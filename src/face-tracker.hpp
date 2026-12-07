/*
 * Smooths detections over time and predicts where faces are "now".
 *
 * Detection results always describe a frame from the past, and BlazeFace drops
 * faces for a frame or two during motion. Tracks therefore extrapolate across the
 * pipeline latency and outlive a missed detection, because a mask that lingers is
 * harmless while a mask that drops out shows the face.
 */

#pragma once

#include "face-detector.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

struct TrackedFace {
	float cx = 0.0f;
	float cy = 0.0f;
	float width = 0.0f;
	float height = 0.0f;
	float angle = 0.0f;
	float profile_risk = 0.0f;
};

class FaceTracker {
public:
	void set_hold_ms(uint32_t ms)
	{
		hold_ns_.store(static_cast<uint64_t>(ms) * 1000000ULL, std::memory_order_relaxed);
	}

	// Duration (ms) a lost face keeps gliding along its velocity vector.
	// Defaults to 0 (disabled) on raw FaceTracker for backwards compatibility.
	void set_coast_ms(uint32_t ms)
	{
		coast_ns_.store(static_cast<uint64_t>(ms) * 1000000ULL, std::memory_order_relaxed);
	}

	uint32_t coast_ms() const
	{
		return static_cast<uint32_t>(coast_ns_.load(std::memory_order_relaxed) / 1000000ULL);
	}

	// Exponential velocity damping during coasting in [0.0, 1.0].
	// 0.0 = pure constant-velocity straight coast; 1.0 = strong exponential brake.
	void set_coast_damping(float damping)
	{
		const float clamped = std::isfinite(damping) ? std::clamp(damping, 0.0f, 1.0f) : 0.25f;
		coast_damping_.store(clamped, std::memory_order_relaxed);
	}

	float coast_damping() const { return coast_damping_.load(std::memory_order_relaxed); }

	// Tightens matching, velocity, and expansion caps for dense IRL crowds so
	// masks stay crisp without bleeding onto adjacent pedestrians.
	void set_crowd_mode(bool enabled) { crowd_mode_.store(enabled, std::memory_order_relaxed); }

	bool crowd_mode() const { return crowd_mode_.load(std::memory_order_relaxed); }

	// Multiplies vx/vy of tracks not matched in the latest update by clamp(factor, 0, 1)
	// so old coast vectors brake immediately on a sharp global camera whip-pan or cut.
	void dampen_unmatched_velocities(float factor);

	// Clears all tracks and resets capture history (e.g., on resolution or model change).
	void reset();

	// Batches must arrive in capture order; older ones are ignored.
	void update(const DetectionBatch &batch);

	// Faces predicted for `now_ns`. Expired tracks are dropped.
	const std::vector<TrackedFace> &predict(uint64_t now_ns);

	// Capture time of the newest batch, or 0 if none has arrived.
	uint64_t last_capture_ns() const { return last_capture_ns_; }

private:
	struct Track {
		float cx, cy, width, height, angle, profile_risk;
		float vx, vy; // Normalized units per second.
		float measured_x, measured_y;
		uint64_t updated_ns;
		bool matched;
		uint32_t hit_count = 1;
	};

	std::vector<Track> tracks_;
	std::vector<TrackedFace> predicted_;
	std::atomic<uint64_t> hold_ns_{500000000ULL};
	std::atomic<uint64_t> coast_ns_{0ULL};
	std::atomic<float> coast_damping_{0.25f};
	std::atomic<bool> crowd_mode_{false};
	uint64_t last_capture_ns_ = 0;
};
