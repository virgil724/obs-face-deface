/*
 * Fast CPU motion tripwire for privacy fail-closed protection.
 *
 * Downsamples staged RGBA/RGB frames to a fixed 64x36 grayscale grid and
 * computes normalized L1/SAD frame difference in <0.2 ms CPU. A sudden camera
 * whip-pan, tripod collapse, scene cut, or exposure flash immediately latches
 * the tripwire until `stable_frames_required` consecutive quiet frames elapse.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

struct MotionTripwireConfig {
	bool enabled = true;
	// Normalized L1/SAD threshold in (0, 1]. Default 0.14 catches whip-pans,
	// tripod collapses, scene cuts, and exposure flashes while ignoring normal
	// talking/hand motion (~0.01 - 0.05).
	float threshold = 0.14f;
	// Schmitt-trigger release ratio in [0.1, 1.0]. While latched, a frame only
	// counts as stable when diff <= threshold * release_ratio.
	float release_ratio = 0.65f;
	// Consecutive stable frames required to unlatch.
	uint32_t stable_frames_required = 4;

	// Maps a UI sensitivity slider in [0.0, 1.0] (0 = least sensitive,
	// 1 = most sensitive) to a recommended normalized L1 threshold.
	static float threshold_from_sensitivity(float sensitivity);
};

struct MotionTripwireResult {
	float diff = 0.0f;
	bool tripped_this_frame = false;
	bool latched = false;
	uint32_t stable_frames = 0;
};

class MotionTripwire {
public:
	static constexpr uint32_t kGridWidth = 64;
	static constexpr uint32_t kGridHeight = 36;
	static constexpr size_t kGridSize = static_cast<size_t>(kGridWidth) * static_cast<size_t>(kGridHeight);

	MotionTripwire() = default;
	explicit MotionTripwire(const MotionTripwireConfig &config);

	void configure(const MotionTripwireConfig &config);
	const MotionTripwireConfig &config() const { return config_; }

	// Evaluates a newly staged RGBA (channels == 4) or RGB (channels == 3)
	// frame. `stride_bytes` may be 0 for tightly packed rows.
	// Safe against null/empty/invalid dimensions (returns current state).
	MotionTripwireResult update(const uint8_t *pixels, int width, int height, uint32_t stride_bytes = 0,
				    int channels = 4);

	// Immediately latches the tripwire (e.g., on resolution change or scene switch)
	// until `stable_frames_required` quiet frames are observed.
	void force_latch();

	// Clears baseline frame and latch state.
	void reset();

	bool is_latched() const { return latched_; }
	bool has_baseline() const { return has_prev_; }
	float last_diff() const { return last_diff_; }
	uint32_t stable_frames() const { return stable_frames_; }

private:
	static void downsample_luma(const uint8_t *pixels, int width, int height, uint32_t stride_bytes, int channels,
				    std::array<uint8_t, kGridSize> &out);

	MotionTripwireConfig config_{};
	std::array<uint8_t, kGridSize> prev_{};
	std::array<uint8_t, kGridSize> curr_{};
	bool has_prev_ = false;
	bool latched_ = false;
	float last_diff_ = 0.0f;
	uint32_t stable_frames_ = 0;
};
