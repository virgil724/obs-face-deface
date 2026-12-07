#include "face-tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace {

// Time constants rather than per-sample gains: differentiating a jittery box at a
// high detection rate would otherwise turn a few pixels of noise into a huge velocity.
constexpr float kPositionTauSeconds = 0.03f;
constexpr float kVelocityTauSeconds = 0.15f;
constexpr float kSizeGainGrow = 0.7f;
constexpr float kSizeGainShrink = 0.2f;
constexpr float kProfileRiskGainGrow = 0.7f;
constexpr float kProfileRiskGainShrink = 0.15f;
constexpr float kAngleGain = 0.4f;
constexpr uint64_t kMaxPredictionNs = 120000000ULL;
constexpr float kMinVelocityDtSeconds = 0.004f;
constexpr float kMaxVelocityDtSeconds = 0.25f;
constexpr float kMaxVelocityJumpFactor = 1.0f;
constexpr float kMaxUnexpectedInnovationFactor = 0.5f;
constexpr float kHardVelocityJumpFactor = 1.25f;
constexpr float kJumpVelocityDamping = 0.5f;
constexpr float kMinFaceSize = 1e-4f;
// During hold_ms after a face is lost, gradually expand the mask up to +35% so a
// turning or moving person does not slip out of a frozen circle.
constexpr float kMaxHoldExpansion = 0.35f;
constexpr uint64_t kHoldExpandDurationNs = 500000000ULL;
constexpr float kMaxCoastDisplacement = 1.5f;
constexpr float kCoastDampingRateScale = 2.5f;
constexpr float kOffScreenCoastMargin = 0.05f;

struct TrackerBounds {
	float match_distance;         // Max center distance in units of the larger face size.
	float max_match_size_ratio;   // Max ratio max(track, face) / min(track, face).
	float max_velocity_in_sizes;  // Per-axis velocity cap in face-sizes per second.
	float max_velocity_abs;       // Per-axis velocity cap in normalized screen units per second.
	float max_pred_disp_factor;   // Max |v * dt| prediction displacement relative to track size.
	float max_vel_expand_factor;  // Max 2 * |v| * dt expansion relative to track width / height.
};

constexpr TrackerBounds kDefaultBounds{
	0.75f,
	2.2f,
	12.0f,
	2.0f,
	0.65f,
	0.60f,
};

constexpr TrackerBounds kCrowdBounds{
	0.60f,
	1.8f,
	8.0f,
	1.4f,
	0.45f,
	0.35f,
};

const TrackerBounds &active_bounds(bool crowd_mode)
{
	return crowd_mode ? kCrowdBounds : kDefaultBounds;
}

float max_velocity_for_size(float face_size, const TrackerBounds &bounds)
{
	const float clamped_size = std::max(face_size, kMinFaceSize);
	return std::min(bounds.max_velocity_abs, clamped_size * bounds.max_velocity_in_sizes);
}

float bounded_displacement(float velocity, float dt, float track_size, const TrackerBounds &bounds)
{
	const float max_disp = bounds.max_pred_disp_factor * std::max(track_size, kMinFaceSize);
	return std::clamp(velocity * dt, -max_disp, max_disp);
}

struct CoastDisplacement {
	float dx;
	float dy;
};

CoastDisplacement compute_coast_displacement(float vx, float vy, uint64_t age_ns, uint64_t coast_ns, float damping,
					     float track_size, uint32_t hit_count, const TrackerBounds &bounds)
{
	if (coast_ns > kMaxPredictionNs && age_ns > kMaxPredictionNs && hit_count >= 2) {
		const float t_coast = static_cast<float>(std::min(age_ns, coast_ns)) * 1e-9f;
		const float k = std::clamp(damping, 0.0f, 1.0f) * kCoastDampingRateScale;
		const float eff_t = (k < 1e-3f) ? t_coast : (1.0f - std::exp(-k * t_coast)) / k;
		return {
			std::clamp(vx * eff_t, -kMaxCoastDisplacement, kMaxCoastDisplacement),
			std::clamp(vy * eff_t, -kMaxCoastDisplacement, kMaxCoastDisplacement),
		};
	}
	const float dt = static_cast<float>(std::min(age_ns, kMaxPredictionNs)) * 1e-9f;
	return {
		bounded_displacement(vx, dt, track_size, bounds),
		bounded_displacement(vy, dt, track_size, bounds),
	};
}

float wrap_angle(float angle)
{
	const float pi = std::numbers::pi_v<float>;
	while (angle > pi)
		angle -= 2.0f * pi;
	while (angle < -pi)
		angle += 2.0f * pi;
	return angle;
}

} // namespace

void FaceTracker::dampen_unmatched_velocities(float factor)
{
	const float clamped = std::isfinite(factor) ? std::clamp(factor, 0.0f, 1.0f) : 0.0f;
	for (Track &track : tracks_) {
		if (!track.matched) {
			track.vx *= clamped;
			track.vy *= clamped;
		}
	}
}

void FaceTracker::reset()
{
	tracks_.clear();
	predicted_.clear();
	last_capture_ns_ = 0;
}

void FaceTracker::update(const DetectionBatch &batch)
{
	if (batch.capture_ns <= last_capture_ns_)
		return;
	last_capture_ns_ = batch.capture_ns;

	const TrackerBounds &bounds = active_bounds(crowd_mode_.load(std::memory_order_relaxed));
	const uint64_t coast_ns = coast_ns_.load(std::memory_order_relaxed);
	const float coast_damping = coast_damping_.load(std::memory_order_relaxed);

	for (Track &track : tracks_)
		track.matched = false;

	std::vector<bool> used(batch.faces.size(), false);

	struct Candidate {
		float distance;
		size_t track;
		size_t face;
	};
	std::vector<Candidate> candidates;
	for (size_t t = 0; t < tracks_.size(); t++) {
		const Track &track = tracks_[t];
		const uint64_t age_ns = batch.capture_ns > track.updated_ns ? batch.capture_ns - track.updated_ns : 0;
		const float dt = static_cast<float>(age_ns) * 1e-9f;
		const float track_size = std::max(std::max(track.width, track.height), kMinFaceSize);
		float pred_x = track.cx;
		float pred_y = track.cy;
		const bool use_coast_pred = coast_ns > kMaxPredictionNs && age_ns > kMaxPredictionNs &&
					    age_ns <= coast_ns && track.hit_count >= 2;
		if (use_coast_pred) {
			const CoastDisplacement disp = compute_coast_displacement(
				track.vx, track.vy, age_ns, coast_ns, coast_damping, track_size, track.hit_count,
				bounds);
			pred_x += disp.dx;
			pred_y += disp.dy;
		} else if (dt <= kMaxVelocityDtSeconds) {
			const float pred_dt = static_cast<float>(std::min(age_ns, kMaxPredictionNs)) * 1e-9f;
			pred_x += bounded_displacement(track.vx, pred_dt, track_size, bounds);
			pred_y += bounded_displacement(track.vy, pred_dt, track_size, bounds);
		}
		for (size_t f = 0; f < batch.faces.size(); f++) {
			const FaceDetection &face = batch.faces[f];
			const float face_size = std::max(std::max(face.width, face.height), kMinFaceSize);
			const float size_ratio = std::max(track_size, face_size) / std::min(track_size, face_size);
			if (size_ratio > bounds.max_match_size_ratio)
				continue;
			const float dx = face.cx - pred_x;
			const float dy = face.cy - pred_y;
			const float size = std::max(track_size, face_size);
			const float distance = std::sqrt(dx * dx + dy * dy) / size;
			if (distance < bounds.match_distance)
				candidates.push_back({distance, t, f});
		}
	}
	std::sort(candidates.begin(), candidates.end(),
		  [](const Candidate &a, const Candidate &b) { return a.distance < b.distance; });

	for (const Candidate &candidate : candidates) {
		Track &track = tracks_[candidate.track];
		if (track.matched || used[candidate.face])
			continue;
		const FaceDetection &face = batch.faces[candidate.face];
		track.matched = true;
		used[candidate.face] = true;

		const uint64_t age_ns = batch.capture_ns > track.updated_ns ? batch.capture_ns - track.updated_ns : 0;
		const float dt = static_cast<float>(age_ns) * 1e-9f;
		const float track_size = std::max(std::max(track.width, track.height), kMinFaceSize);
		const float face_size = std::max(std::max(face.width, face.height), kMinFaceSize);
		const float ref_size = std::max(track_size, face_size);

		float predicted_x = track.cx;
		float predicted_y = track.cy;
		const bool reacquired_from_coast = coast_ns > kMaxPredictionNs && age_ns > kMaxPredictionNs &&
						   age_ns <= coast_ns && track.hit_count >= 2;
		if (reacquired_from_coast) {
			const CoastDisplacement disp = compute_coast_displacement(
				track.vx, track.vy, age_ns, coast_ns, coast_damping, track_size, track.hit_count,
				bounds);
			predicted_x += disp.dx;
			predicted_y += disp.dy;
		} else if (dt <= kMaxVelocityDtSeconds) {
			const float pred_dt = static_cast<float>(std::min(age_ns, kMaxPredictionNs)) * 1e-9f;
			predicted_x += bounded_displacement(track.vx, pred_dt, track_size, bounds);
			predicted_y += bounded_displacement(track.vy, pred_dt, track_size, bounds);
		}
		const float position_gain = 1.0f - std::exp(-dt / kPositionTauSeconds);
		track.cx = predicted_x + position_gain * (face.cx - predicted_x);
		track.cy = predicted_y + position_gain * (face.cy - predicted_y);

		if (dt > kMaxVelocityDtSeconds) {
			if (reacquired_from_coast) {
				// Re-locked along a coasted trajectory: smoothly blend decayed coast
				// velocity with average occlusion-gap velocity instead of spiking or zeroing.
				const float k = std::clamp(coast_damping, 0.0f, 1.0f) * kCoastDampingRateScale;
				const float residual_decay = std::exp(-k * dt);
				const float max_vel = max_velocity_for_size(ref_size, bounds);
				const float avg_vx = std::clamp((face.cx - track.measured_x) / dt, -max_vel, max_vel);
				const float avg_vy = std::clamp((face.cy - track.measured_y) / dt, -max_vel, max_vel);
				track.vx = 0.5f * (track.vx * residual_decay) + 0.5f * avg_vx;
				track.vy = 0.5f * (track.vy * residual_decay) + 0.5f * avg_vy;
			} else {
				// Large gap (seek or stall): drop stale pre-gap velocity.
				track.vx = 0.0f;
				track.vy = 0.0f;
			}
		} else if (dt >= kMinVelocityDtSeconds) {
			const float raw_dx = face.cx - track.measured_x;
			const float raw_dy = face.cy - track.measured_y;
			const float raw_jump = std::hypot(raw_dx, raw_dy);
			const float innovation = std::hypot(face.cx - predicted_x, face.cy - predicted_y);
			const bool anomalous_jump =
				raw_jump > kHardVelocityJumpFactor * ref_size ||
				(raw_jump > kMaxVelocityJumpFactor * ref_size &&
				 innovation > kMaxUnexpectedInnovationFactor * ref_size);
			if (anomalous_jump) {
				track.vx *= kJumpVelocityDamping;
				track.vy *= kJumpVelocityDamping;
			} else {
				const float max_vel = max_velocity_for_size(ref_size, bounds);
				const float sample_vx = std::clamp(raw_dx / dt, -max_vel, max_vel);
				const float sample_vy = std::clamp(raw_dy / dt, -max_vel, max_vel);
				const float velocity_gain = 1.0f - std::exp(-dt / kVelocityTauSeconds);
				track.vx += velocity_gain * (sample_vx - track.vx);
				track.vy += velocity_gain * (sample_vy - track.vy);
			}
		}
		track.measured_x = face.cx;
		track.measured_y = face.cy;

		const auto smooth_size = [](float current, float measured) {
			const float gain = measured > current ? kSizeGainGrow : kSizeGainShrink;
			return current + gain * (measured - current);
		};
		track.width = smooth_size(track.width, face.width);
		track.height = smooth_size(track.height, face.height);
		const float updated_size = std::max(std::max(track.width, track.height), kMinFaceSize);
		const float max_vel = max_velocity_for_size(updated_size, bounds);
		track.vx = std::clamp(track.vx, -max_vel, max_vel);
		track.vy = std::clamp(track.vy, -max_vel, max_vel);
		track.angle = wrap_angle(track.angle + kAngleGain * wrap_angle(face.angle - track.angle));
		const float clamped_risk = std::clamp(face.profile_risk, 0.0f, 1.0f);
		const float risk_gain = clamped_risk > track.profile_risk ? kProfileRiskGainGrow : kProfileRiskGainShrink;
		track.profile_risk += risk_gain * (clamped_risk - track.profile_risk);
		track.updated_ns = batch.capture_ns;
		if (track.hit_count < std::numeric_limits<uint32_t>::max())
			++track.hit_count;
	}

	for (size_t f = 0; f < batch.faces.size(); f++) {
		if (used[f])
			continue;
		const FaceDetection &face = batch.faces[f];
		tracks_.push_back({face.cx, face.cy, face.width, face.height, face.angle,
				   std::clamp(face.profile_risk, 0.0f, 1.0f), 0.0f, 0.0f, face.cx, face.cy,
				   batch.capture_ns, true, 1u});
	}
}

const std::vector<TrackedFace> &FaceTracker::predict(uint64_t now_ns)
{
	const uint64_t hold_ns = hold_ns_.load(std::memory_order_relaxed);
	const uint64_t coast_ns = coast_ns_.load(std::memory_order_relaxed);
	const uint64_t retention_ns = std::max(hold_ns, coast_ns);
	const float coast_damping = coast_damping_.load(std::memory_order_relaxed);
	const TrackerBounds &bounds = active_bounds(crowd_mode_.load(std::memory_order_relaxed));

	predicted_.clear();
	size_t write_idx = 0;
	for (size_t i = 0; i < tracks_.size(); ++i) {
		const Track &track = tracks_[i];
		const uint64_t age_ns = now_ns > track.updated_ns ? now_ns - track.updated_ns : 0;
		if (age_ns > retention_ns)
			continue;

		const float dt_vel = static_cast<float>(std::min(age_ns, kMaxPredictionNs)) * 1e-9f;
		const float track_size = std::max(std::max(track.width, track.height), kMinFaceSize);
		float hold_expand = 1.0f;
		if (hold_ns > 0 && age_ns > 0) {
			const uint64_t expand_window = std::min(hold_ns, kHoldExpandDurationNs);
			if (!track.matched) {
				const float t = std::clamp(static_cast<float>(age_ns) / static_cast<float>(expand_window),
							   0.0f, 1.0f);
				hold_expand = 1.0f + kMaxHoldExpansion * t;
			} else if (age_ns > kMaxPredictionNs) {
				const float t = std::clamp(static_cast<float>(age_ns - kMaxPredictionNs) /
								   static_cast<float>(expand_window),
							   0.0f, 1.0f);
				hold_expand = 1.0f + kMaxHoldExpansion * t;
			}
		}

		// Velocity-based width/height expansion stays strictly clamped to kMaxPredictionNs
		// and bounds.max_vel_expand_factor so multi-second coasting never explodes masks.
		const float short_disp_x = bounded_displacement(track.vx, dt_vel, track_size, bounds);
		const float short_disp_y = bounded_displacement(track.vy, dt_vel, track_size, bounds);
		const float vel_expand_w =
			std::min(2.0f * std::abs(short_disp_x), bounds.max_vel_expand_factor * track.width);
		const float vel_expand_h =
			std::min(2.0f * std::abs(short_disp_y), bounds.max_vel_expand_factor * track.height);
		const float pred_w = (track.width + vel_expand_w) * hold_expand;
		const float pred_h = (track.height + vel_expand_h) * hold_expand;

		// Decoupled analytic damped position coasting.
		const CoastDisplacement disp = compute_coast_displacement(
			track.vx, track.vy, age_ns, coast_ns, coast_damping, track_size, track.hit_count, bounds);
		const float pred_cx = track.cx + disp.dx;
		const float pred_cy = track.cy + disp.dy;

		// Off-screen auto-cull during coasting: prune unmatched/stale tracks that glide
		// completely past the frame border so they don't linger at the screen edge.
		if (coast_ns > 0 && (!track.matched || age_ns > kMaxPredictionNs)) {
			const bool off_screen = (pred_cx + 0.5f * pred_w < -kOffScreenCoastMargin) ||
						(pred_cx - 0.5f * pred_w > 1.0f + kOffScreenCoastMargin) ||
						(pred_cy + 0.5f * pred_h < -kOffScreenCoastMargin) ||
						(pred_cy - 0.5f * pred_h > 1.0f + kOffScreenCoastMargin);
			if (off_screen)
				continue;
		}

		if (write_idx != i)
			tracks_[write_idx] = track;
		++write_idx;
		predicted_.push_back({pred_cx, pred_cy, pred_w, pred_h, track.angle, track.profile_risk});
	}
	tracks_.erase(tracks_.begin() + static_cast<ptrdiff_t>(write_idx), tracks_.end());
	return predicted_;
}
