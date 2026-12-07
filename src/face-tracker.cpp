#include "face-tracker.hpp"

#include <algorithm>
#include <cmath>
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
constexpr float kMatchDistance = 0.75f; // In units of the larger face size.
constexpr uint64_t kMaxPredictionNs = 120000000ULL;
// During hold_ms after a face is lost, gradually expand the mask up to +35% so a
// turning or moving person does not slip out of a frozen circle.
constexpr float kMaxHoldExpansion = 0.35f;
constexpr uint64_t kHoldExpandDurationNs = 500000000ULL;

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
		const float pred_dt = static_cast<float>(std::min(age_ns, kMaxPredictionNs)) * 1e-9f;
		const float pred_x = track.cx + track.vx * pred_dt;
		const float pred_y = track.cy + track.vy * pred_dt;
		for (size_t f = 0; f < batch.faces.size(); f++) {
			const FaceDetection &face = batch.faces[f];
			const float dx = face.cx - pred_x;
			const float dy = face.cy - pred_y;
			const float size = std::max({track.width, track.height, face.width, face.height});
			const float distance = std::sqrt(dx * dx + dy * dy) / std::max(size, 1e-4f);
			if (distance < kMatchDistance)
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
		const float pred_dt = static_cast<float>(std::min(age_ns, kMaxPredictionNs)) * 1e-9f;
		const float predicted_x = track.cx + track.vx * pred_dt;
		const float predicted_y = track.cy + track.vy * pred_dt;
		const float position_gain = 1.0f - std::exp(-dt / kPositionTauSeconds);
		track.cx = predicted_x + position_gain * (face.cx - predicted_x);
		track.cy = predicted_y + position_gain * (face.cy - predicted_y);
		if (dt > 0.0f) {
			const float velocity_gain = 1.0f - std::exp(-dt / kVelocityTauSeconds);
			track.vx += velocity_gain * ((face.cx - track.measured_x) / dt - track.vx);
			track.vy += velocity_gain * ((face.cy - track.measured_y) / dt - track.vy);
		}
		track.measured_x = face.cx;
		track.measured_y = face.cy;

		const auto smooth_size = [](float current, float measured) {
			const float gain = measured > current ? kSizeGainGrow : kSizeGainShrink;
			return current + gain * (measured - current);
		};
		track.width = smooth_size(track.width, face.width);
		track.height = smooth_size(track.height, face.height);
		track.angle = wrap_angle(track.angle + kAngleGain * wrap_angle(face.angle - track.angle));
		const float clamped_risk = std::clamp(face.profile_risk, 0.0f, 1.0f);
		const float risk_gain = clamped_risk > track.profile_risk ? kProfileRiskGainGrow : kProfileRiskGainShrink;
		track.profile_risk += risk_gain * (clamped_risk - track.profile_risk);
		track.updated_ns = batch.capture_ns;
	}

	for (size_t f = 0; f < batch.faces.size(); f++) {
		if (used[f])
			continue;
		const FaceDetection &face = batch.faces[f];
		tracks_.push_back({face.cx, face.cy, face.width, face.height, face.angle,
				   std::clamp(face.profile_risk, 0.0f, 1.0f), 0.0f, 0.0f, face.cx, face.cy,
				   batch.capture_ns, true});
	}
}

const std::vector<TrackedFace> &FaceTracker::predict(uint64_t now_ns)
{
	const uint64_t hold_ns = hold_ns_.load(std::memory_order_relaxed);
	tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
				     [&](const Track &track) {
					     return now_ns > track.updated_ns && now_ns - track.updated_ns > hold_ns;
				     }),
		      tracks_.end());

	predicted_.clear();
	for (const Track &track : tracks_) {
		const uint64_t age_ns = now_ns > track.updated_ns ? now_ns - track.updated_ns : 0;
		const float dt = static_cast<float>(std::min(age_ns, kMaxPredictionNs)) * 1e-9f;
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
		// The prediction can be wrong by about as far as it moved the face, so the
		// mask also grows by that distance on each side, and gradually expands during hold.
		const float pred_w = (track.width + 2.0f * std::abs(track.vx) * dt) * hold_expand;
		const float pred_h = (track.height + 2.0f * std::abs(track.vy) * dt) * hold_expand;
		predicted_.push_back({track.cx + track.vx * dt, track.cy + track.vy * dt, pred_w, pred_h, track.angle,
				      track.profile_risk});
	}
	return predicted_;
}
