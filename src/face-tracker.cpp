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
constexpr float kAngleGain = 0.4f;
constexpr float kMatchDistance = 0.75f; // In units of the larger face size.
constexpr uint64_t kMaxPredictionNs = 120000000ULL;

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
		for (size_t f = 0; f < batch.faces.size(); f++) {
			const Track &track = tracks_[t];
			const FaceDetection &face = batch.faces[f];
			const float dx = face.cx - track.cx;
			const float dy = face.cy - track.cy;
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

		const float dt = static_cast<float>(batch.capture_ns - track.updated_ns) * 1e-9f;
		const float predicted_x = track.cx + track.vx * dt;
		const float predicted_y = track.cy + track.vy * dt;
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
		track.updated_ns = batch.capture_ns;
	}

	for (size_t f = 0; f < batch.faces.size(); f++) {
		if (used[f])
			continue;
		const FaceDetection &face = batch.faces[f];
		tracks_.push_back({face.cx, face.cy, face.width, face.height, face.angle, 0.0f, 0.0f, face.cx, face.cy,
				   batch.capture_ns, true});
	}
}

const std::vector<TrackedFace> &FaceTracker::predict(uint64_t now_ns)
{
	tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
				     [&](const Track &track) {
					     return now_ns > track.updated_ns && now_ns - track.updated_ns > hold_ns_;
				     }),
		      tracks_.end());

	predicted_.clear();
	for (const Track &track : tracks_) {
		const uint64_t age_ns = now_ns > track.updated_ns ? now_ns - track.updated_ns : 0;
		const float dt = static_cast<float>(std::min(age_ns, kMaxPredictionNs)) * 1e-9f;
		// The prediction can be wrong by about as far as it moved the face, so the
		// mask also grows by that distance on each side.
		predicted_.push_back({track.cx + track.vx * dt, track.cy + track.vy * dt,
				      track.width + 2.0f * std::abs(track.vx) * dt,
				      track.height + 2.0f * std::abs(track.vy) * dt, track.angle});
	}
	return predicted_;
}
