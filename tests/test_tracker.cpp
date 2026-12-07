// Unit tests for FaceTracker. Exits non-zero on the first failure.

#include "face-tracker.hpp"
#include "mask-geometry.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr uint64_t kMs = 1000000ULL;

#define CHECK(condition)                                                          \
	do {                                                                      \
		if (!(condition)) {                                               \
			std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #condition); \
			std::exit(1);                                             \
		}                                                                 \
	} while (0)

DetectionBatch batch(uint64_t t_ms, std::vector<FaceDetection> faces)
{
	DetectionBatch out;
	out.capture_ns = t_ms * kMs;
	out.faces = std::move(faces);
	return out;
}

FaceDetection face(float cx, float cy, float size = 0.2f)
{
	return {cx, cy, size, size, 0.9f, 0.0f};
}

void new_face_is_masked_immediately()
{
	FaceTracker tracker;
	tracker.update(batch(100, {face(0.5f, 0.5f)}));
	const auto &faces = tracker.predict(100 * kMs);
	CHECK(faces.size() == 1);
	CHECK(std::abs(faces[0].cx - 0.5f) < 1e-5f);
}

void missed_detection_holds_then_expires()
{
	FaceTracker tracker;
	tracker.set_hold_ms(500);
	tracker.update(batch(100, {face(0.5f, 0.5f)}));
	tracker.update(batch(133, {}));
	CHECK(tracker.predict(500 * kMs).size() == 1);
	CHECK(tracker.predict(601 * kMs).empty());
}

void moving_face_is_extrapolated_with_a_bound()
{
	FaceTracker tracker;
	// 0.5 units per second to the right, sampled at 30 Hz.
	for (int i = 0; i < 20; i++)
		tracker.update(batch(1000 + i * 33, {face(0.2f + 0.5f * i * 0.033f, 0.5f)}));

	const float last_x = 0.2f + 0.5f * 19 * 0.033f;
	const uint64_t last_ms = 1000 + 19 * 33;

	const float ahead = tracker.predict((last_ms + 50) * kMs)[0].cx;
	CHECK(std::abs(ahead - (last_x + 0.025f)) < 0.01f);

	// Prediction stops at the bound however long detection has been silent.
	const float capped = tracker.predict((last_ms + 120) * kMs)[0].cx;
	const float stale = tracker.predict((last_ms + 400) * kMs)[0].cx;
	CHECK(std::abs(capped - stale) < 1e-5f);
}

void box_jitter_does_not_become_velocity()
{
	FaceTracker tracker;
	// A still face at 60 Hz whose box jitters by 1% of the frame width.
	for (int i = 0; i < 60; i++) {
		const float jitter = i % 2 == 0 ? 0.01f : -0.01f;
		tracker.update(batch(1000 + i * 16, {face(0.5f + jitter, 0.5f)}));
	}
	const uint64_t last_ms = 1000 + 59 * 16;
	const TrackedFace predicted = tracker.predict((last_ms + 120) * kMs)[0];
	CHECK(std::abs(predicted.cx - 0.5f) < 0.03f);
}

void mask_grows_with_motion()
{
	FaceTracker still;
	FaceTracker moving;
	for (int i = 0; i < 20; i++) {
		still.update(batch(1000 + i * 33, {face(0.5f, 0.5f)}));
		moving.update(batch(1000 + i * 33, {face(0.2f + 0.5f * i * 0.033f, 0.5f)}));
	}
	const uint64_t now = (1000 + 19 * 33 + 50) * kMs;
	CHECK(moving.predict(now)[0].width > still.predict(now)[0].width + 0.03f);
	CHECK(std::abs(moving.predict(now)[0].height - still.predict(now)[0].height) < 1e-3f);
}

void separate_faces_keep_separate_tracks()
{
	FaceTracker tracker;
	tracker.update(batch(100, {face(0.2f, 0.5f), face(0.8f, 0.5f)}));
	tracker.update(batch(133, {face(0.81f, 0.5f), face(0.21f, 0.5f)}));
	const auto &faces = tracker.predict(133 * kMs);
	CHECK(faces.size() == 2);
	CHECK(faces[0].cx < 0.3f);
	CHECK(faces[1].cx > 0.7f);
}

void distant_detection_starts_a_new_track()
{
	FaceTracker tracker;
	tracker.update(batch(100, {face(0.1f, 0.5f)}));
	tracker.update(batch(133, {face(0.9f, 0.5f)}));
	CHECK(tracker.predict(133 * kMs).size() == 2);
}

void size_grows_faster_than_it_shrinks()
{
	FaceTracker grow;
	grow.update(batch(100, {face(0.5f, 0.5f, 0.2f)}));
	grow.update(batch(133, {face(0.5f, 0.5f, 0.4f)}));

	FaceTracker shrink;
	shrink.update(batch(100, {face(0.5f, 0.5f, 0.4f)}));
	shrink.update(batch(133, {face(0.5f, 0.5f, 0.2f)}));

	const float grown = grow.predict(133 * kMs)[0].width - 0.2f;
	const float shrunk = 0.4f - shrink.predict(133 * kMs)[0].width;
	CHECK(grown > shrunk);
}

void out_of_order_batch_is_ignored()
{
	FaceTracker tracker;
	tracker.update(batch(200, {face(0.5f, 0.5f)}));
	tracker.update(batch(100, {face(0.1f, 0.1f)}));
	CHECK(tracker.last_capture_ns() == 200 * kMs);
	CHECK(tracker.predict(200 * kMs).size() == 1);
}

void angle_interpolates_across_the_wrap()
{
	FaceTracker tracker;
	FaceDetection a = face(0.5f, 0.5f);
	a.angle = 3.1f;
	FaceDetection b = a;
	b.angle = -3.1f;
	tracker.update(batch(100, {a}));
	tracker.update(batch(133, {b}));
	// The short way round stays near +/-pi rather than swinging through zero.
	CHECK(std::abs(tracker.predict(133 * kMs)[0].angle) > 3.0f);
}

void velocity_predicted_matching_keeps_fast_face_on_single_track()
{
	FaceTracker tracker;
	const float vx = 1.6f; // Normalized units per second.
	const float size = 0.15f;
	uint64_t t_ms = 1000;
	float x = 0.1f;
	for (int i = 0; i < 15; i++) {
		tracker.update(batch(t_ms, {face(x, 0.5f, size)}));
		t_ms += 33;
		x += vx * 0.033f;
	}

	// Simulate a 100ms gap: face moves 0.16 units (> 0.75 * 0.15 = 0.1125 from stale
	// position, so unpredicted matching would spawn a duplicate track).
	const uint64_t gap_ms = 100;
	const uint64_t resume_ms = (t_ms - 33) + gap_ms;
	const float resume_x = (x - vx * 0.033f) + vx * (gap_ms * 1e-3f);
	tracker.update(batch(resume_ms, {face(resume_x, 0.5f, size)}));

	const auto &faces = tracker.predict(resume_ms * kMs);
	CHECK(faces.size() == 1);
	const float cx_at_resume = faces[0].cx;
	CHECK(std::abs(cx_at_resume - resume_x) < 0.03f);

	// Velocity survived the gap and still extrapolates forward.
	const float ahead = tracker.predict((resume_ms + 50) * kMs)[0].cx;
	CHECK(ahead > cx_at_resume + 0.04f);
}

void lost_face_expands_during_hold_with_cap()
{
	FaceTracker tracker;
	tracker.set_hold_ms(2000);
	const float base_size = 0.2f;
	tracker.update(batch(100, {face(0.5f, 0.5f, base_size)}));
	tracker.update(batch(133, {})); // Face lost.

	const float w_early = tracker.predict(150 * kMs)[0].width;
	const float w_mid = tracker.predict(350 * kMs)[0].width;
	const float w_full = tracker.predict(700 * kMs)[0].width;
	const float w_late = tracker.predict(1600 * kMs)[0].width;

	CHECK(w_early > base_size);
	CHECK(w_mid > w_early + 0.01f);
	CHECK(w_full > w_mid + 0.01f);
	// Capped at +35% even during a long hold window.
	CHECK(std::abs(w_full - base_size * 1.35f) < 1e-3f);
	CHECK(std::abs(w_late - base_size * 1.35f) < 1e-3f);

	// Expires cleanly after hold_ms.
	CHECK(tracker.predict(2101 * kMs).empty());
}

void profile_risk_and_mask_widening()
{
	// Frontal face: nose centered between eyes and ears.
	const std::array<FaceKeypoint, kBlazeFaceKeypointCount> frontal = {{
		{0.45f, 0.45f}, // right eye
		{0.55f, 0.45f}, // left eye
		{0.50f, 0.52f}, // nose tip
		{0.50f, 0.58f}, // mouth
		{0.38f, 0.50f}, // right ear
		{0.62f, 0.50f}, // left ear
	}};
	const float frontal_risk = compute_profile_risk(frontal, 6, 1920.0f, 1080.0f);
	CHECK(frontal_risk < 0.05f);

	// Roll-invariant: 45-degree tilted frontal face should still have low profile_risk.
	const float c = std::cos(0.785398f);
	const float s = std::sin(0.785398f);
	std::array<FaceKeypoint, kBlazeFaceKeypointCount> rolled{};
	for (size_t i = 0; i < kBlazeFaceKeypointCount; i++) {
		const float dx = frontal[i].x - 0.5f;
		const float dy = frontal[i].y - 0.5f;
		rolled[i] = {0.5f + dx * c - dy * s, 0.5f + dx * s + dy * c};
	}
	const float rolled_risk = compute_profile_risk(rolled, 6, 1000.0f, 1000.0f);
	CHECK(rolled_risk < 0.05f);

	// Turned / side-profile face: nose shifts strongly toward one eye and ear.
	const std::array<FaceKeypoint, kBlazeFaceKeypointCount> profile = {{
		{0.48f, 0.45f}, // right eye
		{0.55f, 0.45f}, // left eye
		{0.555f, 0.52f}, // nose tip past left eye
		{0.54f, 0.58f}, // mouth
		{0.39f, 0.50f}, // right ear
		{0.57f, 0.50f}, // left ear
	}};
	const float turned_risk = compute_profile_risk(profile, 6, 1920.0f, 1080.0f);
	CHECK(turned_risk > 0.75f);

	// Tracker propagates profile_risk and widens more quickly than it shrinks.
	FaceTracker tracker;
	FaceDetection f0 = face(0.5f, 0.5f, 0.2f);
	f0.profile_risk = frontal_risk;
	FaceDetection f1 = f0;
	f1.profile_risk = turned_risk;
	tracker.update(batch(100, {f0}));
	const TrackedFace tf_frontal = tracker.predict(100 * kMs)[0];
	tracker.update(batch(133, {f1}));
	const TrackedFace tf_turned = tracker.predict(133 * kMs)[0];
	CHECK(tf_turned.profile_risk > 0.5f);

	// Geometry widens mask radius and icon size for turned faces.
	const FaceCircle c_frontal = face_circle(tf_frontal, 1920, 1080, kFeatherSoft, 1.0f);
	const FaceCircle c_turned = face_circle(tf_turned, 1920, 1080, kFeatherSoft, 1.0f);
	CHECK(c_turned.inner_radius > c_frontal.inner_radius * 1.15f);
	CHECK(c_turned.outer_radius > c_frontal.outer_radius * 1.15f);

	const IconPlacement p_frontal = icon_placement(tf_frontal, 1920, 1080, 1.0f);
	const IconPlacement p_turned = icon_placement(tf_turned, 1920, 1080, 1.0f);
	CHECK(p_turned.height > p_frontal.height * 1.15f);
}

void reset_clears_tracks_and_capture_history()
{
	FaceTracker tracker;
	tracker.update(batch(500, {face(0.5f, 0.5f)}));
	CHECK(tracker.last_capture_ns() == 500 * kMs);
	CHECK(tracker.predict(500 * kMs).size() == 1);

	tracker.reset();
	CHECK(tracker.last_capture_ns() == 0);
	CHECK(tracker.predict(500 * kMs).empty());

	// Fresh batch after reset is accepted even with a smaller timestamp.
	tracker.update(batch(100, {face(0.3f, 0.4f)}));
	CHECK(tracker.last_capture_ns() == 100 * kMs);
	CHECK(tracker.predict(100 * kMs).size() == 1);
}

} // namespace

int main()
{
	new_face_is_masked_immediately();
	missed_detection_holds_then_expires();
	moving_face_is_extrapolated_with_a_bound();
	box_jitter_does_not_become_velocity();
	mask_grows_with_motion();
	separate_faces_keep_separate_tracks();
	distant_detection_starts_a_new_track();
	size_grows_faster_than_it_shrinks();
	out_of_order_batch_is_ignored();
	angle_interpolates_across_the_wrap();
	velocity_predicted_matching_keeps_fast_face_on_single_track();
	lost_face_expands_during_hold_with_cap();
	profile_risk_and_mask_widening();
	reset_clears_tracks_and_capture_history();
	std::printf("all tracker tests passed\n");
	return 0;
}
