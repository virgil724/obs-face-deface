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

void crossing_pedestrians_of_different_sizes_do_not_cross_match()
{
	FaceTracker tracker;
	tracker.set_hold_ms(500);

	const float fg_size = 0.18f;
	const float bg_size = 0.04f;
	uint64_t t_ms = 1000;

	// Foreground pedestrian walks left-to-right across a distant pedestrian's position.
	for (int i = 0; i < 12; i++) {
		const float fg_x = 0.35f + 0.025f * static_cast<float>(i);
		const float bg_x = 0.52f - 0.004f * static_cast<float>(i);
		tracker.update(batch(t_ms, {face(fg_x, 0.5f, fg_size), face(bg_x, 0.5f, bg_size)}));
		const auto &faces = tracker.predict((t_ms + 33) * kMs);
		CHECK(faces.size() == 2);
		bool saw_fg = false;
		bool saw_bg = false;
		for (const TrackedFace &tf : faces) {
			if (tf.width > 0.12f) {
				saw_fg = true;
				// Foreground mask never explodes into a full-body blob.
				CHECK(tf.width <= fg_size * 1.65f);
				CHECK(tf.height <= fg_size * 1.65f);
			} else {
				saw_bg = true;
				// Distant pedestrian stays crisp and never inherits foreground scale.
				CHECK(tf.width <= bg_size * 1.65f);
				CHECK(tf.height <= bg_size * 1.65f);
			}
		}
		CHECK(saw_fg && saw_bg);
		t_ms += 33;
	}

	// Occlusion test: foreground face drops out while a tiny distant face sits directly
	// inside the foreground box (center offset 0.02 << 0.75 * 0.18).
	FaceTracker occluded;
	occluded.set_hold_ms(500);
	occluded.update(batch(100, {face(0.50f, 0.50f, fg_size)}));
	occluded.update(batch(133, {face(0.52f, 0.50f, bg_size)}));
	const auto &after = occluded.predict(166 * kMs);
	// Scale-incompatible tiny face must spawn its own track instead of stealing the big track.
	CHECK(after.size() == 2);
	bool has_large = false;
	bool has_small = false;
	for (const TrackedFace &tf : after) {
		if (tf.width >= fg_size) {
			has_large = true;
			CHECK(tf.width <= fg_size * 1.40f);
		} else {
			has_small = true;
			CHECK(tf.width <= bg_size * 1.15f);
		}
	}
	CHECK(has_large && has_small);
}

void video_seek_and_whip_pan_never_explode_mask()
{
	// 1) Camera whip-pan: extreme per-frame jumps plus a tiny-dt timestamp burst.
	FaceTracker pan;
	pan.set_hold_ms(500);
	const float size = 0.16f;
	uint64_t t_ms = 1000;
	float x = 0.10f;
	for (int i = 0; i < 10; i++) {
		pan.update(batch(t_ms, {face(x, 0.5f, size)}));
		const auto &active = pan.predict((t_ms + 120) * kMs);
		CHECK(!active.empty());
		bool saw_matched_bounded = false;
		for (const TrackedFace &tf : active) {
			// Even any unmatched ghost track held during a whip-pan stays strictly
			// within (1 + 0.60) * 1.35 = 2.16x face size (never a 5x-10x full-body blob).
			CHECK(tf.width <= size * 1.60f * 1.35f + 1e-3f);
			CHECK(tf.height <= size * 1.60f * 1.35f + 1e-3f);
			// The actively matched track at the latest position stays <= 1.60x face size.
			if (std::abs(tf.cx - x) < size * 1.2f && tf.width <= size * 1.60f + 1e-3f &&
			    tf.height <= size * 1.60f + 1e-3f)
				saw_matched_bounded = true;
		}
		CHECK(saw_matched_bounded);
		t_ms += (i == 4) ? 2 : 33; // Inject a 2ms burst frame glitch.
		x += 0.10f;                // ~3.0 screen-widths/sec whip-pan.
	}

	// Even when the face is lost after a whip-pan and enters full hold_ms expansion,
	// pred_w stays bounded by (1 + 0.60) * 1.35 = 2.16x face size (never 5x-10x blobs).
	pan.update(batch(t_ms, {}));
	const auto &held = pan.predict((t_ms + 450) * kMs);
	CHECK(!held.empty());
	for (const TrackedFace &tf : held) {
		CHECK(tf.width <= size * 1.60f * 1.35f + 1e-3f);
		CHECK(tf.height <= size * 1.60f * 1.35f + 1e-3f);
	}

	// 2) Sustained fast single-track pan: verify active velocity expansion cap (+60%)
	// and displacement cap (0.65 * size) hold strictly on a single matched track.
	FaceTracker fast_pan;
	fast_pan.set_hold_ms(500);
	uint64_t fp_ms = 1000;
	float fp_x = 0.05f;
	for (int i = 0; i < 15; i++) {
		fast_pan.update(batch(fp_ms, {face(fp_x, 0.5f, size)}));
		fp_ms += 33;
		fp_x += 0.08f; // ~2.42 screen-widths/sec (above kDefaultBounds.max_velocity_abs = 2.0).
	}
	const uint64_t fp_last_ms = fp_ms - 33;
	const std::vector<TrackedFace> fp_now = fast_pan.predict(fp_last_ms * kMs);
	const std::vector<TrackedFace> fp_ahead = fast_pan.predict((fp_last_ms + 120) * kMs);
	CHECK(fp_now.size() == 1);
	CHECK(fp_ahead.size() == 1);
	CHECK(fp_ahead[0].width <= size * 1.60f + 1e-3f);
	CHECK(fp_ahead[0].height <= size * 1.01f);
	CHECK(fp_ahead[0].cx > fp_now[0].cx + 0.05f);
	CHECK(std::abs(fp_ahead[0].cx - fp_now[0].cx) <= 0.65f * size + 1e-3f);

	// 3) Video seek / stall (> 250ms gap within hold_ms): stale pre-seek velocity is cleared.
	FaceTracker seek;
	seek.set_hold_ms(600);
	const float seek_size = 0.18f;
	uint64_t s_ms = 1000;
	float sx = 0.20f;
	for (int i = 0; i < 12; i++) {
		seek.update(batch(s_ms, {face(sx, 0.5f, seek_size)}));
		s_ms += 33;
		sx += 1.4f * 0.033f;
	}
	const uint64_t last_ms = s_ms - 33;
	const float last_x = sx - 1.4f * 0.033f;

	// Seek forward 350ms (> 250ms velocity reset threshold) with a face near the old spot.
	const uint64_t post_seek_ms = last_ms + 350;
	const float post_seek_x = last_x + 0.04f;
	seek.update(batch(post_seek_ms, {face(post_seek_x, 0.5f, seek_size)}));

	const std::vector<TrackedFace> at_seek = seek.predict(post_seek_ms * kMs);
	CHECK(at_seek.size() == 1);
	const std::vector<TrackedFace> after_seek = seek.predict((post_seek_ms + 100) * kMs);
	CHECK(after_seek.size() == 1);
	// Velocity was zeroed by the seek gap, so there is no forward drift or velocity bloat.
	CHECK(std::abs(after_seek[0].cx - at_seek[0].cx) < 1e-4f);
	CHECK(after_seek[0].width <= seek_size * 1.02f);

	// 4) Anomalous jump (> 1.25 * size) on an already-moving track dampens velocity
	// instead of injecting a massive spike.
	FaceTracker jump;
	const float j_size = 0.16f;
	uint64_t j_ms = 1000;
	float jx = 0.10f;
	for (int i = 0; i < 12; i++) {
		jump.update(batch(j_ms, {face(jx, 0.5f, j_size)}));
		j_ms += 33;
		jx += 1.5f * 0.033f;
	}
	const uint64_t j_last_ms = j_ms - 33;
	const float j_last_x = jx - 1.5f * 0.033f;
	const std::vector<TrackedFace> before_now = jump.predict(j_last_ms * kMs);
	const std::vector<TrackedFace> before_ahead = jump.predict((j_last_ms + 50) * kMs);
	const float pre_jump_step = before_ahead[0].cx - before_now[0].cx;

	// Jump by 0.21f (> 1.25 * 0.16 = 0.20f) over 80ms; still within predicted match gate.
	const uint64_t j_after_ms = j_last_ms + 80;
	jump.update(batch(j_after_ms, {face(j_last_x + 0.21f, 0.5f, j_size)}));
	const std::vector<TrackedFace> after_now = jump.predict(j_after_ms * kMs);
	const std::vector<TrackedFace> after_ahead = jump.predict((j_after_ms + 50) * kMs);
	CHECK(after_now.size() == 1);
	CHECK(after_ahead.size() == 1);
	const float post_jump_step = after_ahead[0].cx - after_now[0].cx;
	CHECK(post_jump_step < pre_jump_step * 0.7f);
	CHECK(after_ahead[0].width <= j_size * 1.60f + 1e-3f);
}

void normal_fast_head_movement_tracks_smoothly()
{
	FaceTracker tracker;
	const float size = 0.18f;
	const float vx = 0.9f;
	const float vy = 0.5f;
	uint64_t t_ms = 1000;
	float x = 0.15f;
	float y = 0.25f;

	for (int i = 0; i < 14; i++) {
		tracker.update(batch(t_ms, {face(x, y, size)}));
		t_ms += 33;
		x += vx * 0.033f;
		y += vy * 0.033f;
	}

	// Brief 99ms dropout (2 missed frames) during fast diagonal head movement.
	const uint64_t resume_ms = (t_ms - 33) + 99;
	const float resume_x = (x - vx * 0.033f) + vx * 0.099f;
	const float resume_y = (y - vy * 0.033f) + vy * 0.099f;
	tracker.update(batch(resume_ms, {face(resume_x, resume_y, size)}));

	const std::vector<TrackedFace> at_resume = tracker.predict(resume_ms * kMs);
	CHECK(at_resume.size() == 1);
	CHECK(std::abs(at_resume[0].cx - resume_x) < 0.03f);
	CHECK(std::abs(at_resume[0].cy - resume_y) < 0.03f);

	// Predictive tracking continues smoothly and expands within bounds.
	const std::vector<TrackedFace> ahead = tracker.predict((resume_ms + 50) * kMs);
	CHECK(ahead.size() == 1);
	CHECK(ahead[0].cx > at_resume[0].cx + 0.03f);
	CHECK(ahead[0].cy > at_resume[0].cy + 0.015f);
	CHECK(ahead[0].width > size + 0.03f);
	CHECK(ahead[0].width <= size * 1.61f);
	CHECK(ahead[0].height <= size * 1.61f);
}

void crowd_mode_tightens_expansion_and_matching()
{
	FaceTracker normal;
	FaceTracker crowd;
	CHECK(!normal.crowd_mode());
	crowd.set_crowd_mode(true);
	CHECK(crowd.crowd_mode());

	const float size = 0.12f;
	const float vx = 0.9f;
	uint64_t t_ms = 1000;
	float x = 0.15f;
	for (int i = 0; i < 15; i++) {
		const DetectionBatch b = batch(t_ms, {face(x, 0.5f, size)});
		normal.update(b);
		crowd.update(b);
		t_ms += 33;
		x += vx * 0.033f;
	}

	const uint64_t eval_ns = (t_ms - 33 + 100) * kMs;
	const auto &n_faces = normal.predict(eval_ns);
	const auto &c_faces = crowd.predict(eval_ns);
	CHECK(n_faces.size() == 1);
	CHECK(c_faces.size() == 1);
	// Crowd mode caps velocity expansion tighter (+35% vs +60%) so dense crowds stay crisp.
	CHECK(c_faces[0].width <= size * 1.36f);
	CHECK(c_faces[0].width < n_faces[0].width);
}

void coast_constant_velocity_two_seconds_with_bounded_size()
{
	FaceTracker tracker;
	CHECK(tracker.coast_ms() == 0);
	CHECK(std::abs(tracker.coast_damping() - 0.25f) < 1e-5f);
	tracker.set_hold_ms(500);
	tracker.set_coast_ms(2000);
	tracker.set_coast_damping(0.0f);
	CHECK(tracker.coast_ms() == 2000);
	CHECK(std::abs(tracker.coast_damping()) < 1e-5f);

	const float size = 0.10f;
	const float vx = 0.22f;
	const float vy = 0.04f;
	uint64_t t_ms = 1000;
	float x = 0.10f;
	float y = 0.40f;
	for (int i = 0; i < 20; i++) {
		tracker.update(batch(t_ms, {face(x, y, size)}));
		t_ms += 33;
		x += vx * 0.033f;
		y += vy * 0.033f;
	}
	const uint64_t last_ms = t_ms - 33;
	const TrackedFace at_last = tracker.predict(last_ms * kMs)[0];

	// Face is lost behind an obstacle.
	tracker.update(batch(last_ms + 33, {}));

	// Glides smoothly along v * t for the full 2.0 s even though hold_ms is only 500 ms.
	const auto p500 = tracker.predict((last_ms + 500) * kMs);
	const auto p1000 = tracker.predict((last_ms + 1000) * kMs);
	const auto p1500 = tracker.predict((last_ms + 1500) * kMs);
	const auto p2000 = tracker.predict((last_ms + 2000) * kMs);
	CHECK(p500.size() == 1 && p1000.size() == 1 && p1500.size() == 1 && p2000.size() == 1);

	const float dx500 = p500[0].cx - at_last.cx;
	const float dx1000 = p1000[0].cx - at_last.cx;
	const float dx1500 = p1500[0].cx - at_last.cx;
	const float dx2000 = p2000[0].cx - at_last.cx;
	CHECK(std::abs(dx500 - vx * 0.5f) < 0.02f);
	CHECK(std::abs(dx1000 - vx * 1.0f) < 0.03f);
	CHECK(std::abs(dx1500 - vx * 1.5f) < 0.04f);
	CHECK(std::abs(dx2000 - vx * 2.0f) < 0.05f);
	CHECK(std::abs((p2000[0].cy - at_last.cy) - vy * 2.0f) < 0.02f);

	// Anti-explosion guarantee: box width/height stay strictly bounded to short-term
	// vel_expand (<= +60%) * hold_expand (<= +35%) and do NOT grow across coast time.
	const float max_box = size * 1.60f * 1.35f + 1e-3f;
	CHECK(p500[0].width <= max_box && p500[0].height <= max_box);
	CHECK(p2000[0].width <= max_box && p2000[0].height <= max_box);
	CHECK(std::abs(p2000[0].width - p1000[0].width) < 1e-4f);
	CHECK(std::abs(p2000[0].height - p1000[0].height) < 1e-4f);

	// Expires cleanly after max(hold_ms, coast_ms) = 2000 ms.
	CHECK(tracker.predict((last_ms + 2001) * kMs).empty());
}

void coast_damping_curves_and_ordering()
{
	auto run_coast = [](uint32_t coast_ms, float damping, float &out_d1000, float &out_d2000) {
		FaceTracker tracker;
		tracker.set_hold_ms(2200);
		tracker.set_coast_ms(coast_ms);
		tracker.set_coast_damping(damping);

		const float size = 0.10f;
		const float vx = 0.25f;
		uint64_t t_ms = 1000;
		float x = 0.10f;
		for (int i = 0; i < 20; i++) {
			tracker.update(batch(t_ms, {face(x, 0.5f, size)}));
			t_ms += 33;
			x += vx * 0.033f;
		}
		const uint64_t last_ms = t_ms - 33;
		const float base_x = tracker.predict(last_ms * kMs)[0].cx;
		tracker.update(batch(last_ms + 33, {}));
		const auto p1000 = tracker.predict((last_ms + 1000) * kMs);
		const auto p2000 = tracker.predict((last_ms + 2000) * kMs);
		CHECK(p1000.size() == 1 && p2000.size() == 1);
		out_d1000 = p1000[0].cx - base_x;
		out_d2000 = p2000[0].cx - base_x;
	};

	float freeze_1s = 0.0f, freeze_2s = 0.0f;
	float undamped_1s = 0.0f, undamped_2s = 0.0f;
	float mild_1s = 0.0f, mild_2s = 0.0f;
	float strong_1s = 0.0f, strong_2s = 0.0f;

	run_coast(0, 0.25f, freeze_1s, freeze_2s);
	run_coast(2000, 0.0f, undamped_1s, undamped_2s);
	run_coast(2000, 0.25f, mild_1s, mild_2s);
	run_coast(2000, 0.80f, strong_1s, strong_2s);

	// Both damped curves glide much farther than the 120ms freeze, slow smoothly,
	// and travel strictly less distance than undamped coasting.
	CHECK(strong_2s > freeze_2s * 2.5f);
	CHECK(mild_2s > strong_2s + 0.08f);
	CHECK(undamped_2s > mild_2s + 0.12f);

	// Deceleration check: second 1.0s covers strictly less distance than first 1.0s.
	CHECK((mild_2s - mild_1s) > 0.0f && (mild_2s - mild_1s) < mild_1s);
	CHECK((strong_2s - strong_1s) > 0.0f && (strong_2s - strong_1s) < strong_1s * 0.25f);
}

void coast_offscreen_auto_cull()
{
	FaceTracker tracker;
	tracker.set_hold_ms(500);
	tracker.set_coast_ms(3000);
	tracker.set_coast_damping(0.0f);

	const float size = 0.10f;
	const float vx = 0.50f;
	uint64_t t_ms = 1000;
	float x = 0.45f;
	for (int i = 0; i < 15; i++) {
		tracker.update(batch(t_ms, {face(x, 0.5f, size)}));
		t_ms += 33;
		x += vx * 0.033f;
	}
	const uint64_t last_ms = t_ms - 33;
	tracker.update(batch(last_ms + 33, {}));

	// Still on screen shortly after disappearing (~0.68 + 0.25 = 0.93).
	CHECK(tracker.predict((last_ms + 500) * kMs).size() == 1);

	// Completely exits the right edge well before 3000 ms expires and is pruned immediately.
	CHECK(tracker.predict((last_ms + 1300) * kMs).empty());
	// Stays pruned on subsequent queries.
	CHECK(tracker.predict((last_ms + 1400) * kMs).empty());
}

void coast_single_hit_noise_guard()
{
	FaceTracker tracker;
	tracker.set_hold_ms(500);
	tracker.set_coast_ms(2000);
	tracker.set_coast_damping(0.0f);

	// Single-frame detection (hit_count == 1), immediately lost.
	tracker.update(batch(1000, {face(0.5f, 0.5f, 0.12f)}));
	tracker.update(batch(1033, {}));

	const auto p300 = tracker.predict(1300 * kMs);
	const auto p1200 = tracker.predict(2200 * kMs);
	CHECK(p300.size() == 1);
	CHECK(p1200.size() == 1);
	// Never shoots off during coast.
	CHECK(std::abs(p300[0].cx - 0.5f) < 1e-5f);
	CHECK(std::abs(p300[0].cy - 0.5f) < 1e-5f);
	CHECK(std::abs(p1200[0].cx - 0.5f) < 1e-5f);
	CHECK(std::abs(p1200[0].cy - 0.5f) < 1e-5f);
	CHECK(p1200[0].width <= 0.12f * 1.35f + 1e-4f);
}

void coast_reacquires_pedestrian_behind_obstacle()
{
	FaceTracker tracker;
	tracker.set_hold_ms(500);
	tracker.set_coast_ms(2000);
	tracker.set_coast_damping(0.25f);

	const float size = 0.12f;
	const float vx = 0.24f;
	const float vy = 0.03f;
	uint64_t t_ms = 1000;
	float x = 0.15f;
	float y = 0.45f;
	for (int i = 0; i < 20; i++) {
		tracker.update(batch(t_ms, {face(x, y, size)}));
		t_ms += 33;
		x += vx * 0.033f;
		y += vy * 0.033f;
	}
	const uint64_t last_ms = t_ms - 33;

	// Pedestrian walks behind a pole for 1.2 s while coasting.
	tracker.update(batch(last_ms + 33, {}));
	const auto coasted = tracker.predict((last_ms + 1200) * kMs);
	CHECK(coasted.size() == 1);
	const float reemerge_x = coasted[0].cx + 0.015f;
	const float reemerge_y = coasted[0].cy - 0.005f;

	// Pedestrian re-emerges near the coasted position at +1.2 s.
	const uint64_t reemerge_ms = last_ms + 1200;
	tracker.update(batch(reemerge_ms, {face(reemerge_x, reemerge_y, size)}));

	// Must re-lock onto the single existing track rather than spawning a duplicate.
	const auto at_relock = tracker.predict(reemerge_ms * kMs);
	CHECK(at_relock.size() == 1);
	CHECK(std::abs(at_relock[0].cx - reemerge_x) < 0.01f);
	CHECK(std::abs(at_relock[0].cy - reemerge_y) < 0.01f);

	// Post-reacquisition velocity continues smoothly forward without a velocity spike or blob.
	const auto ahead = tracker.predict((reemerge_ms + 100) * kMs);
	CHECK(ahead.size() == 1);
	const float step_100ms = ahead[0].cx - at_relock[0].cx;
	CHECK(step_100ms > 0.005f && step_100ms < 0.04f);
	CHECK(ahead[0].width <= size * 1.60f + 1e-3f);
}

void dampen_unmatched_velocities_brakes_only_unmatched_tracks()
{
	FaceTracker braked;
	FaceTracker control;
	braked.set_hold_ms(500);
	braked.set_coast_ms(2000);
	braked.set_coast_damping(0.0f);
	control.set_hold_ms(500);
	control.set_coast_ms(2000);
	control.set_coast_damping(0.0f);

	const float size = 0.10f;
	const float vx = 0.25f;
	uint64_t t_ms = 1000;
	float x = 0.10f;
	for (int i = 0; i < 18; i++) {
		const DetectionBatch b = batch(t_ms, {face(x, 0.25f, size), face(x, 0.75f, size)});
		braked.update(b);
		control.update(b);
		t_ms += 33;
		x += vx * 0.033f;
	}

	// Next batch: top face (y=0.25) is lost (unmatched), bottom face (y=0.75) stays matched.
	const DetectionBatch partial = batch(t_ms, {face(x, 0.75f, size)});
	braked.update(partial);
	control.update(partial);

	const auto base_b = braked.predict(t_ms * kMs);
	const auto base_c = control.predict(t_ms * kMs);
	CHECK(base_b.size() == 2 && base_c.size() == 2);
	const float top_base_x = base_b[0].cx;
	const float bot_base_x = base_b[1].cx;

	// Brake unmatched tracks on `braked` to 25% velocity (simulating global camera whip-pan).
	braked.dampen_unmatched_velocities(0.25f);

	// 1.0 s later for unmatched top face: braked moved ~25% as far as control.
	const auto later_b = braked.predict((t_ms + 1000) * kMs);
	const auto later_c = control.predict((t_ms + 1000) * kMs);
	CHECK(later_b.size() == 2 && later_c.size() == 2);
	const float top_disp_braked = later_b[0].cx - top_base_x;
	const float top_disp_control = later_c[0].cx - top_base_x;
	CHECK(top_disp_control > 0.18f);
	CHECK(top_disp_braked > 0.02f);
	CHECK(top_disp_braked < top_disp_control * 0.35f);

	// Matched bottom face was NOT braked (identical forward prediction to control).
	const float bot_disp_braked = later_b[1].cx - bot_base_x;
	const float bot_disp_control = later_c[1].cx - bot_base_x;
	CHECK(std::abs(bot_disp_braked - bot_disp_control) < 1e-4f);
}

void coast_defaults_and_clamping_backwards_compatible()
{
	FaceTracker tracker;
	// Raw FaceTracker defaults to coast_ms == 0 so legacy behavior is unchanged.
	CHECK(tracker.coast_ms() == 0);
	CHECK(std::abs(tracker.coast_damping() - 0.25f) < 1e-5f);

	// Damping setter clamps out-of-range and NaN values safely.
	tracker.set_coast_damping(-0.5f);
	CHECK(tracker.coast_damping() == 0.0f);
	tracker.set_coast_damping(2.5f);
	CHECK(tracker.coast_damping() == 1.0f);
	tracker.set_coast_damping(std::nanf(""));
	CHECK(std::abs(tracker.coast_damping() - 0.25f) < 1e-5f);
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
	crossing_pedestrians_of_different_sizes_do_not_cross_match();
	video_seek_and_whip_pan_never_explode_mask();
	normal_fast_head_movement_tracks_smoothly();
	crowd_mode_tightens_expansion_and_matching();
	coast_constant_velocity_two_seconds_with_bounded_size();
	coast_damping_curves_and_ordering();
	coast_offscreen_auto_cull();
	coast_single_hit_noise_guard();
	coast_reacquires_pedestrian_behind_obstacle();
	dampen_unmatched_velocities_brakes_only_unmatched_tracks();
	coast_defaults_and_clamping_backwards_compatible();
	std::printf("all tracker tests passed\n");
	return 0;
}
