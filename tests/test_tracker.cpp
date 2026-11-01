// Unit tests for FaceTracker. Exits non-zero on the first failure.

#include "face-tracker.hpp"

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
	std::printf("all tracker tests passed\n");
	return 0;
}
