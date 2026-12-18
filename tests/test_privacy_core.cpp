// Unit tests for P1 standalone privacy core modules:
//   - MotionTripwire
//   - StaticZonesConfig
//   - LookaheadRing & LookaheadSlotPool
//   - SafetyMonitorHub

#include "face-tracker.hpp"
#include "lookahead-ring.hpp"
#include "mask-geometry.hpp"
#include "motion-tripwire.hpp"
#include "safety-monitor.hpp"
#include "static-zones.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t kMs = 1000000ULL;

#define CHECK(condition)                                                                   \
	do {                                                                               \
		if (!(condition)) {                                                        \
			std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #condition); \
			std::exit(1);                                                      \
		}                                                                          \
	} while (0)

std::vector<uint8_t> make_solid_frame(int w, int h, int channels, uint8_t r, uint8_t g, uint8_t b, uint32_t stride = 0)
{
	const uint32_t row_bytes = stride > 0 ? stride : static_cast<uint32_t>(w * channels);
	std::vector<uint8_t> buf(static_cast<size_t>(row_bytes) * static_cast<size_t>(h), 0);
	for (int y = 0; y < h; ++y) {
		uint8_t *row = buf.data() + static_cast<size_t>(y) * row_bytes;
		for (int x = 0; x < w; ++x) {
			uint8_t *p = row + static_cast<size_t>(x) * static_cast<size_t>(channels);
			p[0] = r;
			p[1] = g;
			p[2] = b;
			if (channels == 4)
				p[3] = 255;
		}
	}
	return buf;
}

FaceDetection make_face(float cx, float cy, float size = 0.2f, float score = 0.9f)
{
	return {cx, cy, size, size, score, 0.0f};
}

// ---- MotionTripwire tests ----

void test_motion_tripwire_trip_and_hysteresis()
{
	MotionTripwireConfig cfg;
	cfg.enabled = true;
	cfg.threshold = 0.14f;
	cfg.release_ratio = 0.5f; // release when diff <= 0.07
	cfg.stable_frames_required = 4;

	MotionTripwire tw(cfg);
	const auto dark = make_solid_frame(640, 360, 4, 30, 30, 30);
	const auto bright = make_solid_frame(640, 360, 4, 210, 210, 210);
	const auto mild = make_solid_frame(640, 360, 4, 236, 236, 236); // delta ~26/255 = ~0.10 (deadband: 0.07..0.14)

	// Baseline frame never spuriously trips.
	auto r = tw.update(dark.data(), 640, 360, 0, 4);
	CHECK(!r.tripped_this_frame);
	CHECK(!r.latched);
	CHECK(tw.has_baseline());

	// Quiet frame stays unlatched.
	r = tw.update(dark.data(), 640, 360, 0, 4);
	CHECK(r.diff < 1e-5f);
	CHECK(!r.latched);

	// Exposure flash / scene cut immediately trips and latches.
	r = tw.update(bright.data(), 640, 360, 0, 4);
	CHECK(r.diff > 0.5f);
	CHECK(r.tripped_this_frame);
	CHECK(r.latched);
	CHECK(r.stable_frames == 0);

	// 2 quiet frames: still latched (needs 4).
	r = tw.update(bright.data(), 640, 360, 0, 4);
	CHECK(r.latched && r.stable_frames == 1);
	r = tw.update(bright.data(), 640, 360, 0, 4);
	CHECK(r.latched && r.stable_frames == 2);

	// Deadband motion (~0.10, between 0.07 and 0.14) resets stable counter!
	r = tw.update(mild.data(), 640, 360, 0, 4);
	CHECK(!r.tripped_this_frame);
	CHECK(r.latched);
	CHECK(r.stable_frames == 0);

	// 4 consecutive quiet frames clear the latch on frame 4.
	for (uint32_t i = 1; i <= 3; ++i) {
		r = tw.update(mild.data(), 640, 360, 0, 4);
		CHECK(r.latched);
		CHECK(r.stable_frames == i);
	}
	r = tw.update(mild.data(), 640, 360, 0, 4);
	CHECK(!r.latched);
	CHECK(r.stable_frames == 0);

	// When full-frame tripwire blackout is disabled, diff is still computed for
	// velocity braking without ever tripping or latching blackout.
	MotionTripwireConfig disabled_cfg = cfg;
	disabled_cfg.enabled = false;
	MotionTripwire passive(disabled_cfg);
	auto pr = passive.update(dark.data(), 640, 360, 0, 4);
	CHECK(!pr.tripped_this_frame && !pr.latched && pr.diff < 1e-5f);
	pr = passive.update(bright.data(), 640, 360, 0, 4);
	CHECK(!pr.tripped_this_frame && !pr.latched);
	CHECK(pr.diff > 0.5f && passive.last_diff() > 0.5f);
}

void test_motion_tripwire_formats_edge_cases_and_speed()
{
	MotionTripwire tw;

	// Strided 3-channel RGB frame.
	const uint32_t stride = 320 * 3 + 16;
	const auto rgb_a = make_solid_frame(320, 180, 3, 20, 40, 60, stride);
	const auto rgb_b = make_solid_frame(320, 180, 3, 220, 200, 180, stride);
	tw.update(rgb_a.data(), 320, 180, stride, 3);
	const auto res = tw.update(rgb_b.data(), 320, 180, stride, 3);
	CHECK(res.tripped_this_frame && res.latched);

	// Invalid / tiny inputs must never crash or corrupt state.
	const auto tiny = make_solid_frame(1, 1, 4, 255, 255, 255);
	tw.reset();
	CHECK(!tw.has_baseline() && !tw.is_latched());
	tw.update(nullptr, 640, 360, 0, 4);
	CHECK(!tw.has_baseline());
	tw.update(tiny.data(), 1, 1, 0, 4);
	CHECK(tw.has_baseline());
	tw.force_latch();
	CHECK(tw.is_latched());

	// Sensitivity helper monotonicity: higher sensitivity -> lower threshold.
	CHECK(MotionTripwireConfig::threshold_from_sensitivity(1.0f) <
	      MotionTripwireConfig::threshold_from_sensitivity(0.5f));
	CHECK(MotionTripwireConfig::threshold_from_sensitivity(0.5f) <
	      MotionTripwireConfig::threshold_from_sensitivity(0.0f));

	// Performance check on realistic 640x360 RGBA staged frames (< 0.2 ms target).
	const auto f1 = make_solid_frame(640, 360, 4, 50, 100, 150);
	const auto f2 = make_solid_frame(640, 360, 4, 55, 102, 148);
	tw.reset();
	tw.update(f1.data(), 640, 360, 0, 4);
	constexpr int kIters = 200;
	const auto t0 = std::chrono::steady_clock::now();
	for (int i = 0; i < kIters; ++i)
		tw.update((i & 1) ? f1.data() : f2.data(), 640, 360, 0, 4);
	const auto t1 = std::chrono::steady_clock::now();
	const double avg_ms =
		std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(kIters);
	std::printf("[bench] MotionTripwire 640x360 RGBA avg: %.4f ms\n", avg_ms);
	// Generous upper bound for Debug/CI VMs while still catching regressions.
	CHECK(avg_ms < 2.0);
}

// ---- StaticZonesConfig tests ----

void test_static_zones_clamping_and_packing()
{
	StaticZonesConfig cfg;
	CHECK(!cfg.has_any_active());
	CHECK(cfg.active_zone_count() == 0);

	// Out-of-bounds and NaN values must sanitize cleanly.
	cfg.set_zone(0, {true, -0.2f, 0.8f, 0.5f, 0.5f});
	const StaticZone z0 = cfg.zone(0);
	CHECK(std::abs(z0.x - 0.0f) < 1e-6f);
	CHECK(std::abs(z0.y - 0.8f) < 1e-6f);
	CHECK(std::abs(z0.w - 0.5f) < 1e-6f);
	CHECK(std::abs(z0.h - 0.2f) < 1e-6f);

	cfg.set_zone(1, {true, std::numeric_limits<float>::quiet_NaN(), 0.25f, 0.25f, 0.25f});
	CHECK(std::abs(cfg.zone(1).x - 0.0f) < 1e-6f);
	CHECK(cfg.zone(1).is_active());

	// Disabled zone and zero-area zone are inactive.
	cfg.set_zone(2, {false, 0.1f, 0.1f, 0.2f, 0.2f});
	cfg.set_zone(3, {true, 0.5f, 0.5f, 0.0f, 0.2f});
	CHECK(cfg.active_zone_count() == 2);
	CHECK(cfg.has_active_zones());
	CHECK(cfg.has_any_active());

	// Out-of-range index ignored safely.
	cfg.set_zone(99, {true, 0.0f, 0.0f, 1.0f, 1.0f});
	CHECK(cfg.active_zone_count() == 2);

	const PackedStaticZoneUniforms u = cfg.pack_uniforms();
	CHECK(u.active_count == 2);
	CHECK(std::abs(u.rects[0][0] - 0.0f) < 1e-6f && std::abs(u.rects[0][2] - 0.5f) < 1e-6f);
	CHECK(std::abs(u.rects[0][1] - 0.8f) < 1e-6f && std::abs(u.rects[0][3] - 1.0f) < 1e-6f);
	CHECK(u.rects[2][2] == 0.0f && u.rects[3][2] == 0.0f);

	// Outward rounding check: 0.101..0.201 on 100px -> floor(10.1)=10, ceil(20.1)=21 -> w=11.
	cfg.clear_zones();
	cfg.set_zone(0, {true, 0.101f, 0.202f, 0.100f, 0.100f});
	const PixelRect r = cfg.zone_to_pixels(0, 100, 100);
	CHECK(r.x == 10 && r.w == 11);
	CHECK(r.y == 20 && r.h == 11);
}

void test_static_zones_union_rasterization()
{
	StaticZonesConfig cfg;
	cfg.set_zone(0, {true, 0.5f, 0.0f, 0.5f, 0.5f}); // top-right quadrant

	// Pre-populate dynamic mask with 120 in top-left quadrant.
	std::vector<uint8_t> mask(16 * 16, 0);
	for (int y = 0; y < 8; ++y)
		for (int x = 0; x < 8; ++x)
			mask[y * 16 + x] = 120;

	cfg.rasterize_zones_union(mask.data(), 16, 16);
	CHECK(mask[0 * 16 + 0] == 120);  // dynamic preserved
	CHECK(mask[0 * 16 + 10] == 255); // static zone applied
	CHECK(mask[12 * 16 + 12] == 0);  // untouched outside both

	// Static PNG RGBA mask union (alpha channel) over bottom half.
	std::vector<uint8_t> png_rgba(8 * 8 * 4, 0);
	for (int y = 4; y < 8; ++y) {
		for (int x = 0; x < 8; ++x) {
			uint8_t *px = png_rgba.data() + (y * 8 + x) * 4;
			px[0] = 255;
			px[1] = 255;
			px[2] = 255;
			px[3] = 200;
		}
	}
	StaticMaskImageConfig img_cfg;
	img_cfg.enabled = true;
	img_cfg.file_path = "mirror-mask.png";
	img_cfg.alpha_threshold = 0.5f;
	img_cfg.use_alpha_channel = true;
	cfg.set_mask_image(img_cfg);
	CHECK(cfg.has_active_mask_image());

	StaticZonesConfig::union_rgba_mask_image(mask.data(), 16, 16, 16, png_rgba.data(), 8, 8, 8 * 4, img_cfg);
	CHECK(mask[0 * 16 + 0] == 120);   // dynamic still preserved
	CHECK(mask[0 * 16 + 10] == 255);  // static rect preserved
	CHECK(mask[12 * 16 + 12] == 200); // static PNG alpha union applied
}

// ---- LookaheadRing & LookaheadSlotPool tests ----

void test_lookahead_ring_exact_match_union_and_fail_closed()
{
	LookaheadConfig cfg;
	cfg.target_delay_ms = 50; // 3 frames @ 60fps
	cfg.fps = 60.0f;
	cfg.frame_width = 1920;
	cfg.frame_height = 1080;
	cfg.bytes_per_pixel = 4;
	cfg.max_vram_bytes = 128ull * 1024ull * 1024ull;
	cfg.lookahead_union = true;
	cfg.fail_closed_on_missing = true;

	LookaheadRing ring(cfg);
	CHECK(!ring.is_bypassed());
	CHECK(!ring.vram_clamped());
	CHECK(ring.effective_delay_frames() == 3);
	CHECK(ring.slot_count() == 4);
	CHECK(std::abs(ring.effective_delay_ms() - 50.0f) < 0.01f);

	// Warmup: first 3 frames cannot release yet and must emit fail_closed = true.
	const auto p1 = ring.push_frame(100 * kMs);
	CHECK(p1.frame_id == 1 && p1.gpu_slot == 0 && !p1.bypass);
	auto d = ring.pop_release();
	CHECK(!d.ready && d.fail_closed);

	const auto p2 = ring.push_frame(116 * kMs);
	CHECK(p2.frame_id == 2 && p2.gpu_slot == 1);
	d = ring.pop_release();
	CHECK(!d.ready && d.fail_closed);

	const auto p3 = ring.push_frame(133 * kMs);
	CHECK(p3.frame_id == 3 && p3.gpu_slot == 2);
	d = ring.pop_release();
	CHECK(!d.ready && d.fail_closed);

	// Detections arrive for frames 1 and 2 (not yet 3).
	CHECK(ring.submit_detection(p1.frame_id, {make_face(0.2f, 0.5f)}));
	CHECK(ring.submit_detection(p2.frame_id, {make_face(0.4f, 0.5f)}));

	// Frame 4 arrives -> now 4 frames buffered (> 3 delay), frame 1 releases with union of [1, 2].
	const auto p4 = ring.push_frame(150 * kMs);
	CHECK(p4.frame_id == 4 && p4.gpu_slot == 3);
	CHECK(ring.can_release());
	d = ring.pop_release();
	CHECK(d.ready);
	CHECK(!d.fail_closed);
	CHECK(d.exact_detection_arrived);
	CHECK(d.frame_id == 1 && d.gpu_slot == 0);
	CHECK(d.exact_face_count == 1);
	CHECK(d.union_frames_used == 2);
	CHECK(d.faces.size() == 2);

	// Late detection for already-released frame 1 is rejected.
	CHECK(!ring.submit_detection(1, {}));
	CHECK(ring.late_detections() == 1);

	// Push frame 5, release frame 2 (has exact detection).
	const auto p5 = ring.push_frame(166 * kMs);
	CHECK(p5.gpu_slot == 0); // wraps cleanly to freed slot 0
	// Submit detection for frame 4, but NOT frame 3!
	CHECK(ring.submit_detection(p4.frame_id, {make_face(0.7f, 0.5f)}));
	d = ring.pop_release();
	CHECK(d.ready && !d.fail_closed && d.frame_id == 2);

	// Push frame 6, release frame 3: frame 3 missed its detection deadline even though
	// frame 4 arrived -> MUST strictly assert fail_closed = true!
	ring.push_frame(183 * kMs);
	d = ring.pop_release();
	CHECK(d.ready);
	CHECK(d.frame_id == 3);
	CHECK(!d.exact_detection_arrived);
	CHECK(d.fail_closed);
	CHECK(ring.missed_deadlines() == 1);
}

void test_lookahead_ring_subframerate_bracketing_and_stall()
{
	// 1) Simulate a 60 Hz ring (100 ms / 6 frames) fed by a ~25 Hz (every 3rd frame)
	//    sub-framerate model (e.g. HeadSegmentation ~40 ms CPU) with bracketing enabled.
	LookaheadConfig cfg;
	cfg.target_delay_ms = 100; // 6 frames @ 60 fps
	cfg.fps = 60.0f;
	cfg.frame_width = 1920;
	cfg.frame_height = 1080;
	cfg.bytes_per_pixel = 4;
	cfg.lookahead_union = true;
	cfg.fail_closed_on_missing = true;
	cfg.allow_subframerate_bracketing = true;

	LookaheadRing ring(cfg);
	CHECK(ring.effective_delay_frames() == 6);
	CHECK(ring.slot_count() == 7);

	// Push 60 ticks (1 full second @ 60 fps). A ~25 Hz worker completes every 3rd frame
	// (frames 1, 4, 7, 10, ...) with ~3 frames of inference+readback latency.
	uint32_t warmup_fail_closed = 0;
	uint32_t post_warmup_released = 0;
	uint32_t post_warmup_fail_closed = 0;
	uint32_t post_warmup_exact = 0;
	uint32_t post_warmup_bracketed = 0;

	for (uint64_t tick = 1; tick <= 60; ++tick) {
		const auto pushed = ring.push_frame(tick * 16667000ULL);
		CHECK(pushed.frame_id == tick);

		// Inference finishes 3 ticks after capture for every 3rd frame (1, 4, 7, ...).
		if (tick >= 4 && ((tick - 4) % 3 == 0)) {
			const uint64_t finished_id = tick - 3;
			CHECK(ring.submit_detection(finished_id, {}));
			CHECK(ring.last_completed_frame_id() == finished_id);
		}

		const auto dec = ring.pop_release();
		if (tick <= 6) {
			CHECK(!dec.ready && dec.fail_closed);
			++warmup_fail_closed;
		} else {
			CHECK(dec.ready);
			++post_warmup_released;
			if (dec.fail_closed)
				++post_warmup_fail_closed;
			if (dec.exact_detection_arrived)
				++post_warmup_exact;
			else
				++post_warmup_bracketed;
		}
	}
	CHECK(warmup_fail_closed == 6);
	CHECK(post_warmup_released == 54);
	CHECK(post_warmup_fail_closed == 0);
	CHECK(post_warmup_exact > 0);
	CHECK(post_warmup_bracketed > 0);
	CHECK(ring.missed_deadlines() == 0);

	// 2) Simulate a worker stall: keep pushing 60 Hz frames with zero new detections.
	//    Once the bounded freshness window expires, fail_closed MUST trip to true!
	const uint64_t last_done = ring.last_completed_frame_id();
	const uint64_t expected_window = std::max<uint64_t>(ring.effective_delay_frames() + 4ULL, 8ULL);
	bool tripped_fail_closed = false;
	uint64_t first_fail_frame = 0;
	for (uint64_t tick = 61; tick <= 95; ++tick) {
		ring.push_frame(tick * 16667000ULL);
		const auto dec = ring.pop_release();
		CHECK(dec.ready);
		if (dec.frame_id > last_done && (dec.frame_id - last_done) <= expected_window) {
			CHECK(!dec.fail_closed);
		} else if (dec.frame_id > last_done + expected_window) {
			CHECK(dec.fail_closed);
			if (!tripped_fail_closed) {
				tripped_fail_closed = true;
				first_fail_frame = dec.frame_id;
			}
		}
	}
	CHECK(tripped_fail_closed);
	CHECK(first_fail_frame == last_done + expected_window + 1);
	CHECK(ring.missed_deadlines() > 0);

	// 3) After clear(), no detection has arrived yet (and pre-reset stale frame IDs
	//    must be rejected), so post-warmup releases MUST stay fail_closed = true until
	//    a fresh post-reset detection arrives.
	const uint64_t pre_reset_id = ring.last_frame_id();
	ring.clear();
	CHECK(ring.last_completed_frame_id() == 0);
	for (uint64_t i = 0; i < 8; ++i) {
		ring.push_frame((100 + i) * 16667000ULL);
		// Attempt to inject pre-reset frame_id -> must be rejected and NOT update freshness.
		CHECK(!ring.submit_detection(pre_reset_id, {}));
		CHECK(ring.last_completed_frame_id() == 0);
		const auto dec = ring.pop_release();
		CHECK(dec.fail_closed);
	}

	// 4) Strict mode (allow_subframerate_bracketing = false, default) under the exact
	//    same 25 Hz feed MUST still fail_closed on every skipped intermediate frame.
	LookaheadConfig strict_cfg = cfg;
	strict_cfg.allow_subframerate_bracketing = false;
	LookaheadRing strict_ring(strict_cfg);
	uint32_t strict_fail_closed = 0;
	uint32_t strict_ok = 0;
	for (uint64_t tick = 1; tick <= 30; ++tick) {
		strict_ring.push_frame(tick * 16667000ULL);
		if (tick >= 4 && ((tick - 4) % 3 == 0))
			CHECK(strict_ring.submit_detection(tick - 3, {}));
		const auto dec = strict_ring.pop_release();
		if (dec.ready) {
			if (dec.exact_detection_arrived) {
				CHECK(!dec.fail_closed);
				++strict_ok;
			} else {
				CHECK(dec.fail_closed);
				++strict_fail_closed;
			}
		}
	}
	CHECK(strict_ok > 0);
	CHECK(strict_fail_closed > 0);
	CHECK(strict_ring.missed_deadlines() == strict_fail_closed);

	// 5) Sub-framerate mode with lookahead_union = false still works via bracketing,
	//    and a 1-frame-late detection still increments late_detections() while updating freshness.
	LookaheadConfig no_union_cfg = cfg;
	no_union_cfg.lookahead_union = false;
	LookaheadRing no_union_ring(no_union_cfg);
	for (uint64_t tick = 1; tick <= 15; ++tick) {
		no_union_ring.push_frame(tick * 16667000ULL);
		if (tick >= 4 && ((tick - 4) % 3 == 0))
			CHECK(no_union_ring.submit_detection(tick - 3, {}));
		const auto dec = no_union_ring.pop_release();
		if (dec.ready)
			CHECK(!dec.fail_closed);
	}
	// Release frame 10 (exact) and frame 11 (bracketed by frame 10), then submit
	// frame 11 late (already popped): late_detections() increments AND freshness updates.
	const uint64_t late_before = no_union_ring.late_detections();
	no_union_ring.push_frame(16 * 16667000ULL);
	auto dec10 = no_union_ring.pop_release();
	CHECK(dec10.ready && dec10.frame_id == 10 && dec10.exact_detection_arrived && !dec10.fail_closed);
	no_union_ring.push_frame(17 * 16667000ULL);
	auto dec11 = no_union_ring.pop_release();
	CHECK(dec11.ready && dec11.frame_id == 11 && !dec11.exact_detection_arrived && !dec11.fail_closed);
	CHECK(!no_union_ring.submit_detection(11, {}));
	CHECK(no_union_ring.late_detections() == late_before + 1);
	CHECK(no_union_ring.last_completed_frame_id() == 11);
}

void test_outdoor_irl_bracketing_release_tracker()
{
	// Simulate OutdoorIrl @ 60 fps with 100 ms lookahead (6 delay frames) where
	// 1280px GPU spikes or CPU mode cause every other frame (even frame IDs: 2, 4, 6, ...)
	// to complete inference while odd frames are superseded by newest-frame-wins.
	LookaheadConfig cfg;
	cfg.target_delay_ms = 100; // 6 frames @ 60 fps
	cfg.fps = 60.0f;
	cfg.frame_width = 1920;
	cfg.frame_height = 1080;
	cfg.bytes_per_pixel = 4;
	cfg.lookahead_union = true;
	cfg.fail_closed_on_missing = true;
	cfg.allow_subframerate_bracketing = true;

	LookaheadRing ring(cfg);
	FaceTracker tracker;
	FaceTracker release_tracker;
	tracker.set_crowd_mode(true);
	release_tracker.set_crowd_mode(true);
	tracker.set_hold_ms(500);
	release_tracker.set_hold_ms(500);

	constexpr uint64_t kFrameNs = 16667000ULL;
	uint32_t exact_releases = 0;
	uint32_t bracketed_releases = 0;
	uint32_t initial_fallback_releases = 0;

	for (uint64_t tick = 1; tick <= 24; ++tick) {
		const uint64_t now_ns = tick * kFrameNs;
		ring.push_frame(now_ns);

		// Even frames complete 2 ticks after capture (33 ms total readback + inference).
		if (tick >= 4 && ((tick - 2) % 2 == 0)) {
			const uint64_t det_id = tick - 2;
			const uint64_t det_ns = det_id * kFrameNs;
			FaceDetection face{};
			face.cx = 0.30f + 0.005f * static_cast<float>(det_id);
			face.cy = 0.45f;
			face.width = 0.12f;
			face.height = 0.20f;
			face.score = 0.90f;

			DetectionBatch batch{};
			batch.capture_ns = det_ns;
			batch.frame_id = det_id;
			batch.faces.push_back(face);
			tracker.update(batch);
			CHECK(ring.submit_detection(det_id, batch.faces));
		}

		const auto dec = ring.pop_release();
		if (!dec.ready)
			continue;

		// Must never fail_closed under sub-framerate OutdoorIrl bracketing.
		CHECK(!dec.fail_closed);

		const uint64_t prev_rel_ns = release_tracker.last_capture_ns();
		if (dec.exact_detection_arrived) {
			DetectionBatch rel_batch{};
			rel_batch.capture_ns = dec.capture_ns;
			rel_batch.frame_id = dec.frame_id;
			const size_t exact_n = std::min<size_t>(dec.exact_face_count, dec.faces.size());
			rel_batch.faces.assign(dec.faces.begin(),
					       dec.faces.begin() + static_cast<ptrdiff_t>(exact_n));
			release_tracker.update(rel_batch);
			CHECK(release_tracker.last_capture_ns() == dec.capture_ns);
			++exact_releases;
		} else {
			// Bracketed frame must NOT overwrite release_tracker with an empty batch.
			CHECK(dec.exact_face_count == 0);
			CHECK(release_tracker.last_capture_ns() == prev_rel_ns);
			++bracketed_releases;
		}

		std::vector<TrackedFace> sticker_faces;
		if (release_tracker.last_capture_ns() != 0) {
			sticker_faces = release_tracker.predict(dec.capture_ns);
		} else {
			sticker_faces = tracker.predict(dec.capture_ns);
			++initial_fallback_releases;
		}
		std::vector<TrackedFace> mask_faces = sticker_faces;
		const size_t exact_n = std::min<size_t>(dec.exact_face_count, dec.faces.size());
		for (size_t i = exact_n; i < dec.faces.size(); ++i) {
			const FaceDetection &d = dec.faces[i];
			mask_faces.push_back({d.cx, d.cy, d.width, d.height, d.angle, d.profile_risk});
		}

		// Both sticker_faces (via release_tracker or initial tracker fallback) and
		// mask_faces (including lookahead-unioned future frames) must stay populated.
		CHECK(!sticker_faces.empty());
		CHECK(mask_faces.size() >= sticker_faces.size());
		if (!dec.exact_detection_arrived)
			CHECK(dec.faces.size() > 0); // future [t+1..t+L] detections unioned
	}

	CHECK(initial_fallback_releases == 1); // Frame 1 (before Frame 2 exact hit)
	CHECK(exact_releases > 0);
	CHECK(bracketed_releases > 0);
	CHECK(ring.missed_deadlines() == 0);
}

void test_lookahead_ring_vram_clamping_and_pool()
{
	// 4K RGBA = 3840 * 2160 * 4 = 33,177,600 bytes (~31.64 MB/frame).
	// Under 128 MB cap, max 4 slots -> max 3 delay frames (50 ms @ 60 fps).
	LookaheadConfig cfg4k;
	cfg4k.target_delay_ms = 150; // wants 9 frames
	cfg4k.fps = 60.0f;
	cfg4k.frame_width = 3840;
	cfg4k.frame_height = 2160;
	cfg4k.bytes_per_pixel = 4;
	cfg4k.max_vram_bytes = 128ull * 1024ull * 1024ull;

	LookaheadRing ring(cfg4k);
	CHECK(ring.vram_clamped());
	CHECK(ring.requested_delay_frames() == 9);
	CHECK(ring.effective_delay_frames() == 3);
	CHECK(ring.slot_count() == 4);
	CHECK(ring.estimated_vram_bytes() <= cfg4k.max_vram_bytes);
	CHECK(std::abs(ring.effective_delay_ms() - 50.0f) < 0.01f);

	// 8K RGBA (~126.6 MB/frame): cannot fit 2 slots inside 128 MB -> safely clamps to bypass (0).
	LookaheadConfig cfg8k = cfg4k;
	cfg8k.frame_width = 7680;
	cfg8k.frame_height = 4320;
	ring.configure(cfg8k);
	CHECK(ring.vram_clamped());
	CHECK(ring.is_bypassed());
	CHECK(ring.slot_count() == 0);
	CHECK(ring.effective_delay_ms() == 0.0f);

	// Monotonic frame_id survives reconfigure/clear so stale IDs never alias.
	const uint64_t id_before = ring.push_frame(100 * kMs).frame_id;
	ring.configure(cfg4k);
	const uint64_t id_after = ring.push_frame(200 * kMs).frame_id;
	CHECK(id_after > id_before);

	// LookaheadSlotPool lifecycle check (zero leaked handles).
	int created = 0;
	int destroyed = 0;
	{
		LookaheadSlotPool<int, std::function<int()>, std::function<void(int)>> pool(
			[&]() { return ++created; }, [&](int) { ++destroyed; });
		pool.configure(cfg4k); // 4 slots
		CHECK(pool.handle_count() == 4 && created == 4 && destroyed == 0);
		CHECK(pool.slot(0) != 0 && pool.slot(3) != 0 && pool.slot(4) == 0);

		// Resolution change recreates all slots cleanly.
		LookaheadConfig cfg1080 = cfg4k;
		cfg1080.frame_width = 1920;
		cfg1080.frame_height = 1080;
		cfg1080.target_delay_ms = 33; // 2 delay frames -> 3 slots
		pool.configure(cfg1080);
		CHECK(pool.handle_count() == 3);
		CHECK(destroyed == 4 && created == 7);

		// Resolution-only change with identical slot_count (1920x1080 -> 1280x720,
		// both 3 slots) MUST clear queued slots and recreate handles cleanly.
		pool.ring().push_frame(300 * kMs);
		CHECK(pool.ring().buffered_frames() == 1);
		LookaheadConfig cfg720 = cfg1080;
		cfg720.frame_width = 1280;
		cfg720.frame_height = 720;
		pool.configure(cfg720);
		CHECK(pool.handle_count() == 3);
		CHECK(pool.ring().buffered_frames() == 0);
		CHECK(destroyed == 7 && created == 10);
	}
	CHECK(created == destroyed);

	// Standalone LookaheadRing also clears queued entries on resolution-only change.
	LookaheadConfig cfg_a;
	cfg_a.target_delay_ms = 50;
	cfg_a.fps = 60.0f;
	cfg_a.frame_width = 1920;
	cfg_a.frame_height = 1080;
	LookaheadRing standalone(cfg_a);
	standalone.push_frame(100 * kMs);
	CHECK(standalone.buffered_frames() == 1);
	LookaheadConfig cfg_b = cfg_a;
	cfg_b.frame_width = 1280;
	cfg_b.frame_height = 720;
	standalone.configure(cfg_b);
	CHECK(standalone.slot_count() == 4);
	CHECK(standalone.buffered_frames() == 0);
}

void test_adaptive_privacy_floors()
{
	// Close-up face (45% of 1920px = 864px) with low user strength (20%):
	// adaptive floor must push sigma >= 86.4px and mosaic block >= ~121px (snapped).
	const std::vector<TrackedFace> closeup = {{0.5f, 0.5f, 0.45f, 0.45f, 0.0f, 0.0f}};
	const float max_px = max_face_size_pixels(closeup, 1920, 1080);
	CHECK(std::abs(max_px - 864.0f) < 1e-3f);

	const float base_sigma = blur_sigma_pixels(1920, 0.2f);
	const float floor_sigma = adaptive_blur_sigma_pixels(1920, 0.2f, max_px, true);
	const float off_sigma = adaptive_blur_sigma_pixels(1920, 0.2f, max_px, false);
	CHECK(std::abs(off_sigma - base_sigma) < 1e-4f);
	CHECK(floor_sigma >= max_px * kMinBlurSigmaFaceRatio - 1e-4f);
	CHECK(floor_sigma > base_sigma * 5.0f);

	const float base_block = pixellate_block_pixels(1920, 1080, 0.2f);
	const float floor_block = adaptive_pixellate_block_pixels(1920, 1080, 0.2f, max_px, true);
	const float off_block = adaptive_pixellate_block_pixels(1920, 1080, 0.2f, max_px, false);
	CHECK(std::abs(off_block - base_block) < 1e-4f);
	CHECK(floor_block >= max_px * kMinMosaicBlockFaceRatio - 1e-4f);
	CHECK(floor_block > base_block * 2.0f);
}

// ---- SafetyMonitorHub tests ----

void test_safety_monitor_hub()
{
	// State priority checks.
	CHECK(compute_safety_state(kSafetyFlagNone) == SafetyState::Offline);
	CHECK(compute_safety_state(kSafetyFlagLocked) == SafetyState::Locked);
	CHECK(compute_safety_state(kSafetyFlagLocked | kSafetyFlagEdgeWarning) == SafetyState::EdgeWarning);
	CHECK(compute_safety_state(kSafetyFlagEdgeWarning | kSafetyFlagLowConfidence) == SafetyState::LowConfidence);
	CHECK(compute_safety_state(kSafetyFlagLowConfidence | kSafetyFlagMotionTrip) == SafetyState::MotionTrip);
	CHECK(compute_safety_state(kSafetyFlagMotionTrip | kSafetyFlagFailClosed) == SafetyState::FailClosed);
	CHECK(compute_safety_state(kSafetyFlagFailClosed | kSafetyFlagPanic) == SafetyState::Panic);
	CHECK(compute_safety_state(kSafetyFlagPanic | kSafetyFlagUnmasked) == SafetyState::Unmasked);
	// P2 states & flags.
	CHECK(compute_safety_state(kSafetyFlagLocked | kSafetyFlagPoseFallback) == SafetyState::PoseFallback);
	CHECK(safety_state_severity(SafetyState::PoseFallback) == SafetySeverity::Warning);
	CHECK(std::string(safety_state_label(SafetyState::PoseFallback)) == "POSE FALLBACK");
	CHECK(compute_safety_state(kSafetyFlagFailClosed | kSafetyFlagIntrusionLatched) == SafetyState::IntrusionLatched);
	CHECK(safety_state_severity(SafetyState::IntrusionLatched) == SafetySeverity::Critical);
	CHECK(std::string(safety_state_label(SafetyState::IntrusionLatched)) == "INTRUSION LATCHED");
	CHECK(compute_safety_state(kSafetyFlagModelMissing) == SafetyState::FailClosed);
	CHECK(compute_safety_state(kSafetyFlagIntrusionLatched | kSafetyFlagPanic) == SafetyState::Panic);

	auto &hub = SafetyMonitorHub::instance();
	hub.clear();
	CHECK(hub.instance_count() == 0);

	FilterSafetySnapshot cam_a;
	cam_a.instance_name = "Main Cam";
	cam_a.scenario_label = "HANDCAM GUARD";
	cam_a.flags = kSafetyFlagLocked | kSafetyFlagStaticZones;
	cam_a.state = compute_safety_state(cam_a.flags);
	cam_a.face_count = 1;
	cam_a.effective_delay_ms = 50.0f;
	cam_a.inference_ms = 4.2f;
	cam_a.ring_fill_ratio = 1.0f;
	cam_a.frame_width = 1920;
	cam_a.frame_height = 1080;
	cam_a.mask_active = true;
	cam_a.updated_ns = 1000 * kMs;
	hub.publish(cam_a);

	FilterSafetySnapshot cam_b;
	cam_b.instance_name = "Desk Cam";
	cam_b.flags = kSafetyFlagEdgeWarning;
	cam_b.state = compute_safety_state(cam_b.flags);
	cam_b.updated_ns = 1000 * kMs;
	hub.publish(cam_b);

	auto all = hub.snapshot_all(1500 * kMs, 2000 * kMs);
	CHECK(all.size() == 2);
	CHECK(all[0].instance_name == "Desk Cam"); // sorted deterministically
	CHECK(all[1].instance_name == "Main Cam");
	CHECK(all[1].scenario_label == "HANDCAM GUARD");
	CHECK(SafetyMonitorHub::overall_severity(all) == SafetySeverity::Warning);

	// Stale timeout marks returned snapshots Offline without losing registration.
	auto stale = hub.snapshot_all(5000 * kMs, 2000 * kMs);
	CHECK(stale.size() == 2);
	CHECK(stale[0].state == SafetyState::Offline && !stale[0].mask_active);
	CHECK(stale[1].state == SafetyState::Offline && !stale[1].mask_active);
	CHECK(SafetyMonitorHub::overall_severity(stale) == SafetySeverity::Offline);

	// Concurrent publisher + reader stress test.
	std::atomic<bool> stop{false};
	std::thread writer([&]() {
		for (int i = 0; i < 500; ++i) {
			FilterSafetySnapshot s = cam_a;
			s.face_count = static_cast<uint32_t>(i % 4);
			s.updated_ns = static_cast<uint64_t>(2000 + i) * kMs;
			hub.publish(s);
		}
		stop.store(true);
	});
	std::thread reader([&]() {
		while (!stop.load()) {
			auto snaps = hub.snapshot_all(2500 * kMs, 2000 * kMs);
			CHECK(!snaps.empty());
		}
	});
	writer.join();
	reader.join();

	hub.remove("Main Cam");
	hub.remove("Desk Cam");
	CHECK(hub.instance_count() == 0);
}

template<typename Box> bool point_in_any_box(float px, float py, const std::vector<Box> &boxes, float eps = 1e-5f)
{
	for (const Box &b : boxes) {
		const float x0 = b.cx - 0.5f * b.width;
		const float x1 = b.cx + 0.5f * b.width;
		const float y0 = b.cy - 0.5f * b.height;
		const float y1 = b.cy + 0.5f * b.height;
		if (px >= x0 - eps && px <= x1 + eps && py >= y0 - eps && py <= y1 + eps)
			return true;
	}
	return false;
}

static const box_merge::FrameSize kFs{1920.0f, 1080.0f};

// The maskers draw circles (face_circle), so coverage is judged on circles, not rectangle corners:
// every input's fully-masked disc must lie inside some output's fully-masked disc.
template<typename Box> void check_all_corners_covered(const std::vector<FaceDetection> &inputs, const std::vector<Box> &outputs)
{
	for (const FaceDetection &d : inputs) {
		bool ok = false;
		for (const Box &o : outputs)
			ok = ok || box_merge::circle_contains(o, d, kFs);
		CHECK(ok);
	}
}

// True when every input's mask circle (what the masker draws) is inside some output's circle.
template<typename Box> bool circles_covered(const std::vector<FaceDetection> &inputs, const std::vector<Box> &outputs)
{
	for (const FaceDetection &d : inputs) {
		bool ok = false;
		for (const Box &o : outputs)
			ok = ok || box_merge::circle_contains(o, d, kFs);
		if (!ok)
			return false;
	}
	return true;
}

void test_box_merge_circle_coverage()
{
	// Diagonally offset square faces: rectangle-envelope merge would leave part of each fully
	// masked disc in the fade zone. Must stay separate (or be covered by circle containment).
	const float P = 100.0f;
	FaceDetection a{}, b{};
	a.cx = 0.30f; a.cy = 0.40f; a.width = P / 1920.0f; a.height = P / 1080.0f;
	b = a;
	b.cx += 0.6f * P / 1920.0f;
	b.cy += 0.6f * P / 1080.0f;
	std::vector<TrackedFace> out;
	std::vector<BoxClusterMeta> meta;
	box_merge::merge_detections_into_tracked(out, meta, {a, b}, kFs);
	CHECK(circles_covered({a, b}, out));

	// Exact frame-t tracked faces are never fused with each other.
	std::vector<TrackedFace> tracked = {{a.cx, a.cy, a.width, a.height, 0.0f, 0.0f},
					    {b.cx, b.cy, b.width, b.height, 0.0f, 0.0f}};
	std::vector<BoxClusterMeta> meta2;
	box_merge::merge_detections_into_tracked(tracked, meta2, {}, kFs);
	CHECK(tracked.size() == 2);
	// Two overlapping exact faces stay separate even when a lookahead detection arrives.
	FaceDetection c = a;
	box_merge::merge_detections_into_tracked(tracked, meta2, {c}, kFs);
	CHECK(tracked.size() == 2);
	CHECK(circles_covered({a, b, c}, tracked));

	// Randomised: whatever merges, every input circle stays inside an output circle.
	uint32_t rng = 12345u;
	auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return static_cast<float>(rng >> 8) / 16777216.0f; };
	for (int iter = 0; iter < 200; ++iter) {
		std::vector<FaceDetection> in;
		for (int i = 0; i < 8; ++i) {
			FaceDetection d{};
			d.cx = 0.4f + 0.1f * rnd();
			d.cy = 0.4f + 0.1f * rnd();
			d.width = (60.0f + 60.0f * rnd()) / 1920.0f;
			d.height = (60.0f + 80.0f * rnd()) / 1080.0f;
			d.profile_risk = rnd();
			in.push_back(d);
		}
		std::vector<TrackedFace> o;
		std::vector<BoxClusterMeta> m;
		box_merge::merge_detections_into_tracked(o, m, in, kFs);
		CHECK(circles_covered(in, o));
	}
}

void test_lookahead_ring_union_dedup_and_conservative_merge()
{
	LookaheadConfig cfg;
	cfg.target_delay_ms = 150; // 9 delay frames @ 60 fps -> 10 slots
	cfg.fps = 60.0f;
	cfg.frame_width = 1920;
	cfg.frame_height = 1080;
	cfg.bytes_per_pixel = 4;
	cfg.lookahead_union = true;
	cfg.fail_closed_on_missing = true;

	// 1) 15 moving faces across 10 slots [t, t+9]:
	//    - exact_face_count == 15 and first 15 entries match frame `t` exactly
	//    - overlapping future detections merge into ~15 conservative envelopes (NOT 135)
	//    - every corner of every input detection in [t, t+9] lies inside at least one returned box
	//    - maximum profile_risk is preserved
	//    - union_frames_used == 10
	{
		LookaheadRing ring(cfg);
		CHECK(ring.effective_delay_frames() == 9);
		CHECK(ring.slot_count() == 10);

		constexpr int kFaces = 15;
		std::vector<std::vector<FaceDetection>> slot_inputs(10);
		std::vector<FaceDetection> all_inputs;

		for (int s = 0; s < 10; ++s) {
			const auto push = ring.push_frame(static_cast<uint64_t>(s + 1) * 16666667ULL);
			std::vector<FaceDetection> frame_faces;
			frame_faces.reserve(kFaces);
			for (int i = 0; i < kFaces; ++i) {
				const int col = i % 5;
				const int row = i / 5;
				FaceDetection d{};
				d.cx = 0.08f + static_cast<float>(col) * 0.19f + 0.004f * static_cast<float>(s);
				d.cy = 0.20f + static_cast<float>(row) * 0.30f + 0.001f * static_cast<float>(s);
				d.width = 120.0f / 1920.0f;
				d.height = 150.0f / 1080.0f;
				d.score = 0.90f;
				d.profile_risk = (s == 7 && i == 3) ? 0.85f : 0.15f;
				frame_faces.push_back(d);
				all_inputs.push_back(d);
			}
			slot_inputs[static_cast<size_t>(s)] = frame_faces;
			CHECK(ring.submit_detection(push.frame_id, std::move(frame_faces)));
		}

		const auto dec = ring.pop_release();
		CHECK(dec.ready && !dec.fail_closed && dec.exact_detection_arrived);
		CHECK(dec.exact_face_count == kFaces);
		CHECK(dec.union_frames_used == 10);
		// Regression guard: unmerged concatenation would emit 150 entries; merged emits <= 30.
		CHECK(dec.faces.size() <= static_cast<size_t>(kFaces * 2));
		CHECK(dec.faces.size() >= static_cast<size_t>(kFaces));

		// First exact_face_count entries must be bit-for-bit equal to frame `t` detections.
		for (size_t i = 0; i < kFaces; ++i) {
			CHECK(std::abs(dec.faces[i].cx - slot_inputs[0][i].cx) < 1e-6f);
			CHECK(std::abs(dec.faces[i].cy - slot_inputs[0][i].cy) < 1e-6f);
			CHECK(std::abs(dec.faces[i].width - slot_inputs[0][i].width) < 1e-6f);
			CHECK(std::abs(dec.faces[i].height - slot_inputs[0][i].height) < 1e-6f);
			CHECK(std::abs(dec.faces[i].profile_risk - slot_inputs[0][i].profile_risk) < 1e-6f);
		}

		// Every corner of every input box in [t, t+9] must be covered.
		check_all_corners_covered(all_inputs, dec.faces);

		// Maximum profile_risk (0.85f on face 3 at slot 7) must be preserved in merged output.
		bool found_high_risk = false;
		for (size_t i = dec.exact_face_count; i < dec.faces.size(); ++i) {
			if (dec.faces[i].profile_risk >= 0.849f)
				found_high_risk = true;
		}
		CHECK(found_high_risk);

		// Folding dec.faces into tracked faces via box_merge reduces 15 exact + 15 future -> 15!
		std::vector<TrackedFace> tracked;
		for (const FaceDetection &d : slot_inputs[0])
			tracked.push_back({d.cx, d.cy, d.width, d.height, d.angle, d.profile_risk});
		std::vector<BoxClusterMeta> meta;
		box_merge::merge_detections_into_tracked(tracked, meta, dec.faces, kFs);
		CHECK(tracked.size() == static_cast<size_t>(kFaces));
		check_all_corners_covered(all_inputs, tracked);
	}

	// 2) Stationary faces across [t, t+9]: future boxes are strictly enclosed by exact frame `t`
	//    detections with equal profile_risk -> zero redundant duplicates appended.
	{
		LookaheadRing ring(cfg);
		const std::vector<FaceDetection> static_faces = {
			make_face(0.25f, 0.50f, 0.12f),
			make_face(0.75f, 0.50f, 0.12f),
		};
		for (int s = 0; s < 10; ++s) {
			const auto push = ring.push_frame(static_cast<uint64_t>(s + 1) * 16666667ULL);
			CHECK(ring.submit_detection(push.frame_id, static_faces));
		}
		const auto dec = ring.pop_release();
		CHECK(dec.ready && !dec.fail_closed);
		CHECK(dec.exact_face_count == 2);
		CHECK(dec.union_frames_used == 10);
		CHECK(dec.faces.size() == 2);
		check_all_corners_covered(static_faces, dec.faces);
	}

	// 3) Two non-overlapping faces remain separate entries after merging.
	{
		std::vector<TrackedFace> out;
		std::vector<BoxClusterMeta> meta;
		const std::vector<FaceDetection> separated = {
			make_face(0.20f, 0.50f, 0.10f),
			make_face(0.45f, 0.50f, 0.10f),
		};
		box_merge::merge_detections_into_tracked(out, meta, separated, kFs);
		CHECK(out.size() == 2);
		check_all_corners_covered(separated, out);
	}

	// 4) Cluster expansion cap: a dense row of 6 closely-packed overlapping faces must NOT
	//    collapse into one giant bounding box spanning the whole row.
	{
		std::vector<TrackedFace> out;
		std::vector<BoxClusterMeta> meta;
		std::vector<FaceDetection> dense_row;
		const float w = 0.08f;
		const float h = 0.12f;
		for (int i = 0; i < 6; ++i) {
			FaceDetection d{};
			d.cx = 0.15f + static_cast<float>(i) * 0.055f; // ~31% overlap between adjacent boxes
			d.cy = 0.50f;
			d.width = w;
			d.height = h;
			d.score = 0.9f;
			dense_row.push_back(d);
		}
		box_merge::merge_detections_into_tracked(out, meta, dense_row, kFs);
		CHECK(out.size() >= 3); // Must not collapse all 6 into 1 giant mask
		for (const TrackedFace &tf : out) {
			CHECK(tf.width <= w * box_merge::kMaxClusterWidthRatio + 1e-4f);
			CHECK(tf.height <= h * box_merge::kMaxClusterHeightRatio + 1e-4f);
		}
		check_all_corners_covered(dense_row, out);
	}
}

} // namespace

int main()
{
	test_motion_tripwire_trip_and_hysteresis();
	test_motion_tripwire_formats_edge_cases_and_speed();
	test_static_zones_clamping_and_packing();
	test_static_zones_union_rasterization();
	test_lookahead_ring_exact_match_union_and_fail_closed();
	test_lookahead_ring_subframerate_bracketing_and_stall();
	test_outdoor_irl_bracketing_release_tracker();
	test_lookahead_ring_vram_clamping_and_pool();
	test_adaptive_privacy_floors();
	test_safety_monitor_hub();
	test_lookahead_ring_union_dedup_and_conservative_merge();
	test_box_merge_circle_coverage();
	std::printf("all privacy core tests passed\n");
	return 0;
}
