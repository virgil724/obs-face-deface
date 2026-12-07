// Unit tests + live end-to-end smoke test for the P2 MediaPipe multi-task
// privacy engine against the real libmediapipe.dll and all 4 P2 models.
//
// Usage:
//   tasks_smoke --unit-only
//   tasks_smoke <libmediapipe.dll> <models_dir>

#include "face-detector.hpp"
#include "hand-pose-guard.hpp"
#include "privacy-segmenter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char *expr, int line)
{
	if (!cond) {
		std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
		g_failures++;
	}
}

#define CHECK(expr) check((expr), #expr, __LINE__)

bool near(float a, float b, float eps = 1e-3f)
{
	return std::fabs(a - b) <= eps;
}

void test_rotate_180()
{
	constexpr int w = 5;
	constexpr int h = 3;
	constexpr uint32_t stride = (w + 2) * 4; // test padded stride
	std::vector<uint8_t> src(static_cast<size_t>(h) * stride, 0xCC);
	for (int y = 0; y < h; y++) {
		for (int x = 0; x < w; x++) {
			uint8_t *p = src.data() + static_cast<size_t>(y) * stride + static_cast<size_t>(x) * 4;
			p[0] = static_cast<uint8_t>(x * 10 + y);
			p[1] = static_cast<uint8_t>(y * 40);
			p[2] = static_cast<uint8_t>(x * 30);
			p[3] = 255;
		}
	}

	const std::vector<uint8_t> rot = rotate_rgba_180(src.data(), w, h, stride);
	CHECK(rot.size() == static_cast<size_t>(w) * h * 4);
	for (int y = 0; y < h; y++) {
		for (int x = 0; x < w; x++) {
			const uint8_t *orig = src.data() + static_cast<size_t>(h - 1 - y) * stride +
					      static_cast<size_t>(w - 1 - x) * 4;
			const uint8_t *dst = rot.data() + (static_cast<size_t>(y) * w + x) * 4;
			CHECK(std::memcmp(orig, dst, 4) == 0);
		}
	}

	const std::vector<uint8_t> rot2 = rotate_rgba_180(rot.data(), w, h, 0);
	for (int y = 0; y < h; y++) {
		const uint8_t *orig_row = src.data() + static_cast<size_t>(y) * stride;
		const uint8_t *dst_row = rot2.data() + static_cast<size_t>(y) * w * 4;
		CHECK(std::memcmp(orig_row, dst_row, static_cast<size_t>(w) * 4) == 0);
	}

	float cx = 0.25f, cy = 0.80f, angle = 0.30f;
	map_box_from_rotated_180(cx, cy, angle);
	CHECK(near(cx, 0.75f));
	CHECK(near(cy, 0.20f));
	CHECK(near(angle, -2.8415926f, 1e-3f));
}

void test_hand_keep_mask_rasterizer()
{
	HandDetection hand{};
	// Place a realistic upright open hand centered around (0.5, 0.5).
	const float coords[21][2] = {
		{0.50f, 0.70f}, // 0 wrist
		{0.44f, 0.65f}, {0.40f, 0.58f}, {0.37f, 0.52f}, {0.35f, 0.47f}, // thumb
		{0.46f, 0.54f}, {0.45f, 0.45f}, {0.45f, 0.38f}, {0.45f, 0.32f}, // index
		{0.50f, 0.52f}, {0.50f, 0.42f}, {0.50f, 0.35f}, {0.50f, 0.28f}, // middle
		{0.54f, 0.54f}, {0.55f, 0.45f}, {0.55f, 0.38f}, {0.55f, 0.32f}, // ring
		{0.58f, 0.58f}, {0.60f, 0.50f}, {0.61f, 0.44f}, {0.62f, 0.39f}, // pinky
	};
	for (size_t i = 0; i < HandDetection::kNumLandmarks; i++)
		hand.landmarks[i] = {coords[i][0], coords[i][1], 0.0f};

	std::vector<uint8_t> mask;
	rasterize_hand_keep_mask({hand}, 160, 90, 0.22f, 3.0f, WorkspaceRoiMode::None, {}, mask);
	CHECK(mask.size() == 160 * 90);
	// Palm center (80, 54) and middle fingertip (80, 25) must be kept (255).
	CHECK(mask[54 * 160 + 80] == 255);
	CHECK(mask[25 * 160 + 80] == 255);
	// Far corners must be masked out (0).
	CHECK(mask[0] == 0);
	CHECK(mask[89 * 160 + 159] == 0);

	// Union workspace ROI with zero hands keeps the ROI visible.
	NormalizedBox roi{0.1f, 0.2f, 0.2f, 0.3f};
	rasterize_hand_keep_mask({}, 160, 90, 0.22f, 3.0f, WorkspaceRoiMode::Union, roi, mask);
	CHECK(mask[30 * 160 + 30] == 255);
	CHECK(mask[80 * 160 + 140] == 0);

	// Intersect workspace ROI clips hand pixels outside ROI.
	rasterize_hand_keep_mask({hand}, 160, 90, 0.22f, 3.0f, WorkspaceRoiMode::Intersect, roi, mask);
	CHECK(mask[54 * 160 + 80] == 0);
}

void test_pose_head_geometry()
{
	std::vector<PoseLandmarkPoint> lms(33);
	for (auto &p : lms) {
		p.visibility = 0.0f;
		p.has_visibility = true;
	}

	// Case 1: frontal upper body (landmarks 0..12 visible).
	auto set_lm = [&](size_t idx, float x, float y, float vis = 0.9f) {
		lms[idx].x = x;
		lms[idx].y = y;
		lms[idx].visibility = vis;
		lms[idx].has_visibility = true;
	};
	set_lm(0, 0.50f, 0.30f);  // nose
	set_lm(2, 0.53f, 0.27f);  // left eye
	set_lm(5, 0.47f, 0.27f);  // right eye
	set_lm(7, 0.57f, 0.29f);  // left ear
	set_lm(8, 0.43f, 0.29f);  // right ear
	set_lm(9, 0.52f, 0.34f);  // mouth left
	set_lm(10, 0.48f, 0.34f); // mouth right
	set_lm(11, 0.65f, 0.52f); // left shoulder
	set_lm(12, 0.35f, 0.52f); // right shoulder

	PoseHeadRegion reg{};
	CHECK(compute_head_region_from_pose_landmarks(lms.data(), lms.size(), 0.25f, 1.45f, reg));
	CHECK(reg.has_head_landmarks);
	CHECK(reg.has_shoulders);
	CHECK(near(reg.cx, 0.50f, 0.03f));
	CHECK(reg.width >= 0.20f);
	CHECK(reg.height >= 0.25f);
	CHECK(reg.radius > 0.12f);
	// Must cover above eyes (forehead/hair) and below mouth (neck).
	CHECK(reg.cy - 0.5f * reg.height < 0.20f);
	CHECK(reg.cy + 0.5f * reg.height > 0.44f);

	// Case 2: back-turned / occluded face where only shoulders are visible.
	for (size_t i = 0; i <= 10; i++)
		lms[i].visibility = 0.05f;
	PoseHeadRegion back_reg{};
	CHECK(compute_head_region_from_pose_landmarks(lms.data(), lms.size(), 0.25f, 1.45f, back_reg));
	CHECK(!back_reg.has_head_landmarks);
	CHECK(back_reg.has_shoulders);
	CHECK(near(back_reg.cx, 0.50f, 0.02f));
	CHECK(back_reg.cy < 0.52f); // inferred above shoulder midpoint
	CHECK(back_reg.width >= 0.20f);

	// Case 3: no usable landmarks -> returns false.
	lms[11].visibility = 0.05f;
	lms[12].visibility = 0.05f;
	PoseHeadRegion empty_reg{};
	CHECK(!compute_head_region_from_pose_landmarks(lms.data(), lms.size(), 0.25f, 1.45f, empty_reg));
}

// Generates a 640x360 synthetic RGBA frame containing a studio-like background
// and a simple person silhouette + hand-like skin blob so inference exercises
// non-trivial activations.
std::vector<uint8_t> make_synthetic_frame(int width, int height)
{
	std::vector<uint8_t> rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
	for (int y = 0; y < height; y++) {
		for (int x = 0; x < width; x++) {
			const float nx = static_cast<float>(x) / static_cast<float>(width);
			const float ny = static_cast<float>(y) / static_cast<float>(height);

			uint8_t r = static_cast<uint8_t>(30 + nx * 35);
			uint8_t g = static_cast<uint8_t>(40 + ny * 35);
			uint8_t b = static_cast<uint8_t>(55 + (1.0f - nx) * 35);

			// Torso ellipse
			const float tx = (nx - 0.50f) / 0.22f;
			const float ty = (ny - 0.80f) / 0.32f;
			if (tx * tx + ty * ty <= 1.0f) {
				r = 55;
				g = 75;
				b = 115;
			}
			// Head skin ellipse
			const float hx = (nx - 0.50f) / 0.09f;
			const float hy = (ny - 0.34f) / 0.16f;
			if (hx * hx + hy * hy <= 1.0f) {
				r = 215;
				g = 175;
				b = 148;
				// Hair cap
				if (ny < 0.27f) {
					r = 35;
					g = 28;
					b = 24;
				}
			}

			uint8_t *p = rgba.data() + (static_cast<size_t>(y) * width + x) * 4u;
			p[0] = r;
			p[1] = g;
			p[2] = b;
			p[3] = 255;
		}
	}
	return rgba;
}

std::string join_path(const std::string &dir, const std::string &name)
{
	if (dir.empty())
		return name;
	const char last = dir.back();
	if (last == '/' || last == '\\')
		return dir + name;
	return dir + "\\" + name;
}

template<typename Fn>
bool benchmark(const char *label, int warmup, int runs, Fn &&fn, double &avg_ms, double &best_ms, double &max_ms)
{
	for (int i = 0; i < warmup; i++) {
		if (!fn()) {
			std::fprintf(stderr, "%s warmup %d failed\n", label, i);
			return false;
		}
	}

	double total = 0.0;
	best_ms = 1e9;
	max_ms = 0.0;
	for (int i = 0; i < runs; i++) {
		const auto t0 = std::chrono::steady_clock::now();
		if (!fn()) {
			std::fprintf(stderr, "%s run %d failed\n", label, i);
			return false;
		}
		const double ms =
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		total += ms;
		best_ms = std::min(best_ms, ms);
		max_ms = std::max(max_ms, ms);
	}
	avg_ms = total / static_cast<double>(runs);
	return true;
}

int run_live_smoke(const std::string &dll_path, const std::string &models_dir)
{
	constexpr int kWidth = 640;
	constexpr int kHeight = 360;
	constexpr int kWarmup = 3;
	constexpr int kRuns = 20;

	const std::vector<uint8_t> frame = make_synthetic_frame(kWidth, kHeight);
	std::vector<uint8_t> rotated(frame.size());

	// Benchmark rotate_rgba_180 on 640x360
	double rot_avg = 0.0, rot_best = 0.0, rot_max = 0.0;
	benchmark(
		"rotate_rgba_180", 5, 50,
		[&]() {
			rotate_rgba_180(frame.data(), kWidth, kHeight, 0, rotated.data());
			return true;
		},
		rot_avg, rot_best, rot_max);
	std::printf("[bench] rotate_rgba_180 (640x360): avg %.3f ms, best %.3f ms, max %.3f ms\n", rot_avg, rot_best,
		    rot_max);

	std::string error;

	// 1. SelfieMulticlass (also loads libmediapipe.dll; subsequent tasks pass "" to test already-loaded reuse!)
	{
		PrivacySegmenterOptions opts{};
		opts.mode = SegmentationMode::SelfieMulticlass;
		opts.multiclass_flags = MulticlassMaskFlags::kHeadHairFace;

		const auto c0 = std::chrono::steady_clock::now();
		auto seg = PrivacySegmenter::create(
			dll_path, join_path(models_dir, "selfie_multiclass_256x256.tflite"), opts, error);
		if (!seg) {
			std::fprintf(stderr, "SelfieMulticlass create failed: %s\n", error.c_str());
			return 1;
		}
		const double create_ms =
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();

		std::printf("[model] selfie_multiclass_256x256.tflite create %.1f ms, labels (%zu):", create_ms,
			    seg->labels().size());
		for (size_t i = 0; i < seg->labels().size(); i++)
			std::printf(" [%zu]=%s", i, seg->labels()[i].c_str());
		std::printf("\n");

		SegmentationMask mask{};
		double avg = 0.0, best = 0.0, worst = 0.0;
		if (!benchmark(
			    "SelfieMulticlass", kWarmup, kRuns,
			    [&]() {
				    if (!seg->segment(frame.data(), kWidth, kHeight, mask, error)) {
					    std::fprintf(stderr, "SelfieMulticlass error: %s\n", error.c_str());
					    return false;
				    }
				    return true;
			    },
			    avg, best, worst))
			return 1;

		CHECK(mask.width > 0 && mask.height > 0);
		CHECK(mask.data.size() == static_cast<size_t>(mask.width) * static_cast<size_t>(mask.height));

		// Also verify runtime flag switch without reload.
		seg->set_multiclass_flags(MulticlassMaskFlags::kFullPerson);
		SegmentationMask full_mask{};
		if (!seg->segment(frame.data(), kWidth, kHeight, full_mask, error)) {
			std::fprintf(stderr, "SelfieMulticlass full-person error: %s\n", error.c_str());
			return 1;
		}
		CHECK(full_mask.data.size() == mask.data.size());

		std::printf("[bench] SelfieMulticlass (640x360 -> %dx%d): avg %.2f ms, best %.2f ms, max %.2f ms "
			    "(head_cov=%.3f, full_cov=%.3f)\n",
			    mask.width, mask.height, avg, best, worst, mask.foreground_coverage,
			    full_mask.foreground_coverage);

		// Also benchmark at 256x144 (near native 256x256 input) to separate inference vs upsample cost.
		const std::vector<uint8_t> small_frame = make_synthetic_frame(256, 144);
		double s_avg = 0.0, s_best = 0.0, s_worst = 0.0;
		if (!benchmark(
			    "SelfieMulticlass-256x144", kWarmup, kRuns,
			    [&]() { return seg->segment(small_frame.data(), 256, 144, mask, error); }, s_avg, s_best,
			    s_worst))
			return 1;
		std::printf("[bench] SelfieMulticlass (256x144 -> %dx%d): avg %.2f ms, best %.2f ms, max %.2f ms\n",
			    mask.width, mask.height, s_avg, s_best, s_worst);

		// Verify non-4-aligned odd width respects MpImageGetWidthStep without crash/overrun.
		const std::vector<uint8_t> odd_frame = make_synthetic_frame(255, 143);
		SegmentationMask odd_mask{};
		if (!seg->segment(odd_frame.data(), 255, 143, odd_mask, error)) {
			std::fprintf(stderr, "SelfieMulticlass odd-width error: %s\n", error.c_str());
			return 1;
		}
		CHECK(odd_mask.width == 255 && odd_mask.height == 143);
		CHECK(odd_mask.data.size() == 255u * 143u);
	}

	// 2. SelfieLandscape (passing empty dll_path to prove reuse of already-loaded libmediapipe.dll)
	{
		PrivacySegmenterOptions opts{};
		opts.mode = SegmentationMode::SelfieLandscape;

		const auto c0 = std::chrono::steady_clock::now();
		auto seg = PrivacySegmenter::create(
			"", join_path(models_dir, "selfie_segmenter_landscape.tflite"), opts, error);
		if (!seg) {
			std::fprintf(stderr, "SelfieLandscape create failed: %s\n", error.c_str());
			return 1;
		}
		const double create_ms =
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();

		std::printf("[model] selfie_segmenter_landscape.tflite create %.1f ms, labels (%zu):", create_ms,
			    seg->labels().size());
		for (size_t i = 0; i < seg->labels().size(); i++)
			std::printf(" [%zu]=%s", i, seg->labels()[i].c_str());
		std::printf("\n");

		SegmentationMask mask{};
		double avg = 0.0, best = 0.0, worst = 0.0;
		if (!benchmark(
			    "SelfieLandscape", kWarmup, kRuns,
			    [&]() {
				    if (!seg->segment(frame.data(), kWidth, kHeight, mask, error)) {
					    std::fprintf(stderr, "SelfieLandscape error: %s\n", error.c_str());
					    return false;
				    }
				    return true;
			    },
			    avg, best, worst))
			return 1;

		CHECK(mask.width > 0 && mask.height > 0);
		CHECK(mask.data.size() == static_cast<size_t>(mask.width) * static_cast<size_t>(mask.height));
		CHECK(seg->last_channel_count() >= 1);
		std::printf("[bench] SelfieLandscape (640x360 -> %dx%d, channels=%u): avg %.2f ms, best %.2f ms, "
			    "max %.2f ms (cov=%.3f)\n",
			    mask.width, mask.height, seg->last_channel_count(), avg, best, worst,
			    mask.foreground_coverage);

		// Also verify VIDEO running mode ABI with monotonic timestamps.
		PrivacySegmenterOptions vopts{};
		vopts.mode = SegmentationMode::SelfieLandscape;
		vopts.use_video_mode = true;
		auto vseg = PrivacySegmenter::create(
			"", join_path(models_dir, "selfie_segmenter_landscape.tflite"), vopts, error);
		if (!vseg) {
			std::fprintf(stderr, "SelfieLandscape VIDEO create failed: %s\n", error.c_str());
			return 1;
		}
		for (int i = 0; i < 3; i++) {
			if (!vseg->segment_for_video(frame.data(), kWidth, kHeight, i * 33, mask, error)) {
				std::fprintf(stderr, "SelfieLandscape VIDEO step %d failed: %s\n", i, error.c_str());
				return 1;
			}
		}
		std::printf("[check] SelfieLandscape VIDEO mode OK (3 monotonic frames)\n");
	}

	// 3. HandKeepMaskDetector (reusing already-loaded libmediapipe.dll)
	{
		HandKeepMaskOptions opts{};
		opts.max_hands = 2;
		opts.mask_width = 160;
		opts.mask_height = 90;
		opts.roi_mode = WorkspaceRoiMode::Union;
		opts.workspace_roi = {0.25f, 0.55f, 0.50f, 0.40f};

		const auto c0 = std::chrono::steady_clock::now();
		auto hand = HandKeepMaskDetector::create("", join_path(models_dir, "hand_landmarker.task"), opts,
							 error);
		if (!hand) {
			std::fprintf(stderr, "HandKeepMaskDetector create failed: %s\n", error.c_str());
			return 1;
		}
		const double create_ms =
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();

		HandKeepMaskResult res{};
		double avg = 0.0, best = 0.0, worst = 0.0;
		if (!benchmark(
			    "HandKeepMaskDetector", kWarmup, kRuns,
			    [&]() {
				    if (!hand->detect(frame.data(), kWidth, kHeight, res, error)) {
					    std::fprintf(stderr, "HandKeepMaskDetector error: %s\n", error.c_str());
					    return false;
				    }
				    return true;
			    },
			    avg, best, worst))
			return 1;

		CHECK(res.mask_width == 160 && res.mask_height == 90);
		CHECK(res.keep_mask.size() == 160 * 90);
		size_t kept_px = 0;
		for (uint8_t v : res.keep_mask)
			if (v > 0)
				kept_px++;
		CHECK(kept_px > 0); // Workspace ROI union guarantees kept area even on synthetic frame.

		std::printf("[bench] HandKeepMaskDetector (create %.1f ms, 640x360): avg %.2f ms, best %.2f ms, "
			    "max %.2f ms (hands=%zu, keep_px=%zu/%zu)\n",
			    create_ms, avg, best, worst, res.hands.size(), kept_px, res.keep_mask.size());
	}

	// 4. PoseHeadFallback (reusing already-loaded libmediapipe.dll)
	{
		PoseHeadFallbackOptions opts{};
		opts.max_poses = 2;

		const auto c0 = std::chrono::steady_clock::now();
		auto pose = PoseHeadFallback::create("", join_path(models_dir, "pose_landmarker_lite.task"), opts,
						     error);
		if (!pose) {
			std::fprintf(stderr, "PoseHeadFallback create failed: %s\n", error.c_str());
			return 1;
		}
		const double create_ms =
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();

		std::vector<PoseHeadRegion> regions;
		double avg = 0.0, best = 0.0, worst = 0.0;
		if (!benchmark(
			    "PoseHeadFallback", kWarmup, kRuns,
			    [&]() {
				    if (!pose->detect_heads(frame.data(), kWidth, kHeight, regions, error)) {
					    std::fprintf(stderr, "PoseHeadFallback error: %s\n", error.c_str());
					    return false;
				    }
				    return true;
			    },
			    avg, best, worst))
			return 1;

		// Also run once on 180-degree rotated frame to confirm zero crash on inverted input.
		if (!pose->detect_heads(rotated.data(), kWidth, kHeight, regions, error)) {
			std::fprintf(stderr, "PoseHeadFallback rotated frame error: %s\n", error.c_str());
			return 1;
		}

		std::printf("[bench] PoseHeadFallback (create %.1f ms, 640x360): avg %.2f ms, best %.2f ms, "
			    "max %.2f ms (regions=%zu)\n",
			    create_ms, avg, best, worst, regions.size());
	}

	// 5. Multi-scenario DetectionWorker end-to-end verification (fail-closed + all 4 modes).
	{
		DetectionWorker worker(dll_path, [](const std::string &) {});
		auto submit_and_wait = [&](const std::vector<uint8_t> &img, int w, int h, uint64_t ts,
					   DetectionBatch &out) -> bool {
			worker.submit(img.data(), w, h, static_cast<uint32_t>(w * 4), ts);
			for (int attempt = 0; attempt < 400; ++attempt) {
				if (worker.take_result(out))
					return true;
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
			}
			return false;
		};

		// 5a. Missing model MUST fail closed (model_ready == false, has_model_error == true).
		ScenarioWorkerConfig bad_cfg{};
		bad_cfg.mode = ScenarioMode::PersonSilhouette;
		bad_cfg.person_seg_model_path = join_path(models_dir, "does_not_exist.tflite");
		worker.set_scenario_config(bad_cfg);
		DetectionBatch batch{};
		CHECK(submit_and_wait(frame, kWidth, kHeight, 1000000ULL, batch));
		CHECK(!batch.model_ready);
		CHECK(worker.has_model_error());

		// 5b. HandcamGuard with KeepHandsOnly + Workspace ROI + Overhead 180 intrusion detection.
		ScenarioWorkerConfig hand_cfg{};
		hand_cfg.mode = ScenarioMode::HandcamGuard;
		hand_cfg.face_model_path = join_path(models_dir, "blaze_face_full_range.tflite");
		hand_cfg.hand_model_path = join_path(models_dir, "hand_landmarker.task");
		hand_cfg.keep_hands_only = true;
		hand_cfg.intrusion_latch = true;
		hand_cfg.overhead_180_detect = true;
		hand_cfg.workspace_roi_mode = WorkspaceRoiMode::Union;
		hand_cfg.workspace_roi = {0.20f, 0.45f, 0.60f, 0.50f};
		worker.set_scenario_config(hand_cfg);
		CHECK(submit_and_wait(frame, kWidth, kHeight, 2000000ULL, batch));
		CHECK(batch.model_ready);
		CHECK(!worker.has_model_error());
		CHECK(batch.mask_kind == RasterMaskKind::KeepMask);
		CHECK(batch.mask_width == 160 && batch.mask_height == 90);
		CHECK(batch.raster_mask.size() == 160u * 90u);

		// 5c. HeadSegmentation (256x144 async multiclass).
		const std::vector<uint8_t> small_frame = make_synthetic_frame(256, 144);
		ScenarioWorkerConfig head_cfg{};
		head_cfg.mode = ScenarioMode::HeadSegmentation;
		head_cfg.head_seg_model_path = join_path(models_dir, "selfie_multiclass_256x256.tflite");
		head_cfg.multiclass_flags = MulticlassMaskFlags::kHeadHairFace;
		worker.set_scenario_config(head_cfg);
		CHECK(submit_and_wait(small_frame, 256, 144, 3000000ULL, batch));
		CHECK(batch.model_ready);
		CHECK(batch.mask_kind == RasterMaskKind::ObscureMask);
		CHECK(batch.mask_width == 256 && batch.mask_height == 144);

		// 5d. PersonSilhouette (640x360 fast landscape).
		ScenarioWorkerConfig silh_cfg{};
		silh_cfg.mode = ScenarioMode::PersonSilhouette;
		silh_cfg.person_seg_model_path = join_path(models_dir, "selfie_segmenter_landscape.tflite");
		worker.set_scenario_config(silh_cfg);
		CHECK(submit_and_wait(frame, kWidth, kHeight, 4000000ULL, batch));
		CHECK(batch.model_ready);
		CHECK(batch.mask_kind == RasterMaskKind::ObscureMask);
		CHECK(batch.mask_width == kWidth && batch.mask_height == kHeight);

		// 5e. FaceMask with conditional PoseHeadFallback enabled.
		ScenarioWorkerConfig face_cfg{};
		face_cfg.mode = ScenarioMode::FaceMask;
		face_cfg.face_model_path = join_path(models_dir, "blaze_face_full_range.tflite");
		face_cfg.pose_model_path = join_path(models_dir, "pose_landmarker_lite.task");
		face_cfg.pose_fallback = true;
		worker.set_scenario_config(face_cfg);
		CHECK(submit_and_wait(frame, kWidth, kHeight, 5000000ULL, batch));
		CHECK(batch.model_ready);
		CHECK(batch.mask_kind == RasterMaskKind::None);

		std::printf("[check] DetectionWorker multi-scenario & fail-closed OK\n");
	}

	return g_failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char **argv)
{
	test_rotate_180();
	test_hand_keep_mask_rasterizer();
	test_pose_head_geometry();

	if (g_failures != 0) {
		std::fprintf(stderr, "Unit tests failed (%d failures)\n", g_failures);
		return 1;
	}
	std::printf("[unit] rotate_rgba_180, rasterize_hand_keep_mask, compute_head_region_from_pose_landmarks OK\n");

	if (argc >= 2 && std::strcmp(argv[1], "--unit-only") == 0)
		return 0;

	const std::string dll_path = argc >= 2 ? argv[1] : "external\\mediapipe\\libmediapipe.dll";
	const std::string models_dir = argc >= 3 ? argv[2] : "data\\models";
	return run_live_smoke(dll_path, models_dir);
}
