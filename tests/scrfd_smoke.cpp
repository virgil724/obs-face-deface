// Unit tests + live ONNX Runtime DirectML (GPU) benchmark + real London street
// crowd accuracy comparison (BlazeFace Full Range vs SCRFD-2.5G vs SCRFD-10G).
//
// Usage:
//   scrfd_smoke --unit-only
//   scrfd_smoke <onnxruntime.dll> <models_dir> [libmediapipe.dll] [png_dir]

#include "face-detector.hpp"
#include "onnx-scrfd-detector.hpp"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

bool approx_eq(float a, float b, float eps = 1e-3f)
{
	return std::fabs(a - b) <= eps;
}

std::wstring to_wide(const std::string &utf8)
{
	if (utf8.empty())
		return {};
	const int len = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
	std::wstring out(static_cast<size_t>(len), L'\0');
	MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), len);
	return out;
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

// ---- Unit Tests ----

void test_letterbox()
{
	// Dynamic 16:9 (1920x1080) at 640 / 960 / 1280 -> exact multiples of 32, zero squashing.
	const ScrfdLetterbox lb640 = compute_scrfd_letterbox(1920, 1080, 640);
	CHECK(lb640.net_width == 640 && lb640.net_height == 384);
	CHECK(lb640.scaled_width == 640 && lb640.scaled_height == 360);
	CHECK(approx_eq(lb640.scale, 640.0f / 1920.0f, 1e-5f));

	const ScrfdLetterbox lb960 = compute_scrfd_letterbox(1920, 1080, 960);
	CHECK(lb960.net_width == 960 && lb960.net_height == 544);
	CHECK(lb960.scaled_width == 960 && lb960.scaled_height == 540);
	CHECK(approx_eq(lb960.scale, 0.5f, 1e-5f));

	const ScrfdLetterbox lb1280 = compute_scrfd_letterbox(1920, 1080, 1280);
	CHECK(lb1280.net_width == 1280 && lb1280.net_height == 736);
	CHECK(lb1280.scaled_width == 1280 && lb1280.scaled_height == 720);
	CHECK(approx_eq(lb1280.scale, 1280.0f / 1920.0f, 1e-5f));

	// Dynamic 9:16 portrait (1080x1920) at 640.
	const ScrfdLetterbox lb_port = compute_scrfd_letterbox(1080, 1920, 640);
	CHECK(lb_port.net_width == 384 && lb_port.net_height == 640);
	CHECK(lb_port.scaled_width == 360 && lb_port.scaled_height == 640);
	CHECK(approx_eq(lb_port.scale, 640.0f / 1920.0f, 1e-5f));

	// Fixed 640x640 model on 16:9 and 9:16 -> aspect ratio preserved cleanly.
	const ScrfdLetterbox lb_fix_land = compute_scrfd_letterbox(1920, 1080, 1280, 640, 640);
	CHECK(lb_fix_land.net_width == 640 && lb_fix_land.net_height == 640);
	CHECK(lb_fix_land.scaled_width == 640 && lb_fix_land.scaled_height == 360);
	CHECK(approx_eq(lb_fix_land.scale, 640.0f / 1920.0f, 1e-5f));

	const ScrfdLetterbox lb_fix_port = compute_scrfd_letterbox(1080, 1920, 1280, 640, 640);
	CHECK(lb_fix_port.net_width == 640 && lb_fix_port.net_height == 640);
	CHECK(lb_fix_port.scaled_width == 360 && lb_fix_port.scaled_height == 640);
	CHECK(approx_eq(lb_fix_port.scale, 640.0f / 1920.0f, 1e-5f));
}

void test_preprocess_nchw()
{
	// 128x64 solid RGBA (R=255, G=128, B=0, A=255) -> 64x32 content inside 64x64 fixed box.
	constexpr int sw = 128;
	constexpr int sh = 64;
	constexpr uint32_t padded_stride = (sw + 3) * 4;
	std::vector<uint8_t> rgba(static_cast<size_t>(sh) * padded_stride, 0xAA);
	for (int y = 0; y < sh; ++y) {
		for (int x = 0; x < sw; ++x) {
			uint8_t *p = rgba.data() + static_cast<size_t>(y) * padded_stride + static_cast<size_t>(x) * 4;
			p[0] = 255;
			p[1] = 128;
			p[2] = 0;
			p[3] = 255;
		}
	}

	const ScrfdLetterbox lb = compute_scrfd_letterbox(sw, sh, 64, 64, 64);
	CHECK(lb.scaled_width == 64 && lb.scaled_height == 32);

	std::vector<float> nchw;
	preprocess_rgba_to_scrfd_nchw(rgba.data(), padded_stride, lb, nchw);
	const size_t plane = 64u * 64u;
	CHECK(nchw.size() == plane * 3u);

	// Inside active content region (0, 0) and (63, 31).
	const float exp_r = (255.0f - 127.5f) / 128.0f;
	const float exp_g = (128.0f - 127.5f) / 128.0f;
	const float exp_b = (0.0f - 127.5f) / 128.0f;
	CHECK(approx_eq(nchw[0], exp_r, 1e-4f));
	CHECK(approx_eq(nchw[plane + 0], exp_g, 1e-4f));
	CHECK(approx_eq(nchw[2 * plane + 0], exp_b, 1e-4f));

	const size_t last_active = 31u * 64u + 63u;
	CHECK(approx_eq(nchw[last_active], exp_r, 1e-4f));
	CHECK(approx_eq(nchw[plane + last_active], exp_g, 1e-4f));
	CHECK(approx_eq(nchw[2 * plane + last_active], exp_b, 1e-4f));

	// Padded letterbox region (row 32..63) must equal (0 - 127.5) / 128.
	const float exp_pad = -127.5f / 128.0f;
	const size_t pad_idx = 40u * 64u + 10u;
	CHECK(approx_eq(nchw[pad_idx], exp_pad, 1e-5f));
	CHECK(approx_eq(nchw[plane + pad_idx], exp_pad, 1e-5f));
	CHECK(approx_eq(nchw[2 * plane + pad_idx], exp_pad, 1e-5f));
}

void test_decode_scrfd_9_outputs_and_nms()
{
	// 1920x1080 letterboxed to 640x384 (content 640x360, scale = 1/3).
	const ScrfdLetterbox lb = compute_scrfd_letterbox(1920, 1080, 640);
	constexpr int n8 = (640 / 8) * (384 / 8) * 2;   // 7680
	constexpr int n16 = (640 / 16) * (384 / 16) * 2; // 1920
	constexpr int n32 = (640 / 32) * (384 / 32) * 2; // 480

	std::vector<float> s8(n8, 0.01f), b8(n8 * 4, 0.0f), k8(n8 * 10, 0.0f);
	std::vector<float> s16(n16, 0.01f), b16(n16 * 4, 0.0f), k16(n16 * 10, 0.0f);
	std::vector<float> s32(n32, 0.01f), b32(n32 * 4, 0.0f), k32(n32 * 10, 0.0f);

	// Face A (frontal, high score 0.92) at stride 16, grid (20, 11) -> anchor (320, 176).
	// Net box: [288, 128]..[352, 224] -> dl=2, dt=3, dr=2, db=3 (in stride-16 units).
	{
		const int fm_w = 640 / 16;
		const int idx = (11 * fm_w + 20) * 2 + 0;
		s16[idx] = 0.92f;
		b16[idx * 4 + 0] = 2.0f;
		b16[idx * 4 + 1] = 3.0f;
		b16[idx * 4 + 2] = 2.0f;
		b16[idx * 4 + 3] = 3.0f;
		// Level eyes: right eye (304, 160), left eye (336, 160), centered nose (320, 176),
		// mouth corners (308, 200) and (332, 200).
		k16[idx * 10 + 0] = -1.0f;
		k16[idx * 10 + 1] = -1.0f;
		k16[idx * 10 + 2] = 1.0f;
		k16[idx * 10 + 3] = -1.0f;
		k16[idx * 10 + 4] = 0.0f;
		k16[idx * 10 + 5] = 0.0f;
		k16[idx * 10 + 6] = -0.75f;
		k16[idx * 10 + 7] = 1.5f;
		k16[idx * 10 + 8] = 0.75f;
		k16[idx * 10 + 9] = 1.5f;
	}

	// Duplicate of Face A at stride 8 with lower score 0.75 -> must be suppressed by NMS!
	{
		const int fm_w = 640 / 8;
		const int idx = (22 * fm_w + 40) * 2 + 1; // anchor (320, 176)
		s8[idx] = 0.75f;
		b8[idx * 4 + 0] = 3.8f;
		b8[idx * 4 + 1] = 5.8f;
		b8[idx * 4 + 2] = 4.1f;
		b8[idx * 4 + 3] = 6.0f;
	}

	// Face B (rolled & side-profile, score 0.81) at stride 32, grid (5, 5) -> anchor (160, 160).
	// Net box: [128, 128]..[192, 192] -> dl=1, dt=1, dr=1, db=1.
	{
		const int fm_w = 640 / 32;
		const int idx = (5 * fm_w + 5) * 2 + 0;
		s32[idx] = 0.81f;
		b32[idx * 4 + 0] = 1.0f;
		b32[idx * 4 + 1] = 1.0f;
		b32[idx * 4 + 2] = 1.0f;
		b32[idx * 4 + 3] = 1.0f;
		// Tilted eyes + strongly asymmetric nose (side profile).
		k32[idx * 10 + 0] = -0.5f;
		k32[idx * 10 + 1] = -0.3f;
		k32[idx * 10 + 2] = 0.5f;
		k32[idx * 10 + 3] = 0.2f;
		k32[idx * 10 + 4] = 0.48f; // nose almost on top of left eye
		k32[idx * 10 + 5] = 0.25f;
		k32[idx * 10 + 6] = -0.2f;
		k32[idx * 10 + 7] = 0.6f;
		k32[idx * 10 + 8] = 0.3f;
		k32[idx * 10 + 9] = 0.7f;
	}

	// Sub-threshold detection (0.25 < 0.40) -> must be filtered out.
	s8[10] = 0.25f;
	b8[40] = 1.0f;
	b8[41] = 1.0f;
	b8[42] = 1.0f;
	b8[43] = 1.0f;

	// Deliberately shuffle the 9 output tensors to verify order-independent matching.
	std::vector<ScrfdTensorView> shuffled = {
		{k32.data(), {n32, 10}}, {s8.data(), {n8, 1}},  {b16.data(), {1, n16, 4}},
		{k8.data(), {n8, 10}},   {s32.data(), {n32}},   {b8.data(), {n8, 4}},
		{s16.data(), {n16, 1}},  {k16.data(), {n16, 10}}, {b32.data(), {n32, 4}},
	};

	std::vector<FaceDetection> faces;
	std::string error;
	CHECK(decode_scrfd_outputs(shuffled, lb, 0.40f, 0.40f, faces, error));
	CHECK(faces.size() == 2);
	if (faces.size() == 2) {
		// Highest score first: Face A
		const FaceDetection &a = faces[0];
		CHECK(approx_eq(a.score, 0.92f));
		CHECK(approx_eq(a.cx, 320.0f / 640.0f, 1e-3f));
		CHECK(approx_eq(a.cy, 176.0f / 360.0f, 1e-3f));
		CHECK(approx_eq(a.width, 64.0f / 640.0f, 1e-3f));
		CHECK(approx_eq(a.height, 96.0f / 360.0f, 1e-3f));
		CHECK(a.has_keypoints);
		CHECK(approx_eq(a.angle, 0.0f, 1e-3f));
		CHECK(a.profile_risk < 0.05f);

		// Second: Face B (rolled + side profile)
		const FaceDetection &b = faces[1];
		CHECK(approx_eq(b.score, 0.81f));
		CHECK(approx_eq(b.cx, 160.0f / 640.0f, 1e-3f));
		CHECK(approx_eq(b.cy, 160.0f / 360.0f, 1e-3f));
		CHECK(b.angle > 0.3f);
		CHECK(b.profile_risk > 0.7f);
	}
}

void test_missing_dll_clean_error()
{
	std::string error;
	auto det = OnnxScrfdDetector::create("C:\\nonexistent_dir_xyz\\onnxruntime.dll", "nonexistent.onnx", error);
	CHECK(det == nullptr);
	CHECK(!error.empty());
}

// ---- WIC PNG Loader (for real London street benchmark) ----

struct RgbaImage {
	int width = 0;
	int height = 0;
	std::vector<uint8_t> rgba;
};

bool load_png_rgba(const std::string &path, RgbaImage &out, std::string &error)
{
	out = {};
	IWICImagingFactory *factory = nullptr;
	HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory));
	if (FAILED(hr) || !factory) {
		error = "CoCreateInstance(CLSID_WICImagingFactory) failed";
		return false;
	}

	IWICBitmapDecoder *decoder = nullptr;
	IWICBitmapFrameDecode *frame = nullptr;
	IWICFormatConverter *converter = nullptr;
	const auto cleanup = [&]() {
		if (converter)
			converter->Release();
		if (frame)
			frame->Release();
		if (decoder)
			decoder->Release();
		if (factory)
			factory->Release();
	};

	const std::wstring wpath = to_wide(path);
	hr = factory->CreateDecoderFromFilename(wpath.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnLoad,
						&decoder);
	if (FAILED(hr) || !decoder) {
		cleanup();
		error = "WIC CreateDecoderFromFilename failed for " + path;
		return false;
	}

	hr = decoder->GetFrame(0, &frame);
	if (FAILED(hr) || !frame) {
		cleanup();
		error = "WIC GetFrame failed";
		return false;
	}

	UINT w = 0, h = 0;
	hr = frame->GetSize(&w, &h);
	if (FAILED(hr) || w == 0 || h == 0) {
		cleanup();
		error = "WIC GetSize failed";
		return false;
	}

	hr = factory->CreateFormatConverter(&converter);
	if (FAILED(hr) || !converter) {
		cleanup();
		error = "WIC CreateFormatConverter failed";
		return false;
	}

	hr = converter->Initialize(frame, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0,
				   WICBitmapPaletteTypeCustom);
	if (FAILED(hr)) {
		cleanup();
		error = "WIC FormatConverter Initialize failed";
		return false;
	}

	out.width = static_cast<int>(w);
	out.height = static_cast<int>(h);
	out.rgba.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
	hr = converter->CopyPixels(nullptr, w * 4u, static_cast<UINT>(out.rgba.size()), out.rgba.data());
	cleanup();
	if (FAILED(hr)) {
		out = {};
		error = "WIC CopyPixels failed";
		return false;
	}
	return true;
}

std::vector<uint8_t> make_synthetic_1080p(int width, int height)
{
	std::vector<uint8_t> rgba(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
	for (int y = 0; y < height; ++y) {
		for (int x = 0; x < width; ++x) {
			uint8_t *p = rgba.data() + (static_cast<size_t>(y) * width + x) * 4u;
			p[0] = static_cast<uint8_t>((x * 255) / std::max(1, width - 1));
			p[1] = static_cast<uint8_t>((y * 255) / std::max(1, height - 1));
			p[2] = 96;
			p[3] = 255;
		}
	}
	return rgba;
}

template<typename Fn>
bool benchmark(const char *label, int warmup, int runs, Fn &&fn, double &avg_ms, double &best_ms, double &max_ms)
{
	for (int i = 0; i < warmup; ++i) {
		if (!fn()) {
			std::fprintf(stderr, "%s warmup %d failed\n", label, i);
			return false;
		}
	}
	double total = 0.0;
	best_ms = 1e9;
	max_ms = 0.0;
	for (int i = 0; i < runs; ++i) {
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

size_t count_above(const std::vector<FaceDetection> &faces, float conf)
{
	size_t n = 0;
	for (const FaceDetection &f : faces) {
		if (f.score >= conf)
			++n;
	}
	return n;
}

bool wait_for_worker_batch(DetectionWorker &worker, DetectionBatch &out, int timeout_ms = 5000)
{
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	while (std::chrono::steady_clock::now() < deadline) {
		if (worker.take_result(out))
			return true;
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
	}
	return false;
}

bool wait_for_status_rev(DetectionWorker &worker, uint64_t min_rev, int timeout_ms = 5000)
{
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	while (std::chrono::steady_clock::now() < deadline) {
		if (worker.status_revision() >= min_rev && !worker.is_reloading())
			return true;
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
	}
	return false;
}

void test_worker_outdoor_irl_fail_closed()
{
	std::string logged_err;
	DetectionWorker worker("C:\\nonexistent_obs_deface_dir\\libmediapipe.dll",
			       [&](const std::string &err) { logged_err = err; });
	CHECK(worker.status_revision() == 0);
	CHECK(!worker.is_reloading());

	ScenarioWorkerConfig cfg{};
	cfg.mode = ScenarioMode::OutdoorIrl;
	cfg.ort_dll_path = "C:\\nonexistent_obs_deface_dir\\onnxruntime.dll";
	cfg.scrfd_model_path = "C:\\nonexistent_obs_deface_dir\\scrfd_10g.onnx";
	cfg.scrfd_long_side = 960;
	cfg.scrfd_use_directml = true;
	CHECK(worker.set_scenario_config(cfg));

	const std::vector<uint8_t> frame(64u * 64u * 4u, 128u);
	worker.submit(frame.data(), 64, 64, 64u * 4u, 1000000ULL, 0, 1);

	DetectionBatch batch{};
	CHECK(wait_for_worker_batch(worker, batch, 3000));
	CHECK(batch.scenario == ScenarioMode::OutdoorIrl);
	CHECK(!batch.model_ready);
	CHECK(batch.faces.empty());
	CHECK(worker.has_model_error());
	CHECK(!worker.last_error_message().empty());
	CHECK(worker.active_provider().empty());
	const uint64_t rev1 = worker.status_revision();
	CHECK(rev1 >= 1);
	CHECK(!worker.is_reloading());

	// Toggling scrfd_use_directml (true -> false -> true) must bump status_revision and clear is_reloading.
	cfg.scrfd_use_directml = false;
	CHECK(worker.set_scenario_config(cfg));
	CHECK(wait_for_status_rev(worker, rev1 + 1, 3000));
	const uint64_t rev2 = worker.status_revision();
	CHECK(rev2 > rev1);
	CHECK(!worker.is_reloading());

	cfg.scrfd_use_directml = true;
	CHECK(worker.set_scenario_config(cfg));
	CHECK(wait_for_status_rev(worker, rev2 + 1, 3000));
	CHECK(worker.status_revision() > rev2);
	CHECK(!worker.is_reloading());
}

void test_worker_outdoor_irl_live(const std::string &ort_dll, const std::string &models_dir)
{
	std::string last_err;
	DetectionWorker worker(ort_dll, [&](const std::string &err) { last_err = err; });
	worker.set_min_confidence(0.45f);
	CHECK(worker.status_revision() == 0);
	CHECK(!worker.is_reloading());

	const std::vector<uint8_t> synth = make_synthetic_1080p(960, 540);
	const uint32_t stride = 960u * 4u;

	// 1. Real SCRFD-2.5G @ 960 with DirectML GPU (or CPU fallback).
	ScenarioWorkerConfig cfg{};
	cfg.mode = ScenarioMode::OutdoorIrl;
	cfg.ort_dll_path = ort_dll;
	cfg.scrfd_model_path = join_path(models_dir, "scrfd_2.5g.onnx");
	cfg.scrfd_long_side = 960;
	cfg.scrfd_use_directml = true;
	CHECK(worker.set_scenario_config(cfg));

	worker.submit(synth.data(), 960, 540, stride, 1000000ULL, 0, 1);
	DetectionBatch batch{};
	CHECK(wait_for_worker_batch(worker, batch, 10000));
	CHECK(batch.scenario == ScenarioMode::OutdoorIrl);
	CHECK(batch.model_ready);
	CHECK(batch.inference_ms > 0.0f);
	CHECK(!worker.has_model_error());
	const uint64_t rev1 = worker.status_revision();
	CHECK(rev1 >= 1);
	CHECK(!worker.is_reloading());
	const std::string provider_25g = worker.active_provider();
	CHECK(provider_25g == "DirectML" || provider_25g == "CPU");

	// 2. Runtime resolution switch (960 -> 1280) without model reload.
	cfg.scrfd_long_side = 1280;
	CHECK(!worker.set_scenario_config(cfg));
	CHECK(!worker.is_reloading());
	worker.submit(synth.data(), 960, 540, stride, 2000000ULL, 0, 2);
	CHECK(wait_for_worker_batch(worker, batch, 10000));
	CHECK(batch.model_ready);
	CHECK(batch.frame_id == 2);
	CHECK(worker.status_revision() == rev1);

	// 3. Structural switch to SCRFD-10G @ 960.
	cfg.scrfd_model_path = join_path(models_dir, "scrfd_10g.onnx");
	cfg.scrfd_long_side = 960;
	CHECK(worker.set_scenario_config(cfg));
	worker.submit(synth.data(), 960, 540, stride, 3000000ULL, 0, 3);
	CHECK(wait_for_worker_batch(worker, batch, 10000));
	CHECK(batch.scenario == ScenarioMode::OutdoorIrl);
	CHECK(batch.model_ready);
	CHECK(batch.inference_ms > 0.0f);
	CHECK(!worker.has_model_error());
	const uint64_t rev2 = worker.status_revision();
	CHECK(rev2 > rev1);
	CHECK(!worker.is_reloading());

	// 4. Explicit CPU provider switch (true -> false) increments status_revision and clears is_reloading.
	cfg.scrfd_use_directml = false;
	CHECK(worker.set_scenario_config(cfg));
	CHECK(wait_for_status_rev(worker, rev2 + 1, 10000));
	const uint64_t rev3 = worker.status_revision();
	CHECK(rev3 > rev2);
	CHECK(!worker.is_reloading());
	CHECK(worker.active_provider() == "CPU");
	worker.submit(synth.data(), 960, 540, stride, 4000000ULL, 0, 4);
	CHECK(wait_for_worker_batch(worker, batch, 10000));
	CHECK(batch.model_ready);
	CHECK(worker.active_provider() == "CPU");

	// 4b. Toggle DirectML back on (false -> true) increments status_revision and clears is_reloading.
	cfg.scrfd_use_directml = true;
	CHECK(worker.set_scenario_config(cfg));
	CHECK(wait_for_status_rev(worker, rev3 + 1, 10000));
	const uint64_t rev4 = worker.status_revision();
	CHECK(rev4 > rev3);
	CHECK(!worker.is_reloading());
	CHECK(worker.active_provider() == provider_25g);
	worker.submit(synth.data(), 960, 540, stride, 4500000ULL, 0, 5);
	CHECK(wait_for_worker_batch(worker, batch, 10000));
	CHECK(batch.model_ready);

	// 5. Missing SCRFD model path -> must fail closed (model_ready == false, has_model_error == true).
	cfg.scrfd_model_path = join_path(models_dir, "nonexistent_scrfd_model.onnx");
	CHECK(worker.set_scenario_config(cfg));
	worker.submit(synth.data(), 960, 540, stride, 5000000ULL, 0, 6);
	CHECK(wait_for_worker_batch(worker, batch, 5000));
	CHECK(batch.scenario == ScenarioMode::OutdoorIrl);
	CHECK(!batch.model_ready);
	CHECK(batch.faces.empty());
	CHECK(worker.has_model_error());
	CHECK(worker.active_provider().empty());
	CHECK(worker.status_revision() > rev4);
	CHECK(!worker.is_reloading());

	std::printf("[worker] DetectionWorker OutdoorIrl (2.5G=%s, 10G, DML<->CPU toggle rev/reload, missing-model fail-closed) OK\n",
		    provider_25g.c_str());
}

int run_live_smoke(const std::string &ort_dll, const std::string &models_dir, const std::string &mp_dll,
		   const std::string &png_dir)
{
	const std::vector<uint8_t> synth_1080p = make_synthetic_1080p(1920, 1080);
	std::vector<FaceDetection> faces;
	std::string error;

	const std::array<const char *, 2> model_files = {"scrfd_2.5g.onnx", "scrfd_10g.onnx"};
	const std::array<int, 3> long_sides = {640, 960, 1280};

	std::printf("=== Live ONNX Runtime DirectML vs CPU Benchmark (1920x1080 RGBA) ===\n");
	for (size_t mi = 0; mi < model_files.size(); ++mi) {
		const std::string model_path = join_path(models_dir, model_files[mi]);
		// First model loads explicit ort_dll; second passes "" to verify loaded-module reuse.
		const std::string dll_arg = (mi == 0) ? ort_dll : "";

		// DirectML GPU run across 640 / 960 / 1280.
		ScrfdDetectorOptions gpu_opts{};
		gpu_opts.use_gpu = true;
		gpu_opts.input_long_side = 640;
		gpu_opts.score_threshold = 0.25f;
		gpu_opts.iou_threshold = 0.40f;

		const auto c0 = std::chrono::steady_clock::now();
		auto gpu_det = OnnxScrfdDetector::create(dll_arg, model_path, gpu_opts, error);
		if (!gpu_det) {
			std::fprintf(stderr, "Failed to create GPU detector for %s: %s\n", model_files[mi],
				     error.c_str());
			return 1;
		}
		const double create_ms =
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();

		std::printf("[model] %s provider=%s create=%.1f ms dynamic=%s fixed=%dx%d outputs=%zu%s%s\n",
			    model_files[mi], gpu_det->active_provider().c_str(), create_ms,
			    gpu_det->has_dynamic_input_shape() ? "true" : "false", gpu_det->fixed_input_width(),
			    gpu_det->fixed_input_height(), gpu_det->output_count(),
			    gpu_det->fallback_reason().empty() ? "" : " fallback=",
			    gpu_det->fallback_reason().c_str());

		CHECK(gpu_det->output_count() == 9);

		for (int ls : long_sides) {
			gpu_det->set_input_long_side(ls);
			const ScrfdLetterbox lb = compute_scrfd_letterbox(
				1920, 1080, ls, gpu_det->fixed_input_width(), gpu_det->fixed_input_height());
			double avg = 0.0, best = 0.0, worst = 0.0;
			if (!benchmark(
				    model_files[mi], 3, 20,
				    [&]() { return gpu_det->detect(synth_1080p.data(), 1920, 1080, faces, error); },
				    avg, best, worst)) {
				std::fprintf(stderr, "detect failed: %s\n", error.c_str());
				return 1;
			}
			std::printf("  [%s] %s long=%4d (net %4dx%-4d): avg %6.2f ms, best %6.2f ms, max %6.2f ms\n",
				    gpu_det->active_provider().c_str(), model_files[mi], ls, lb.net_width,
				    lb.net_height, avg, best, worst);
			if (!gpu_det->has_dynamic_input_shape())
				break;
		}

		// CPU EP reference run at 640.
		ScrfdDetectorOptions cpu_opts{};
		cpu_opts.use_gpu = false;
		cpu_opts.input_long_side = 640;
		cpu_opts.score_threshold = 0.25f;
		cpu_opts.iou_threshold = 0.40f;
		auto cpu_det = OnnxScrfdDetector::create("", model_path, cpu_opts, error);
		if (!cpu_det) {
			std::fprintf(stderr, "Failed to create CPU detector for %s: %s\n", model_files[mi],
				     error.c_str());
			return 1;
		}
		CHECK(cpu_det->active_provider() == "CPU");
		double c_avg = 0.0, c_best = 0.0, c_worst = 0.0;
		if (!benchmark(
			    "CPU-640", 2, 10,
			    [&]() { return cpu_det->detect(synth_1080p.data(), 1920, 1080, faces, error); }, c_avg,
			    c_best, c_worst)) {
			std::fprintf(stderr, "CPU detect failed: %s\n", error.c_str());
			return 1;
		}
		std::printf("  [CPU     ] %s long= 640 (net  640x384 ): avg %6.2f ms, best %6.2f ms, max %6.2f ms\n",
			    model_files[mi], c_avg, c_best, c_worst);
	}

	// ---- Real London Street Crowd Accuracy Comparison (optional when png_dir provided) ----
	if (!png_dir.empty()) {
		const HRESULT com_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
		const bool com_init = SUCCEEDED(com_hr);

		const std::array<const char *, 5> png_names = {
			"yt041_0_raw.png", "yt041_1_raw.png", "yt041_2_raw.png", "yt041_3_raw.png", "conf50_60s.png",
		};
		std::vector<std::pair<std::string, RgbaImage>> images;
		for (const char *name : png_names) {
			const std::string full = join_path(png_dir, name);
			if (!std::filesystem::exists(to_wide(full)))
				continue;
			RgbaImage img{};
			std::string img_err;
			if (!load_png_rgba(full, img, img_err)) {
				std::fprintf(stderr, "Warning: could not load %s: %s\n", full.c_str(), img_err.c_str());
				continue;
			}
			images.emplace_back(name, std::move(img));
		}

		if (com_init)
			CoUninitialize();

		if (images.empty()) {
			std::printf("[london] No benchmark PNGs found in %s\n", png_dir.c_str());
		} else {
			std::printf("\n=== Real London Street Accuracy Benchmark (%zu images) ===\n", images.size());
			std::unique_ptr<MediaPipeFaceDetector> blaze;
			if (!mp_dll.empty()) {
				const std::string blaze_path = join_path(models_dir, "blaze_face_full_range.tflite");
				blaze = MediaPipeFaceDetector::create(mp_dll, blaze_path, error);
				if (!blaze)
					std::fprintf(stderr, "Warning: BlazeFace create failed: %s\n", error.c_str());
			}

			ScrfdDetectorOptions opts{};
			opts.use_gpu = true;
			opts.score_threshold = 0.20f;
			opts.iou_threshold = 0.40f;
			auto s25 = OnnxScrfdDetector::create("", join_path(models_dir, "scrfd_2.5g.onnx"), opts, error);
			auto s10 = OnnxScrfdDetector::create("", join_path(models_dir, "scrfd_10g.onnx"), opts, error);
			if (!s25 || !s10) {
				std::fprintf(stderr, "SCRFD create failed for London bench: %s\n", error.c_str());
				return 1;
			}

			std::printf("%-18s %9s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s\n", "Image",
				    "Size", "BlazeFull", "2.5G@640", "2.5G@960", "2.5G@1280", "10G@640", "10G@960",
				    "10G@1280");
			std::printf("%-18s %9s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s\n", "", "",
				    "c.40 / c.50", "c.40 / c.50", "c.40 / c.50", "c.40 / c.50", "c.40 / c.50",
				    "c.40 / c.50", "c.40 / c.50");
			std::printf("--------------------------------------------------------------------------------"
				    "---------------------------------------\n");

			struct Totals {
				size_t c40 = 0;
				size_t c50 = 0;
				double total_ms = 0.0;
			};
			std::array<Totals, 7> totals{};

			for (const auto &[name, img] : images) {
				auto run_one = [&](int col, auto &&fn) -> std::string {
					std::vector<FaceDetection> dets;
					const auto t0 = std::chrono::steady_clock::now();
					if (!fn(dets))
						return "ERR";
					const double ms = std::chrono::duration<double, std::milli>(
								  std::chrono::steady_clock::now() - t0)
								  .count();
					const size_t n40 = count_above(dets, 0.40f);
					const size_t n50 = count_above(dets, 0.50f);
					totals[static_cast<size_t>(col)].c40 += n40;
					totals[static_cast<size_t>(col)].c50 += n50;
					totals[static_cast<size_t>(col)].total_ms += ms;
					char buf[32];
					std::snprintf(buf, sizeof(buf), "%3zu / %3zu", n40, n50);
					return buf;
				};

				const std::string c0 =
					blaze ? run_one(0,
							[&](std::vector<FaceDetection> &d) {
								return blaze->detect(img.rgba.data(), img.width,
										     img.height, d, error);
							})
					      : "  N/A";

				auto run_scrfd = [&](int col, OnnxScrfdDetector *det, int ls) {
					det->set_input_long_side(ls);
					return run_one(col, [&](std::vector<FaceDetection> &d) {
						return det->detect(img.rgba.data(), img.width, img.height, d, error);
					});
				};

				const std::string c1 = run_scrfd(1, s25.get(), 640);
				const std::string c2 = run_scrfd(2, s25.get(), 960);
				const std::string c3 = run_scrfd(3, s25.get(), 1280);
				const std::string c4 = run_scrfd(4, s10.get(), 640);
				const std::string c5 = run_scrfd(5, s10.get(), 960);
				const std::string c6 = run_scrfd(6, s10.get(), 1280);

				char dim[24];
				std::snprintf(dim, sizeof(dim), "%dx%d", img.width, img.height);
				std::printf("%-18s %9s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s\n",
					    name.c_str(), dim, c0.c_str(), c1.c_str(), c2.c_str(), c3.c_str(),
					    c4.c_str(), c5.c_str(), c6.c_str());
			}

			std::printf("--------------------------------------------------------------------------------"
				    "---------------------------------------\n");
			auto fmt_tot = [&](int col) -> std::string {
				char buf[32];
				std::snprintf(buf, sizeof(buf), "%3zu / %3zu", totals[static_cast<size_t>(col)].c40,
					      totals[static_cast<size_t>(col)].c50);
				return buf;
			};
			std::printf("%-18s %9s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s | %-11s\n", "TOTAL", "",
				    blaze ? fmt_tot(0).c_str() : "  N/A", fmt_tot(1).c_str(), fmt_tot(2).c_str(),
				    fmt_tot(3).c_str(), fmt_tot(4).c_str(), fmt_tot(5).c_str(), fmt_tot(6).c_str());

			// Print per-image top-5 sample detections for yt041_0_raw.png on SCRFD-10G@960 to verify
			// valid normalized boxes, roll angle, and profile_risk values.
			s10->set_input_long_side(960);
			std::vector<FaceDetection> sample;
			if (s10->detect(images[0].second.rgba.data(), images[0].second.width, images[0].second.height,
					sample, error)) {
				std::printf("\n[sample] %s SCRFD-10G@960 (conf>=0.40: %zu faces, top 5):\n",
					    images[0].first.c_str(), count_above(sample, 0.40f));
				const size_t show = std::min<size_t>(sample.size(), 5u);
				for (size_t i = 0; i < show; ++i) {
					const FaceDetection &f = sample[i];
					std::printf("  #%zu score=%.3f box=(%.3f,%.3f %.3fx%.3f) angle=%.2frad "
						    "profile_risk=%.2f kps=%s\n",
						    i, f.score, f.cx, f.cy, f.width, f.height, f.angle, f.profile_risk,
						    f.has_keypoints ? "yes" : "no");
				}
			}
		}
	}

	test_worker_outdoor_irl_live(ort_dll, models_dir);

	return g_failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char **argv)
{
	test_letterbox();
	test_preprocess_nchw();
	test_decode_scrfd_9_outputs_and_nms();
	test_missing_dll_clean_error();
	test_worker_outdoor_irl_fail_closed();

	if (g_failures != 0) {
		std::fprintf(stderr, "Unit tests failed (%d failures)\n", g_failures);
		return 1;
	}
	std::printf("[unit] compute_scrfd_letterbox, preprocess_rgba_to_scrfd_nchw, decode_scrfd_outputs + NMS OK\n");

	if (argc >= 2 && std::strcmp(argv[1], "--unit-only") == 0)
		return 0;

	const std::string ort_dll = argc >= 2 ? argv[1] : "external\\onnxruntime-dml\\onnxruntime.dll";
	const std::string models_dir = argc >= 3 ? argv[2] : "data\\models";
	const std::string mp_dll = argc >= 4 ? argv[3] : "";
	const std::string png_dir = argc >= 5 ? argv[4] : "";
	return run_live_smoke(ort_dll, models_dir, mp_dll, png_dir);
}
