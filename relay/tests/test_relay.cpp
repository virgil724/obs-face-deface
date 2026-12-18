/*
 * Unit tests for deface-relay:
 *   1. FrameMasker (Blur, Pixelate, Solid, SolidCore, ProfileRisk, StaticZones, CoverAll)
 *   2. RelayPipeline (missing-model fail-closed, LookaheadRing warmup & release,
 *                     extended 300ms delay, panic toggle, live config, motion tripwire)
 *   3. HttpControlServer (live loopback TCP: GET /, GET /api/status, POST /api/panic,
 *                         POST /api/config, 404, strict Bearer & ?token= 401/200 auth)
 *   4. FfmpegRunner command-line builder & ffprobe output parser
 */

#include "ffmpeg-runner.hpp"
#include "frame-masker.hpp"
#include "http-control.hpp"
#include "relay-pipeline.hpp"
#include "relay-state.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
using TestSocket = SOCKET;
constexpr TestSocket kTestInvalidSocket = INVALID_SOCKET;
inline void test_close_socket(TestSocket s)
{
	if (s != INVALID_SOCKET)
		closesocket(s);
}
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using TestSocket = int;
constexpr TestSocket kTestInvalidSocket = -1;
inline void test_close_socket(TestSocket s)
{
	if (s >= 0)
		::close(s);
}
#endif

namespace {

int g_failures = 0;

void check_impl(bool cond, const char *expr, int line)
{
	if (!cond) {
		std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
		++g_failures;
	}
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

std::vector<uint8_t> make_checkerboard(uint32_t w, uint32_t h, uint32_t cell = 2)
{
	std::vector<uint8_t> buf(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
	for (uint32_t y = 0; y < h; ++y) {
		for (uint32_t x = 0; x < w; ++x) {
			const bool white = (((x / cell) + (y / cell)) & 1u) != 0u;
			const uint8_t v = white ? 240 : 20;
			const size_t off = (static_cast<size_t>(y) * w + x) * 4u;
			buf[off + 0] = v;
			buf[off + 1] = white ? 220 : 40;
			buf[off + 2] = white ? 200 : 60;
			buf[off + 3] = 255;
		}
	}
	return buf;
}

std::vector<uint8_t> make_solid_frame(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b)
{
	std::vector<uint8_t> buf(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
	for (size_t i = 0; i < buf.size(); i += 4) {
		buf[i + 0] = r;
		buf[i + 1] = g;
		buf[i + 2] = b;
		buf[i + 3] = 255;
	}
	return buf;
}

double region_red_stddev(const std::vector<uint8_t> &rgba, uint32_t w, uint32_t x0, uint32_t y0, uint32_t x1,
			 uint32_t y1)
{
	double sum = 0.0;
	double sum_sq = 0.0;
	size_t count = 0;
	for (uint32_t y = y0; y < y1; ++y) {
		for (uint32_t x = x0; x < x1; ++x) {
			const double v = rgba[(static_cast<size_t>(y) * w + x) * 4u];
			sum += v;
			sum_sq += v * v;
			++count;
		}
	}
	if (count == 0)
		return 0.0;
	const double mean = sum / static_cast<double>(count);
	const double var = std::max(0.0, sum_sq / static_cast<double>(count) - mean * mean);
	return std::sqrt(var);
}

bool pixel_equals(const std::vector<uint8_t> &rgba, uint32_t w, uint32_t x, uint32_t y, uint8_t r, uint8_t g,
		  uint8_t b)
{
	const size_t off = (static_cast<size_t>(y) * w + x) * 4u;
	return rgba[off + 0] == r && rgba[off + 1] == g && rgba[off + 2] == b;
}

bool has_arg_pair(const std::vector<std::string> &args, const std::string &flag, const std::string &val)
{
	for (size_t i = 0; i + 1 < args.size(); ++i) {
		if (args[i] == flag && args[i + 1] == val)
			return true;
	}
	return false;
}

bool has_arg(const std::vector<std::string> &args, const std::string &token)
{
	return std::find(args.begin(), args.end(), token) != args.end();
}

struct HttpResponse {
	int status = 0;
	std::string raw;
	std::string body;
};

HttpResponse send_http_request(uint16_t port, const std::string &request)
{
	HttpResponse resp{};
	TestSocket s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
	if (s == kTestInvalidSocket)
		return resp;

	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(port);
	::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

	if (::connect(s, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		test_close_socket(s);
		return resp;
	}

	size_t sent = 0;
	while (sent < request.size()) {
		const auto rc = ::send(s, request.data() + sent, static_cast<int>(request.size() - sent), 0);
		if (rc <= 0)
			break;
		sent += static_cast<size_t>(rc);
	}

	char buf[4096];
	for (;;) {
		const auto got = ::recv(s, buf, sizeof(buf), 0);
		if (got <= 0)
			break;
		resp.raw.append(buf, static_cast<size_t>(got));
	}
	test_close_socket(s);

	const size_t sp1 = resp.raw.find(' ');
	if (sp1 != std::string::npos)
		resp.status = std::atoi(resp.raw.c_str() + sp1 + 1);
	const size_t hdr_end = resp.raw.find("\r\n\r\n");
	if (hdr_end != std::string::npos)
		resp.body = resp.raw.substr(hdr_end + 4);
	return resp;
}

// =========================================================================
// 1. FrameMasker Tests
// =========================================================================
void test_frame_masker()
{
	std::printf("[test] FrameMasker...\n");

	// Style string parsing round-trip.
	relay::MaskStyle parsed = relay::MaskStyle::Blur;
	CHECK(relay::parse_mask_style("BLUR", parsed) && parsed == relay::MaskStyle::Blur);
	CHECK(relay::parse_mask_style("pixelate", parsed) && parsed == relay::MaskStyle::Pixelate);
	CHECK(relay::parse_mask_style("pixellate", parsed) && parsed == relay::MaskStyle::Pixelate);
	CHECK(relay::parse_mask_style("solid", parsed) && parsed == relay::MaskStyle::Solid);
	CHECK(relay::parse_mask_style("solid-core", parsed) && parsed == relay::MaskStyle::SolidCore);
	CHECK(relay::parse_mask_style("solid_core", parsed) && parsed == relay::MaskStyle::SolidCore);
	CHECK(!relay::parse_mask_style("unknown_style", parsed));
	CHECK(std::strcmp(relay::mask_style_name(relay::MaskStyle::SolidCore), "solid_core") == 0);

	constexpr uint32_t W = 320;
	constexpr uint32_t H = 240;

	TrackedFace center_face{};
	center_face.cx = 0.5f;
	center_face.cy = 0.5f;
	center_face.width = 0.25f;
	center_face.height = 0.30f;
	center_face.profile_risk = 0.0f;

	relay::FrameMasker masker;

	// 1a. Blur: destroys high-frequency checkerboard inside face, preserves far corner.
	{
		auto frame = make_checkerboard(W, H, 2);
		const auto orig = frame;
		const double orig_std = region_red_stddev(frame, W, 140, 100, 180, 140);
		CHECK(orig_std > 90.0);

		relay::MaskConfig cfg{};
		cfg.style = relay::MaskStyle::Blur;
		cfg.strength = 1.0f;
		cfg.adaptive_floor = true;

		masker.apply(frame.data(), W, H, 0, {center_face}, cfg);
		const double blurred_std = region_red_stddev(frame, W, 140, 100, 180, 140);
		CHECK(blurred_std < 15.0);
		// Far top-left corner untouched.
		CHECK(std::memcmp(frame.data(), orig.data(), 40 * 4) == 0);
	}

	// 1b. Profile risk widening increases masked radius (matching mask-geometry.hpp).
	{
		auto frame_front = make_solid_frame(W, H, 200, 100, 50);
		auto frame_profile = frame_front;
		relay::MaskConfig cfg{};
		cfg.style = relay::MaskStyle::Solid;
		cfg.solid_color = {10, 20, 30, 255};

		TrackedFace f_front = center_face;
		f_front.profile_risk = 0.0f;
		TrackedFace f_prof = center_face;
		f_prof.profile_risk = 1.0f;

		masker.apply(frame_front.data(), W, H, 0, {f_front}, cfg);
		masker.apply(frame_profile.data(), W, H, 0, {f_prof}, cfg);

		size_t front_masked = 0;
		size_t prof_masked = 0;
		for (uint32_t y = 0; y < H; ++y) {
			for (uint32_t x = 0; x < W; ++x) {
				if (pixel_equals(frame_front, W, x, y, 10, 20, 30))
					++front_masked;
				if (pixel_equals(frame_profile, W, x, y, 10, 20, 30))
					++prof_masked;
			}
		}
		CHECK(front_masked > 1000);
		CHECK(prof_masked > static_cast<size_t>(static_cast<double>(front_masked) * 1.5));
	}

	// 1c. Pixelate: creates uniform mosaic blocks inside face circle.
	{
		auto frame = make_checkerboard(W, H, 2);
		const auto orig = frame;
		relay::MaskConfig cfg{};
		cfg.style = relay::MaskStyle::Pixelate;
		cfg.strength = 1.0f;
		cfg.adaptive_floor = true;

		masker.apply(frame.data(), W, H, 0, {center_face}, cfg);
		// Inside center face, checkerboard variance collapses into smooth block average (~130).
		const double center_std = region_red_stddev(frame, W, 150, 110, 170, 130);
		CHECK(center_std < 12.0);
		CHECK(std::memcmp(frame.data(), orig.data(), 32 * 4) == 0);
	}

	// 1d. Solid & SolidCore: opaque center + feathered edge.
	{
		auto frame = make_solid_frame(W, H, 200, 200, 200);
		relay::MaskConfig cfg{};
		cfg.style = relay::MaskStyle::SolidCore;
		cfg.solid_color = {0, 0, 0, 255};
		cfg.core_threshold = 0.45f;

		masker.apply(frame.data(), W, H, 0, {center_face}, cfg);
		// Center is 100% opaque solid color.
		CHECK(pixel_equals(frame, W, 160, 120, 0, 0, 0));
		// Corner is untouched.
		CHECK(pixel_equals(frame, W, 5, 5, 200, 200, 200));

		// Verify feathered transition exists between center and outer radius.
		const FaceCircle c = face_circle(center_face, W, H, kFeatherSoft, cfg.mask_scale);
		bool found_feathered = false;
		for (int x = static_cast<int>(c.cx + c.inner_radius); x <= static_cast<int>(c.cx + c.outer_radius); ++x) {
			if (x >= 0 && x < static_cast<int>(W)) {
				const uint8_t r = frame[(static_cast<size_t>(120) * W + static_cast<size_t>(x)) * 4u];
				if (r > 10 && r < 190) {
					found_feathered = true;
					break;
				}
			}
		}
		CHECK(found_feathered);
	}

	// 1e. StaticZonesConfig masking (even with zero faces!).
	{
		auto frame = make_solid_frame(W, H, 180, 180, 180);
		StaticZonesConfig zones;
		zones.set_zone(0, StaticZone{true, 0.0f, 0.0f, 0.25f, 0.25f}); // Top-left 80x60

		relay::MaskConfig cfg{};
		cfg.style = relay::MaskStyle::Solid;
		cfg.solid_color = {12, 34, 56, 255};

		masker.apply(frame.data(), W, H, 0, {}, cfg, &zones);
		CHECK(pixel_equals(frame, W, 10, 10, 12, 34, 56));
		CHECK(pixel_equals(frame, W, 79, 59, 12, 34, 56));
		CHECK(pixel_equals(frame, W, 200, 150, 180, 180, 180));
	}

	// 1f. Full-frame cover_all: Solid AND FastBlur.
	{
		auto frame_solid = make_checkerboard(W, H, 2);
		relay::MaskConfig cfg{};
		cfg.cover_all_style = relay::CoverAllStyle::Solid;
		cfg.panic_color = {0, 0, 0, 255};
		masker.apply_cover_all(frame_solid.data(), W, H, 0, cfg);
		CHECK(pixel_equals(frame_solid, W, 0, 0, 0, 0, 0));
		CHECK(pixel_equals(frame_solid, W, W / 2, H / 2, 0, 0, 0));
		CHECK(pixel_equals(frame_solid, W, W - 1, H - 1, 0, 0, 0));

		auto frame_blur = make_checkerboard(W, H, 2);
		cfg.cover_all_style = relay::CoverAllStyle::FastBlur;
		masker.apply_cover_all(frame_blur.data(), W, H, 0, cfg);
		const double std_after = region_red_stddev(frame_blur, W, 16, 16, W - 16, H - 16);
		CHECK(std_after < 15.0);
	}

	// 1g. Bit-exact equivalence between optimized 3-pass box blur and naive reference
	// across standard, boundary (w == diam +/- 1), narrow/short, and edge-clamped ROIs.
	{
		auto ref_box_radius_for_sigma = [](float sigma) -> int {
			if (sigma <= 0.5f)
				return 1;
			const float ideal_w = std::sqrt(4.0f * sigma * sigma + 1.0f);
			int r = static_cast<int>(std::floor((ideal_w - 1.0f) * 0.5f + 0.5f));
			return std::max(r, 1);
		};

		auto ref_box_blur_3pass_rgba = [](std::vector<uint8_t> &buf, int w, int h, int radius) {
			const int diam = radius * 2 + 1;
			const size_t stride = static_cast<size_t>(w) * 4u;
			std::vector<uint8_t> tmp(buf.size());

			for (int pass = 0; pass < 3; ++pass) {
				// Reference horizontal pass
				for (int y = 0; y < h; ++y) {
					const uint8_t *row_in = buf.data() + static_cast<size_t>(y) * stride;
					uint8_t *row_out = tmp.data() + static_cast<size_t>(y) * stride;
					int acc[4] = {0, 0, 0, 0};
					for (int k = -radius; k <= radius; ++k) {
						const int sx = std::clamp(k, 0, w - 1);
						const uint8_t *p = row_in + static_cast<size_t>(sx) * 4u;
						for (int c = 0; c < 4; ++c)
							acc[c] += p[c];
					}
					for (int x = 0; x < w; ++x) {
						uint8_t *out = row_out + static_cast<size_t>(x) * 4u;
						for (int c = 0; c < 4; ++c)
							out[c] = static_cast<uint8_t>((acc[c] + diam / 2) / diam);
						const int lx = std::clamp(x - radius, 0, w - 1);
						const int rx = std::clamp(x + radius + 1, 0, w - 1);
						const uint8_t *pl = row_in + static_cast<size_t>(lx) * 4u;
						const uint8_t *pr = row_in + static_cast<size_t>(rx) * 4u;
						for (int c = 0; c < 4; ++c)
							acc[c] += static_cast<int>(pr[c]) - static_cast<int>(pl[c]);
					}
				}
				// Reference vertical pass
				for (int x = 0; x < w; ++x) {
					const size_t col_off = static_cast<size_t>(x) * 4u;
					int acc[4] = {0, 0, 0, 0};
					for (int k = -radius; k <= radius; ++k) {
						const int sy = std::clamp(k, 0, h - 1);
						const uint8_t *p = tmp.data() + static_cast<size_t>(sy) * stride + col_off;
						for (int c = 0; c < 4; ++c)
							acc[c] += p[c];
					}
					for (int y = 0; y < h; ++y) {
						uint8_t *out = buf.data() + static_cast<size_t>(y) * stride + col_off;
						for (int c = 0; c < 4; ++c)
							out[c] = static_cast<uint8_t>((acc[c] + diam / 2) / diam);
						const int ty = std::clamp(y - radius, 0, h - 1);
						const int by = std::clamp(y + radius + 1, 0, h - 1);
						const uint8_t *pt = tmp.data() + static_cast<size_t>(ty) * stride + col_off;
						const uint8_t *pb = tmp.data() + static_cast<size_t>(by) * stride + col_off;
						for (int c = 0; c < 4; ++c)
							acc[c] += static_cast<int>(pb[c]) - static_cast<int>(pt[c]);
					}
				}
			}
		};

		auto make_noise_frame = [](uint32_t w, uint32_t h, uint32_t seed) {
			std::vector<uint8_t> buf(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
			uint32_t s = seed;
			for (size_t i = 0; i < buf.size(); i += 4) {
				s = s * 1664525u + 1013904223u;
				buf[i + 0] = static_cast<uint8_t>((s >> 24) & 0xFFu);
				s = s * 1664525u + 1013904223u;
				buf[i + 1] = static_cast<uint8_t>((s >> 24) & 0xFFu);
				s = s * 1664525u + 1013904223u;
				buf[i + 2] = static_cast<uint8_t>((s >> 24) & 0xFFu);
				buf[i + 3] = 255;
			}
			return buf;
		};

		struct BlurCase {
			uint32_t w;
			uint32_t h;
			float strength;
		};
		// All cases keep sigma < 14.0f (scale == 1) so box_blur_3pass_rgba runs directly at 1:1.
		const BlurCase cases[] = {
			// Standard dimensions (w > diam, h > diam)
			{128, 96, 1.0f},  // sigma = 2.56, radius = 2, diam = 5
			{160, 120, 2.0f}, // sigma = 6.40, radius = 6, diam = 13
			{200, 150, 3.0f}, // sigma = 12.0, radius = 12, diam = 25
			// Boundary around diam = 5 (sigma = 2.0, radius = 2)
			{4, 4, 0.5f},
			{5, 5, 0.5f},
			{6, 6, 0.5f},
			// Boundary around diam = 13 (w = 300 -> sigma = 6.0 with strength = 1.0 -> radius = 6)
			{12, 12, 0.5f},
			{13, 13, 0.5f},
			{14, 14, 0.5f},
			// Narrow and short ROIs (w <= diam or h <= diam)
			{1, 1, 1.0f},
			{1, 25, 1.0f},
			{25, 1, 1.0f},
			{2, 3, 1.0f},
			{3, 2, 1.0f},
			{3, 40, 1.0f},
			{40, 3, 1.0f},
		};

		StaticZonesConfig full_zone;
		full_zone.set_zone(0, StaticZone{true, 0.0f, 0.0f, 1.0f, 1.0f});

		uint32_t seed = 0xC0FFEEu;
		for (const BlurCase &tc : cases) {
			auto actual = make_noise_frame(tc.w, tc.h, seed++);
			auto expected = actual;

			relay::MaskConfig cfg{};
			cfg.style = relay::MaskStyle::Blur;
			cfg.strength = tc.strength;
			cfg.adaptive_floor = false;

			masker.apply(actual.data(), tc.w, tc.h, 0, {}, cfg, &full_zone);

			const float sigma = std::max(2.0f, blur_sigma_pixels(tc.w, tc.strength));
			const int radius = ref_box_radius_for_sigma(sigma);
			ref_box_blur_3pass_rgba(expected, static_cast<int>(tc.w), static_cast<int>(tc.h), radius);

			CHECK(actual == expected);
		}

		// Edge-clamped partial static zones touching each border of a larger frame.
		const uint32_t fw = 96;
		const uint32_t fh = 72;
		const StaticZone edge_zones[] = {
			{true, 0.0f, 0.0f, 0.15f, 0.15f},   // top-left corner
			{true, 0.85f, 0.85f, 0.15f, 0.15f}, // bottom-right corner
			{true, 0.0f, 0.40f, 1.0f, 0.05f},   // thin full-width horizontal strip
			{true, 0.45f, 0.0f, 0.05f, 1.0f},   // thin full-height vertical strip
		};
		for (const StaticZone &ez : edge_zones) {
			auto actual = make_noise_frame(fw, fh, seed++);
			auto expected = actual;

			StaticZonesConfig zones;
			zones.set_zone(0, ez);

			relay::MaskConfig cfg{};
			cfg.style = relay::MaskStyle::Blur;
			cfg.strength = 2.0f; // sigma = 3.84 < 14.0 -> scale == 1
			cfg.adaptive_floor = false;

			masker.apply(actual.data(), fw, fh, 0, {}, cfg, &zones);

			const float sigma = std::max(2.0f, blur_sigma_pixels(fw, cfg.strength));
			const int radius = ref_box_radius_for_sigma(sigma);
			const int pad = std::clamp(static_cast<int>(std::ceil(sigma * 2.0f)), 4, 96);
			const auto rects = zones.active_pixel_rects(fw, fh);
			for (const PixelRect &rect : rects) {
				const int rx0 = static_cast<int>(std::min(rect.x, fw));
				const int ry0 = static_cast<int>(std::min(rect.y, fh));
				const int rx1 = static_cast<int>(std::min(rect.x + rect.w, fw));
				const int ry1 = static_cast<int>(std::min(rect.y + rect.h, fh));
				const int x0 = std::max(0, rx0 - pad);
				const int y0 = std::max(0, ry0 - pad);
				const int x1 = std::min(static_cast<int>(fw), rx1 + pad);
				const int y1 = std::min(static_cast<int>(fh), ry1 + pad);
				const int rw = x1 - x0;
				const int rh = y1 - y0;
				std::vector<uint8_t> roi(static_cast<size_t>(rw) * static_cast<size_t>(rh) * 4u);
				for (int y = 0; y < rh; ++y) {
					std::memcpy(roi.data() + static_cast<size_t>(y) * static_cast<size_t>(rw) * 4u,
						    expected.data() + (static_cast<size_t>(y0 + y) * fw + static_cast<size_t>(x0)) * 4u,
						    static_cast<size_t>(rw) * 4u);
				}
				ref_box_blur_3pass_rgba(roi, rw, rh, radius);
				for (int y = ry0; y < ry1; ++y) {
					for (int x = rx0; x < rx1; ++x) {
						const uint8_t *bp = roi.data() + (static_cast<size_t>(y - y0) * static_cast<size_t>(rw) +
										  static_cast<size_t>(x - x0)) * 4u;
						uint8_t *dst = expected.data() + (static_cast<size_t>(y) * fw + static_cast<size_t>(x)) * 4u;
						dst[0] = bp[0];
						dst[1] = bp[1];
						dst[2] = bp[2];
					}
				}
			}
			CHECK(actual == expected);
		}
	}
}

// =========================================================================
// 2. RelayPipeline Tests
// =========================================================================
void test_relay_pipeline()
{
	std::printf("[test] RelayPipeline...\n");

	constexpr uint32_t W = 160;
	constexpr uint32_t H = 120;
	constexpr uint64_t kStepNs = 33333333ULL; // ~30 fps

	// 2a. Missing model strictly fails closed (MODEL_ERR, zero pixel leak).
	{
		relay::PipelineConfig cfg{};
		cfg.model_path = "nonexistent_missing_model_xyz.onnx";
		cfg.nominal_fps = 30.0f;
		cfg.target_delay_ms = 150;
		cfg.initial_live.panic_color = {0, 0, 0, 255};

		relay::RelayPipeline pipe(cfg);
		const bool started_ok = pipe.start();
		CHECK(!started_ok);

		auto in = make_solid_frame(W, H, 220, 150, 80);
		std::vector<uint8_t> out(in.size(), 255);
		for (int i = 0; i < 8; ++i) {
			CHECK(pipe.process_frame(in.data(), out.data(), W, H, static_cast<uint64_t>(i) * kStepNs));
			CHECK(pixel_equals(out, W, W / 2, H / 2, 0, 0, 0));
		}

		const auto snap = pipe.snapshot_telemetry();
		CHECK(snap.model_err);
		CHECK(snap.fail_closed);
		CHECK(snap.status_label == "MODEL_ERR");
		pipe.stop();
	}

	// 2b. Synthetic async detector + LookaheadRing warmup, SAFE release, Panic, LiveConfig, MotionTripwire.
	{
		std::atomic<bool> emit_face{true};
		auto mock_detector = [&](const uint8_t *, int, int, std::vector<FaceDetection> &faces,
					 std::string &) -> bool {
			if (emit_face.load(std::memory_order_relaxed)) {
				FaceDetection d{};
				d.cx = 0.5f;
				d.cy = 0.5f;
				d.width = 0.25f;
				d.height = 0.30f;
				d.score = 0.90f;
				faces.push_back(d);
			}
			return true;
		};

		relay::PipelineConfig cfg{};
		cfg.nominal_fps = 30.0f;
		cfg.target_delay_ms = 150; // 5 delay frames @ 30 fps
		cfg.lookahead_union = true;
		cfg.allow_subframerate_bracketing = true;
		cfg.initial_live.mask_type = relay::MaskStyle::Solid;
		cfg.initial_live.solid_color = {11, 22, 33, 255};
		cfg.initial_live.panic_color = {0, 0, 0, 255};
		cfg.initial_live.motion_tripwire = false;

		relay::RelayPipeline pipe(cfg, mock_detector, "MockGPU");
		CHECK(pipe.start());

		auto in = make_solid_frame(W, H, 200, 200, 200);
		std::vector<uint8_t> out(in.size(), 0);

		// Frames 0..4 are LookaheadRing warmup -> MUST be fail-closed (all black).
		for (int i = 0; i < 5; ++i) {
			CHECK(pipe.process_frame(in.data(), out.data(), W, H, static_cast<uint64_t>(i) * kStepNs));
			CHECK(pipe.wait_for_idle(1000));
			CHECK(pixel_equals(out, W, 5, 5, 0, 0, 0));
			CHECK(pipe.snapshot_telemetry().fail_closed);
		}

		// Frame 5 releases delayed frame 0 with exact + union detections -> SAFE!
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 5ULL * kStepNs));
		CHECK(pipe.wait_for_idle(1000));

		const auto safe_snap = pipe.snapshot_telemetry();
		CHECK(safe_snap.status_label == "SAFE");
		CHECK(!safe_snap.fail_closed);
		CHECK(safe_snap.active_provider == "MockGPU");
		CHECK(safe_snap.face_count >= 1);
		CHECK(safe_snap.effective_delay_frames == 5);
		// Face center masked with solid_color {11, 22, 33}, corner unmasked {200, 200, 200}.
		CHECK(pixel_equals(out, W, W / 2, H / 2, 11, 22, 33));
		CHECK(pixel_equals(out, W, 5, 5, 200, 200, 200));

		// Panic toggle immediately covers full frame and updates status to PANIC.
		pipe.set_panic(true);
		CHECK(pipe.is_panic());
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 6ULL * kStepNs));
		CHECK(pipe.wait_for_idle(1000));
		CHECK(pixel_equals(out, W, 5, 5, 0, 0, 0));
		CHECK(pixel_equals(out, W, W / 2, H / 2, 0, 0, 0));
		CHECK(pipe.snapshot_telemetry().status_label == "PANIC");

		// Clearing panic restores SAFE.
		pipe.set_panic(false);
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 7ULL * kStepNs));
		CHECK(pipe.wait_for_idle(1000));
		CHECK(pipe.snapshot_telemetry().status_label == "SAFE");
		CHECK(pixel_equals(out, W, 5, 5, 200, 200, 200));

		// MotionTripwire: enable and trigger sudden full-frame luminance flash.
		auto live = pipe.live_config();
		live.motion_tripwire = true;
		live.motion_threshold = 0.14f;
		live.motion_recovery_frames = 2;
		pipe.update_live_config(live);

		auto flash = make_solid_frame(W, H, 10, 10, 10);
		CHECK(pipe.process_frame(flash.data(), out.data(), W, H, 8ULL * kStepNs));
		CHECK(pipe.wait_for_idle(1000));
		CHECK(pipe.snapshot_telemetry().motion_trip);
		CHECK(pipe.snapshot_telemetry().status_label == "MOTION_TRIP");
		CHECK(pixel_equals(out, W, 5, 5, 0, 0, 0));

		// Feed 2 quiet frames to recover from motion tripwire.
		CHECK(pipe.process_frame(flash.data(), out.data(), W, H, 9ULL * kStepNs));
		CHECK(pipe.wait_for_idle(1000));
		CHECK(pipe.process_frame(flash.data(), out.data(), W, H, 10ULL * kStepNs));
		CHECK(pipe.wait_for_idle(1000));
		CHECK(!pipe.snapshot_telemetry().motion_trip);
		CHECK(pipe.snapshot_telemetry().status_label == "SAFE");

		pipe.stop();
	}

	// 2c. Extended Lookahead delay (> 150 ms: 300 ms @ 30 fps = 9 delay frames).
	{
		auto mock_detector = [](const uint8_t *, int, int, std::vector<FaceDetection> &, std::string &) -> bool {
			return true;
		};
		relay::PipelineConfig cfg{};
		cfg.nominal_fps = 30.0f;
		cfg.target_delay_ms = 300;
		relay::RelayPipeline pipe(cfg, mock_detector, "Mock");
		CHECK(pipe.start());

		auto in = make_solid_frame(W, H, 100, 100, 100);
		std::vector<uint8_t> out(in.size(), 0);
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 0));
		CHECK(pipe.effective_delay_frames() == 9);
		CHECK(std::fabs(pipe.effective_delay_ms() - 300.0f) < 1.0f);
		pipe.stop();
	}

	// 2d. Moving crowd lookahead union deduplication & zero-leak regression test:
	//     15 moving faces with 150 ms delay @ 60 fps (9 delay frames) must merge into 15
	//     envelopes (not ~150 duplicates) while still masking every face trajectory pixel.
	{
		constexpr uint32_t CW = 640;
		constexpr uint32_t CH = 360;
		constexpr uint64_t kStep60Ns = 16666667ULL;
		constexpr int kCrowdFaces = 15;

		auto make_crowd = [](int frame_idx) {
			std::vector<FaceDetection> faces;
			faces.reserve(kCrowdFaces);
			for (int i = 0; i < kCrowdFaces; ++i) {
				const int col = i % 5;
				const int row = i / 5;
				FaceDetection d{};
				// Move ~0.0045 normalized per frame (~2.9 px/frame on 640w, > old 0.00025 dist_sq over window).
				const float phase = static_cast<float>(frame_idx);
				d.cx = 0.10f + static_cast<float>(col) * 0.19f + 0.015f * std::sin(phase * 0.15f);
				d.cy = 0.20f + static_cast<float>(row) * 0.30f + 0.010f * std::cos(phase * 0.12f);
				d.width = 0.0625f;
				d.height = 0.1389f;
				d.score = 0.92f;
				d.profile_risk = 0.10f;
				faces.push_back(d);
			}
			return faces;
		};

		std::atomic<int> det_frame{0};
		auto mock_crowd_detector = [&](const uint8_t *, int, int, std::vector<FaceDetection> &faces,
					       std::string &) -> bool {
			const int idx = det_frame.fetch_add(1, std::memory_order_relaxed);
			faces = make_crowd(idx);
			return true;
		};

		relay::PipelineConfig cfg{};
		cfg.nominal_fps = 60.0f;
		cfg.target_delay_ms = 150; // 9 delay frames @ 60 fps
		cfg.lookahead_union = true;
		cfg.allow_subframerate_bracketing = false;
		cfg.initial_live.mask_type = relay::MaskStyle::Solid;
		cfg.initial_live.solid_color = {11, 22, 33, 255};
		cfg.initial_live.panic_color = {0, 0, 0, 255};
		cfg.initial_live.crowd_mode = true;

		relay::RelayPipeline pipe(cfg, mock_crowd_detector, "MockCrowd");
		CHECK(pipe.start());

		auto in = make_solid_frame(CW, CH, 200, 200, 200);
		std::vector<uint8_t> out(in.size(), 0);

		// Warmup 9 frames, then release frames 0..5 (total 15 frames).
		for (int f = 0; f < 15; ++f) {
			CHECK(pipe.process_frame(in.data(), out.data(), CW, CH,
						 static_cast<uint64_t>(f + 1) * kStep60Ns));
			CHECK(pipe.wait_for_idle(1000));
		}

		const auto snap = pipe.snapshot_telemetry();
		CHECK(snap.status_label == "SAFE");
		CHECK(!snap.fail_closed);
		// Regression guard: must deduplicate to ~15 faces, never ~150!
		CHECK(snap.face_count == static_cast<uint32_t>(kCrowdFaces));

		// Frame released on f == 14 is frame_idx == 5, with lookahead union over [5..14].
		// Verify centers of all 15 faces at frame 5 AND future frame 14 are masked!
		const auto released_faces = make_crowd(5);
		const auto future_faces = make_crowd(14);
		for (int i = 0; i < kCrowdFaces; ++i) {
			const uint32_t rx = static_cast<uint32_t>(std::clamp(released_faces[i].cx * CW, 0.0f, float(CW - 1)));
			const uint32_t ry = static_cast<uint32_t>(std::clamp(released_faces[i].cy * CH, 0.0f, float(CH - 1)));
			CHECK(pixel_equals(out, CW, rx, ry, 11, 22, 33));

			const uint32_t fx = static_cast<uint32_t>(std::clamp(future_faces[i].cx * CW, 0.0f, float(CW - 1)));
			const uint32_t fy = static_cast<uint32_t>(std::clamp(future_faces[i].cy * CH, 0.0f, float(CH - 1)));
			CHECK(pixel_equals(out, CW, fx, fy, 11, 22, 33));
		}
		// Far corner background remains untouched (faces did not collapse into one giant mask).
		CHECK(pixel_equals(out, CW, 4, 4, 200, 200, 200));

		pipe.stop();
	}
}

// =========================================================================
// 3. HttpControlServer Tests (Live Loopback TCP)
// =========================================================================
void test_http_control()
{
	std::printf("[test] HttpControlServer...\n");

	auto mock_detector = [](const uint8_t *, int, int, std::vector<FaceDetection> &, std::string &) -> bool {
		return true;
	};

	// 3a. Open server (no token) on ephemeral port.
	{
		relay::PipelineConfig pcfg{};
		pcfg.nominal_fps = 30.0f;
		pcfg.target_delay_ms = 150;
		relay::RelayPipeline pipe(pcfg, mock_detector, "Mock");
		CHECK(pipe.start());

		relay::HttpControlConfig hcfg{};
		hcfg.bind_address = "127.0.0.1";
		hcfg.port = 0;
		relay::HttpControlServer server(pipe, hcfg);
		std::string err;
		CHECK(server.start(err));
		const uint16_t port = server.bound_port();
		CHECK(port > 0);

		// GET /
		const auto r_index = send_http_request(port, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_index.status == 200);
		CHECK(r_index.body.find("deface-relay") != std::string::npos);
		CHECK(r_index.body.find("PANIC BLACKOUT") != std::string::npos);
		CHECK(r_index.body.find("user-scalable=no") == std::string::npos);
		CHECK(r_index.body.find("maximum-scale=1") == std::string::npos);
		CHECK(r_index.body.find("degradeBanner") != std::string::npos);
		CHECK(r_index.body.find("authCard") != std::string::npos);
		CHECK(r_index.body.find("cStrength") != std::string::npos);
		CHECK(r_index.body.find("cHold") != std::string::npos);

		// GET /api/status
		const auto r_status = send_http_request(port, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_status.status == 200);
		CHECK(r_status.body.find("\"provider\":\"Mock\"") != std::string::npos);
		CHECK(r_status.body.find("\"panic\":false") != std::string::npos);

		// POST /api/panic JSON enabled:true
		const std::string p_body = "{\"enabled\":true}";
		const auto r_p1 = send_http_request(
			port, "POST /api/panic HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
			      "Content-Length: " +
				      std::to_string(p_body.size()) + "\r\n\r\n" + p_body);
		CHECK(r_p1.status == 200);
		CHECK(r_p1.body.find("\"panic\":true") != std::string::npos);
		CHECK(pipe.is_panic());

		// POST /api/panic?enabled=0
		const auto r_p2 = send_http_request(
			port, "POST /api/panic?enabled=0 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
		CHECK(r_p2.status == 200);
		CHECK(r_p2.body.find("\"panic\":false") != std::string::npos);
		CHECK(!pipe.is_panic());

		// POST /api/panic toggle (no body/query)
		const auto r_p3 = send_http_request(
			port, "POST /api/panic HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
		CHECK(r_p3.status == 200);
		CHECK(pipe.is_panic());

		// POST /api/config JSON hot-update
		const std::string c_body =
			"{\"confidence\":0.55,\"mask_type\":\"pixelate\",\"mask_scale\":1.35,"
			"\"strength\":1.75,\"hold_ms\":850,"
			"\"coast_ms\":2200,\"coast_damping\":0.40,\"motion_tripwire\":true}";
		const auto r_cfg = send_http_request(
			port, "POST /api/config HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
			      "Content-Length: " +
				      std::to_string(c_body.size()) + "\r\n\r\n" + c_body);
		CHECK(r_cfg.status == 200);
		const auto live = pipe.live_config();
		CHECK(std::fabs(live.confidence - 0.55f) < 0.01f);
		CHECK(live.mask_type == relay::MaskStyle::Pixelate);
		CHECK(std::fabs(live.mask_scale - 1.35f) < 0.01f);
		CHECK(std::fabs(live.strength - 1.75f) < 0.01f);
		CHECK(live.hold_ms == 850);
		CHECK(live.coast_ms == 2200);
		CHECK(std::fabs(live.coast_damping - 0.40f) < 0.01f);
		CHECK(live.motion_tripwire);

		// POST /api/config via query params
		const auto r_cfg_q = send_http_request(
			port,
			"POST /api/config?mask_type=solid_core&confidence=0.45 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
		CHECK(r_cfg_q.status == 200);
		const auto live2 = pipe.live_config();
		CHECK(live2.mask_type == relay::MaskStyle::SolidCore);
		CHECK(std::fabs(live2.confidence - 0.45f) < 0.01f);

		// 404 unknown route
		const auto r_404 = send_http_request(port, "GET /does-not-exist HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_404.status == 404);

		server.stop();
		pipe.stop();
	}

	// 3b. Token-authenticated server (401 on missing/wrong token, 200 on Bearer or ?token=).
	{
		relay::PipelineConfig pcfg{};
		relay::RelayPipeline pipe(pcfg, mock_detector, "Mock");
		CHECK(pipe.start());

		relay::HttpControlConfig hcfg{};
		hcfg.bind_address = "127.0.0.1";
		hcfg.port = 0;
		hcfg.auth_token = "secret-irl-42";
		relay::HttpControlServer server(pipe, hcfg);
		std::string err;
		CHECK(server.start(err));
		const uint16_t port = server.bound_port();
		CHECK(port > 0);

		// Static HTML shell is served on GET / and GET /index.html without a token
		// so the browser can render the inline token prompt.
		const auto r_shell = send_http_request(port, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_shell.status == 200);
		CHECK(r_shell.body.find("authCard") != std::string::npos);
		const auto r_shell_idx = send_http_request(port, "GET /index.html HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_shell_idx.status == 200);

		// All /api/* endpoints strictly enforce HTTP 401 without a valid token.
		CHECK(send_http_request(port, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n").status == 401);
		CHECK(send_http_request(
			      port,
			      "POST /api/panic?enabled=1 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong\r\nContent-Length: 0\r\n\r\n")
			      .status == 401);
		CHECK(!pipe.is_panic());
		const std::string unauth_cfg = "{\"strength\":2.5,\"hold_ms\":1200}";
		CHECK(send_http_request(
			      port, "POST /api/config HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
				    "Content-Length: " +
					    std::to_string(unauth_cfg.size()) + "\r\n\r\n" + unauth_cfg)
			      .status == 401);
		CHECK(std::fabs(pipe.live_config().strength - 1.0f) < 0.01f);
		CHECK(pipe.live_config().hold_ms == 500);

		// Authorized via Authorization: Bearer
		const auto ok_bearer = send_http_request(
			port, "GET /api/status HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-irl-42\r\n\r\n");
		CHECK(ok_bearer.status == 200);

		// Authorized via ?token=
		const auto ok_query = send_http_request(
			port,
			"POST /api/panic?token=secret-irl-42&enabled=1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
		CHECK(ok_query.status == 200);
		CHECK(pipe.is_panic());

		server.stop();
		pipe.stop();
	}
}

// =========================================================================
// 4. FFmpeg Command-Line Builder & ffprobe Parser Tests
// =========================================================================
void test_ffmpeg_builders()
{
	std::printf("[test] FfmpegRunner builders & ffprobe parser...\n");

	// Output format detection
	CHECK(relay::detect_output_format("rtsp://127.0.0.1:8554/irl-clean") == "rtsp");
	CHECK(relay::detect_output_format("rtsps://host/stream") == "rtsp");
	CHECK(relay::detect_output_format("srt://10.0.0.5:8890?streamid=publish:clean") == "mpegts");
	CHECK(relay::detect_output_format("rtmp://live.twitch.tv/app/key") == "flv");
	CHECK(relay::detect_output_format("output.mp4").empty());
	CHECK(relay::detect_output_format("/tmp/out.mkv").empty());

	// Linux RTX 2070 auto config: CUDA decode + NVENC encode + A/V-synced audio copy
	{
		relay::FfmpegConfig cfg{};
		cfg.input_url = "rtsp://127.0.0.1:8554/irl-raw";
		cfg.output_url = "rtsp://127.0.0.1:8554/irl-clean";
		cfg.width = 1920;
		cfg.height = 1080;
		cfg.fps = 60.0;
		cfg.hwaccel = "auto";
		cfg.encoder = "auto";
		cfg.bitrate = "8000k";
		cfg.copy_audio = true;
		cfg.lookahead_delay_ms = 150.0;
		cfg.audio_offset_ms = 25.0;
		cfg.is_linux_target = true;

		const auto dec = relay::build_decoder_args(cfg);
		CHECK(has_arg_pair(dec, "-rtsp_transport", "tcp"));
		CHECK(has_arg_pair(dec, "-hwaccel", "cuda"));
		CHECK(has_arg_pair(dec, "-i", cfg.input_url));
		CHECK(has_arg_pair(dec, "-pix_fmt", "rgba"));
		CHECK(has_arg_pair(dec, "-f", "rawvideo"));
		CHECK(has_arg(dec, "pipe:1"));

		const auto enc = relay::build_encoder_args(cfg);
		CHECK(has_arg_pair(enc, "-f", "rawvideo"));
		CHECK(has_arg_pair(enc, "-pix_fmt", "rgba"));
		CHECK(has_arg_pair(enc, "-s", "1920x1080"));
		CHECK(has_arg_pair(enc, "-r", "60"));
		CHECK(has_arg_pair(enc, "-i", "pipe:0"));
		CHECK(has_arg_pair(enc, "-itsoffset", "0.175"));
		CHECK(has_arg_pair(enc, "-i", cfg.input_url));
		CHECK(has_arg_pair(enc, "-map", "0:v:0"));
		CHECK(has_arg_pair(enc, "-map", "1:a?"));
		CHECK(has_arg_pair(enc, "-c:a", "copy"));
		CHECK(has_arg_pair(enc, "-c:v", "h264_nvenc"));
		CHECK(has_arg_pair(enc, "-preset", "p4"));
		CHECK(has_arg_pair(enc, "-tune", "ull"));
		CHECK(has_arg_pair(enc, "-zerolatency", "1"));
		CHECK(has_arg_pair(enc, "-b:v", "8000k"));
		CHECK(has_arg_pair(enc, "-g", "120"));
		CHECK(has_arg_pair(enc, "-f", "rtsp"));
		CHECK(enc.back() == cfg.output_url);
	}

	// libx264 + --no-audio + SRT output
	{
		relay::FfmpegConfig cfg{};
		cfg.input_url = "input.mp4";
		cfg.output_url = "srt://127.0.0.1:8890?streamid=publish:clean";
		cfg.width = 1280;
		cfg.height = 720;
		cfg.fps = 30.0;
		cfg.hwaccel = "none";
		cfg.encoder = "libx264";
		cfg.copy_audio = false;
		cfg.is_linux_target = false;

		const auto dec = relay::build_decoder_args(cfg);
		CHECK(!has_arg(dec, "-hwaccel"));

		const auto enc = relay::build_encoder_args(cfg);
		CHECK(has_arg(enc, "-an"));
		CHECK(!has_arg(enc, "-itsoffset"));
		CHECK(!has_arg_pair(enc, "-c:a", "copy"));
		CHECK(has_arg_pair(enc, "-c:v", "libx264"));
		CHECK(has_arg_pair(enc, "-preset", "ultrafast"));
		CHECK(has_arg_pair(enc, "-tune", "zerolatency"));
		CHECK(has_arg_pair(enc, "-f", "mpegts"));
		CHECK(has_arg_pair(enc, "-g", "60"));
	}

	// ffprobe flat output parser
	{
		const std::string sample =
			"streams.stream.0.codec_type=\"video\"\n"
			"streams.stream.0.width=1920\n"
			"streams.stream.0.height=1080\n"
			"streams.stream.0.r_frame_rate=\"60000/1001\"\n"
			"streams.stream.0.avg_frame_rate=\"60000/1001\"\n"
			"streams.stream.1.codec_type=\"audio\"\n";
		relay::StreamProbeResult res{};
		CHECK(relay::parse_ffprobe_output(sample, res));
		CHECK(res.width == 1920);
		CHECK(res.height == 1080);
		CHECK(std::fabs(res.fps - 59.94005994) < 0.01);
		CHECK(res.has_audio);
	}
}

// =========================================================================
// 5. Atomic State File, Reconnect Reset, & ffprobe Retry Tests
// =========================================================================
void test_state_persistence_and_reconnect()
{
	std::printf("[test] State persistence, stream reset & ffprobe retry...\n");

	namespace fs = std::filesystem;
	const fs::path tmp_dir = fs::temp_directory_path() / "deface_relay_unit_test_state";
	std::error_code ec;
	fs::remove_all(tmp_dir, ec);
	fs::create_directories(tmp_dir, ec);

	// 5a. Atomic state file round-trip + no leftover sibling .tmp files.
	{
		const fs::path state_path = tmp_dir / "state.json";
		relay::PersistedState orig{};
		orig.panic = true;
		orig.config.confidence = 0.42f;
		orig.config.mask_type = relay::MaskStyle::SolidCore;
		orig.config.strength = 1.75f;
		orig.config.mask_scale = 1.45f;
		orig.config.adaptive_floor = false;
		orig.config.hold_ms = 650;
		orig.config.coast_ms = 2400;
		orig.config.coast_damping = 0.35f;
		orig.config.motion_tripwire = true;
		orig.config.motion_threshold = 0.22f;
		orig.config.motion_recovery_frames = 6;
		orig.config.crowd_mode = false;
		orig.config.cover_all_style = relay::CoverAllStyle::FastBlur;
		orig.config.solid_color = {12, 34, 56, 255};
		orig.config.panic_color = {99, 10, 20, 255};
		orig.config.blur_text = true;
		orig.config.text_threshold = 0.44f;
		orig.config.text_mask_padding = 0.35f;
		orig.config.text_stride = 4;

		std::string err;
		CHECK(relay::save_state_file_atomic(state_path.string(), orig, err));
		CHECK(fs::exists(state_path));

		// Ensure no leftover .tmp files in directory.
		size_t file_count = 0;
		for (const auto &entry : fs::directory_iterator(tmp_dir)) {
			(void)entry;
			++file_count;
		}
		CHECK(file_count == 1);

		relay::PersistedState loaded{};
		CHECK(relay::load_state_file(state_path.string(), loaded, err) == relay::StateLoadResult::Loaded);
		CHECK(loaded.panic == true);
		CHECK(std::fabs(loaded.config.confidence - 0.42f) < 0.002f);
		CHECK(loaded.config.mask_type == relay::MaskStyle::SolidCore);
		CHECK(std::fabs(loaded.config.strength - 1.75f) < 0.002f);
		CHECK(std::fabs(loaded.config.mask_scale - 1.45f) < 0.002f);
		CHECK(loaded.config.adaptive_floor == false);
		CHECK(loaded.config.hold_ms == 650);
		CHECK(loaded.config.coast_ms == 2400);
		CHECK(std::fabs(loaded.config.coast_damping - 0.35f) < 0.002f);
		CHECK(loaded.config.motion_tripwire == true);
		CHECK(std::fabs(loaded.config.motion_threshold - 0.22f) < 0.002f);
		CHECK(loaded.config.motion_recovery_frames == 6);
		CHECK(loaded.config.crowd_mode == false);
		CHECK(loaded.config.cover_all_style == relay::CoverAllStyle::FastBlur);
		CHECK(loaded.config.solid_color.r == 12 && loaded.config.solid_color.g == 34 &&
		      loaded.config.solid_color.b == 56);
		CHECK(loaded.config.panic_color.r == 99 && loaded.config.panic_color.g == 10 &&
		      loaded.config.panic_color.b == 20);
		CHECK(loaded.config.blur_text == true);
		CHECK(std::fabs(loaded.config.text_threshold - 0.44f) < 0.002f);
		CHECK(std::fabs(loaded.config.text_mask_padding - 0.35f) < 0.002f);
		CHECK(loaded.config.text_stride == 4);
	}

	// 5b. Missing state file returns NotFound; corrupt/truncated state file falls back cleanly.
	{
		relay::PersistedState defaults{};
		defaults.panic = false;
		defaults.config.confidence = 0.37f;
		defaults.config.coast_ms = 1234;
		std::string err;

		CHECK(relay::load_state_file((tmp_dir / "does_not_exist.json").string(), defaults, err) ==
		      relay::StateLoadResult::NotFound);
		CHECK(!defaults.panic);
		CHECK(defaults.config.coast_ms == 1234);

		const fs::path corrupt_path = tmp_dir / "corrupt.json";
		{
			std::ofstream ofs(corrupt_path, std::ios::binary);
			ofs << "{\"panic\": true, \"confidence\": 0.55"; // Truncated JSON (missing '}')
		}
		CHECK(relay::load_state_file(corrupt_path.string(), defaults, err) ==
		      relay::StateLoadResult::CorruptOrIoError);
		// Defaults must remain untouched after corrupt load!
		CHECK(!defaults.panic);
		CHECK(std::fabs(defaults.config.confidence - 0.37f) < 0.001f);
		CHECK(defaults.config.coast_ms == 1234);

		{
			std::ofstream ofs(corrupt_path, std::ios::binary | std::ios::trunc);
			ofs << "not json at all!!!";
		}
		CHECK(relay::load_state_file(corrupt_path.string(), defaults, err) ==
		      relay::StateLoadResult::CorruptOrIoError);
		CHECK(!defaults.panic);
		CHECK(defaults.config.coast_ms == 1234);
	}

	// 5c. Stream reset preserves panic_, live_config_, and detector while enforcing fail-closed warmup.
	{
		constexpr uint32_t W = 160;
		constexpr uint32_t H = 120;
		constexpr uint64_t kStepNs = 33333333ULL;

		auto mock_detector = [](const uint8_t *, int, int, std::vector<FaceDetection> &faces,
					std::string &) -> bool {
			FaceDetection d{};
			d.cx = 0.5f;
			d.cy = 0.5f;
			d.width = 0.25f;
			d.height = 0.30f;
			d.score = 0.90f;
			faces.push_back(d);
			return true;
		};

		relay::PipelineConfig pcfg{};
		pcfg.nominal_fps = 30.0f;
		pcfg.target_delay_ms = 150; // 5 delay frames @ 30 fps
		pcfg.initial_live.mask_type = relay::MaskStyle::Solid;
		pcfg.initial_live.solid_color = {11, 22, 33, 255};
		pcfg.initial_live.panic_color = {0, 0, 0, 255};

		relay::RelayPipeline pipe(pcfg, mock_detector, "MockGPU");
		CHECK(pipe.start());

		auto in = make_solid_frame(W, H, 200, 200, 200);
		std::vector<uint8_t> out(in.size(), 255);

		// Warm up session #1 -> SAFE.
		for (int i = 0; i <= 5; ++i) {
			CHECK(pipe.process_frame(in.data(), out.data(), W, H, static_cast<uint64_t>(i) * kStepNs));
			CHECK(pipe.wait_for_idle(1000));
		}
		CHECK(pipe.snapshot_telemetry().status_label == "SAFE");

		// Arm panic and update live config before stream drop.
		pipe.set_panic(true);
		auto live = pipe.live_config();
		live.confidence = 0.61f;
		live.coast_ms = 2700;
		pipe.update_live_config(live);

		// Simulate disconnect + stream reset.
		pipe.reset_stream_state(30.0f);
		pipe.set_stream_state(relay::StreamState::Reconnecting, 2, 1000, "ingest EOF");

		const auto recon_snap = pipe.snapshot_telemetry();
		CHECK(pipe.is_panic());
		CHECK(recon_snap.panic);
		CHECK(recon_snap.reconnecting);
		CHECK(recon_snap.stream_state == relay::StreamState::Reconnecting);
		CHECK(recon_snap.status_label == "PANIC"); // Panic remains highest priority.
		CHECK(recon_snap.active_provider == "MockGPU");
		CHECK(std::fabs(pipe.live_config().confidence - 0.61f) < 0.005f);
		CHECK(pipe.live_config().coast_ms == 2700);

		// Reconnect session #2: panic stays active -> full blackout on every frame.
		pipe.set_stream_state(relay::StreamState::Streaming, 0, 0, "");
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 0));
		CHECK(pipe.wait_for_idle(1000));
		CHECK(pixel_equals(out, W, 5, 5, 0, 0, 0));
		CHECK(pipe.snapshot_telemetry().panic);
		CHECK(pipe.snapshot_telemetry().fail_closed); // Lookahead ring is still warming up!

		// Disarm panic mid-warmup -> MUST STILL fail-closed until ring warms up (frames 1..4).
		pipe.set_panic(false);
		for (int i = 1; i < 5; ++i) {
			CHECK(pipe.process_frame(in.data(), out.data(), W, H, static_cast<uint64_t>(i) * kStepNs));
			CHECK(pipe.wait_for_idle(1000));
			CHECK(pipe.snapshot_telemetry().fail_closed);
			CHECK(pixel_equals(out, W, 5, 5, 0, 0, 0));
		}
		// Frame 5 finishes warmup -> SAFE again with preserved live_config!
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 5ULL * kStepNs));
		CHECK(pipe.wait_for_idle(1000));
		CHECK(!pipe.snapshot_telemetry().fail_closed);
		CHECK(pipe.snapshot_telemetry().status_label == "SAFE");
		CHECK(pixel_equals(out, W, 5, 5, 200, 200, 200));

		pipe.stop();
	}

	// 5d. HTTP control server remains reachable during RECONNECTING, persists panic/config,
	//     and a restarted RelayPipeline restores them from disk before the first frame.
	{
		const fs::path http_state_path = tmp_dir / "http_state.json";
		auto mock_detector = [](const uint8_t *, int, int, std::vector<FaceDetection> &, std::string &) -> bool {
			return true;
		};

		{
			relay::PipelineConfig pcfg{};
			pcfg.nominal_fps = 30.0f;
			pcfg.state_file_path = http_state_path.string();
			relay::RelayPipeline pipe(pcfg, mock_detector, "Mock");
			CHECK(pipe.start());
			pipe.set_stream_state(relay::StreamState::Reconnecting, 3, 2000, "rtsp timeout");

			relay::HttpControlConfig hcfg{};
			hcfg.bind_address = "127.0.0.1";
			hcfg.port = 0;
			relay::HttpControlServer server(pipe, hcfg);
			std::string err;
			CHECK(server.start(err));
			const uint16_t port = server.bound_port();
			CHECK(port > 0);

			// GET /api/status returns HTTP 200 with RECONNECTING status while offline.
			const auto r_st = send_http_request(port, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
			CHECK(r_st.status == 200);
			CHECK(r_st.body.find("\"status\":\"RECONNECTING\"") != std::string::npos);
			CHECK(r_st.body.find("\"stream_state\":\"reconnecting\"") != std::string::npos);
			CHECK(r_st.body.find("\"reconnecting\":true") != std::string::npos);
			CHECK(r_st.body.find("\"reconnect_attempts\":3") != std::string::npos);

			// Toggle panic ON and update config while offline.
			const std::string p_body = "{\"enabled\":true}";
			const auto r_p = send_http_request(
				port, "POST /api/panic HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
				      "Content-Length: " +
					      std::to_string(p_body.size()) + "\r\n\r\n" + p_body);
			CHECK(r_p.status == 200);
			CHECK(pipe.is_panic());

			const std::string c_body = "{\"confidence\":0.48,\"coast_ms\":3100,\"mask_type\":\"pixelate\"}";
			const auto r_c = send_http_request(
				port, "POST /api/config HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
				      "Content-Length: " +
					      std::to_string(c_body.size()) + "\r\n\r\n" + c_body);
			CHECK(r_c.status == 200);

			server.stop();
			pipe.stop();
		}

		// Simulate process restart: load state file into a fresh RelayPipeline.
		relay::PersistedState restored{};
		std::string err;
		CHECK(relay::load_state_file(http_state_path.string(), restored, err) == relay::StateLoadResult::Loaded);
		CHECK(restored.panic == true);
		CHECK(std::fabs(restored.config.confidence - 0.48f) < 0.005f);
		CHECK(restored.config.coast_ms == 3100);
		CHECK(restored.config.mask_type == relay::MaskStyle::Pixelate);

		relay::PipelineConfig pcfg2{};
		pcfg2.nominal_fps = 30.0f;
		pcfg2.initial_live = restored.config;
		pcfg2.initial_panic = restored.panic;
		pcfg2.state_file_path = http_state_path.string();
		relay::RelayPipeline pipe2(pcfg2, mock_detector, "Mock");
		CHECK(pipe2.is_panic());
		CHECK(pipe2.snapshot_telemetry().status_label == "PANIC");
		CHECK(pipe2.live_config().coast_ms == 3100);
	}

	// 5e. ffprobe retry logic: portrait 1080x1920 & 720p60 recovery, bounded backoff, exhaustion & cancel.
	{
		relay::FfmpegConfig fcfg{};
		fcfg.input_url = "rtsp://127.0.0.1:8554/irl-raw";
		relay::ProbeRetryOptions ropts{};
		ropts.max_attempts = 5;
		ropts.initial_backoff_ms = 200;
		ropts.max_backoff_ms = 500;

		// Portrait 1080x1920 succeeds on attempt 3 after 2 transient failures.
		int call_count = 0;
		std::vector<uint32_t> sleeps;
		relay::StreamProbeResult res{};
		std::string err;
		uint32_t used = 0;
		const bool ok_portrait = relay::probe_stream_with_retry(
			fcfg, res, err, ropts,
			[&](const relay::FfmpegConfig &, relay::StreamProbeResult &out, std::string &e) -> bool {
				++call_count;
				if (call_count < 3) {
					e = "rtsp 404 stream not ready";
					return false;
				}
				out.width = 1080;
				out.height = 1920;
				out.fps = 30.0;
				out.has_audio = true;
				return true;
			},
			[&](uint32_t ms) -> bool {
				sleeps.push_back(ms);
				return true;
			},
			&used);
		CHECK(ok_portrait);
		CHECK(used == 3);
		CHECK(res.width == 1080 && res.height == 1920);
		CHECK(std::fabs(res.fps - 30.0) < 0.01);
		CHECK(sleeps.size() == 2 && sleeps[0] == 200 && sleeps[1] == 400);

		// 720p60 succeeds on attempt 4 and respects max_backoff_ms cap (200 -> 400 -> 500).
		call_count = 0;
		sleeps.clear();
		const bool ok_720p60 = relay::probe_stream_with_retry(
			fcfg, res, err, ropts,
			[&](const relay::FfmpegConfig &, relay::StreamProbeResult &out, std::string &e) -> bool {
				++call_count;
				if (call_count < 4) {
					e = "transient probe fail";
					return false;
				}
				out.width = 1280;
				out.height = 720;
				out.fps = 60.0;
				return true;
			},
			[&](uint32_t ms) -> bool {
				sleeps.push_back(ms);
				return true;
			},
			&used);
		CHECK(ok_720p60);
		CHECK(used == 4);
		CHECK(res.width == 1280 && res.height == 720 && std::fabs(res.fps - 60.0) < 0.01);
		CHECK(sleeps.size() == 3 && sleeps[0] == 200 && sleeps[1] == 400 && sleeps[2] == 500);

		// Cancellation via sleep_fn stops immediately after attempt 1.
		call_count = 0;
		const bool ok_cancel = relay::probe_stream_with_retry(
			fcfg, res, err, ropts,
			[&](const relay::FfmpegConfig &, relay::StreamProbeResult &, std::string &e) -> bool {
				++call_count;
				e = "offline";
				return false;
			},
			[](uint32_t) -> bool { return false; }, &used);
		CHECK(!ok_cancel);
		CHECK(call_count == 1);
		CHECK(used == 1);
	}

	fs::remove_all(tmp_dir, ec);
}

// =========================================================================
// 6. Optional DBNet Text Blur (FrameMasker + RelayPipeline + HTTP Control)
// =========================================================================
void test_text_blur_integration()
{
	std::printf("[test] Text Blur (FrameMasker + RelayPipeline opt-in/fail-closed + HTTP)...\n");

	constexpr uint32_t W = 160;
	constexpr uint32_t H = 120;
	constexpr uint64_t kStepNs = 33333333ULL;

	// Build a synthetic R8 text mask covering the bottom-right quadrant [x: 75..95%, y: 75..95%].
	TextMaskBuffer text_mask;
	text_mask.width = 32;
	text_mask.height = 24;
	text_mask.data.assign(32u * 24u, 0);
	for (int y = 18; y < 23; ++y) {
		for (int x = 24; x < 30; ++x)
			text_mask.data[static_cast<size_t>(y) * 32u + static_cast<size_t>(x)] = 255;
	}

	// 6a. FrameMasker text mask union across all 4 styles (Solid, SolidCore, Pixelate, Blur).
	{
		relay::FrameMasker masker;
		std::vector<TrackedFace> faces = {{0.25f, 0.25f, 0.20f, 0.25f, 0.0f, 0.0f}};

		// Solid & SolidCore: both face (top-left) and text (bottom-right) become solid color; center untouched.
		for (relay::MaskStyle style : {relay::MaskStyle::Solid, relay::MaskStyle::SolidCore}) {
			auto frame = make_solid_frame(W, H, 180, 190, 200);
			relay::MaskConfig cfg{};
			cfg.style = style;
			cfg.solid_color = {12, 34, 56, 255};
			masker.apply(frame.data(), W, H, 0, faces, cfg, nullptr, &text_mask);

			CHECK(pixel_equals(frame, W, 40, 30, 12, 34, 56));   // face masked
			CHECK(pixel_equals(frame, W, 136, 102, 12, 34, 56)); // text masked
			CHECK(pixel_equals(frame, W, 80, 60, 180, 190, 200)); // center untouched
		}

		// Pixelate & Blur on high-frequency checkerboard: text ROI variance drops while untouched corner stays sharp.
		for (relay::MaskStyle style : {relay::MaskStyle::Pixelate, relay::MaskStyle::Blur}) {
			std::vector<uint8_t> frame(W * H * 4, 255);
			for (uint32_t y = 0; y < H; ++y) {
				for (uint32_t x = 0; x < W; ++x) {
					const uint8_t v = ((x + y) & 1u) ? 250 : 10;
					uint8_t *p = &frame[(y * W + x) * 4];
					p[0] = v;
					p[1] = v;
					p[2] = v;
					p[3] = 255;
				}
			}
			relay::MaskConfig cfg{};
			cfg.style = style;
			cfg.strength = 1.0f;
			masker.apply(frame.data(), W, H, 0, {}, cfg, nullptr, &text_mask);

			// Untouched top-left pixel still has full checkerboard contrast.
			const int diff_out = std::abs(static_cast<int>(frame[(4 * W + 4) * 4]) -
						      static_cast<int>(frame[(4 * W + 5) * 4]));
			CHECK(diff_out == 240);

			// Text ROI pixel contrast is strongly reduced.
			const int diff_in = std::abs(static_cast<int>(frame[(102 * W + 135) * 4]) -
						     static_cast<int>(frame[(102 * W + 136) * 4]));
			CHECK(diff_in < 100);
		}
	}

	// 6b. Default OFF: zero overhead (text detector never called) and no ModelErr even with empty text_model_path.
	{
		std::atomic<int> text_calls{0};
		auto mock_face = [](const uint8_t *, int, int, std::vector<FaceDetection> &, std::string &) -> bool {
			return true;
		};
		auto mock_text = [&text_calls, &text_mask](const uint8_t *, int, int, float, float,
							   TextDetectionResult &out, std::string &) -> bool {
			text_calls.fetch_add(1, std::memory_order_relaxed);
			out.mask = text_mask;
			out.boxes = {{0.75f, 0.75f, 0.19f, 0.21f, 0.9f}};
			return true;
		};

		relay::PipelineConfig pcfg{};
		pcfg.nominal_fps = 30.0f;
		pcfg.target_delay_ms = 0;
		pcfg.text_model_path = ""; // intentionally empty
		pcfg.initial_live.mask_type = relay::MaskStyle::Solid;
		pcfg.initial_live.solid_color = {0, 200, 0, 255};
		// Default blur_text must be false!
		CHECK(!pcfg.initial_live.blur_text);

		relay::RelayPipeline pipe(pcfg, mock_face, "Mock", mock_text);
		CHECK(pipe.start());

		auto in = make_solid_frame(W, H, 200, 200, 200);
		std::vector<uint8_t> out(in.size(), 0);
		for (int f = 0; f < 4; ++f) {
			CHECK(pipe.process_frame(in.data(), out.data(), W, H, static_cast<uint64_t>(f) * kStepNs));
			CHECK(pipe.wait_for_idle(1000));
		}
		CHECK(text_calls.load() == 0);
		const auto snap_off = pipe.snapshot_telemetry();
		CHECK(!snap_off.model_err);
		CHECK(!snap_off.text_model_err);
		CHECK(snap_off.status_label == "SAFE");
		CHECK(pixel_equals(out, W, 136, 102, 200, 200, 200)); // text region untouched when OFF

		// Turn blur_text ON with stride=2: text detector runs at half rate, every frame stays masked.
		auto live = pipe.live_config();
		live.blur_text = true;
		live.text_stride = 2;
		pipe.update_live_config(live);
		CHECK(pipe.wait_for_idle(1000));

		for (int f = 4; f < 10; ++f) {
			CHECK(pipe.process_frame(in.data(), out.data(), W, H, static_cast<uint64_t>(f) * kStepNs));
			CHECK(pipe.wait_for_idle(1000));
		}
		// 6 frames submitted with stride=2 -> 3 text detector calls.
		CHECK(text_calls.load() == 3);
		const auto snap_on = pipe.snapshot_telemetry();
		CHECK(!snap_on.model_err);
		CHECK(snap_on.status_label == "SAFE");
		CHECK(snap_on.text_box_count == 1);
		CHECK(pixel_equals(out, W, 136, 102, 0, 200, 0)); // text region masked!
		CHECK(pixel_equals(out, W, 10, 10, 200, 200, 200)); // non-text region untouched

		pipe.stop();
	}

	// 6c. Opt-in blur_text=true with missing text_model_path MUST fail closed with ModelErr,
	//     and toggling blur_text=false MUST recover cleanly to SAFE.
	{
		auto mock_face = [](const uint8_t *, int, int, std::vector<FaceDetection> &, std::string &) -> bool {
			return true;
		};
		relay::PipelineConfig pcfg{};
		pcfg.nominal_fps = 30.0f;
		pcfg.target_delay_ms = 0;
		pcfg.text_model_path = ""; // missing!
		pcfg.initial_live.blur_text = false;
		pcfg.initial_live.panic_color = {0, 0, 0, 255};

		relay::RelayPipeline pipe(pcfg, mock_face, "Mock");
		CHECK(pipe.start());

		auto in = make_solid_frame(W, H, 150, 150, 150);
		std::vector<uint8_t> out(in.size(), 0);
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 0));
		CHECK(pipe.wait_for_idle(1000));
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 1ULL * kStepNs));
		CHECK(pipe.wait_for_idle(1000));
		CHECK(pipe.snapshot_telemetry().status_label == "SAFE");

		// Enable blur_text without a configured text model -> strict fail-closed MODEL_ERR!
		auto live = pipe.live_config();
		live.blur_text = true;
		pipe.update_live_config(live);
		CHECK(pipe.wait_for_idle(1000));

		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 2ULL * kStepNs));
		const auto err_snap = pipe.snapshot_telemetry();
		CHECK(err_snap.model_err);
		CHECK(err_snap.text_model_err);
		CHECK((err_snap.status_flags & static_cast<uint32_t>(relay::StatusFlag::ModelErr)) != 0);
		CHECK(err_snap.status_label == "MODEL_ERR");
		CHECK(pixel_equals(out, W, 10, 10, 0, 0, 0)); // fail-closed blackout!

		// Disable blur_text -> clears text_model_err and recovers to SAFE.
		live.blur_text = false;
		pipe.update_live_config(live);
		CHECK(pipe.wait_for_idle(1000));
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 3ULL * kStepNs));
		CHECK(pipe.wait_for_idle(1000));
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 4ULL * kStepNs));
		const auto rec_snap = pipe.snapshot_telemetry();
		CHECK(!rec_snap.model_err);
		CHECK(!rec_snap.text_model_err);
		CHECK(rec_snap.status_label == "SAFE");
		CHECK(pixel_equals(out, W, 10, 10, 150, 150, 150));

		pipe.stop();
	}

	// 6e. Turning blur_text off and straight back on after a failed text model load
	//     must still report MODEL_ERR (the worker may never observe the OFF state).
	{
		auto mock_face = [](const uint8_t *, int, int, std::vector<FaceDetection> &, std::string &) -> bool {
			return true;
		};
		relay::PipelineConfig pcfg{};
		pcfg.nominal_fps = 30.0f;
		pcfg.target_delay_ms = 0;
		pcfg.text_model_path = ""; // missing!
		pcfg.initial_live.blur_text = true;
		pcfg.initial_live.panic_color = {0, 0, 0, 255};

		relay::RelayPipeline pipe(pcfg, mock_face, "Mock");
		CHECK(!pipe.start()); // text model error

		auto live = pipe.live_config();
		live.blur_text = false;
		pipe.update_live_config(live);
		live.blur_text = true;
		pipe.update_live_config(live);
		CHECK(pipe.wait_for_idle(1000));

		auto in = make_solid_frame(W, H, 150, 150, 150);
		std::vector<uint8_t> out(in.size(), 0);
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 0));
		CHECK(pipe.wait_for_idle(1000));
		CHECK(pipe.process_frame(in.data(), out.data(), W, H, 1ULL * kStepNs));
		const auto snap = pipe.snapshot_telemetry();
		CHECK(snap.text_model_err);
		CHECK(snap.status_label == "MODEL_ERR");
		CHECK(pixel_equals(out, W, 10, 10, 0, 0, 0));

		pipe.stop();
	}

	// 6f. A resolution change must not reuse the previous source's text mask on a
	//     stride-skipped frame.
	{
		constexpr uint32_t W2 = 192;
		constexpr uint32_t H2 = 144;
		std::atomic<int> text_calls{0};
		auto mock_face = [](const uint8_t *, int, int, std::vector<FaceDetection> &, std::string &) -> bool {
			return true;
		};
		auto mock_text = [&text_calls, &text_mask](const uint8_t *, int width, int, float, float,
							   TextDetectionResult &out, std::string &) -> bool {
			text_calls.fetch_add(1, std::memory_order_relaxed);
			if (width == static_cast<int>(W)) {
				out.mask = text_mask;
				out.boxes = {{0.75f, 0.75f, 0.19f, 0.21f, 0.9f}};
			} else {
				out.mask.width = text_mask.width;
				out.mask.height = text_mask.height;
				out.mask.data.assign(text_mask.data.size(), 0);
			}
			return true;
		};

		relay::PipelineConfig pcfg{};
		pcfg.nominal_fps = 30.0f;
		pcfg.target_delay_ms = 0;
		pcfg.initial_live.mask_type = relay::MaskStyle::Solid;
		pcfg.initial_live.solid_color = {0, 200, 0, 255};
		pcfg.initial_live.blur_text = true;
		pcfg.initial_live.text_stride = 2;

		relay::RelayPipeline pipe(pcfg, mock_face, "Mock", mock_text);
		CHECK(pipe.start());

		auto in = make_solid_frame(W, H, 200, 200, 200);
		std::vector<uint8_t> out(in.size(), 0);
		uint64_t f = 0;
		// Three frames at W x H leave the stride counter on a skip slot.
		for (; f < 3; ++f) {
			CHECK(pipe.process_frame(in.data(), out.data(), W, H, f * kStepNs));
			CHECK(pipe.wait_for_idle(1000));
		}
		CHECK(text_calls.load() == 2);

		auto in2 = make_solid_frame(W2, H2, 200, 200, 200);
		std::vector<uint8_t> out2(in2.size(), 0);
		for (int i = 0; i < 2; ++i, ++f) {
			CHECK(pipe.process_frame(in2.data(), out2.data(), W2, H2, f * kStepNs));
			CHECK(pipe.wait_for_idle(1000));
		}
		// The first new-resolution frame runs the detector (empty mask) instead of
		// inheriting the old source's mask, so the text region stays untouched.
		CHECK(text_calls.load() == 3);
		CHECK(pipe.snapshot_telemetry().status_label == "SAFE");
		CHECK(pixel_equals(out2, W2, 163, 122, 200, 200, 200));

		pipe.stop();
	}

	// 6d. HTTP control API & UI expose text blur settings with default blur_text=false.
	{
		auto mock_face = [](const uint8_t *, int, int, std::vector<FaceDetection> &, std::string &) -> bool {
			return true;
		};
		relay::PipelineConfig pcfg{};
		relay::RelayPipeline pipe(pcfg, mock_face, "Mock");
		CHECK(pipe.start());

		relay::HttpControlConfig hcfg{};
		hcfg.bind_address = "127.0.0.1";
		hcfg.port = 0;
		relay::HttpControlServer server(pipe, hcfg);
		std::string err;
		CHECK(server.start(err));
		const uint16_t port = server.bound_port();
		CHECK(port > 0);

		const auto r_ui = send_http_request(port, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_ui.status == 200);
		CHECK(r_ui.body.find("cBlurText") != std::string::npos);

		const auto r_st = send_http_request(port, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
		CHECK(r_st.status == 200);
		CHECK(r_st.body.find("\"blur_text\":false") != std::string::npos);

		const std::string body =
			"{\"blur_text\":true,\"text_threshold\":0.42,\"text_mask_padding\":0.35,\"text_stride\":4}";
		const auto r_cfg = send_http_request(
			port, "POST /api/config HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
			      "Content-Length: " +
				      std::to_string(body.size()) + "\r\n\r\n" + body);
		CHECK(r_cfg.status == 200);
		const auto updated = pipe.live_config();
		CHECK(updated.blur_text);
		CHECK(std::fabs(updated.text_threshold - 0.42f) < 0.01f);
		CHECK(std::fabs(updated.text_mask_padding - 0.35f) < 0.01f);
		CHECK(updated.text_stride == 4);

		server.stop();
		pipe.stop();
	}
}

} // namespace

int main()
{
	test_frame_masker();
	test_relay_pipeline();
	test_http_control();
	test_ffmpeg_builders();
	test_state_persistence_and_reconnect();
	test_text_blur_integration();

	if (g_failures == 0) {
		std::printf("ALL RELAY TESTS PASSED\n");
		return 0;
	}
	std::fprintf(stderr, "RELAY TESTS FAILED: %d failure(s)\n", g_failures);
	return 1;
}
