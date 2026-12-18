#include "face-types.hpp"
#include "lookahead-ring.hpp"
#include "onnx-text-detector.hpp"
#include "text-detector.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			++g_failures;                                                              \
		}                                                                                  \
	} while (0)

void test_letterbox()
{
	std::printf("[test] DBNet letterbox geometry...\n");

	// Dynamic shape: 1920x1080 -> long side 640 -> scaled 640x360 -> padded 640x384 (multiple of 32).
	const DbNetLetterbox lb = compute_dbnet_letterbox(1920, 1080, 640);
	CHECK(lb.src_width == 1920);
	CHECK(lb.src_height == 1080);
	CHECK(lb.scaled_width == 640);
	CHECK(lb.scaled_height == 360);
	CHECK(lb.net_width == 640);
	CHECK(lb.net_height == 384);
	CHECK((lb.net_width % 32) == 0);
	CHECK((lb.net_height % 32) == 0);
	CHECK(std::fabs(lb.scale - (640.0f / 1920.0f)) < 1e-4f);

	// Portrait 720x1280 -> long side 640 -> scaled 360x640 -> padded 384x640.
	const DbNetLetterbox lb_p = compute_dbnet_letterbox(720, 1280, 640);
	CHECK(lb_p.scaled_width == 360);
	CHECK(lb_p.scaled_height == 640);
	CHECK(lb_p.net_width == 384);
	CHECK(lb_p.net_height == 640);

	// Fixed model input size 320x320.
	const DbNetLetterbox lb_fix = compute_dbnet_letterbox(640, 320, 960, 320, 320);
	CHECK(lb_fix.net_width == 320);
	CHECK(lb_fix.net_height == 320);
	CHECK(lb_fix.scaled_width == 320);
	CHECK(lb_fix.scaled_height == 160);
}

void test_preprocess_nchw()
{
	std::printf("[test] DBNet NCHW preprocessing...\n");

	// 64x32 solid RGBA image: R=255, G=128, B=0, A=255.
	const int w = 64;
	const int h = 32;
	std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4, 0);
	for (size_t i = 0; i < rgba.size(); i += 4) {
		rgba[i + 0] = 255; // R
		rgba[i + 1] = 128; // G
		rgba[i + 2] = 0;   // B
		rgba[i + 3] = 255; // A
	}

	// Fixed 64x64 so top half (y < 32) is content, bottom half (y >= 32) is zero-padded.
	const DbNetLetterbox lb = compute_dbnet_letterbox(w, h, 64, 64, 64);
	CHECK(lb.scaled_width == 64);
	CHECK(lb.scaled_height == 32);

	std::vector<float> nchw;
	preprocess_rgba_to_dbnet_nchw(rgba.data(), 0, lb, nchw);
	CHECK(nchw.size() == 3u * 64u * 64u);

	const size_t plane = 64u * 64u;
	// PaddleOCR DBNet uses BGR order with ImageNet mean/std:
	// ch0 (B=0):   (0.0 - 0.406) / 0.225 = -1.80444
	// ch1 (G=128): (128/255 - 0.456) / 0.224 = +0.20518
	// ch2 (R=255): (1.0 - 0.485) / 0.229 = +2.24891
	const float exp_b = (0.0f - 0.406f) / 0.225f;
	const float exp_g = (128.0f / 255.0f - 0.456f) / 0.224f;
	const float exp_r = (1.0f - 0.485f) / 0.229f;

	CHECK(std::fabs(nchw[0 * plane + 0] - exp_b) < 1e-3f);
	CHECK(std::fabs(nchw[1 * plane + 0] - exp_g) < 1e-3f);
	CHECK(std::fabs(nchw[2 * plane + 0] - exp_r) < 1e-3f);

	// Bottom padding row (y = 40) must equal normalized black (0, 0, 0) pixel values.
	const size_t pad_idx = 40u * 64u + 10u;
	CHECK(std::fabs(nchw[0 * plane + pad_idx] - (-0.406f / 0.225f)) < 1e-3f);
	CHECK(std::fabs(nchw[1 * plane + pad_idx] - (-0.456f / 0.224f)) < 1e-3f);
	CHECK(std::fabs(nchw[2 * plane + pad_idx] - (-0.485f / 0.229f)) < 1e-3f);
}

void test_dilate_r8_mask()
{
	std::printf("[test] Separable R8 mask dilation...\n");

	const int w = 16;
	const int h = 16;
	std::vector<uint8_t> src(static_cast<size_t>(w) * h, 0);
	src[8 * w + 8] = 200;

	std::vector<uint8_t> dst;
	dilate_r8_mask(src.data(), w, h, 2, 1, dst);
	CHECK(dst.size() == src.size());

	int nonzero = 0;
	for (int y = 0; y < h; ++y) {
		for (int x = 0; x < w; ++x) {
			const bool inside = (x >= 6 && x <= 10 && y >= 7 && y <= 9);
			const uint8_t v = dst[static_cast<size_t>(y) * w + x];
			if (inside) {
				CHECK(v == 200);
				++nonzero;
			} else {
				CHECK(v == 0);
			}
		}
	}
	CHECK(nonzero == 5 * 3);
}

void test_decode_probability_map()
{
	std::printf("[test] DBNet probability map decoding & box extraction...\n");

	// Source 640x360 -> scaled 640x360 inside net 640x384 (bottom 24 rows are letterbox pad).
	const DbNetLetterbox lb = compute_dbnet_letterbox(640, 360, 640);
	const int map_w = 160;
	const int map_h = 96; // 96 = 384 / 4; content rows = 90 (360 / 4).
	std::vector<float> prob(static_cast<size_t>(map_w) * map_h, 0.05f);

	// Place a text region in the upper-left quadrant: x in [16..48), y in [18..36) -> norm x=[0.1..0.3], y=[0.2..0.4].
	for (int y = 18; y < 36; ++y) {
		for (int x = 16; x < 48; ++x)
			prob[static_cast<size_t>(y) * map_w + x] = 0.85f;
	}
	// Place noise in the bottom letterbox padding (y >= 90) — must be ignored!
	for (int y = 91; y < 96; ++y) {
		for (int x = 100; x < 140; ++x)
			prob[static_cast<size_t>(y) * map_w + x] = 0.99f;
	}

	TextDetectionResult res{};
	std::string err;
	CHECK(decode_dbnet_probability_map(prob.data(), map_w, map_h, lb, 0.30f, 0.20f, 160, res, err));
	CHECK(res.mask.valid());
	CHECK(res.mask.width == 160);
	CHECK(res.mask.height == 90);
	CHECK(res.boxes.size() == 1);

	if (!res.boxes.empty()) {
		const TextDetectionBox &b = res.boxes[0];
		// Center should be near (0.20, 0.30) and score near 0.85.
		CHECK(std::fabs(b.x + b.width * 0.5f - 0.20f) < 0.04f);
		CHECK(std::fabs(b.y + b.height * 0.5f - 0.30f) < 0.04f);
		CHECK(b.score > 0.80f);
	}

	// Center of text region in output mask must be 255; bottom-right corner must be 0.
	CHECK(res.mask.data[27u * res.mask.width + 32u] == 255);
	CHECK(res.mask.data[89u * res.mask.width + 159u] == 0);
}

void test_union_r8_masks()
{
	std::printf("[test] R8 mask union (same & mismatched dimensions)...\n");

	TextMaskBuffer a;
	a.width = 8;
	a.height = 8;
	a.data.assign(64, 0);
	a.data[1 * 8 + 1] = 255;

	TextMaskBuffer b;
	b.width = 4;
	b.height = 4;
	b.data.assign(16, 0);
	b.data[3 * 4 + 3] = 200; // bottom-right corner

	union_r8_masks(a, b);
	CHECK(a.width == 8 && a.height == 8);
	CHECK(a.data[1 * 8 + 1] == 255);
	CHECK(a.data[7 * 8 + 7] == 200);
	CHECK(a.data[0] == 0);
}

void test_union_r8_masks_downscale()
{
	std::printf("[test] union_r8_masks keeps thin rows when src is larger than dst...\n");

	// 8x8 dst, 8x12 src: point sampling reads src rows 0,1,3,4,6,7,9,10 only, so
	// a one-pixel text row at 2, 5, 8 or 11 used to vanish. Every row must survive.
	for (int row = 0; row < 12; ++row) {
		TextMaskBuffer dst;
		dst.width = 8;
		dst.height = 8;
		dst.data.assign(64, 0);
		TextMaskBuffer src;
		src.width = 8;
		src.height = 12;
		src.data.assign(96, 0);
		for (int x = 0; x < 8; ++x)
			src.data[static_cast<size_t>(row) * 8 + static_cast<size_t>(x)] = 200;
		union_r8_masks(dst, src);
		size_t nonzero = 0;
		for (uint8_t v : dst.data)
			nonzero += v == 200 ? 1 : 0;
		CHECK(nonzero >= 8);
	}
}

void test_text_min_hold()
{
	std::printf("[test] text_mask_min_hold_ms covers one detection cycle...\n");

	// 30 fps, stride 2, 20 ms inference: next result lands ~2*33+20 ms later.
	const uint32_t h = text_mask_min_hold_ms(2, 33.3f, 20.0f);
	CHECK(h > 2 * 33 + 20);
	CHECK(h < 1000);
	// Slow detector: cadence is bounded by inference, not the frame rate.
	CHECK(text_mask_min_hold_ms(2, 33.3f, 120.0f) > 2 * 120 + 120);
	// With hold_ms == 0 the caller's max(hold_ms, h) is h: the mask must survive
	// until the next result arrives.
	TextMaskTemporalHold hold;
	TextMaskBuffer m;
	m.width = 4;
	m.height = 4;
	m.data.assign(16, 0);
	m.data[5] = 255;
	constexpr uint64_t kMs = 1000000ULL;
	hold.update(100ULL * kMs, m, {});
	TextMaskBuffer out_m;
	std::vector<TextDetectionBox> out_b;
	CHECK(hold.resolve((100ULL + 90ULL) * kMs, h, out_m, out_b));
	CHECK(!hold.resolve((100ULL + 90ULL) * kMs, 0, out_m, out_b));
}

void test_temporal_hold()
{
	std::printf("[test] TextMaskTemporalHold anti-flicker union & expiry...\n");

	TextMaskTemporalHold hold;
	TextMaskBuffer m1;
	m1.width = 8;
	m1.height = 8;
	m1.data.assign(64, 0);
	m1.data[1 * 8 + 1] = 255;
	std::vector<TextDetectionBox> b1 = {{0.1f, 0.1f, 0.2f, 0.1f, 0.9f}};

	TextMaskBuffer m2;
	m2.width = 8;
	m2.height = 8;
	m2.data.assign(64, 0);
	m2.data[2 * 8 + 2] = 255;
	std::vector<TextDetectionBox> b2 = {{0.2f, 0.2f, 0.2f, 0.1f, 0.85f}};

	constexpr uint64_t kMs = 1000000ULL;
	hold.update(100ULL * kMs, m1, b1);
	hold.update(133ULL * kMs, m2, b2);

	// At t=150ms (within 250ms union window), both m1 and m2 pixels must be present.
	TextMaskBuffer out_m;
	std::vector<TextDetectionBox> out_b;
	CHECK(hold.resolve(150ULL * kMs, 500, out_m, out_b));
	CHECK(out_m.data[1 * 8 + 1] == 255);
	CHECK(out_m.data[2 * 8 + 2] == 255);
	CHECK(out_b.size() == 1);

	// Empty update does not erase held mask immediately.
	TextMaskBuffer empty;
	empty.width = 8;
	empty.height = 8;
	empty.data.assign(64, 0);
	hold.update(200ULL * kMs, empty, {});
	CHECK(hold.resolve(400ULL * kMs, 500, out_m, out_b));
	CHECK(out_m.data[2 * 8 + 2] == 255);

	// Past hold_ms (133 + 500 = 633ms), mask expires cleanly.
	CHECK(!hold.resolve(700ULL * kMs, 500, out_m, out_b));
	CHECK(!out_m.valid());
}

void test_lookahead_text_union()
{
	std::printf("[test] LookaheadRing [t..t+L] text mask union...\n");

	LookaheadConfig cfg{};
	cfg.target_delay_ms = 67; // 2 frames @ 30 fps
	cfg.fps = 30.0f;
	cfg.frame_width = 640;
	cfg.frame_height = 360;
	cfg.lookahead_union = true;
	cfg.fail_closed_on_missing = true;

	LookaheadRing ring(cfg);
	CHECK(!ring.is_bypassed());
	CHECK(ring.effective_delay_frames() == 2);

	constexpr uint64_t kStep = 33333333ULL;
	const auto p1 = ring.push_frame(1ULL * kStep);
	const auto p2 = ring.push_frame(2ULL * kStep);
	const auto p3 = ring.push_frame(3ULL * kStep);

	TextMaskBuffer m1;
	m1.width = 8;
	m1.height = 8;
	m1.data.assign(64, 0);
	m1.data[1 * 8 + 1] = 255;

	TextMaskBuffer m2;
	m2.width = 8;
	m2.height = 8;
	m2.data.assign(64, 0);
	m2.data[5 * 8 + 5] = 255;

	ring.submit_detection(p1.frame_id, {}, m1, {{0.1f, 0.1f, 0.1f, 0.1f, 0.9f}});
	ring.submit_detection(p2.frame_id, {}, m2, {{0.6f, 0.6f, 0.1f, 0.1f, 0.8f}});
	ring.submit_detection(p3.frame_id, {}, TextMaskBuffer{}, {});

	const LookaheadReleaseDecision dec = ring.pop_release();
	CHECK(dec.ready);
	CHECK(!dec.fail_closed);
	CHECK(dec.frame_id == p1.frame_id);
	CHECK(dec.text_mask.valid());
	// Both frame 1 and future frame 2 text pixels must be unioned onto releasing frame 1!
	CHECK(dec.text_mask.data[1 * 8 + 1] == 255);
	CHECK(dec.text_mask.data[5 * 8 + 5] == 255);
	CHECK(dec.text_boxes.size() == 2);
}

void draw_block_rect(std::vector<uint8_t> &rgba, int w, int h, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g,
		     uint8_t b)
{
	x0 = std::max(0, x0);
	y0 = std::max(0, y0);
	x1 = std::min(w, x1);
	y1 = std::min(h, y1);
	for (int y = y0; y < y1; ++y) {
		for (int x = x0; x < x1; ++x) {
			uint8_t *p = &rgba[(static_cast<size_t>(y) * w + x) * 4];
			p[0] = r;
			p[1] = g;
			p[2] = b;
			p[3] = 255;
		}
	}
}

// Draws crisp 5x7 bitmap text onto an RGBA buffer for live ONNX DBNet verification.
void draw_text_banner(std::vector<uint8_t> &rgba, int w, int h)
{
	// White background
	std::fill(rgba.begin(), rgba.end(), 255);
	// Simple 5x7 glyphs for "STOP 1234"
	static constexpr const char *kGlyphs[9][7] = {
		// S
		{" ### ", "#   #", "#    ", " ### ", "    #", "#   #", " ### "},
		// T
		{"#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  "},
		// O
		{" ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "},
		// P
		{"#### ", "#   #", "#   #", "#### ", "#    ", "#    ", "#    "},
		// space
		{"     ", "     ", "     ", "     ", "     ", "     ", "     "},
		// 1
		{"  #  ", " ##  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "},
		// 2
		{" ### ", "#   #", "    #", "  ## ", " #   ", "#    ", "#####"},
		// 3
		{" ### ", "#   #", "    #", "  ## ", "    #", "#   #", " ### "},
		// 4
		{"#   #", "#   #", "#   #", "#####", "    #", "    #", "    #"},
	};

	const int scale = 8;
	const int start_x = 80;
	const int start_y = 140;
	for (int g = 0; g < 9; ++g) {
		const int gx = start_x + g * (6 * scale);
		for (int row = 0; row < 7; ++row) {
			for (int col = 0; col < 5; ++col) {
				if (kGlyphs[g][row][col] == '#') {
					draw_block_rect(rgba, w, h, gx + col * scale, start_y + row * scale,
							gx + (col + 1) * scale, start_y + (row + 1) * scale, 15, 15,
							15);
				}
			}
		}
	}
}

void test_live_onnx(const std::string &ort_lib, const std::string &model_path)
{
	std::printf("[test] Live ONNX DBNet inference (%s)...\n", model_path.c_str());

	TextDetectorOptions opts{};
	opts.use_gpu = false; // CPU for deterministic sandbox test
	opts.input_long_side = 640;
	opts.prob_threshold = 0.25f;
	opts.mask_padding = 0.25f;

	std::string err;
	auto det = OnnxTextDetector::create(ort_lib, model_path, opts, err);
	if (!det)
		std::fprintf(stderr, "OnnxTextDetector::create error: %s\n", err.c_str());
	CHECK(det != nullptr);
	if (!det)
		return;

	std::printf("  provider=%s dynamic=%d\n", det->active_provider().c_str(), det->has_dynamic_input_shape() ? 1 : 0);
	CHECK(!det->active_provider().empty());

	const int w = 640;
	const int h = 360;
	std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4, 255);
	draw_text_banner(rgba, w, h);

	TextDetectionResult res{};
	const bool ok = det->detect(rgba.data(), w, h, res, err);
	if (!ok)
		std::fprintf(stderr, "OnnxTextDetector::detect error: %s\n", err.c_str());
	CHECK(ok);
	CHECK(res.mask.valid());

	size_t nonzero = 0;
	for (uint8_t v : res.mask.data) {
		if (v > 0)
			++nonzero;
	}
	std::printf("  detected boxes=%zu mask=%dx%d nonzero_px=%zu\n", res.boxes.size(), res.mask.width,
		    res.mask.height, nonzero);
	CHECK(nonzero > 0);
	CHECK(!res.boxes.empty());
}

} // namespace

int main(int argc, char **argv)
{
	test_letterbox();
	test_preprocess_nchw();
	test_dilate_r8_mask();
	test_decode_probability_map();
	test_union_r8_masks();
	test_union_r8_masks_downscale();
	test_text_min_hold();
	test_temporal_hold();
	test_lookahead_text_union();

	if (argc >= 4 && std::strcmp(argv[1], "--live") == 0) {
		test_live_onnx(argv[2], argv[3]);
	}

	if (g_failures == 0) {
		std::printf("ALL TEXT DETECTOR TESTS PASSED\n");
		return 0;
	}
	std::fprintf(stderr, "TEXT DETECTOR TESTS FAILED: %d failure(s)\n", g_failures);
	return 1;
}
