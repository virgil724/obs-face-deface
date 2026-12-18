/*
 * Pure C++20 ROI-scoped RGBA frame anonymizer for the standalone deface-relay.
 *
 * Uses the exact face_circle() geometry and adaptive privacy floors from
 * src/mask-geometry.hpp (including profile_risk widening) and supports
 * StaticZonesConfig exclusion rectangles plus sub-millisecond full-frame
 * cover-all / panic blackout.
 */

#pragma once

#include "mask-geometry.hpp"
#include "static-zones.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace relay {

enum class MaskStyle : int {
	Blur = 0,
	Pixelate = 1,
	Solid = 2,
	SolidCore = 3,
};

enum class CoverAllStyle : int {
	Solid = 0,
	FastBlur = 1,
};

struct RgbaColor {
	uint8_t r = 0;
	uint8_t g = 0;
	uint8_t b = 0;
	uint8_t a = 255;
};

struct MaskConfig {
	MaskStyle style = MaskStyle::Blur;
	float strength = 1.0f;
	float mask_scale = 1.0f;
	bool adaptive_floor = true;
	RgbaColor solid_color{0, 0, 0, 255};
	// Inner opaque core threshold in [0.1, 0.95] for SolidCore (center inside
	// inner_radius is always 100% opaque, fading smoothly to outer_radius).
	float core_threshold = 0.45f;
	CoverAllStyle cover_all_style = CoverAllStyle::Solid;
	RgbaColor panic_color{0, 0, 0, 255};
};

const char *mask_style_name(MaskStyle style);
bool parse_mask_style(std::string_view text, MaskStyle &out);

class FrameMasker {
public:
	// Applies face masks, optional static exclusion zones, and optional DBNet
	// text raster mask in-place on an RGBA frame (stride_bytes == 0 implies width * 4).
	void apply(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
		   const std::vector<TrackedFace> &faces, const MaskConfig &cfg,
		   const StaticZonesConfig *static_zones = nullptr,
		   const TextMaskBuffer *text_mask = nullptr);

	// Covers the entire frame (panic blackout or fail-closed protection).
	// Solid fill and 4x-downsampled fast blur both run in < 1 ms at 1080p.
	void apply_cover_all(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
			     const MaskConfig &cfg);

private:
	void blur_roi_into_scratch(const uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
				   int x0, int y0, int x1, int y1, float sigma, int &out_w, int &out_h, int &out_scale);

	void apply_face_blur(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
			     const FaceCircle &circle, float sigma);
	void apply_face_pixelate(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
				 const FaceCircle &circle, int block_px);
	void apply_face_solid(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
			      const FaceCircle &circle, const RgbaColor &color);
	void apply_face_solid_core(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
				   const FaceCircle &circle, const RgbaColor &color, float core_threshold);

	void apply_static_rect(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
			       const PixelRect &rect, const MaskConfig &cfg, float sigma, int block_px);
	void apply_text_mask(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
			     const TextMaskBuffer &text_mask, const MaskConfig &cfg, float sigma, int block_px);

	void box_blur_3pass_rgba(uint8_t *buf, int w, int h, int radius);

	// Reusable scratch buffers (zero per-frame heap churn in steady state).
	std::vector<uint8_t> roi_buf_;
	std::vector<uint8_t> tmp_buf_;
	std::vector<uint8_t> down_buf_;
	std::vector<int32_t> col_acc_;
};

} // namespace relay
