/*
 * Static Exclusion Zones and optional static PNG alpha mask configuration.
 *
 * Allows permanently masking fixed scene regions (mirrors, glossy monitors,
 * whiteboards, framed photos, windows) via up to 4 normalized rectangles and/or
 * an external static PNG mask texture, combined as max(dynamic_mask, static_mask)
 * inside the filter's mask render target.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

constexpr size_t kMaxStaticZones = 4;

// Normalized top-left rectangle in [0, 1] x [0, 1].
struct StaticZone {
	bool enabled = false;
	float x = 0.0f;
	float y = 0.0f;
	float w = 0.0f;
	float h = 0.0f;

	// Returns a validated copy with NaN/Inf sanitized and coordinates clamped
	// inside [0, 1] with x + w <= 1 and y + h <= 1.
	StaticZone clamped() const;

	// True when enabled and has strictly positive area after clamping.
	bool is_active() const;
};

struct PixelRect {
	uint32_t x = 0;
	uint32_t y = 0;
	uint32_t w = 0;
	uint32_t h = 0;

	bool empty() const { return w == 0 || h == 0; }
};

struct StaticMaskImageConfig {
	bool enabled = false;
	std::string file_path; // UTF-8 path to static PNG mask
	// Normalized threshold [0, 1] above which a pixel is masked.
	float alpha_threshold = 0.05f;
	// When true, uses the PNG alpha channel; when false, uses RGB luminance.
	bool use_alpha_channel = true;
	// Optionally invert mask polarity.
	bool invert = false;

	StaticMaskImageConfig clamped() const;
	bool is_active() const;
};

// Packed normalized (x0, y0, x1, y1) rectangles ready for shader uniforms
// zone_rect_0 .. zone_rect_3. Inactive zones pack to (0, 0, 0, 0).
struct PackedStaticZoneUniforms {
	std::array<std::array<float, 4>, kMaxStaticZones> rects{};
	uint32_t active_count = 0;
};

class StaticZonesConfig {
public:
	void set_zone(size_t index, const StaticZone &zone);
	StaticZone zone(size_t index) const;
	const std::array<StaticZone, kMaxStaticZones> &zones() const { return zones_; }

	void clear_zones();

	void set_mask_image(const StaticMaskImageConfig &image);
	const StaticMaskImageConfig &mask_image() const { return mask_image_; }

	bool has_active_zones() const;
	bool has_active_mask_image() const;
	bool has_any_active() const;
	size_t active_zone_count() const;

	// Converts zone `index` to pixel coordinates in a target of size
	// (target_width, target_height). Uses outward floor/ceil rounding so a
	// static privacy zone never under-covers by 1px due to truncation.
	PixelRect zone_to_pixels(size_t index, uint32_t target_width, uint32_t target_height) const;

	std::vector<PixelRect> active_pixel_rects(uint32_t target_width, uint32_t target_height) const;

	// Packs all active zones into normalized (x0, y0, x1, y1) uniforms for
	// GPU union in `PSStaticZonesUnion`.
	PackedStaticZoneUniforms pack_uniforms() const;

	// Clean adapter for OBS `mask_render`: calls `draw_rect(const PixelRect &)`
	// for every active zone so the filter can paint solid 1.0 quads (which
	// equals max(dynamic_mask, 1.0)) onto `mask_render`.
	template<typename DrawRectFn>
	void for_each_render_rect(uint32_t target_width, uint32_t target_height, DrawRectFn &&draw_rect) const
	{
		if (target_width == 0 || target_height == 0)
			return;
		for (size_t i = 0; i < kMaxStaticZones; ++i) {
			const PixelRect r = zone_to_pixels(i, target_width, target_height);
			if (!r.empty())
				draw_rect(r);
		}
	}

	// CPU reference union: dst[p] = max(dst[p], zone_mask[p]) in [0, 255].
	void rasterize_zones_union(uint8_t *dst_mask, uint32_t width, uint32_t height, uint32_t stride = 0) const;

	// CPU reference union for an external RGBA static PNG mask image:
	// dst[p] = max(dst[p], static_png_mask[p]) in [0, 255].
	static void union_rgba_mask_image(uint8_t *dst_mask, uint32_t dst_width, uint32_t dst_height,
					  uint32_t dst_stride, const uint8_t *src_rgba, uint32_t src_width,
					  uint32_t src_height, uint32_t src_stride, const StaticMaskImageConfig &cfg);

private:
	std::array<StaticZone, kMaxStaticZones> zones_{};
	StaticMaskImageConfig mask_image_{};
};
