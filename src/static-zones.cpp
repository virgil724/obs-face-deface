#include "static-zones.hpp"

#include <algorithm>
#include <cmath>

namespace {

float clamp01(float v)
{
	if (!std::isfinite(v))
		return 0.0f;
	return std::clamp(v, 0.0f, 1.0f);
}

} // namespace

StaticZone StaticZone::clamped() const
{
	StaticZone out{};
	out.enabled = enabled;
	out.x = clamp01(x);
	out.y = clamp01(y);
	out.w = std::min(clamp01(w), 1.0f - out.x);
	out.h = std::min(clamp01(h), 1.0f - out.y);
	return out;
}

bool StaticZone::is_active() const
{
	const StaticZone c = clamped();
	return c.enabled && c.w > 0.0f && c.h > 0.0f;
}

StaticMaskImageConfig StaticMaskImageConfig::clamped() const
{
	StaticMaskImageConfig out = *this;
	out.alpha_threshold = clamp01(alpha_threshold);
	return out;
}

bool StaticMaskImageConfig::is_active() const
{
	return enabled && !file_path.empty();
}

void StaticZonesConfig::set_zone(size_t index, const StaticZone &zone)
{
	if (index >= kMaxStaticZones)
		return;
	zones_[index] = zone.clamped();
}

StaticZone StaticZonesConfig::zone(size_t index) const
{
	if (index >= kMaxStaticZones)
		return {};
	return zones_[index];
}

void StaticZonesConfig::clear_zones()
{
	zones_.fill(StaticZone{});
}

void StaticZonesConfig::set_mask_image(const StaticMaskImageConfig &image)
{
	mask_image_ = image.clamped();
}

bool StaticZonesConfig::has_active_zones() const
{
	for (const StaticZone &z : zones_) {
		if (z.is_active())
			return true;
	}
	return false;
}

bool StaticZonesConfig::has_active_mask_image() const
{
	return mask_image_.is_active();
}

bool StaticZonesConfig::has_any_active() const
{
	return has_active_zones() || has_active_mask_image();
}

size_t StaticZonesConfig::active_zone_count() const
{
	size_t count = 0;
	for (const StaticZone &z : zones_) {
		if (z.is_active())
			++count;
	}
	return count;
}

PixelRect StaticZonesConfig::zone_to_pixels(size_t index, uint32_t target_width, uint32_t target_height) const
{
	if (index >= kMaxStaticZones || target_width == 0 || target_height == 0)
		return {};
	const StaticZone z = zones_[index].clamped();
	if (!z.enabled || z.w <= 0.0f || z.h <= 0.0f)
		return {};

	const float fw = static_cast<float>(target_width);
	const float fh = static_cast<float>(target_height);

	// Outward rounding (floor on min edge, ceil on max edge) guarantees full
	// coverage of the configured normalized region.
	const uint32_t x0 = std::min(static_cast<uint32_t>(std::floor(z.x * fw)), target_width);
	const uint32_t y0 = std::min(static_cast<uint32_t>(std::floor(z.y * fh)), target_height);
	const uint32_t x1 = std::min(static_cast<uint32_t>(std::ceil((z.x + z.w) * fw)), target_width);
	const uint32_t y1 = std::min(static_cast<uint32_t>(std::ceil((z.y + z.h) * fh)), target_height);

	if (x1 <= x0 || y1 <= y0)
		return {};
	return {x0, y0, x1 - x0, y1 - y0};
}

std::vector<PixelRect> StaticZonesConfig::active_pixel_rects(uint32_t target_width, uint32_t target_height) const
{
	std::vector<PixelRect> rects;
	rects.reserve(kMaxStaticZones);
	for_each_render_rect(target_width, target_height, [&](const PixelRect &r) { rects.push_back(r); });
	return rects;
}

PackedStaticZoneUniforms StaticZonesConfig::pack_uniforms() const
{
	PackedStaticZoneUniforms packed{};
	for (size_t i = 0; i < kMaxStaticZones; ++i) {
		const StaticZone z = zones_[i].clamped();
		if (z.enabled && z.w > 0.0f && z.h > 0.0f) {
			packed.rects[i] = {z.x, z.y, z.x + z.w, z.y + z.h};
			++packed.active_count;
		} else {
			packed.rects[i] = {0.0f, 0.0f, 0.0f, 0.0f};
		}
	}
	return packed;
}

void StaticZonesConfig::rasterize_zones_union(uint8_t *dst_mask, uint32_t width, uint32_t height,
					      uint32_t stride) const
{
	if (!dst_mask || width == 0 || height == 0)
		return;
	if (stride == 0)
		stride = width;
	if (stride < width)
		return;

	for_each_render_rect(width, height, [&](const PixelRect &r) {
		for (uint32_t y = r.y; y < r.y + r.h; ++y) {
			uint8_t *row = dst_mask + static_cast<size_t>(y) * stride;
			std::fill(row + r.x, row + r.x + r.w, static_cast<uint8_t>(255));
		}
	});
}

void StaticZonesConfig::union_rgba_mask_image(uint8_t *dst_mask, uint32_t dst_width, uint32_t dst_height,
					      uint32_t dst_stride, const uint8_t *src_rgba, uint32_t src_width,
					      uint32_t src_height, uint32_t src_stride,
					      const StaticMaskImageConfig &cfg)
{
	if (!cfg.enabled || !dst_mask || !src_rgba || dst_width == 0 || dst_height == 0 || src_width == 0 ||
	    src_height == 0)
		return;
	if (dst_stride == 0)
		dst_stride = dst_width;
	if (src_stride == 0)
		src_stride = src_width * 4u;
	if (dst_stride < dst_width || src_stride < src_width * 4u)
		return;

	const StaticMaskImageConfig c = cfg.clamped();
	const uint8_t thresh = static_cast<uint8_t>(std::lround(c.alpha_threshold * 255.0f));

	for (uint32_t dy = 0; dy < dst_height; ++dy) {
		const uint32_t sy = std::min((dy * src_height) / dst_height, src_height - 1u);
		const uint8_t *src_row = src_rgba + static_cast<size_t>(sy) * src_stride;
		uint8_t *dst_row = dst_mask + static_cast<size_t>(dy) * dst_stride;

		for (uint32_t dx = 0; dx < dst_width; ++dx) {
			const uint32_t sx = std::min((dx * src_width) / dst_width, src_width - 1u);
			const uint8_t *px = src_row + static_cast<size_t>(sx) * 4u;

			uint8_t sample = 0;
			if (c.use_alpha_channel) {
				sample = px[3];
			} else {
				const uint32_t y = 77u * px[0] + 150u * px[1] + 29u * px[2];
				sample = static_cast<uint8_t>(y >> 8);
			}

			if (c.invert)
				sample = static_cast<uint8_t>(255u - sample);

			const uint8_t val = sample >= thresh ? sample : 0u;
			if (val > dst_row[dx])
				dst_row[dx] = val;
		}
	}
}
