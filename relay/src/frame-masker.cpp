#include "frame-masker.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <string>

namespace relay {
namespace {

inline float clamp_finite(float value, float lo, float hi, float fallback)
{
	return std::isfinite(value) ? std::clamp(value, lo, hi) : fallback;
}

inline uint8_t blend_u8(uint8_t src, uint8_t dst, float alpha)
{
	const float out = static_cast<float>(src) + (static_cast<float>(dst) - static_cast<float>(src)) * alpha;
	return static_cast<uint8_t>(std::clamp(static_cast<int>(out + 0.5f), 0, 255));
}

inline float smoothstep01(float t)
{
	t = std::clamp(t, 0.0f, 1.0f);
	return t * t * (3.0f - 2.0f * t);
}

inline float radial_alpha(float dx, float dy, float inner_r, float outer_r)
{
	const float dist_sq = dx * dx + dy * dy;
	if (dist_sq <= inner_r * inner_r)
		return 1.0f;
	if (dist_sq >= outer_r * outer_r)
		return 0.0f;
	const float dist = std::sqrt(dist_sq);
	const float span = std::max(outer_r - inner_r, 1e-4f);
	return smoothstep01((outer_r - dist) / span);
}

inline int box_radius_for_sigma(float sigma)
{
	if (sigma <= 0.5f)
		return 1;
	// 3-pass box blur variance = 3 * ((2r + 1)^2 - 1) / 12 = r(r + 1) ≈ sigma^2.
	const float ideal_w = std::sqrt(4.0f * sigma * sigma + 1.0f);
	int r = static_cast<int>(std::floor((ideal_w - 1.0f) * 0.5f + 0.5f));
	return std::max(r, 1);
}

template <bool UseRecip>
inline uint8_t div_box_acc(int32_t acc, int half, int diam, uint64_t recip)
{
	if constexpr (UseRecip) {
		return static_cast<uint8_t>((static_cast<uint64_t>(acc + half) * recip) >> 32);
	} else {
		return static_cast<uint8_t>((acc + half) / diam);
	}
}

template <bool UseRecip>
void box_blur_h_rgba_impl(const uint8_t *src, uint8_t *dst, int w, int h, int radius, int diam, uint64_t recip)
{
	const int half = diam / 2;
	const size_t stride = static_cast<size_t>(w) * 4;
	const int init_weight = radius + 1;

	for (int y = 0; y < h; ++y) {
		const uint8_t *row_in = src + static_cast<size_t>(y) * stride;
		uint8_t *row_out = dst + static_cast<size_t>(y) * stride;

		int32_t acc_r = static_cast<int32_t>(row_in[0]) * init_weight;
		int32_t acc_g = static_cast<int32_t>(row_in[1]) * init_weight;
		int32_t acc_b = static_cast<int32_t>(row_in[2]) * init_weight;
		int32_t acc_a = static_cast<int32_t>(row_in[3]) * init_weight;

		for (int k = 1; k <= radius; ++k) {
			const int sx = std::min(k, w - 1);
			const uint8_t *p = row_in + static_cast<size_t>(sx) * 4;
			acc_r += p[0];
			acc_g += p[1];
			acc_b += p[2];
			acc_a += p[3];
		}

		if (w > diam) {
			const uint8_t *first_px = row_in;
			const uint8_t *last_px = row_in + static_cast<size_t>(w - 1) * 4;

			// Left boundary: x - radius <= 0 (left_x = 0), x + radius + 1 < w.
			for (int x = 0; x < radius; ++x) {
				uint8_t *out = row_out + static_cast<size_t>(x) * 4;
				out[0] = div_box_acc<UseRecip>(acc_r, half, diam, recip);
				out[1] = div_box_acc<UseRecip>(acc_g, half, diam, recip);
				out[2] = div_box_acc<UseRecip>(acc_b, half, diam, recip);
				out[3] = div_box_acc<UseRecip>(acc_a, half, diam, recip);

				const uint8_t *pr = row_in + static_cast<size_t>(x + radius + 1) * 4;
				acc_r += static_cast<int32_t>(pr[0]) - static_cast<int32_t>(first_px[0]);
				acc_g += static_cast<int32_t>(pr[1]) - static_cast<int32_t>(first_px[1]);
				acc_b += static_cast<int32_t>(pr[2]) - static_cast<int32_t>(first_px[2]);
				acc_a += static_cast<int32_t>(pr[3]) - static_cast<int32_t>(first_px[3]);
			}

			// Interior: both x - radius and x + radius + 1 are strictly in [0, w - 1].
			const int interior_end = w - radius - 1;
			for (int x = radius; x < interior_end; ++x) {
				uint8_t *out = row_out + static_cast<size_t>(x) * 4;
				out[0] = div_box_acc<UseRecip>(acc_r, half, diam, recip);
				out[1] = div_box_acc<UseRecip>(acc_g, half, diam, recip);
				out[2] = div_box_acc<UseRecip>(acc_b, half, diam, recip);
				out[3] = div_box_acc<UseRecip>(acc_a, half, diam, recip);

				const uint8_t *pl = row_in + static_cast<size_t>(x - radius) * 4;
				const uint8_t *pr = row_in + static_cast<size_t>(x + radius + 1) * 4;
				acc_r += static_cast<int32_t>(pr[0]) - static_cast<int32_t>(pl[0]);
				acc_g += static_cast<int32_t>(pr[1]) - static_cast<int32_t>(pl[1]);
				acc_b += static_cast<int32_t>(pr[2]) - static_cast<int32_t>(pl[2]);
				acc_a += static_cast<int32_t>(pr[3]) - static_cast<int32_t>(pl[3]);
			}

			// Right boundary: x - radius >= 0, x + radius + 1 >= w (right_x = w - 1).
			for (int x = interior_end; x < w; ++x) {
				uint8_t *out = row_out + static_cast<size_t>(x) * 4;
				out[0] = div_box_acc<UseRecip>(acc_r, half, diam, recip);
				out[1] = div_box_acc<UseRecip>(acc_g, half, diam, recip);
				out[2] = div_box_acc<UseRecip>(acc_b, half, diam, recip);
				out[3] = div_box_acc<UseRecip>(acc_a, half, diam, recip);

				const uint8_t *pl = row_in + static_cast<size_t>(x - radius) * 4;
				acc_r += static_cast<int32_t>(last_px[0]) - static_cast<int32_t>(pl[0]);
				acc_g += static_cast<int32_t>(last_px[1]) - static_cast<int32_t>(pl[1]);
				acc_b += static_cast<int32_t>(last_px[2]) - static_cast<int32_t>(pl[2]);
				acc_a += static_cast<int32_t>(last_px[3]) - static_cast<int32_t>(pl[3]);
			}
		} else {
			for (int x = 0; x < w; ++x) {
				uint8_t *out = row_out + static_cast<size_t>(x) * 4;
				out[0] = div_box_acc<UseRecip>(acc_r, half, diam, recip);
				out[1] = div_box_acc<UseRecip>(acc_g, half, diam, recip);
				out[2] = div_box_acc<UseRecip>(acc_b, half, diam, recip);
				out[3] = div_box_acc<UseRecip>(acc_a, half, diam, recip);

				const int left_x = std::clamp(x - radius, 0, w - 1);
				const int right_x = std::clamp(x + radius + 1, 0, w - 1);
				const uint8_t *pl = row_in + static_cast<size_t>(left_x) * 4;
				const uint8_t *pr = row_in + static_cast<size_t>(right_x) * 4;
				acc_r += static_cast<int32_t>(pr[0]) - static_cast<int32_t>(pl[0]);
				acc_g += static_cast<int32_t>(pr[1]) - static_cast<int32_t>(pl[1]);
				acc_b += static_cast<int32_t>(pr[2]) - static_cast<int32_t>(pl[2]);
				acc_a += static_cast<int32_t>(pr[3]) - static_cast<int32_t>(pl[3]);
			}
		}
	}
}

void box_blur_h_rgba(const uint8_t *src, uint8_t *dst, int w, int h, int radius)
{
	const int diam = radius * 2 + 1;
	if (diam < 4096) {
		const uint64_t recip = ((1ULL << 32) + static_cast<uint64_t>(diam) - 1ULL) / static_cast<uint64_t>(diam);
		box_blur_h_rgba_impl<true>(src, dst, w, h, radius, diam, recip);
	} else {
		box_blur_h_rgba_impl<false>(src, dst, w, h, radius, diam, 0ULL);
	}
}

template <bool UseRecip>
void box_blur_v_rgba_impl(const uint8_t *src, uint8_t *dst, int w, int h, int radius, int diam, uint64_t recip,
			  int32_t *col_acc)
{
	const int half = diam / 2;
	const size_t stride = static_cast<size_t>(w) * 4;
	const int32_t init_weight = radius + 1;

	// Seed column accumulators for y = 0 sequentially in row-major order.
	const uint8_t *row0 = src;
	for (size_t i = 0; i < stride; ++i) {
		col_acc[i] = static_cast<int32_t>(row0[i]) * init_weight;
	}
	for (int k = 1; k <= radius; ++k) {
		const int sy = std::min(k, h - 1);
		const uint8_t *row_k = src + static_cast<size_t>(sy) * stride;
		for (size_t i = 0; i < stride; ++i) {
			col_acc[i] += static_cast<int32_t>(row_k[i]);
		}
	}

	// Row-major vertical pass: contiguous inner loop across w * 4 channel bytes.
	for (int y = 0; y < h; ++y) {
		const int top_y = std::clamp(y - radius, 0, h - 1);
		const int bot_y = std::clamp(y + radius + 1, 0, h - 1);
		const uint8_t *top_row = src + static_cast<size_t>(top_y) * stride;
		const uint8_t *bot_row = src + static_cast<size_t>(bot_y) * stride;
		uint8_t *out_row = dst + static_cast<size_t>(y) * stride;

		for (size_t i = 0; i < stride; ++i) {
			const int32_t acc = col_acc[i];
			out_row[i] = div_box_acc<UseRecip>(acc, half, diam, recip);
			col_acc[i] = acc + static_cast<int32_t>(bot_row[i]) - static_cast<int32_t>(top_row[i]);
		}
	}
}

void box_blur_v_rgba(const uint8_t *src, uint8_t *dst, int w, int h, int radius, int32_t *col_acc)
{
	const int diam = radius * 2 + 1;
	if (diam < 4096) {
		const uint64_t recip = ((1ULL << 32) + static_cast<uint64_t>(diam) - 1ULL) / static_cast<uint64_t>(diam);
		box_blur_v_rgba_impl<true>(src, dst, w, h, radius, diam, recip, col_acc);
	} else {
		box_blur_v_rgba_impl<false>(src, dst, w, h, radius, diam, 0ULL, col_acc);
	}
}

void sample_bilinear_rgba(const uint8_t *buf, int w, int h, float fx, float fy, uint8_t out[4])
{
	fx = std::clamp(fx, 0.0f, static_cast<float>(w - 1));
	fy = std::clamp(fy, 0.0f, static_cast<float>(h - 1));
	const int x0 = static_cast<int>(fx);
	const int y0 = static_cast<int>(fy);
	const int x1 = std::min(x0 + 1, w - 1);
	const int y1 = std::min(y0 + 1, h - 1);
	const float tx = fx - static_cast<float>(x0);
	const float ty = fy - static_cast<float>(y0);

	const size_t stride = static_cast<size_t>(w) * 4;
	const uint8_t *p00 = buf + static_cast<size_t>(y0) * stride + static_cast<size_t>(x0) * 4;
	const uint8_t *p10 = buf + static_cast<size_t>(y0) * stride + static_cast<size_t>(x1) * 4;
	const uint8_t *p01 = buf + static_cast<size_t>(y1) * stride + static_cast<size_t>(x0) * 4;
	const uint8_t *p11 = buf + static_cast<size_t>(y1) * stride + static_cast<size_t>(x1) * 4;

	const float w00 = (1.0f - tx) * (1.0f - ty);
	const float w10 = tx * (1.0f - ty);
	const float w01 = (1.0f - tx) * ty;
	const float w11 = tx * ty;

	for (int c = 0; c < 4; ++c) {
		const float v = p00[c] * w00 + p10[c] * w10 + p01[c] * w01 + p11[c] * w11;
		out[c] = static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
	}
}

float sample_bilinear_r8(const uint8_t *buf, int w, int h, float fx, float fy)
{
	fx = std::clamp(fx, 0.0f, static_cast<float>(w - 1));
	fy = std::clamp(fy, 0.0f, static_cast<float>(h - 1));
	const int x0 = static_cast<int>(fx);
	const int y0 = static_cast<int>(fy);
	const int x1 = std::min(x0 + 1, w - 1);
	const int y1 = std::min(y0 + 1, h - 1);
	const float tx = fx - static_cast<float>(x0);
	const float ty = fy - static_cast<float>(y0);

	const float v00 = static_cast<float>(buf[static_cast<size_t>(y0) * static_cast<size_t>(w) + static_cast<size_t>(x0)]);
	const float v10 = static_cast<float>(buf[static_cast<size_t>(y0) * static_cast<size_t>(w) + static_cast<size_t>(x1)]);
	const float v01 = static_cast<float>(buf[static_cast<size_t>(y1) * static_cast<size_t>(w) + static_cast<size_t>(x0)]);
	const float v11 = static_cast<float>(buf[static_cast<size_t>(y1) * static_cast<size_t>(w) + static_cast<size_t>(x1)]);

	const float top = v00 + (v10 - v00) * tx;
	const float bot = v01 + (v11 - v01) * tx;
	return (top + (bot - top) * ty) / 255.0f;
}

} // namespace

const char *mask_style_name(MaskStyle style)
{
	switch (style) {
	case MaskStyle::Blur:
		return "blur";
	case MaskStyle::Pixelate:
		return "pixelate";
	case MaskStyle::Solid:
		return "solid";
	case MaskStyle::SolidCore:
		return "solid_core";
	default:
		return "blur";
	}
}

bool parse_mask_style(std::string_view text, MaskStyle &out)
{
	std::string lower;
	lower.reserve(text.size());
	for (char ch : text)
		lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));

	if (lower == "blur") {
		out = MaskStyle::Blur;
		return true;
	}
	if (lower == "pixelate" || lower == "pixellate" || lower == "mosaic") {
		out = MaskStyle::Pixelate;
		return true;
	}
	if (lower == "solid") {
		out = MaskStyle::Solid;
		return true;
	}
	if (lower == "solid_core" || lower == "solid-core" || lower == "solidcore") {
		out = MaskStyle::SolidCore;
		return true;
	}
	return false;
}

void FrameMasker::box_blur_3pass_rgba(uint8_t *buf, int w, int h, int radius)
{
	if (!buf || w <= 0 || h <= 0 || radius <= 0)
		return;
	const size_t stride = static_cast<size_t>(w) * 4;
	const size_t bytes = stride * static_cast<size_t>(h);
	if (tmp_buf_.size() < bytes)
		tmp_buf_.resize(bytes);
	if (col_acc_.size() < stride)
		col_acc_.resize(stride);

	for (int pass = 0; pass < 3; ++pass) {
		box_blur_h_rgba(buf, tmp_buf_.data(), w, h, radius);
		box_blur_v_rgba(tmp_buf_.data(), buf, w, h, radius, col_acc_.data());
	}
}

void FrameMasker::blur_roi_into_scratch(const uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
					int x0, int y0, int x1, int y1, float sigma, int &out_w, int &out_h,
					int &out_scale)
{
	const int roi_w = x1 - x0;
	const int roi_h = y1 - y0;
	int scale = 1;
	if (sigma >= 32.0f && roi_w >= 16 && roi_h >= 16)
		scale = 4;
	else if (sigma >= 14.0f && roi_w >= 8 && roi_h >= 8)
		scale = 2;

	const int sw = std::max(1, (roi_w + scale - 1) / scale);
	const int sh = std::max(1, (roi_h + scale - 1) / scale);
	const size_t bytes = static_cast<size_t>(sw) * static_cast<size_t>(sh) * 4;
	if (roi_buf_.size() < bytes)
		roi_buf_.resize(bytes);

	if (scale == 1) {
		for (int y = 0; y < roi_h; ++y) {
			const uint8_t *src_row =
				rgba + static_cast<size_t>(y0 + y) * stride_bytes + static_cast<size_t>(x0) * 4;
			uint8_t *dst_row = roi_buf_.data() + static_cast<size_t>(y) * static_cast<size_t>(roi_w) * 4;
			std::memcpy(dst_row, src_row, static_cast<size_t>(roi_w) * 4);
		}
	} else {
		for (int dy = 0; dy < sh; ++dy) {
			const int sy_start = y0 + dy * scale;
			const int sy_end = std::min(sy_start + scale, static_cast<int>(height));
			uint8_t *dst_row = roi_buf_.data() + static_cast<size_t>(dy) * static_cast<size_t>(sw) * 4;
			for (int dx = 0; dx < sw; ++dx) {
				const int sx_start = x0 + dx * scale;
				const int sx_end = std::min(sx_start + scale, static_cast<int>(width));
				int r = 0, g = 0, b = 0, a = 0, count = 0;
				for (int sy = sy_start; sy < sy_end; ++sy) {
					const uint8_t *row = rgba + static_cast<size_t>(sy) * stride_bytes;
					for (int sx = sx_start; sx < sx_end; ++sx) {
						const uint8_t *p = row + static_cast<size_t>(sx) * 4;
						r += p[0];
						g += p[1];
						b += p[2];
						a += p[3];
						++count;
					}
				}
				if (count > 0) {
					uint8_t *out = dst_row + static_cast<size_t>(dx) * 4;
					out[0] = static_cast<uint8_t>(r / count);
					out[1] = static_cast<uint8_t>(g / count);
					out[2] = static_cast<uint8_t>(b / count);
					out[3] = static_cast<uint8_t>(a / count);
				}
			}
		}
	}

	const int radius = box_radius_for_sigma(sigma / static_cast<float>(scale));
	box_blur_3pass_rgba(roi_buf_.data(), sw, sh, radius);

	out_w = sw;
	out_h = sh;
	out_scale = scale;
}

void FrameMasker::apply_face_blur(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
				  const FaceCircle &circle, float sigma)
{
	if (circle.outer_radius <= 0.5f)
		return;

	const int cx0 = std::max(0, static_cast<int>(std::floor(circle.cx - circle.outer_radius)));
	const int cy0 = std::max(0, static_cast<int>(std::floor(circle.cy - circle.outer_radius)));
	const int cx1 = std::min(static_cast<int>(width), static_cast<int>(std::ceil(circle.cx + circle.outer_radius)) + 1);
	const int cy1 = std::min(static_cast<int>(height), static_cast<int>(std::ceil(circle.cy + circle.outer_radius)) + 1);
	if (cx0 >= cx1 || cy0 >= cy1)
		return;

	const int pad = std::clamp(static_cast<int>(std::ceil(sigma * 2.0f)), 4, 96);
	const int x0 = std::max(0, cx0 - pad);
	const int y0 = std::max(0, cy0 - pad);
	const int x1 = std::min(static_cast<int>(width), cx1 + pad);
	const int y1 = std::min(static_cast<int>(height), cy1 + pad);

	int sw = 0, sh = 0, scale = 1;
	blur_roi_into_scratch(rgba, width, height, stride_bytes, x0, y0, x1, y1, sigma, sw, sh, scale);

	const float inv_scale = 1.0f / static_cast<float>(scale);
	for (int y = cy0; y < cy1; ++y) {
		uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
		const float dy = static_cast<float>(y) + 0.5f - circle.cy;
		const float fy = (static_cast<float>(y - y0) + 0.5f) * inv_scale - 0.5f;
		for (int x = cx0; x < cx1; ++x) {
			const float dx = static_cast<float>(x) + 0.5f - circle.cx;
			const float alpha = radial_alpha(dx, dy, circle.inner_radius, circle.outer_radius);
			if (alpha <= 0.0f)
				continue;

			uint8_t blur_px[4];
			if (scale == 1) {
				const uint8_t *bp = roi_buf_.data() +
						    (static_cast<size_t>(y - y0) * static_cast<size_t>(sw) +
						     static_cast<size_t>(x - x0)) *
							    4;
				std::memcpy(blur_px, bp, 4);
			} else {
				const float fx = (static_cast<float>(x - x0) + 0.5f) * inv_scale - 0.5f;
				sample_bilinear_rgba(roi_buf_.data(), sw, sh, fx, fy, blur_px);
			}

			uint8_t *dst = row + static_cast<size_t>(x) * 4;
			if (alpha >= 0.999f) {
				dst[0] = blur_px[0];
				dst[1] = blur_px[1];
				dst[2] = blur_px[2];
			} else {
				dst[0] = blend_u8(dst[0], blur_px[0], alpha);
				dst[1] = blend_u8(dst[1], blur_px[1], alpha);
				dst[2] = blend_u8(dst[2], blur_px[2], alpha);
			}
		}
	}
}

void FrameMasker::apply_face_pixelate(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
				      const FaceCircle &circle, int block_px)
{
	if (circle.outer_radius <= 0.5f)
		return;
	block_px = std::max(block_px, 2);

	const int cx0 = std::max(0, static_cast<int>(std::floor(circle.cx - circle.outer_radius)));
	const int cy0 = std::max(0, static_cast<int>(std::floor(circle.cy - circle.outer_radius)));
	const int cx1 = std::min(static_cast<int>(width), static_cast<int>(std::ceil(circle.cx + circle.outer_radius)) + 1);
	const int cy1 = std::min(static_cast<int>(height), static_cast<int>(std::ceil(circle.cy + circle.outer_radius)) + 1);
	if (cx0 >= cx1 || cy0 >= cy1)
		return;

	const int bx_start = (cx0 / block_px) * block_px;
	const int by_start = (cy0 / block_px) * block_px;

	for (int by = by_start; by < cy1; by += block_px) {
		const int by_end = std::min(by + block_px, static_cast<int>(height));
		for (int bx = bx_start; bx < cx1; bx += block_px) {
			const int bx_end = std::min(bx + block_px, static_cast<int>(width));

			// Compute block average across the full aligned tile.
			int r = 0, g = 0, b = 0, count = 0;
			for (int y = by; y < by_end; ++y) {
				const uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
				for (int x = bx; x < bx_end; ++x) {
					const uint8_t *p = row + static_cast<size_t>(x) * 4;
					r += p[0];
					g += p[1];
					b += p[2];
					++count;
				}
			}
			if (count == 0)
				continue;
			const uint8_t mr = static_cast<uint8_t>(r / count);
			const uint8_t mg = static_cast<uint8_t>(g / count);
			const uint8_t mb = static_cast<uint8_t>(b / count);

			const int y_lo = std::max(by, cy0);
			const int y_hi = std::min(by_end, cy1);
			const int x_lo = std::max(bx, cx0);
			const int x_hi = std::min(bx_end, cx1);

			for (int y = y_lo; y < y_hi; ++y) {
				uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
				const float dy = static_cast<float>(y) + 0.5f - circle.cy;
				for (int x = x_lo; x < x_hi; ++x) {
					const float dx = static_cast<float>(x) + 0.5f - circle.cx;
					const float alpha = radial_alpha(dx, dy, circle.inner_radius, circle.outer_radius);
					if (alpha <= 0.0f)
						continue;
					uint8_t *dst = row + static_cast<size_t>(x) * 4;
					if (alpha >= 0.999f) {
						dst[0] = mr;
						dst[1] = mg;
						dst[2] = mb;
					} else {
						dst[0] = blend_u8(dst[0], mr, alpha);
						dst[1] = blend_u8(dst[1], mg, alpha);
						dst[2] = blend_u8(dst[2], mb, alpha);
					}
				}
			}
		}
	}
}

void FrameMasker::apply_face_solid(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
				   const FaceCircle &circle, const RgbaColor &color)
{
	if (circle.outer_radius <= 0.5f)
		return;

	const int cx0 = std::max(0, static_cast<int>(std::floor(circle.cx - circle.outer_radius)));
	const int cy0 = std::max(0, static_cast<int>(std::floor(circle.cy - circle.outer_radius)));
	const int cx1 = std::min(static_cast<int>(width), static_cast<int>(std::ceil(circle.cx + circle.outer_radius)) + 1);
	const int cy1 = std::min(static_cast<int>(height), static_cast<int>(std::ceil(circle.cy + circle.outer_radius)) + 1);
	if (cx0 >= cx1 || cy0 >= cy1)
		return;

	const float color_a = static_cast<float>(color.a) / 255.0f;
	for (int y = cy0; y < cy1; ++y) {
		uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
		const float dy = static_cast<float>(y) + 0.5f - circle.cy;
		for (int x = cx0; x < cx1; ++x) {
			const float dx = static_cast<float>(x) + 0.5f - circle.cx;
			const float alpha = radial_alpha(dx, dy, circle.inner_radius, circle.outer_radius) * color_a;
			if (alpha <= 0.0f)
				continue;
			uint8_t *dst = row + static_cast<size_t>(x) * 4;
			if (alpha >= 0.999f) {
				dst[0] = color.r;
				dst[1] = color.g;
				dst[2] = color.b;
				dst[3] = 255;
			} else {
				dst[0] = blend_u8(dst[0], color.r, alpha);
				dst[1] = blend_u8(dst[1], color.g, alpha);
				dst[2] = blend_u8(dst[2], color.b, alpha);
			}
		}
	}
}

void FrameMasker::apply_face_solid_core(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
					const FaceCircle &circle, const RgbaColor &color, float core_threshold)
{
	if (circle.outer_radius <= 0.5f)
		return;

	const float thresh = clamp_finite(core_threshold, 0.10f, 0.95f, 0.45f);
	const int cx0 = std::max(0, static_cast<int>(std::floor(circle.cx - circle.outer_radius)));
	const int cy0 = std::max(0, static_cast<int>(std::floor(circle.cy - circle.outer_radius)));
	const int cx1 = std::min(static_cast<int>(width), static_cast<int>(std::ceil(circle.cx + circle.outer_radius)) + 1);
	const int cy1 = std::min(static_cast<int>(height), static_cast<int>(std::ceil(circle.cy + circle.outer_radius)) + 1);
	if (cx0 >= cx1 || cy0 >= cy1)
		return;

	for (int y = cy0; y < cy1; ++y) {
		uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
		const float dy = static_cast<float>(y) + 0.5f - circle.cy;
		for (int x = cx0; x < cx1; ++x) {
			const float dx = static_cast<float>(x) + 0.5f - circle.cx;
			const float m = radial_alpha(dx, dy, circle.inner_radius, circle.outer_radius);
			if (m <= 0.0f)
				continue;

			// 100% opaque center whenever m >= thresh (including all of inner_radius),
			// smoothly feathered edge from thresh down to 0 at outer_radius.
			const float alpha = (m >= thresh) ? 1.0f : smoothstep01(m / thresh);
			uint8_t *dst = row + static_cast<size_t>(x) * 4;
			if (alpha >= 0.999f) {
				dst[0] = color.r;
				dst[1] = color.g;
				dst[2] = color.b;
				dst[3] = 255;
			} else {
				dst[0] = blend_u8(dst[0], color.r, alpha);
				dst[1] = blend_u8(dst[1], color.g, alpha);
				dst[2] = blend_u8(dst[2], color.b, alpha);
			}
		}
	}
}

void FrameMasker::apply_static_rect(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
				    const PixelRect &rect, const MaskConfig &cfg, float sigma, int block_px)
{
	if (rect.empty())
		return;

	const int rx0 = static_cast<int>(std::min(rect.x, width));
	const int ry0 = static_cast<int>(std::min(rect.y, height));
	const int rx1 = static_cast<int>(std::min(rect.x + rect.w, width));
	const int ry1 = static_cast<int>(std::min(rect.y + rect.h, height));
	if (rx0 >= rx1 || ry0 >= ry1)
		return;

	switch (cfg.style) {
	case MaskStyle::Solid:
	case MaskStyle::SolidCore: {
		for (int y = ry0; y < ry1; ++y) {
			uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
			for (int x = rx0; x < rx1; ++x) {
				uint8_t *dst = row + static_cast<size_t>(x) * 4;
				dst[0] = cfg.solid_color.r;
				dst[1] = cfg.solid_color.g;
				dst[2] = cfg.solid_color.b;
				dst[3] = 255;
			}
		}
		break;
	}
	case MaskStyle::Pixelate: {
		const int bpx = std::max(block_px, 2);
		const int bx_start = (rx0 / bpx) * bpx;
		const int by_start = (ry0 / bpx) * bpx;
		for (int by = by_start; by < ry1; by += bpx) {
			const int by_end = std::min(by + bpx, static_cast<int>(height));
			for (int bx = bx_start; bx < rx1; bx += bpx) {
				const int bx_end = std::min(bx + bpx, static_cast<int>(width));
				int r = 0, g = 0, b = 0, count = 0;
				for (int y = by; y < by_end; ++y) {
					const uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
					for (int x = bx; x < bx_end; ++x) {
						const uint8_t *p = row + static_cast<size_t>(x) * 4;
						r += p[0];
						g += p[1];
						b += p[2];
						++count;
					}
				}
				if (count == 0)
					continue;
				const uint8_t mr = static_cast<uint8_t>(r / count);
				const uint8_t mg = static_cast<uint8_t>(g / count);
				const uint8_t mb = static_cast<uint8_t>(b / count);
				const int y_lo = std::max(by, ry0);
				const int y_hi = std::min(by_end, ry1);
				const int x_lo = std::max(bx, rx0);
				const int x_hi = std::min(bx_end, rx1);
				for (int y = y_lo; y < y_hi; ++y) {
					uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
					for (int x = x_lo; x < x_hi; ++x) {
						uint8_t *dst = row + static_cast<size_t>(x) * 4;
						dst[0] = mr;
						dst[1] = mg;
						dst[2] = mb;
					}
				}
			}
		}
		break;
	}
	case MaskStyle::Blur:
	default: {
		const int pad = std::clamp(static_cast<int>(std::ceil(sigma * 2.0f)), 4, 96);
		const int x0 = std::max(0, rx0 - pad);
		const int y0 = std::max(0, ry0 - pad);
		const int x1 = std::min(static_cast<int>(width), rx1 + pad);
		const int y1 = std::min(static_cast<int>(height), ry1 + pad);

		int sw = 0, sh = 0, scale = 1;
		blur_roi_into_scratch(rgba, width, height, stride_bytes, x0, y0, x1, y1, sigma, sw, sh, scale);

		const float inv_scale = 1.0f / static_cast<float>(scale);
		for (int y = ry0; y < ry1; ++y) {
			uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
			const float fy = (static_cast<float>(y - y0) + 0.5f) * inv_scale - 0.5f;
			for (int x = rx0; x < rx1; ++x) {
				uint8_t blur_px[4];
				if (scale == 1) {
					const uint8_t *bp = roi_buf_.data() +
							    (static_cast<size_t>(y - y0) * static_cast<size_t>(sw) +
							     static_cast<size_t>(x - x0)) *
								    4;
					std::memcpy(blur_px, bp, 4);
				} else {
					const float fx = (static_cast<float>(x - x0) + 0.5f) * inv_scale - 0.5f;
					sample_bilinear_rgba(roi_buf_.data(), sw, sh, fx, fy, blur_px);
				}
				uint8_t *dst = row + static_cast<size_t>(x) * 4;
				dst[0] = blur_px[0];
				dst[1] = blur_px[1];
				dst[2] = blur_px[2];
			}
		}
		break;
	}
	}
}

void FrameMasker::apply_text_mask(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
				  const TextMaskBuffer &text_mask, const MaskConfig &cfg, float sigma, int block_px)
{
	if (!text_mask.valid())
		return;

	const int mw = text_mask.width;
	const int mh = text_mask.height;
	const uint8_t *mdata = text_mask.data.data();

	int mx0 = mw;
	int my0 = mh;
	int mx1 = -1;
	int my1 = -1;
	for (int y = 0; y < mh; ++y) {
		const uint8_t *row = mdata + static_cast<size_t>(y) * static_cast<size_t>(mw);
		for (int x = 0; x < mw; ++x) {
			if (row[x] != 0) {
				mx0 = std::min(mx0, x);
				my0 = std::min(my0, y);
				mx1 = std::max(mx1, x);
				my1 = std::max(my1, y);
			}
		}
	}
	if (mx1 < mx0 || my1 < my0)
		return;

	const float sx_to_frame = static_cast<float>(width) / static_cast<float>(mw);
	const float sy_to_frame = static_cast<float>(height) / static_cast<float>(mh);
	const int rx0 = std::clamp(static_cast<int>(std::floor((static_cast<float>(mx0) - 0.5f) * sx_to_frame)), 0,
				   static_cast<int>(width));
	const int ry0 = std::clamp(static_cast<int>(std::floor((static_cast<float>(my0) - 0.5f) * sy_to_frame)), 0,
				   static_cast<int>(height));
	const int rx1 = std::clamp(static_cast<int>(std::ceil((static_cast<float>(mx1) + 1.5f) * sx_to_frame)), 0,
				   static_cast<int>(width));
	const int ry1 = std::clamp(static_cast<int>(std::ceil((static_cast<float>(my1) + 1.5f) * sy_to_frame)), 0,
				   static_cast<int>(height));
	if (rx0 >= rx1 || ry0 >= ry1)
		return;

	const float fx_scale = static_cast<float>(mw) / static_cast<float>(width);
	const float fy_scale = static_cast<float>(mh) / static_cast<float>(height);

	switch (cfg.style) {
	case MaskStyle::Solid: {
		const float color_a = static_cast<float>(cfg.solid_color.a) / 255.0f;
		for (int y = ry0; y < ry1; ++y) {
			uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
			const float fy = (static_cast<float>(y) + 0.5f) * fy_scale - 0.5f;
			for (int x = rx0; x < rx1; ++x) {
				const float fx = (static_cast<float>(x) + 0.5f) * fx_scale - 0.5f;
				const float alpha = sample_bilinear_r8(mdata, mw, mh, fx, fy) * color_a;
				if (alpha <= 0.001f)
					continue;
				uint8_t *dst = row + static_cast<size_t>(x) * 4;
				if (alpha >= 0.999f) {
					dst[0] = cfg.solid_color.r;
					dst[1] = cfg.solid_color.g;
					dst[2] = cfg.solid_color.b;
					dst[3] = 255;
				} else {
					dst[0] = blend_u8(dst[0], cfg.solid_color.r, alpha);
					dst[1] = blend_u8(dst[1], cfg.solid_color.g, alpha);
					dst[2] = blend_u8(dst[2], cfg.solid_color.b, alpha);
				}
			}
		}
		break;
	}
	case MaskStyle::SolidCore: {
		const float thresh = clamp_finite(cfg.core_threshold, 0.10f, 0.95f, 0.45f);
		for (int y = ry0; y < ry1; ++y) {
			uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
			const float fy = (static_cast<float>(y) + 0.5f) * fy_scale - 0.5f;
			for (int x = rx0; x < rx1; ++x) {
				const float fx = (static_cast<float>(x) + 0.5f) * fx_scale - 0.5f;
				const float m = sample_bilinear_r8(mdata, mw, mh, fx, fy);
				if (m <= 0.001f)
					continue;
				const float alpha = (m >= thresh) ? 1.0f : smoothstep01(m / thresh);
				uint8_t *dst = row + static_cast<size_t>(x) * 4;
				if (alpha >= 0.999f) {
					dst[0] = cfg.solid_color.r;
					dst[1] = cfg.solid_color.g;
					dst[2] = cfg.solid_color.b;
					dst[3] = 255;
				} else {
					dst[0] = blend_u8(dst[0], cfg.solid_color.r, alpha);
					dst[1] = blend_u8(dst[1], cfg.solid_color.g, alpha);
					dst[2] = blend_u8(dst[2], cfg.solid_color.b, alpha);
				}
			}
		}
		break;
	}
	case MaskStyle::Pixelate: {
		const int bpx = std::max(block_px, 2);
		const int bx_start = (rx0 / bpx) * bpx;
		const int by_start = (ry0 / bpx) * bpx;
		for (int by = by_start; by < ry1; by += bpx) {
			const int by_end = std::min(by + bpx, static_cast<int>(height));
			for (int bx = bx_start; bx < rx1; bx += bpx) {
				const int bx_end = std::min(bx + bpx, static_cast<int>(width));
				int r = 0, g = 0, b = 0, count = 0;
				for (int y = by; y < by_end; ++y) {
					const uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
					for (int x = bx; x < bx_end; ++x) {
						const uint8_t *p = row + static_cast<size_t>(x) * 4;
						r += p[0];
						g += p[1];
						b += p[2];
						++count;
					}
				}
				if (count == 0)
					continue;
				const uint8_t mr = static_cast<uint8_t>(r / count);
				const uint8_t mg = static_cast<uint8_t>(g / count);
				const uint8_t mb = static_cast<uint8_t>(b / count);
				const int y_lo = std::max(by, ry0);
				const int y_hi = std::min(by_end, ry1);
				const int x_lo = std::max(bx, rx0);
				const int x_hi = std::min(bx_end, rx1);
				for (int y = y_lo; y < y_hi; ++y) {
					uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
					const float fy = (static_cast<float>(y) + 0.5f) * fy_scale - 0.5f;
					for (int x = x_lo; x < x_hi; ++x) {
						const float fx = (static_cast<float>(x) + 0.5f) * fx_scale - 0.5f;
						const float alpha = sample_bilinear_r8(mdata, mw, mh, fx, fy);
						if (alpha <= 0.001f)
							continue;
						uint8_t *dst = row + static_cast<size_t>(x) * 4;
						if (alpha >= 0.999f) {
							dst[0] = mr;
							dst[1] = mg;
							dst[2] = mb;
						} else {
							dst[0] = blend_u8(dst[0], mr, alpha);
							dst[1] = blend_u8(dst[1], mg, alpha);
							dst[2] = blend_u8(dst[2], mb, alpha);
						}
					}
				}
			}
		}
		break;
	}
	case MaskStyle::Blur:
	default: {
		const int pad = std::clamp(static_cast<int>(std::ceil(sigma * 2.0f)), 4, 96);
		const int x0 = std::max(0, rx0 - pad);
		const int y0 = std::max(0, ry0 - pad);
		const int x1 = std::min(static_cast<int>(width), rx1 + pad);
		const int y1 = std::min(static_cast<int>(height), ry1 + pad);

		int sw = 0, sh = 0, scale = 1;
		blur_roi_into_scratch(rgba, width, height, stride_bytes, x0, y0, x1, y1, sigma, sw, sh, scale);

		const float inv_scale = 1.0f / static_cast<float>(scale);
		for (int y = ry0; y < ry1; ++y) {
			uint8_t *row = rgba + static_cast<size_t>(y) * stride_bytes;
			const float mfy = (static_cast<float>(y) + 0.5f) * fy_scale - 0.5f;
			const float fy = (static_cast<float>(y - y0) + 0.5f) * inv_scale - 0.5f;
			for (int x = rx0; x < rx1; ++x) {
				const float mfx = (static_cast<float>(x) + 0.5f) * fx_scale - 0.5f;
				const float alpha = sample_bilinear_r8(mdata, mw, mh, mfx, mfy);
				if (alpha <= 0.001f)
					continue;
				uint8_t blur_px[4];
				if (scale == 1) {
					const uint8_t *bp = roi_buf_.data() +
							    (static_cast<size_t>(y - y0) * static_cast<size_t>(sw) +
							     static_cast<size_t>(x - x0)) *
								    4;
					std::memcpy(blur_px, bp, 4);
				} else {
					const float fx = (static_cast<float>(x - x0) + 0.5f) * inv_scale - 0.5f;
					sample_bilinear_rgba(roi_buf_.data(), sw, sh, fx, fy, blur_px);
				}
				uint8_t *dst = row + static_cast<size_t>(x) * 4;
				if (alpha >= 0.999f) {
					dst[0] = blur_px[0];
					dst[1] = blur_px[1];
					dst[2] = blur_px[2];
				} else {
					dst[0] = blend_u8(dst[0], blur_px[0], alpha);
					dst[1] = blend_u8(dst[1], blur_px[1], alpha);
					dst[2] = blend_u8(dst[2], blur_px[2], alpha);
				}
			}
		}
		break;
	}
	}
}

void FrameMasker::apply(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
			const std::vector<TrackedFace> &faces, const MaskConfig &cfg,
			const StaticZonesConfig *static_zones, const TextMaskBuffer *text_mask)
{
	if (!rgba || width == 0 || height == 0)
		return;
	const uint32_t stride = stride_bytes == 0 ? width * 4u : stride_bytes;
	if (stride < width * 4u)
		return;

	const float strength = clamp_finite(cfg.strength, 0.05f, 3.0f, 1.0f);
	const float scale = clamp_finite(cfg.mask_scale, 0.3f, 3.0f, 1.0f);
	const float max_face_px = max_face_size_pixels(faces, width, height);
	const float sigma = std::max(2.0f, adaptive_blur_sigma_pixels(width, strength, max_face_px, cfg.adaptive_floor));
	const int block_px = std::max(
		2, static_cast<int>(std::lround(
			   adaptive_pixellate_block_pixels(width, height, strength, max_face_px, cfg.adaptive_floor))));

	const float feather = (cfg.style == MaskStyle::Solid) ? kFeatherTight : kFeatherSoft;

	for (const TrackedFace &face : faces) {
		const FaceCircle circle = face_circle(face, width, height, feather, scale);
		switch (cfg.style) {
		case MaskStyle::Blur:
			apply_face_blur(rgba, width, height, stride, circle, sigma);
			break;
		case MaskStyle::Pixelate:
			apply_face_pixelate(rgba, width, height, stride, circle, block_px);
			break;
		case MaskStyle::Solid:
			apply_face_solid(rgba, width, height, stride, circle, cfg.solid_color);
			break;
		case MaskStyle::SolidCore:
			apply_face_solid_core(rgba, width, height, stride, circle, cfg.solid_color, cfg.core_threshold);
			break;
		}
	}

	if (static_zones && static_zones->has_active_zones()) {
		const std::vector<PixelRect> rects = static_zones->active_pixel_rects(width, height);
		for (const PixelRect &rect : rects)
			apply_static_rect(rgba, width, height, stride, rect, cfg, sigma, block_px);
	}

	if (text_mask && text_mask->valid())
		apply_text_mask(rgba, width, height, stride, *text_mask, cfg, sigma, block_px);
}

void FrameMasker::apply_cover_all(uint8_t *rgba, uint32_t width, uint32_t height, uint32_t stride_bytes,
				  const MaskConfig &cfg)
{
	if (!rgba || width == 0 || height == 0)
		return;
	const uint32_t stride = stride_bytes == 0 ? width * 4u : stride_bytes;
	if (stride < width * 4u)
		return;

	if (cfg.cover_all_style == CoverAllStyle::Solid || width < 8 || height < 8) {
		uint32_t packed = 0;
		const uint8_t bytes[4] = {cfg.panic_color.r, cfg.panic_color.g, cfg.panic_color.b, cfg.panic_color.a};
		std::memcpy(&packed, bytes, 4);

		for (uint32_t y = 0; y < height; ++y) {
			uint8_t *row = rgba + static_cast<size_t>(y) * stride;
			if (bytes[0] == bytes[1] && bytes[1] == bytes[2] && bytes[2] == bytes[3]) {
				std::memset(row, bytes[0], static_cast<size_t>(width) * 4);
			} else {
				uint32_t *p32 = reinterpret_cast<uint32_t *>(row);
				for (uint32_t x = 0; x < width; ++x)
					p32[x] = packed;
			}
		}
		return;
	}

	// Fast 4x-downsampled 3-pass box blur (< 1 ms at 1080p in Release).
	constexpr int kScale = 4;
	const int dw = std::max(1, static_cast<int>(width) / kScale);
	const int dh = std::max(1, static_cast<int>(height) / kScale);
	const size_t down_bytes = static_cast<size_t>(dw) * static_cast<size_t>(dh) * 4;
	if (down_buf_.size() < down_bytes)
		down_buf_.resize(down_bytes);

	for (int dy = 0; dy < dh; ++dy) {
		const uint8_t *r0 = rgba + static_cast<size_t>(dy * kScale) * stride;
		const uint8_t *r2 = rgba + static_cast<size_t>(dy * kScale + 2) * stride;
		uint8_t *dst_row = down_buf_.data() + static_cast<size_t>(dy) * static_cast<size_t>(dw) * 4;
		for (int dx = 0; dx < dw; ++dx) {
			// Fast 4-tap subsample of the 4x4 block.
			const size_t o0 = static_cast<size_t>(dx * kScale) * 4;
			const size_t o2 = static_cast<size_t>(dx * kScale + 2) * 4;
			uint8_t *out = dst_row + static_cast<size_t>(dx) * 4;
			out[0] = static_cast<uint8_t>((r0[o0 + 0] + r0[o2 + 0] + r2[o0 + 0] + r2[o2 + 0]) >> 2);
			out[1] = static_cast<uint8_t>((r0[o0 + 1] + r0[o2 + 1] + r2[o0 + 1] + r2[o2 + 1]) >> 2);
			out[2] = static_cast<uint8_t>((r0[o0 + 2] + r0[o2 + 2] + r2[o0 + 2] + r2[o2 + 2]) >> 2);
			out[3] = 255;
		}
	}

	const float strength = clamp_finite(cfg.strength, 0.25f, 3.0f, 1.0f);
	const float sigma = std::max(16.0f, blur_sigma_pixels(width, strength));
	const int radius = std::max(4, box_radius_for_sigma(sigma / static_cast<float>(kScale)));
	box_blur_3pass_rgba(down_buf_.data(), dw, dh, radius);

	// Fast nearest-block expand with 4-pixel unrolled fill (or simple row copy for speed).
	for (uint32_t y = 0; y < height; ++y) {
		const int dy = std::min(static_cast<int>(y) / kScale, dh - 1);
		const uint8_t *src_row = down_buf_.data() + static_cast<size_t>(dy) * static_cast<size_t>(dw) * 4;
		uint32_t *dst_row = reinterpret_cast<uint32_t *>(rgba + static_cast<size_t>(y) * stride);
		const uint32_t *src32 = reinterpret_cast<const uint32_t *>(src_row);
		for (uint32_t x = 0; x < width; ++x) {
			const int dx = std::min(static_cast<int>(x) / kScale, dw - 1);
			dst_row[x] = src32[dx];
		}
	}
}

} // namespace relay
