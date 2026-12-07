#include "motion-tripwire.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace {

float sanitize_unit(float v, float fallback)
{
	if (!std::isfinite(v))
		return fallback;
	return std::clamp(v, 0.0f, 1.0f);
}

inline uint8_t rgb_to_luma(const uint8_t *px)
{
	// Fixed-point Rec.601 luma: (77*R + 150*G + 29*B) >> 8.
	const uint32_t y = 77u * px[0] + 150u * px[1] + 29u * px[2];
	return static_cast<uint8_t>(y >> 8);
}

} // namespace

float MotionTripwireConfig::threshold_from_sensitivity(float sensitivity)
{
	const float s = sanitize_unit(sensitivity, 0.5f);
	// Exponential interpolation from 0.32 (low sensitivity = 0.0) down to
	// 0.04 (high sensitivity = 1.0). Midpoint 0.5 -> ~0.113.
	constexpr float kMaxThreshold = 0.32f;
	constexpr float kMinThreshold = 0.04f;
	return kMaxThreshold * std::pow(kMinThreshold / kMaxThreshold, s);
}

MotionTripwire::MotionTripwire(const MotionTripwireConfig &config)
{
	configure(config);
}

void MotionTripwire::configure(const MotionTripwireConfig &config)
{
	config_.enabled = config.enabled;
	config_.threshold = std::isfinite(config.threshold) ? std::clamp(config.threshold, 0.005f, 1.0f) : 0.14f;
	config_.release_ratio = std::isfinite(config.release_ratio) ? std::clamp(config.release_ratio, 0.1f, 1.0f) : 0.65f;
	config_.stable_frames_required = std::clamp(config.stable_frames_required, 1u, 120u);

	if (!config_.enabled) {
		latched_ = false;
		stable_frames_ = 0;
	}
}

void MotionTripwire::force_latch()
{
	if (!config_.enabled)
		return;
	latched_ = true;
	stable_frames_ = 0;
}

void MotionTripwire::reset()
{
	has_prev_ = false;
	latched_ = false;
	last_diff_ = 0.0f;
	stable_frames_ = 0;
	prev_.fill(0);
	curr_.fill(0);
}

void MotionTripwire::downsample_luma(const uint8_t *pixels, int width, int height, uint32_t stride_bytes, int channels,
				     std::array<uint8_t, kGridSize> &out)
{
	// Precompute 2-tap x coordinates per grid column for fast 2x2 sub-cell box
	// averaging (suppresses sensor noise while running well under 0.05 ms).
	std::array<uint32_t, kGridWidth> x0{};
	std::array<uint32_t, kGridWidth> x1{};
	const uint32_t w = static_cast<uint32_t>(width);
	const uint32_t h = static_cast<uint32_t>(height);
	const uint32_t ch = static_cast<uint32_t>(channels);

	for (uint32_t gx = 0; gx < kGridWidth; ++gx) {
		const uint32_t sx0 = ((gx * 4u + 1u) * w) / (kGridWidth * 4u);
		const uint32_t sx1 = ((gx * 4u + 3u) * w) / (kGridWidth * 4u);
		x0[gx] = std::min(sx0, w - 1u) * ch;
		x1[gx] = std::min(sx1, w - 1u) * ch;
	}

	uint8_t *dst = out.data();
	for (uint32_t gy = 0; gy < kGridHeight; ++gy) {
		const uint32_t sy0 = std::min(((gy * 4u + 1u) * h) / (kGridHeight * 4u), h - 1u);
		const uint32_t sy1 = std::min(((gy * 4u + 3u) * h) / (kGridHeight * 4u), h - 1u);
		const uint8_t *row0 = pixels + static_cast<size_t>(sy0) * stride_bytes;
		const uint8_t *row1 = pixels + static_cast<size_t>(sy1) * stride_bytes;

		for (uint32_t gx = 0; gx < kGridWidth; ++gx) {
			const uint32_t ox0 = x0[gx];
			const uint32_t ox1 = x1[gx];
			const uint32_t sum = static_cast<uint32_t>(rgb_to_luma(row0 + ox0)) +
					     static_cast<uint32_t>(rgb_to_luma(row0 + ox1)) +
					     static_cast<uint32_t>(rgb_to_luma(row1 + ox0)) +
					     static_cast<uint32_t>(rgb_to_luma(row1 + ox1));
			*dst++ = static_cast<uint8_t>((sum + 2u) >> 2);
		}
	}
}

MotionTripwireResult MotionTripwire::update(const uint8_t *pixels, int width, int height, uint32_t stride_bytes,
					    int channels)
{
	MotionTripwireResult result{};
	if (!config_.enabled) {
		latched_ = false;
		stable_frames_ = 0;
	}

	if (!pixels || width <= 0 || height <= 0 || (channels != 3 && channels != 4)) {
		result.diff = last_diff_;
		result.latched = latched_;
		result.stable_frames = stable_frames_;
		return result;
	}

	const uint32_t min_stride = static_cast<uint32_t>(width) * static_cast<uint32_t>(channels);
	if (stride_bytes == 0)
		stride_bytes = min_stride;
	if (stride_bytes < min_stride) {
		result.diff = last_diff_;
		result.latched = latched_;
		result.stable_frames = stable_frames_;
		return result;
	}

	downsample_luma(pixels, width, height, stride_bytes, channels, curr_);

	if (!has_prev_) {
		prev_ = curr_;
		has_prev_ = true;
		last_diff_ = 0.0f;
		result.diff = 0.0f;
		result.latched = latched_;
		result.stable_frames = stable_frames_;
		return result;
	}

	uint64_t sad = 0;
	for (size_t i = 0; i < kGridSize; ++i) {
		const int delta = static_cast<int>(curr_[i]) - static_cast<int>(prev_[i]);
		sad += static_cast<uint64_t>(delta >= 0 ? delta : -delta);
	}
	prev_ = curr_;

	const float diff = static_cast<float>(sad) / (255.0f * static_cast<float>(kGridSize));
	last_diff_ = diff;
	result.diff = diff;

	if (!config_.enabled)
		return result;

	const bool tripped = diff >= config_.threshold;
	if (tripped) {
		latched_ = true;
		stable_frames_ = 0;
	} else if (latched_) {
		const float release_threshold = config_.threshold * config_.release_ratio;
		if (diff <= release_threshold) {
			++stable_frames_;
			if (stable_frames_ >= config_.stable_frames_required) {
				latched_ = false;
				stable_frames_ = 0;
			}
		} else {
			// Still moving inside the hysteresis band: reset recovery counter.
			stable_frames_ = 0;
		}
	}

	result.diff = diff;
	result.tripped_this_frame = tripped;
	result.latched = latched_;
	result.stable_frames = stable_frames_;
	return result;
}
