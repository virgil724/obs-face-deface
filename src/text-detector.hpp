/*
 * Modular text detector interface and temporal mask hold helper for
 * face-core-portable. Allows swapping ONNX text detection models (e.g.
 * PaddleOCR PP-OCRv4 DBNet or future detectors) without touching callers.
 */

#pragma once

#include "face-types.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

struct TextDetectorOptions {
	// Prefer GPU Execution Provider (DirectML on Windows, CUDA on Linux); falls
	// back gracefully to CPU EP if GPU initialization fails.
	bool use_gpu = true;

	// GPU device index (DXGI adapter index on Windows DirectML; CUDA device ID on Linux).
	int device_id = 0;

	// Target long side for dynamic-input DBNet models (rounded to a multiple of 32).
	int input_long_side = 640;

	// Pixel probability threshold in [0.05, 0.95] for binarizing DBNet heatmaps.
	float prob_threshold = 0.30f;

	// Normalized dilation / mask padding ratio in [0.0, 1.0].
	float mask_padding = 0.20f;

	// Maximum dimension (width or height) of the compact R8 output raster mask.
	int mask_max_dim = 256;

	// Intra-op thread count used when running on CPU Execution Provider.
	int cpu_threads = 4;
};

struct TextDetectionResult {
	std::vector<TextDetectionBox> boxes;
	TextMaskBuffer mask;
};

class ITextDetector {
public:
	virtual ~ITextDetector() = default;

	// Detects text regions in an RGBA frame with an explicit row stride in bytes (0 = width * 4).
	virtual bool detect_strided(const uint8_t *rgba, int width, int height, uint32_t stride,
				    TextDetectionResult &out, std::string &error) = 0;

	// Convenience overload for tightly-packed RGBA frames (width * height * 4 bytes).
	bool detect(const uint8_t *rgba, int width, int height, TextDetectionResult &out, std::string &error)
	{
		return detect_strided(rgba, width, height, 0, out, error);
	}

	virtual const std::string &active_provider() const = 0;
	virtual const std::string &fallback_reason() const = 0;

	virtual float prob_threshold() const = 0;
	virtual void set_prob_threshold(float threshold) = 0;

	virtual float mask_padding() const = 0;
	virtual void set_mask_padding(float padding) = 0;
};

// Minimum temporal hold for text masks. Text results land asynchronously for
// an older capture time and only every `stride` detector runs (the worker
// also drops frames while busy), so a hold shorter than one detection cycle
// leaves text unmasked between results; hold_ms == 0 would never mask at all.
// Callers use max(hold_ms, text_mask_min_hold_ms(...)).
inline uint32_t text_mask_min_hold_ms(uint32_t stride, float frame_interval_ms, float inference_ms)
{
	const float interval = std::max(frame_interval_ms, 1.0f);
	const float infer = std::max(inference_ms, 0.0f);
	const float cadence = std::max(interval, infer);
	const float cycle = static_cast<float>(std::max(stride, 1u)) * cadence + infer;
	const float ms = cycle * 1.5f + interval;
	return static_cast<uint32_t>(std::min(ms, 10000.0f)) + 1u;
}

// Temporal hold + short-window union for text masks so moving text does not
// flicker across frames or when inference runs at a configurable frame stride.
class TextMaskTemporalHold {
public:
	void reset()
	{
		current_mask_.clear();
		previous_mask_.clear();
		current_boxes_.clear();
		last_nonempty_ns_ = 0;
		prev_nonempty_ns_ = 0;
	}

	// Records a newly completed text detection result at `capture_ns`.
	void update(uint64_t capture_ns, const TextMaskBuffer &mask, const std::vector<TextDetectionBox> &boxes)
	{
		const bool has_pixels = mask.valid() && mask_has_nonzero(mask);
		if (has_pixels) {
			if (current_mask_.valid()) {
				previous_mask_ = std::move(current_mask_);
				prev_nonempty_ns_ = last_nonempty_ns_;
			}
			current_mask_ = mask;
			current_boxes_ = boxes;
			last_nonempty_ns_ = capture_ns;
		}
	}

	// Resolves the active text mask for `now_ns` with temporal hold duration `hold_ms`,
	// unioning current + previous recent non-empty masks to eliminate inter-frame flicker.
	bool resolve(uint64_t now_ns, uint32_t hold_ms, TextMaskBuffer &out_mask,
		     std::vector<TextDetectionBox> &out_boxes) const
	{
		out_mask.clear();
		out_boxes.clear();

		const uint64_t hold_ns = static_cast<uint64_t>(hold_ms) * 1000000ULL;
		const bool current_fresh =
			current_mask_.valid() &&
			(now_ns <= last_nonempty_ns_ || (now_ns - last_nonempty_ns_) <= hold_ns);
		if (!current_fresh)
			return false;

		out_mask = current_mask_;
		out_boxes = current_boxes_;

		// Union with previous non-empty mask if it is also within the short temporal hold
		// window (capped to 250 ms) so moving text has no single-frame gaps.
		const uint64_t union_window_ns = std::min<uint64_t>(hold_ns, 250ULL * 1000000ULL);
		const bool prev_fresh =
			previous_mask_.valid() &&
			(now_ns <= prev_nonempty_ns_ || (now_ns - prev_nonempty_ns_) <= union_window_ns);
		if (prev_fresh)
			union_r8_masks(out_mask, previous_mask_);

		return out_mask.valid();
	}

private:
	static bool mask_has_nonzero(const TextMaskBuffer &m)
	{
		for (uint8_t v : m.data) {
			if (v != 0)
				return true;
		}
		return false;
	}

	TextMaskBuffer current_mask_;
	TextMaskBuffer previous_mask_;
	std::vector<TextDetectionBox> current_boxes_;
	uint64_t last_nonempty_ns_ = 0;
	uint64_t prev_nonempty_ns_ = 0;
};
