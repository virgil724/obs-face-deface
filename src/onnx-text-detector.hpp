/*
 * Cross-platform ONNX Runtime DBNet text detector (e.g. PaddleOCR PP-OCRv4
 * mobile det ONNX) in face-core-portable.
 *
 * Shares the process-wide dynamic ONNX Runtime library handle & OrtEnv with
 * OnnxScrfdDetector (DirectML on Windows, CUDA on Linux, CPU fallback),
 * preprocesses RGBA frames into multiple-of-32 letterboxed NCHW tensors,
 * thresholds single-channel DBNet probability maps into a compact R8 raster
 * mask with separable morphological dilation, and extracts normalized
 * TextDetectionBox bounding boxes.
 */

#pragma once

#include "text-detector.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct DbNetLetterbox {
	int src_width = 0;
	int src_height = 0;
	// Tensor spatial dimensions passed to ONNX (multiples of 32, or model fixed size).
	int net_width = 0;
	int net_height = 0;
	// Resized content region placed top-left inside [0..net_width) x [0..net_height).
	int scaled_width = 0;
	int scaled_height = 0;
	// Uniform scale factor (net_px = src_px * scale) preserving aspect ratio.
	float scale = 1.0f;
};

// Computes aspect-ratio-preserving multiple-of-32 letterbox geometry for DBNet.
DbNetLetterbox compute_dbnet_letterbox(int src_width, int src_height, int target_long_side, int fixed_w = 0,
				       int fixed_h = 0);

// Resizes tightly-packed or strided RGBA into NCHW float32 BGR normalized with
// PaddleOCR DBNet ImageNet mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
// (in [0, 1] scale), top-left aligned with zero-pixel padding outside scaled_width x scaled_height.
void preprocess_rgba_to_dbnet_nchw(const uint8_t *rgba, uint32_t stride, const DbNetLetterbox &lb,
				   std::vector<float> &out_nchw);

// Separable horizontal + vertical max-filter dilation of an R8 mask in O(W * H).
void dilate_r8_mask(const uint8_t *src, int width, int height, int radius_x, int radius_y, std::vector<uint8_t> &dst);

// Converts a DBNet single-channel probability map [map_h x map_w] into a compact
// R8 raster mask (<= mask_max_dim on long side, dilated according to mask_padding)
// and normalized [0, 1] bounding boxes for connected text regions.
bool decode_dbnet_probability_map(const float *prob_map, int map_w, int map_h, const DbNetLetterbox &lb,
				  float prob_threshold, float mask_padding, int mask_max_dim, TextDetectionResult &out,
				  std::string &error);

class OnnxTextDetector final : public ITextDetector {
public:
	static std::unique_ptr<OnnxTextDetector> create(const std::string &dll_path, const std::string &model_path,
							const TextDetectorOptions &options, std::string &error);
	static std::unique_ptr<OnnxTextDetector> create(const std::string &dll_path, const std::string &model_path,
							std::string &error);

	~OnnxTextDetector() override;

	OnnxTextDetector(const OnnxTextDetector &) = delete;
	OnnxTextDetector &operator=(const OnnxTextDetector &) = delete;

	bool detect_strided(const uint8_t *rgba, int width, int height, uint32_t stride, TextDetectionResult &out,
			    std::string &error) override;

	const std::string &active_provider() const override;
	const std::string &fallback_reason() const override;

	float prob_threshold() const override;
	void set_prob_threshold(float threshold) override;

	float mask_padding() const override;
	void set_mask_padding(float padding) override;

	bool has_dynamic_input_shape() const;
	int fixed_input_width() const;
	int fixed_input_height() const;
	int input_long_side() const;
	void set_input_long_side(int long_side);
	int mask_max_dim() const;
	void set_mask_max_dim(int max_dim);

private:
	struct Impl;
	explicit OnnxTextDetector(std::unique_ptr<Impl> impl);

	std::unique_ptr<Impl> impl_;
};
