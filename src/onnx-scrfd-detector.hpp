/*
 * Cross-platform ONNX Runtime (DirectML on Windows, CUDA on Linux, CPU fallback)
 * + InsightFace SCRFD multi-face detector, independent of OBS and with zero
 * static ORT .lib/.so link dependency.
 *
 * Loads onnxruntime.dll (Windows via LoadLibraryExW) or libonnxruntime.so (Linux
 * via dlopen) dynamically at runtime via OrtGetApiBase, appends the platform GPU
 * Execution Provider (DirectML on Windows, CUDA on Linux, falling back cleanly
 * to CPU EP when unavailable or disabled), and decodes InsightFace SCRFD-BNKPS
 * 9-output (or 6-output) tensors into FaceDetection records.
 */

#pragma once

#include "face-types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ScrfdDetectorOptions {
	// Prefer GPU Execution Provider (DirectML on Windows, CUDA on Linux); falls
	// back gracefully to CPU EP if GPU initialization fails.
	bool use_gpu = true;

	// GPU device index (DXGI adapter index on Windows DirectML; CUDA device ID on Linux;
	// 0 = default/primary GPU).
	int device_id = 0;

	// Target long side for dynamic-input SCRFD models (typical: 640, 960, 1280).
	// Rounded up to a multiple of 32 while preserving the source aspect ratio.
	// Ignored if the ONNX model specifies fixed spatial input dimensions.
	int input_long_side = 640;

	// Confidence floor applied during decoding (callers may apply a stricter
	// threshold to the returned detections without reloading the model).
	float score_threshold = 0.20f;

	// IoU threshold for non-maximum suppression.
	float iou_threshold = 0.40f;

	// Intra-op thread count used when running on the CPU Execution Provider.
	int cpu_threads = 4;
};

struct ScrfdLetterbox {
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

// Lightweight view of a single raw float32 ONNX output tensor for SCRFD decoding.
struct ScrfdTensorView {
	const float *data = nullptr;
	std::vector<int64_t> shape;
};

// Computes aspect-ratio-preserving letterbox geometry.
// If fixed_w > 0 && fixed_h > 0, fits cleanly inside fixed_w x fixed_h without distortion.
// Otherwise scales so max(scaled_w, scaled_h) == target_long_side and rounds net_w/net_h
// up to multiples of 32 (e.g., 1920x1080 @ 640 -> 640x384, @ 960 -> 960x544, @ 1280 -> 1280x736).
ScrfdLetterbox compute_scrfd_letterbox(int src_width, int src_height, int target_long_side, int fixed_w = 0,
				       int fixed_h = 0);

// Resizes tightly-packed or strided RGBA into NCHW float32 RGB normalized with
// InsightFace SCRFD standard (px - 127.5f) / 128.0f, top-left aligned with
// zero-pixel padding (-127.5f / 128.0f) outside scaled_width x scaled_height.
void preprocess_rgba_to_scrfd_nchw(const uint8_t *rgba, uint32_t stride, const ScrfdLetterbox &lb,
				   std::vector<float> &out_nchw);

// Decodes SCRFD-BNKPS output tensors (9 outputs for scores/bboxes/5-kps across
// strides {8, 16, 32}, or 6 outputs without keypoints) regardless of tensor order,
// un-letterboxes into normalized [0, 1] FaceDetection entries, computes roll angle
// and profile_risk, and applies IoU NMS.
bool decode_scrfd_outputs(const std::vector<ScrfdTensorView> &outputs, const ScrfdLetterbox &lb, float score_threshold,
			  float iou_threshold, std::vector<FaceDetection> &faces, std::string &error);

class OnnxScrfdDetector {
public:
	// Returns nullptr and fills `error` on failure. All paths are UTF-8.
	// If `dll_path` is empty, searches for onnxruntime.dll next to the current DLL/EXE
	// on Windows, or libonnxruntime.so next to the executable / standard loader paths on Linux.
	static std::unique_ptr<OnnxScrfdDetector> create(const std::string &dll_path, const std::string &model_path,
							 const ScrfdDetectorOptions &options, std::string &error);
	static std::unique_ptr<OnnxScrfdDetector> create(const std::string &dll_path, const std::string &model_path,
							 std::string &error);

	~OnnxScrfdDetector();

	OnnxScrfdDetector(const OnnxScrfdDetector &) = delete;
	OnnxScrfdDetector &operator=(const OnnxScrfdDetector &) = delete;

	// Detects faces in a tightly-packed RGBA frame (width * height * 4 bytes).
	bool detect(const uint8_t *rgba, int width, int height, std::vector<FaceDetection> &faces, std::string &error);

	// Detects faces in an RGBA frame with an explicit row stride in bytes (0 = width * 4).
	bool detect_strided(const uint8_t *rgba, int width, int height, uint32_t stride,
			    std::vector<FaceDetection> &faces, std::string &error);

	// Execution provider telemetry ("DirectML" on Windows GPU, "CUDA" on Linux GPU, or "CPU").
	const std::string &active_provider() const;
	// Non-empty when GPU EP was requested but initialization fell back to CPU.
	const std::string &fallback_reason() const;

	// Input geometry introspection & runtime tuning (without reloading the model).
	bool has_dynamic_input_shape() const;
	int fixed_input_width() const;
	int fixed_input_height() const;
	int input_long_side() const;
	void set_input_long_side(int long_side);
	float score_threshold() const;
	void set_score_threshold(float threshold);
	float iou_threshold() const;
	void set_iou_threshold(float threshold);
	size_t output_count() const;

private:
	struct Impl;
	explicit OnnxScrfdDetector(std::unique_ptr<Impl> impl);

	std::unique_ptr<Impl> impl_;
};
