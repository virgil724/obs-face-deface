/*
 * Platform-neutral face detection data structures and keypoint geometry
 * helpers shared across the Windows OBS plugin, portable core libraries, and
 * standalone Linux/Windows MediaMTX relay.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

struct FaceKeypoint {
	float x = 0.0f;
	float y = 0.0f;
};

// BlazeFace 6 keypoints: right eye, left eye, nose tip, mouth center, right ear, left ear.
constexpr size_t kBlazeFaceKeypointCount = 6;

struct FaceDetection {
	// Normalized to the image, origin top-left.
	float cx = 0.0f;
	float cy = 0.0f;
	float width = 0.0f;
	float height = 0.0f;
	float score = 0.0f;
	// Roll in radians, in pixel space, from the eye keypoints. Positive is
	// clockwise on screen.
	float angle = 0.0f;
	// Estimated yaw / side-profile risk in [0, 1], derived from keypoint asymmetry.
	float profile_risk = 0.0f;
	std::array<FaceKeypoint, kBlazeFaceKeypointCount> keypoints{};
	bool has_keypoints = false;
};

// Estimates side-profile risk in [0, 1] from BlazeFace/SCRFD keypoint horizontal
// asymmetry along the inter-eye axis (roll-invariant).
float compute_profile_risk(const std::array<FaceKeypoint, kBlazeFaceKeypointCount> &keypoints,
			   uint32_t keypoint_count = static_cast<uint32_t>(kBlazeFaceKeypointCount),
			   float frame_width = 1.0f, float frame_height = 1.0f);

enum class ScenarioMode : int {
	FaceMask = 0,
	HandcamGuard = 1,
	HeadSegmentation = 2,
	PersonSilhouette = 3,
	OutdoorIrl = 4,
};

enum class RasterMaskKind : uint8_t {
	None = 0,
	// 255 = obscure/mask, 0 = keep visible (HeadSegmentation / PersonSilhouette).
	ObscureMask = 1,
	// 255 = keep visible (hands / workspace ROI), 0 = obscure (HandcamGuard).
	KeepMask = 2,
};

struct TextDetectionBox {
	// Normalized to the image [0, 1], origin top-left.
	float x = 0.0f;
	float y = 0.0f;
	float width = 0.0f;
	float height = 0.0f;
	float score = 0.0f;
};

struct TextMaskBuffer {
	int width = 0;
	int height = 0;
	std::vector<uint8_t> data;

	bool valid() const
	{
		return width > 0 && height > 0 &&
		       data.size() >= static_cast<size_t>(width) * static_cast<size_t>(height);
	}

	void clear()
	{
		width = 0;
		height = 0;
		data.clear();
	}
};

// Pixelwise max-union of `src` into `dst`. If `dst` is empty/invalid, copies `src`.
// Resamples `src` cleanly if dimensions differ.
void union_r8_masks(TextMaskBuffer &dst, const TextMaskBuffer &src);

struct DetectionBatch {
	uint64_t capture_ns = 0;
	uint64_t generation = 0;
	uint64_t frame_id = 0;
	float inference_ms = 0.0f;
	std::vector<FaceDetection> faces;

	// P2 multi-scenario telemetry & raster mask output.
	ScenarioMode scenario = ScenarioMode::FaceMask;
	bool model_ready = true;
	bool pose_fallback_used = false;
	bool intrusion_detected = false;
	RasterMaskKind mask_kind = RasterMaskKind::None;
	int mask_width = 0;
	int mask_height = 0;
	std::vector<uint8_t> raster_mask;

	// Dynamic ONNX DBNet text detection output (opt-in, empty when disabled).
	bool text_enabled = false;
	bool text_model_ready = true;
	std::vector<TextDetectionBox> text_boxes;
	TextMaskBuffer text_mask;
};
