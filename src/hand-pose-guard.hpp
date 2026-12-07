/*
 * OBS-free MediaPipe HandLandmarker, PoseLandmarker conditional fallback, and
 * 180-degree overhead frame rotation helpers for the P2 privacy engine.
 *
 * - HandKeepMaskDetector: detects up to 2 hands (21 landmarks each) and
 *   rasterizes a dilated palm+finger keep-mask (optionally combined with a
 *   static workspace ROI) for Whitelist Keep-Hands-Only mode.
 * - PoseHeadFallback: conditional fallback invoked only when primary face
 *   detection drops or reports low confidence; computes a generous head+neck
 *   region from pose landmarks 0..12 (nose, eyes, ears, mouth, shoulders).
 * - rotate_rgba_180(): fast RGBA 180-degree flip for overhead inverted-face
 *   intrusion detection.
 */

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct NormalizedBox {
	// Top-left origin, normalized to [0, 1].
	float x = 0.0f;
	float y = 0.0f;
	float width = 0.0f;
	float height = 0.0f;
};

// ---- Hand Keep-Mask (Whitelist Keep-Hands-Only) ----

struct HandLandmarkPoint {
	float x = 0.0f;
	float y = 0.0f;
	float z = 0.0f;
};

struct HandDetection {
	static constexpr size_t kNumLandmarks = 21;

	std::array<HandLandmarkPoint, kNumLandmarks> landmarks{};
	NormalizedBox bbox{};
	float score = 0.0f;
	std::string handedness; // "Left", "Right", or empty
};

enum class WorkspaceRoiMode {
	None,
	// Keep detected hands OR pixels inside workspace_roi visible.
	Union,
	// Keep only hand pixels that fall inside workspace_roi visible.
	Intersect,
};

struct HandKeepMaskOptions {
	int max_hands = 2;
	float min_detection_confidence = 0.45f;
	float min_presence_confidence = 0.45f;
	float min_tracking_confidence = 0.45f;
	bool use_video_mode = false;

	// Output keep-mask raster dimensions (default 160x90).
	int mask_width = 160;
	int mask_height = 90;
	// Capsule dilation half-width as a fraction of the hand's palm span.
	float dilation_ratio = 0.22f;
	// Minimum dilation radius in mask pixels.
	float min_dilation_px = 3.0f;

	WorkspaceRoiMode roi_mode = WorkspaceRoiMode::None;
	NormalizedBox workspace_roi{};
};

struct HandKeepMaskResult {
	std::vector<HandDetection> hands;
	int mask_width = 0;
	int mask_height = 0;
	// Tightly packed mask_width * mask_height bytes:
	// 255 = keep visible (hand / workspace ROI), 0 = obscure/mask.
	std::vector<uint8_t> keep_mask;
};

// Pure-CPU rasterizer for dilated palm+finger keep-masks + optional workspace ROI.
void rasterize_hand_keep_mask(const std::vector<HandDetection> &hands, int mask_width, int mask_height,
			      float dilation_ratio, float min_dilation_px, WorkspaceRoiMode roi_mode,
			      const NormalizedBox &workspace_roi, std::vector<uint8_t> &out_mask);

class HandKeepMaskDetector {
public:
	static std::unique_ptr<HandKeepMaskDetector> create(const std::string &dll_path, const std::string &model_path,
							    const HandKeepMaskOptions &options, std::string &error);
	~HandKeepMaskDetector();

	HandKeepMaskDetector(const HandKeepMaskDetector &) = delete;
	HandKeepMaskDetector &operator=(const HandKeepMaskDetector &) = delete;

	// `rgba` is tightly packed, width * height * 4 bytes (SRGBA).
	bool detect(const uint8_t *rgba, int width, int height, HandKeepMaskResult &out, std::string &error);
	bool detect_for_video(const uint8_t *rgba, int width, int height, int64_t timestamp_ms, HandKeepMaskResult &out,
			      std::string &error);

	// Updates rasterization / ROI settings without reloading the model.
	void set_mask_size(int width, int height);
	void set_dilation(float dilation_ratio, float min_dilation_px);
	void set_workspace_roi(WorkspaceRoiMode mode, const NormalizedBox &roi);

private:
	HandKeepMaskDetector() = default;

	bool detect_impl(const uint8_t *rgba, int width, int height, bool is_video, int64_t timestamp_ms,
			 HandKeepMaskResult &out, std::string &error);

	void *handle_ = nullptr;
	HandKeepMaskOptions options_{};
	std::vector<char> model_;
};

// ---- Pose Head+Neck Conditional Fallback ----

struct PoseLandmarkPoint {
	float x = 0.0f;
	float y = 0.0f;
	float z = 0.0f;
	float visibility = 1.0f;
	float presence = 1.0f;
	bool has_visibility = false;
	bool has_presence = false;
};

struct PoseHeadRegion {
	// Normalized center and box dimensions in [0, 1] image coordinates.
	float cx = 0.0f;
	float cy = 0.0f;
	float width = 0.0f;
	float height = 0.0f;
	// Generous circular radius (normalized to max(width, height) / 2).
	float radius = 0.0f;
	float confidence = 0.0f;
	bool has_head_landmarks = false;
	bool has_shoulders = false;
};

struct PoseHeadFallbackOptions {
	int max_poses = 2;
	float min_detection_confidence = 0.45f;
	float min_presence_confidence = 0.45f;
	float min_tracking_confidence = 0.45f;
	float min_landmark_visibility = 0.25f;
	// Generous scale multiplier to cover hair, ears, chin, and neck.
	float head_padding = 1.45f;
	bool use_video_mode = false;
};

// Computes a generous head+neck fallback region from MediaPipe pose landmarks
// 0..12 (nose, eyes, ears, mouth, left/right shoulders). Returns false if no
// usable upper-body/head landmarks are present.
bool compute_head_region_from_pose_landmarks(const PoseLandmarkPoint *landmarks, size_t count,
					     float min_landmark_visibility, float head_padding,
					     PoseHeadRegion &out_region);

class PoseHeadFallback {
public:
	static std::unique_ptr<PoseHeadFallback> create(const std::string &dll_path, const std::string &model_path,
							const PoseHeadFallbackOptions &options, std::string &error);
	~PoseHeadFallback();

	PoseHeadFallback(const PoseHeadFallback &) = delete;
	PoseHeadFallback &operator=(const PoseHeadFallback &) = delete;

	// Conditional fallback: call only when primary face detection drops or is low-confidence.
	// `rgba` is tightly packed, width * height * 4 bytes (SRGBA).
	bool detect_heads(const uint8_t *rgba, int width, int height, std::vector<PoseHeadRegion> &regions,
			  std::string &error);
	bool detect_heads_for_video(const uint8_t *rgba, int width, int height, int64_t timestamp_ms,
				    std::vector<PoseHeadRegion> &regions, std::string &error);

private:
	PoseHeadFallback() = default;

	bool detect_impl(const uint8_t *rgba, int width, int height, bool is_video, int64_t timestamp_ms,
			 std::vector<PoseHeadRegion> &regions, std::string &error);

	void *handle_ = nullptr;
	PoseHeadFallbackOptions options_{};
	std::vector<char> model_;
};

// ---- Overhead 180-Degree Inverted Frame Helper ----

// Rotates an RGBA image 180 degrees (both horizontally and vertically).
// `src_stride` is the source row stride in bytes (0 means tightly packed width * 4).
// `dst` must point to at least width * height * 4 bytes (tightly packed) and must
// not alias `src`.
void rotate_rgba_180(const uint8_t *src, int width, int height, uint32_t src_stride, uint8_t *dst);

// Convenience overload returning a newly allocated tightly packed RGBA buffer.
std::vector<uint8_t> rotate_rgba_180(const uint8_t *src, int width, int height, uint32_t src_stride = 0);

// Maps a normalized face/head detection center (cx, cy) and roll angle (radians)
// detected on a 180-degree rotated frame back into the original frame coordinates.
void map_box_from_rotated_180(float &cx, float &cy, float &angle_rad);
