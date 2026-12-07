/*
 * OBS-free MediaPipe ImageSegmenter wrapper for head/hair/neck and person
 * silhouette privacy masking.
 *
 * Dynamically resolves MpImageSegmenter* from libmediapipe.dll (reusing an
 * already-loaded module handle if MediaPipeFaceDetector loaded it first).
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

enum class SegmentationMode {
	// selfie_multiclass_256x256.tflite: 6-class segmentation
	// (0=background, 1=hair, 2=body-skin, 3=face-skin, 4=clothes, 5=others).
	SelfieMulticlass,
	// selfie_segmenter_landscape.tflite: binary person silhouette mask.
	SelfieLandscape,
};

namespace MulticlassMaskFlags {
constexpr uint32_t kHair = 1u << 1;
constexpr uint32_t kBodySkin = 1u << 2;
constexpr uint32_t kFaceSkin = 1u << 3;
constexpr uint32_t kClothes = 1u << 4;
constexpr uint32_t kOthers = 1u << 5;

// Head + hair + face skin + head accessories (default for head/hair/neck masking).
constexpr uint32_t kHeadHairFace = kHair | kFaceSkin | kOthers;
// Head + hair + face + body skin (includes exposed neck/arms).
constexpr uint32_t kHeadAndSkin = kHair | kBodySkin | kFaceSkin | kOthers;
// Entire foreground person silhouette.
constexpr uint32_t kFullPerson = kHair | kBodySkin | kFaceSkin | kClothes | kOthers;
} // namespace MulticlassMaskFlags

struct PrivacySegmenterOptions {
	SegmentationMode mode = SegmentationMode::SelfieMulticlass;
	// Bitmask of MulticlassMaskFlags used when mode == SelfieMulticlass.
	uint32_t multiclass_flags = MulticlassMaskFlags::kHeadHairFace;
	// If false (default), runs in MP_RUNNING_MODE_IMAGE. If true, runs in
	// MP_RUNNING_MODE_VIDEO and callers should use segment_for_video().
	bool use_video_mode = false;
	// When <= 0.0f, outputs soft confidence alpha in [0, 255].
	// When > 0.0f, outputs 255 where combined probability >= threshold, else 0.
	float binary_threshold = 0.0f;
};

struct SegmentationMask {
	int width = 0;
	int height = 0;
	// Tightly packed width * height bytes: 0 = background/keep, 255 = masked foreground.
	std::vector<uint8_t> data;
	// Fraction of pixels with mask value >= 128, in [0.0, 1.0].
	float foreground_coverage = 0.0f;
};

class PrivacySegmenter {
public:
	// Returns nullptr and fills `error` on failure. All paths are UTF-8.
	// If `dll_path` is empty, resolves symbols from an already-loaded libmediapipe.dll.
	static std::unique_ptr<PrivacySegmenter> create(const std::string &dll_path, const std::string &model_path,
							const PrivacySegmenterOptions &options, std::string &error);
	~PrivacySegmenter();

	PrivacySegmenter(const PrivacySegmenter &) = delete;
	PrivacySegmenter &operator=(const PrivacySegmenter &) = delete;

	// `rgba` is tightly packed, width * height * 4 bytes (SRGBA).
	// Valid when created with use_video_mode == false.
	bool segment(const uint8_t *rgba, int width, int height, SegmentationMask &out, std::string &error);

	// Monotonically increasing timestamp_ms required.
	// Valid when created with use_video_mode == true.
	bool segment_for_video(const uint8_t *rgba, int width, int height, int64_t timestamp_ms, SegmentationMask &out,
			       std::string &error);

	// Updates selected classes / threshold without reloading the model.
	void set_multiclass_flags(uint32_t flags) { options_.multiclass_flags = flags; }
	void set_binary_threshold(float threshold) { options_.binary_threshold = threshold; }

	SegmentationMode mode() const { return options_.mode; }
	const std::vector<std::string> &labels() const { return labels_; }
	uint32_t last_channel_count() const { return last_channel_count_; }

private:
	PrivacySegmenter() = default;

	bool segment_impl(const uint8_t *rgba, int width, int height, bool is_video, int64_t timestamp_ms,
			  SegmentationMask &out, std::string &error);

	void *handle_ = nullptr;
	PrivacySegmenterOptions options_{};
	std::vector<char> model_;
	std::vector<std::string> labels_;
	uint32_t last_channel_count_ = 0;
};
