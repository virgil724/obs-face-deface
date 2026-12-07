/*
 * Declarations for the MediaPipe Tasks C API extensions used by the P2
 * multi-task privacy engine (ImageSegmenter, HandLandmarker, PoseLandmarker,
 * and MpImage pixel accessors).
 *
 * Verified directly against the ctypes bindings in the official PyPI wheel
 * mediapipe-1.2.0-py3-none-win_amd64.whl (Apache License 2.0, Copyright The
 * MediaPipe Authors) and the exported symbols of external/mediapipe/libmediapipe.dll.
 *
 * Bump and re-verify this header whenever MEDIAPIPE_VERSION in
 * scripts/setup-deps.ps1 changes.
 */

#pragma once

#include "mediapipe-capi.h"

#include <cstddef>
#include <cstdint>

extern "C" {

// Additional MpImageFormat values from mediapipe/tasks/python/vision/core/image.py
// (mediapipe-capi.h only declares kMpImageFormatSrgba = 2).
enum MpImageFormatExt {
	kMpImageFormatUnknown = 0,
	kMpImageFormatSrgb = 1,
	kMpImageFormatSrgbaExt = 2,
	kMpImageFormatGray8 = 3,
	kMpImageFormatGray16 = 4,
	kMpImageFormatSrgb48 = 7,
	kMpImageFormatSrgba64 = 8,
	kMpImageFormatVec32F1 = 9,
	kMpImageFormatVec32F2 = 12,
	kMpImageFormatVec32F4 = 13,
};

struct MpRectF {
	float left;
	float top;
	float bottom;
	float right;
};

struct MpImageProcessingOptions {
	bool has_region_of_interest;
	MpRectF region_of_interest;
	int rotation_degrees;
};

struct MpStringList {
	char **strings;
	int num_strings;
};

struct MpCategories {
	MpCategory *categories;
	uint32_t categories_count;
};

struct MpLandmark {
	float x;
	float y;
	float z;
	bool has_visibility;
	float visibility;
	bool has_presence;
	float presence;
	char *name;
};

struct MpLandmarks {
	MpLandmark *landmarks;
	uint32_t landmarks_count;
};

struct MpNormalizedLandmark {
	float x;
	float y;
	float z;
	bool has_visibility;
	float visibility;
	bool has_presence;
	float presence;
	char *name;
};

struct MpNormalizedLandmarks {
	MpNormalizedLandmark *landmarks;
	uint32_t landmarks_count;
};

// ---- MpImageSegmenter ----

typedef struct MpImageSegmenterInternal *MpImageSegmenterPtr;

struct MpImageSegmenterResult {
	MpImagePtr *confidence_masks;
	uint32_t confidence_masks_count;
	MpImagePtr category_mask;
	uint32_t has_category_mask;
	float *quality_scores;
	uint32_t quality_scores_count;
};

struct MpImageSegmenterOptions {
	MpBaseOptions base_options;
	MpRunningMode running_mode;
	const char *display_names_locale;
	bool output_confidence_masks;
	bool output_category_mask;
	void (*result_callback)(MpStatus, const MpImageSegmenterResult *, MpImagePtr, int64_t);
};

using MpImageSegmenterCreateFn = MpStatus (*)(MpImageSegmenterOptions *, MpImageSegmenterPtr *, char **);
using MpImageSegmenterSegmentImageFn = MpStatus (*)(MpImageSegmenterPtr, MpImagePtr, const MpImageProcessingOptions *,
						    MpImageSegmenterResult *, char **);
using MpImageSegmenterSegmentForVideoFn = MpStatus (*)(MpImageSegmenterPtr, MpImagePtr,
						       const MpImageProcessingOptions *, int64_t,
						       MpImageSegmenterResult *, char **);
using MpImageSegmenterGetLabelsFn = MpStatus (*)(MpImageSegmenterPtr, MpStringList *, char **);
using MpImageSegmenterCloseResultFn = void (*)(MpImageSegmenterResult *);
using MpImageSegmenterCloseFn = MpStatus (*)(MpImageSegmenterPtr, char **);
using MpStringListFreeFn = void (*)(MpStringList *);

// ---- MpHandLandmarker ----

typedef struct MpHandLandmarkerInternal *MpHandLandmarkerPtr;

struct MpHandLandmarkerResult {
	MpCategories *handedness;
	uint32_t handedness_count;
	MpNormalizedLandmarks *hand_landmarks;
	uint32_t hand_landmarks_count;
	MpLandmarks *hand_world_landmarks;
	uint32_t hand_world_landmarks_count;
};

struct MpHandLandmarkerOptions {
	MpBaseOptions base_options;
	MpRunningMode running_mode;
	int num_hands;
	float min_hand_detection_confidence;
	float min_hand_presence_confidence;
	float min_tracking_confidence;
	void (*result_callback)(MpStatus, const MpHandLandmarkerResult *, MpImagePtr, int64_t);
};

using MpHandLandmarkerCreateFn = MpStatus (*)(MpHandLandmarkerOptions *, MpHandLandmarkerPtr *, char **);
using MpHandLandmarkerDetectImageFn = MpStatus (*)(MpHandLandmarkerPtr, MpImagePtr, const MpImageProcessingOptions *,
						   MpHandLandmarkerResult *, char **);
using MpHandLandmarkerDetectForVideoFn = MpStatus (*)(MpHandLandmarkerPtr, MpImagePtr, const MpImageProcessingOptions *,
						      int64_t, MpHandLandmarkerResult *, char **);
using MpHandLandmarkerCloseResultFn = void (*)(MpHandLandmarkerResult *);
using MpHandLandmarkerCloseFn = MpStatus (*)(MpHandLandmarkerPtr, char **);

// ---- MpPoseLandmarker ----

typedef struct MpPoseLandmarkerInternal *MpPoseLandmarkerPtr;

struct MpPoseLandmarkerResult {
	MpImagePtr *segmentation_masks;
	uint32_t segmentation_masks_count;
	MpNormalizedLandmarks *pose_landmarks;
	uint32_t pose_landmarks_count;
	MpLandmarks *pose_world_landmarks;
	uint32_t pose_world_landmarks_count;
};

struct MpPoseLandmarkerOptions {
	MpBaseOptions base_options;
	MpRunningMode running_mode;
	int num_poses;
	float min_pose_detection_confidence;
	float min_pose_presence_confidence;
	float min_tracking_confidence;
	bool output_segmentation_masks;
	void (*result_callback)(MpStatus, const MpPoseLandmarkerResult *, MpImagePtr, int64_t);
};

using MpPoseLandmarkerCreateFn = MpStatus (*)(MpPoseLandmarkerOptions *, MpPoseLandmarkerPtr *, char **);
using MpPoseLandmarkerDetectImageFn = MpStatus (*)(MpPoseLandmarkerPtr, MpImagePtr, const MpImageProcessingOptions *,
						   MpPoseLandmarkerResult *, char **);
using MpPoseLandmarkerDetectForVideoFn = MpStatus (*)(MpPoseLandmarkerPtr, MpImagePtr, const MpImageProcessingOptions *,
						      int64_t, MpPoseLandmarkerResult *, char **);
using MpPoseLandmarkerCloseResultFn = void (*)(MpPoseLandmarkerResult *);
using MpPoseLandmarkerCloseFn = MpStatus (*)(MpPoseLandmarkerPtr, char **);

// ---- MpImage accessors ----

using MpImageIsEmptyFn = bool (*)(MpImagePtr);
using MpImageGetWidthFn = int (*)(MpImagePtr);
using MpImageGetHeightFn = int (*)(MpImagePtr);
using MpImageGetChannelsFn = int (*)(MpImagePtr);
using MpImageGetWidthStepFn = int (*)(MpImagePtr);
using MpImageGetFormatFn = int (*)(MpImagePtr);
using MpImageDataUint8Fn = MpStatus (*)(MpImagePtr, const uint8_t **, char **);
using MpImageDataFloat32Fn = MpStatus (*)(MpImagePtr, const float **, char **);

} // extern "C"

#if defined(__cplusplus) && defined(_WIN64)
// Compile-time ABI guards against Win64 ctypes layouts in mediapipe-1.2.0-py3-none-win_amd64.whl.
static_assert(sizeof(MpBaseOptions) == 72, "MpBaseOptions Win64 ABI mismatch");
static_assert(sizeof(MpImageProcessingOptions) == 24, "MpImageProcessingOptions Win64 ABI mismatch");
static_assert(offsetof(MpImageProcessingOptions, region_of_interest) == 4, "MpImageProcessingOptions offset mismatch");
static_assert(offsetof(MpImageProcessingOptions, rotation_degrees) == 20, "MpImageProcessingOptions offset mismatch");

static_assert(sizeof(MpStringList) == 16, "MpStringList Win64 ABI mismatch");
static_assert(sizeof(MpCategories) == 16, "MpCategories Win64 ABI mismatch");

static_assert(sizeof(MpLandmark) == 40, "MpLandmark Win64 ABI mismatch");
static_assert(offsetof(MpLandmark, has_visibility) == 12, "MpLandmark offset mismatch");
static_assert(offsetof(MpLandmark, visibility) == 16, "MpLandmark offset mismatch");
static_assert(offsetof(MpLandmark, has_presence) == 20, "MpLandmark offset mismatch");
static_assert(offsetof(MpLandmark, presence) == 24, "MpLandmark offset mismatch");
static_assert(offsetof(MpLandmark, name) == 32, "MpLandmark offset mismatch");
static_assert(sizeof(MpNormalizedLandmark) == 40, "MpNormalizedLandmark Win64 ABI mismatch");
static_assert(sizeof(MpLandmarks) == 16, "MpLandmarks Win64 ABI mismatch");
static_assert(sizeof(MpNormalizedLandmarks) == 16, "MpNormalizedLandmarks Win64 ABI mismatch");

static_assert(sizeof(MpImageSegmenterResult) == 48, "MpImageSegmenterResult Win64 ABI mismatch");
static_assert(offsetof(MpImageSegmenterResult, category_mask) == 16, "MpImageSegmenterResult offset mismatch");
static_assert(offsetof(MpImageSegmenterResult, has_category_mask) == 24, "MpImageSegmenterResult offset mismatch");
static_assert(offsetof(MpImageSegmenterResult, quality_scores) == 32, "MpImageSegmenterResult offset mismatch");
static_assert(sizeof(MpImageSegmenterOptions) == 104, "MpImageSegmenterOptions Win64 ABI mismatch");
static_assert(offsetof(MpImageSegmenterOptions, display_names_locale) == 80, "MpImageSegmenterOptions offset mismatch");
static_assert(offsetof(MpImageSegmenterOptions, output_confidence_masks) == 88,
	      "MpImageSegmenterOptions offset mismatch");
static_assert(offsetof(MpImageSegmenterOptions, output_category_mask) == 89, "MpImageSegmenterOptions offset mismatch");
static_assert(offsetof(MpImageSegmenterOptions, result_callback) == 96, "MpImageSegmenterOptions offset mismatch");

static_assert(sizeof(MpHandLandmarkerResult) == 48, "MpHandLandmarkerResult Win64 ABI mismatch");
static_assert(offsetof(MpHandLandmarkerResult, hand_landmarks) == 16, "MpHandLandmarkerResult offset mismatch");
static_assert(offsetof(MpHandLandmarkerResult, hand_world_landmarks) == 32, "MpHandLandmarkerResult offset mismatch");
static_assert(sizeof(MpHandLandmarkerOptions) == 104, "MpHandLandmarkerOptions Win64 ABI mismatch");
static_assert(offsetof(MpHandLandmarkerOptions, num_hands) == 76, "MpHandLandmarkerOptions offset mismatch");
static_assert(offsetof(MpHandLandmarkerOptions, min_tracking_confidence) == 88,
	      "MpHandLandmarkerOptions offset mismatch");
static_assert(offsetof(MpHandLandmarkerOptions, result_callback) == 96, "MpHandLandmarkerOptions offset mismatch");

static_assert(sizeof(MpPoseLandmarkerResult) == 48, "MpPoseLandmarkerResult Win64 ABI mismatch");
static_assert(offsetof(MpPoseLandmarkerResult, pose_landmarks) == 16, "MpPoseLandmarkerResult offset mismatch");
static_assert(offsetof(MpPoseLandmarkerResult, pose_world_landmarks) == 32, "MpPoseLandmarkerResult offset mismatch");
static_assert(sizeof(MpPoseLandmarkerOptions) == 104, "MpPoseLandmarkerOptions Win64 ABI mismatch");
static_assert(offsetof(MpPoseLandmarkerOptions, output_segmentation_masks) == 92,
	      "MpPoseLandmarkerOptions offset mismatch");
static_assert(offsetof(MpPoseLandmarkerOptions, result_callback) == 96, "MpPoseLandmarkerOptions offset mismatch");
#endif
