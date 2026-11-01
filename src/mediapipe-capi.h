/*
 * Declarations for the subset of the MediaPipe Tasks C API used by this plugin.
 *
 * Mirrors mediapipe/tasks/c/ at tag v1.2.0 (Apache License 2.0, Copyright The
 * MediaPipe Authors). The struct layouts must match libmediapipe.dll, so bump
 * this file together with MEDIAPIPE_VERSION in scripts/setup-deps.ps1.
 */

#pragma once

#include <cstdint>

extern "C" {

typedef enum MpStatus { kMpOk = 0 } MpStatus;

enum MpDelegate { MP_DELEGATE_CPU = 0, MP_DELEGATE_GPU = 1 };

enum MpHostEnvironment { MP_HOST_ENVIRONMENT_UNKNOWN = 0 };

enum MpHostSystem { MP_HOST_SYSTEM_UNKNOWN = 0, MP_HOST_SYSTEM_WINDOWS = 3 };

struct MpBaseOptions {
	const char *model_asset_buffer;
	unsigned int model_asset_buffer_count;
	const char *model_asset_path;
	int file_descriptor;
	MpDelegate delegate;
	MpHostEnvironment host_environment;
	MpHostSystem host_system;
	const char *host_version;
	const char *ca_bundle_path;
	const char *app_id;
	const char *app_version;
};

enum MpRunningMode { MP_RUNNING_MODE_IMAGE = 1, MP_RUNNING_MODE_VIDEO = 2, MP_RUNNING_MODE_LIVE_STREAM = 3 };

typedef enum MpImageFormat { kMpImageFormatSrgba = 2 } MpImageFormat;

typedef struct MpImageInternal *MpImagePtr;
typedef struct MpFaceDetectorInternal *MpFaceDetectorPtr;

struct MpCategory {
	int index;
	float score;
	char *category_name;
	char *display_name;
};

struct MpRect {
	int left;
	int top;
	int bottom;
	int right;
};

struct MpNormalizedKeypoint {
	float x;
	float y;
	char *label;
	float score;
	bool has_score;
};

struct MpDetection {
	MpCategory *categories;
	uint32_t categories_count;
	MpRect bounding_box;
	MpNormalizedKeypoint *keypoints;
	uint32_t keypoints_count;
};

struct MpFaceDetectorResult {
	MpDetection *detections;
	uint32_t detections_count;
};

struct MpImageProcessingOptions;

struct MpFaceDetectorOptions {
	MpBaseOptions base_options;
	MpRunningMode running_mode;
	float min_detection_confidence;
	float min_suppression_threshold;
	void (*result_callback)(MpStatus, const MpFaceDetectorResult *, MpImagePtr, int64_t);
};

using MpFaceDetectorCreateFn = MpStatus (*)(MpFaceDetectorOptions *, MpFaceDetectorPtr *, char **);
using MpFaceDetectorDetectImageFn = MpStatus (*)(MpFaceDetectorPtr, MpImagePtr, const MpImageProcessingOptions *,
						 MpFaceDetectorResult *, char **);
using MpFaceDetectorCloseResultFn = void (*)(MpFaceDetectorResult *);
using MpFaceDetectorCloseFn = MpStatus (*)(MpFaceDetectorPtr, char **);
using MpImageCreateFromUint8DataFn = MpStatus (*)(MpImageFormat, int, int, const uint8_t *, int, MpImagePtr *, char **);
using MpImageFreeFn = void (*)(MpImagePtr);
using MpErrorFreeFn = void (*)(char *);

} // extern "C"
