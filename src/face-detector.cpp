#include "face-detector.hpp"
#include "mediapipe-capi.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace {

// The detector is created permissively and the user-facing threshold is applied
// to its results, so dragging the slider does not reload the model.
constexpr float kDetectorFloorConfidence = 0.2f;
constexpr float kSuppressionThreshold = 0.3f;

// BlazeFace keypoint order: right eye, left eye, nose, mouth, right ear, left ear.
constexpr uint32_t kRightEye = 0;
constexpr uint32_t kLeftEye = 1;

struct MediaPipeApi {
	MpFaceDetectorCreateFn face_detector_create;
	MpFaceDetectorDetectImageFn face_detector_detect_image;
	MpFaceDetectorCloseResultFn face_detector_close_result;
	MpFaceDetectorCloseFn face_detector_close;
	MpImageCreateFromUint8DataFn image_create;
	MpImageFreeFn image_free;
	MpErrorFreeFn error_free;
};

std::wstring to_wide(const std::string &utf8)
{
	const int length = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
	std::wstring wide(length, L'\0');
	MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), wide.data(), length);
	return wide;
}

template<typename Fn> bool resolve(HMODULE module, const char *name, Fn &out, std::string &error)
{
	out = reinterpret_cast<Fn>(GetProcAddress(module, name));
	if (!out)
		error = std::string("libmediapipe.dll has no export ") + name;
	return out != nullptr;
}

// libmediapipe.dll is loaded once and stays loaded: MediaPipe keeps process-wide
// static state that is not safe to unload.
const MediaPipeApi *load_api(const std::string &dll_path, std::string &error)
{
	static std::mutex mutex;
	static MediaPipeApi api;
	static bool loaded = false;

	std::lock_guard lock(mutex);
	if (loaded)
		return &api;

	HMODULE module = LoadLibraryExW(to_wide(dll_path).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
	if (!module) {
		error = "cannot load " + dll_path + " (Win32 error " + std::to_string(GetLastError()) + ")";
		return nullptr;
	}

	if (!resolve(module, "MpFaceDetectorCreate", api.face_detector_create, error) ||
	    !resolve(module, "MpFaceDetectorDetectImage", api.face_detector_detect_image, error) ||
	    !resolve(module, "MpFaceDetectorCloseResult", api.face_detector_close_result, error) ||
	    !resolve(module, "MpFaceDetectorClose", api.face_detector_close, error) ||
	    !resolve(module, "MpImageCreateFromUint8Data", api.image_create, error) ||
	    !resolve(module, "MpImageFree", api.image_free, error) ||
	    !resolve(module, "MpErrorFree", api.error_free, error))
		return nullptr;

	loaded = true;
	return &api;
}

// Only reachable once load_api has succeeded.
const MediaPipeApi &api()
{
	std::string unused;
	return *load_api({}, unused);
}

std::string take_error(char *message, const char *fallback)
{
	if (!message)
		return fallback;
	std::string text = message;
	api().error_free(message);
	return text;
}

} // namespace

std::unique_ptr<MediaPipeFaceDetector> MediaPipeFaceDetector::create(const std::string &dll_path,
								     const std::string &model_path, std::string &error)
{
	if (!load_api(dll_path, error))
		return nullptr;

	std::unique_ptr<MediaPipeFaceDetector> detector(new MediaPipeFaceDetector());

	// Passed as a buffer so that non-ASCII install paths work.
	std::ifstream file(std::filesystem::path(to_wide(model_path)), std::ios::binary);
	if (!file) {
		error = "cannot read model " + model_path;
		return nullptr;
	}
	detector->model_.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());

	MpFaceDetectorOptions options = {};
	options.base_options.model_asset_buffer = detector->model_.data();
	options.base_options.model_asset_buffer_count = static_cast<unsigned int>(detector->model_.size());
	options.base_options.delegate = MP_DELEGATE_CPU;
	options.base_options.host_system = MP_HOST_SYSTEM_WINDOWS;
	options.running_mode = MP_RUNNING_MODE_IMAGE;
	options.min_detection_confidence = kDetectorFloorConfidence;
	options.min_suppression_threshold = kSuppressionThreshold;

	MpFaceDetectorPtr handle = nullptr;
	char *message = nullptr;
	if (api().face_detector_create(&options, &handle, &message) != kMpOk) {
		error = take_error(message, "MpFaceDetectorCreate failed");
		return nullptr;
	}
	detector->handle_ = handle;
	return detector;
}

MediaPipeFaceDetector::~MediaPipeFaceDetector()
{
	if (!handle_)
		return;
	char *message = nullptr;
	if (api().face_detector_close(static_cast<MpFaceDetectorPtr>(handle_), &message) != kMpOk && message)
		api().error_free(message);
}

bool MediaPipeFaceDetector::detect(const uint8_t *rgba, int width, int height, std::vector<FaceDetection> &faces,
				   std::string &error)
{
	faces.clear();

	MpImagePtr image = nullptr;
	char *message = nullptr;
	if (api().image_create(kMpImageFormatSrgba, width, height, rgba, width * height * 4, &image, &message) !=
	    kMpOk) {
		error = take_error(message, "MpImageCreateFromUint8Data failed");
		return false;
	}

	MpFaceDetectorResult result = {};
	const MpStatus status = api().face_detector_detect_image(static_cast<MpFaceDetectorPtr>(handle_), image,
								 nullptr, &result, &message);
	api().image_free(image);
	if (status != kMpOk) {
		error = take_error(message, "MpFaceDetectorDetectImage failed");
		return false;
	}

	for (uint32_t i = 0; i < result.detections_count; i++) {
		const MpDetection &detection = result.detections[i];
		const MpRect &box = detection.bounding_box;

		FaceDetection face = {};
		face.cx = 0.5f * (box.left + box.right) / width;
		face.cy = 0.5f * (box.top + box.bottom) / height;
		face.width = static_cast<float>(box.right - box.left) / width;
		face.height = static_cast<float>(box.bottom - box.top) / height;
		face.score = detection.categories_count > 0 ? detection.categories[0].score : 0.0f;

		if (detection.keypoints_count > kLeftEye) {
			const MpNormalizedKeypoint &right = detection.keypoints[kRightEye];
			const MpNormalizedKeypoint &left = detection.keypoints[kLeftEye];
			face.angle = std::atan2((left.y - right.y) * height, (left.x - right.x) * width);
		}
		faces.push_back(face);
	}
	api().face_detector_close_result(&result);
	return true;
}

DetectionWorker::DetectionWorker(std::string dll_path, ErrorLog log_error)
	: dll_path_(std::move(dll_path)),
	  log_error_(std::move(log_error))
{
	thread_ = std::thread(&DetectionWorker::run, this);
}

DetectionWorker::~DetectionWorker()
{
	{
		std::lock_guard lock(mutex_);
		stopping_ = true;
	}
	wake_.notify_all();
	thread_.join();
}

void DetectionWorker::set_model(const std::string &model_path)
{
	{
		std::lock_guard lock(mutex_);
		if (model_path == model_path_)
			return;
		model_path_ = model_path;
		model_changed_ = true;
	}
	wake_.notify_all();
}

void DetectionWorker::submit(const uint8_t *rgba, int width, int height, uint32_t stride, uint64_t capture_ns)
{
	{
		std::lock_guard lock(mutex_);
		const size_t row_bytes = static_cast<size_t>(width) * 4;
		pending_.resize(row_bytes * height);
		for (int y = 0; y < height; y++)
			std::memcpy(pending_.data() + y * row_bytes, rgba + static_cast<size_t>(y) * stride, row_bytes);
		pending_width_ = width;
		pending_height_ = height;
		pending_capture_ns_ = capture_ns;
		has_pending_ = true;
	}
	wake_.notify_all();
}

bool DetectionWorker::take_result(DetectionBatch &batch)
{
	std::lock_guard lock(mutex_);
	if (!has_result_)
		return false;
	batch = std::move(result_);
	has_result_ = false;
	return true;
}

void DetectionWorker::run()
{
	std::unique_ptr<MediaPipeFaceDetector> detector;
	std::vector<uint8_t> frame;
	std::vector<FaceDetection> faces;
	std::string reported_error;

	const auto report = [&](const std::string &error) {
		if (error != reported_error) {
			reported_error = error;
			log_error_(error);
		}
	};

	for (;;) {
		int width = 0;
		int height = 0;
		uint64_t capture_ns = 0;
		std::string new_model;
		bool load_model = false;
		bool run_detection = false;
		{
			std::unique_lock lock(mutex_);
			wake_.wait(lock, [&] { return stopping_ || model_changed_ || has_pending_; });
			if (stopping_)
				return;
			if (model_changed_) {
				new_model = model_path_;
				load_model = true;
				model_changed_ = false;
			} else {
				frame.swap(pending_);
				width = pending_width_;
				height = pending_height_;
				capture_ns = pending_capture_ns_;
				has_pending_ = false;
				run_detection = true;
			}
		}

		if (load_model) {
			detector.reset();
			std::string error;
			detector = MediaPipeFaceDetector::create(dll_path_, new_model, error);
			if (detector)
				reported_error.clear();
			else
				report(error);
			continue;
		}

		if (!run_detection || !detector)
			continue;

		const auto start = std::chrono::steady_clock::now();
		std::string error;
		const bool ok = detector->detect(frame.data(), width, height, faces, error);
		const auto elapsed = std::chrono::steady_clock::now() - start;
		if (!ok) {
			report(error);
			continue;
		}
		detect_count_++;
		detect_total_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();

		const float min_confidence = min_confidence_;
		faces.erase(std::remove_if(faces.begin(), faces.end(),
					   [&](const FaceDetection &face) { return face.score < min_confidence; }),
			    faces.end());

		std::lock_guard lock(mutex_);
		result_.capture_ns = capture_ns;
		result_.faces = faces;
		has_result_ = true;
	}
}
