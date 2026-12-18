#include "face-detector.hpp"
#include "mediapipe-capi.h"
#include "onnx-scrfd-detector.hpp"
#include "onnx-text-detector.hpp"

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
constexpr float kScrfdIouThreshold = 0.4f;
constexpr size_t kMaxPendingLookaheadFrames = 4;
constexpr size_t kMaxCompletedBatches = 16;

// BlazeFace keypoint indices needed for eye-line roll angle.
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

std::string to_utf8(const std::wstring &wide)
{
	if (wide.empty())
		return {};
	const int length = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0,
					       nullptr, nullptr);
	if (length <= 0)
		return {};
	std::string utf8(static_cast<size_t>(length), '\0');
	WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), utf8.data(), length, nullptr,
			    nullptr);
	return utf8;
}

std::string resolve_ort_dll_path(const std::string &configured_ort_path, const std::string &mp_dll_path)
{
	if (!configured_ort_path.empty())
		return configured_ort_path;
	if (mp_dll_path.empty())
		return {};
	const std::filesystem::path p(to_wide(mp_dll_path));
	if (_wcsicmp(p.filename().wstring().c_str(), L"onnxruntime.dll") == 0)
		return mp_dll_path;
	return to_utf8((p.parent_path() / L"onnxruntime.dll").wstring());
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

	HMODULE module = GetModuleHandleW(L"libmediapipe.dll");
	if (!module) {
		if (dll_path.empty()) {
			error = "libmediapipe.dll is not loaded and no dll_path was provided";
			return nullptr;
		}
		module = LoadLibraryExW(to_wide(dll_path).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
		if (!module) {
			error = "cannot load " + dll_path + " (Win32 error " + std::to_string(GetLastError()) + ")";
			return nullptr;
		}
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

		const uint32_t kp_count =
			std::min<uint32_t>(detection.keypoints_count, static_cast<uint32_t>(kBlazeFaceKeypointCount));
		for (uint32_t k = 0; k < kp_count; k++)
			face.keypoints[k] = {detection.keypoints[k].x, detection.keypoints[k].y};
		face.has_keypoints = (kp_count >= kBlazeFaceKeypointCount);

		if (kp_count > kLeftEye) {
			const FaceKeypoint &right = face.keypoints[kRightEye];
			const FaceKeypoint &left = face.keypoints[kLeftEye];
			face.angle = std::atan2((left.y - right.y) * height, (left.x - right.x) * width);
			face.profile_risk = compute_profile_risk(face.keypoints, kp_count, static_cast<float>(width),
								 static_cast<float>(height));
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

bool DetectionWorker::set_model(const std::string &model_path)
{
	{
		std::lock_guard lock(mutex_);
		if (model_path == scenario_config_.face_model_path && config_changed_ == false &&
		    !scenario_config_.face_model_path.empty())
			return false;
		scenario_config_.face_model_path = model_path;
		config_changed_ = true;
		reloading_.store(true, std::memory_order_release);
		generation_++;
		pending_queue_.clear();
		results_queue_.clear();
	}
	wake_.notify_all();
	return true;
}

bool DetectionWorker::set_scenario_config(const ScenarioWorkerConfig &config)
{
	bool structural_change = false;
	{
		std::lock_guard lock(mutex_);
		const ScenarioWorkerConfig &prev = scenario_config_;
		const bool mode_changed = (config.mode != prev.mode);
		const bool face_needed_now = (config.mode == ScenarioMode::FaceMask) ||
					     (config.mode == ScenarioMode::HandcamGuard &&
					      (config.intrusion_latch || !config.keep_hands_only));
		const bool face_needed_prev = (prev.mode == ScenarioMode::FaceMask) ||
					      (prev.mode == ScenarioMode::HandcamGuard &&
					       (prev.intrusion_latch || !prev.keep_hands_only));
		const bool face_changed =
			(face_needed_now != face_needed_prev) ||
			(face_needed_now && config.face_model_path != prev.face_model_path);

		const bool pose_needed_now = (config.mode == ScenarioMode::FaceMask && config.pose_fallback);
		const bool pose_needed_prev = (prev.mode == ScenarioMode::FaceMask && prev.pose_fallback);
		const bool pose_changed =
			(pose_needed_now != pose_needed_prev) ||
			(pose_needed_now && config.pose_model_path != prev.pose_model_path);

		const bool hand_needed_now = (config.mode == ScenarioMode::HandcamGuard && config.keep_hands_only);
		const bool hand_needed_prev = (prev.mode == ScenarioMode::HandcamGuard && prev.keep_hands_only);
		const bool hand_changed =
			(hand_needed_now != hand_needed_prev) ||
			(hand_needed_now && config.hand_model_path != prev.hand_model_path);

		const bool head_seg_changed = (config.mode == ScenarioMode::HeadSegmentation) &&
					      (mode_changed || config.head_seg_model_path != prev.head_seg_model_path);
		const bool person_seg_changed =
			(config.mode == ScenarioMode::PersonSilhouette) &&
			(mode_changed || config.person_seg_model_path != prev.person_seg_model_path);

		const bool scrfd_needed_now = (config.mode == ScenarioMode::OutdoorIrl);
		const bool scrfd_needed_prev = (prev.mode == ScenarioMode::OutdoorIrl);
		const bool scrfd_changed =
			(scrfd_needed_now != scrfd_needed_prev) ||
			(scrfd_needed_now && (config.scrfd_model_path != prev.scrfd_model_path ||
					      config.ort_dll_path != prev.ort_dll_path ||
					      config.scrfd_use_directml != prev.scrfd_use_directml));

		const bool text_needed_now = config.blur_text;
		const bool text_needed_prev = prev.blur_text;
		const bool text_changed =
			(text_needed_now != text_needed_prev) ||
			(text_needed_now && (config.text_model_path != prev.text_model_path ||
					     config.ort_dll_path != prev.ort_dll_path ||
					     config.text_use_directml != prev.text_use_directml));

		structural_change = mode_changed || face_changed || pose_changed || hand_changed || head_seg_changed ||
				    person_seg_changed || scrfd_changed || text_changed;
		scenario_config_ = config;
		if (structural_change) {
			config_changed_ = true;
			reloading_.store(true, std::memory_order_release);
			generation_++;
			pending_queue_.clear();
			results_queue_.clear();
		}
	}
	if (structural_change)
		wake_.notify_all();
	return structural_change;
}

std::string DetectionWorker::last_error_message() const
{
	std::lock_guard lock(error_mutex_);
	return last_error_;
}

std::string DetectionWorker::active_provider() const
{
	std::lock_guard lock(error_mutex_);
	return active_provider_;
}

std::string DetectionWorker::provider_fallback_reason() const
{
	std::lock_guard lock(error_mutex_);
	return provider_fallback_reason_;
}

uint64_t DetectionWorker::invalidate()
{
	std::lock_guard lock(mutex_);
	generation_++;
	pending_queue_.clear();
	results_queue_.clear();
	return generation_;
}

void DetectionWorker::submit(const uint8_t *rgba, int width, int height, uint32_t stride, uint64_t capture_ns,
			     uint64_t generation, uint64_t frame_id)
{
	{
		std::lock_guard lock(mutex_);
		if (generation != 0 && generation != generation_)
			return;
		const size_t row_bytes = static_cast<size_t>(width) * 4;
		PendingFrame item;
		const bool single_slot_latest =
			(frame_id == 0) || (scenario_config_.mode == ScenarioMode::HeadSegmentation) ||
			(scenario_config_.mode == ScenarioMode::OutdoorIrl);
		if (single_slot_latest && !pending_queue_.empty()) {
			// Reuse buffer in zero-latency or sub-framerate mode (newest-frame-wins,
			// preserving its real frame_id and capture_ns so no stale backlog builds up).
			item.pixels = std::move(pending_queue_.back().pixels);
			pending_queue_.clear();
		} else if (!single_slot_latest && pending_queue_.size() >= kMaxPendingLookaheadFrames) {
			item.pixels = std::move(pending_queue_.front().pixels);
			pending_queue_.pop_front();
		}
		item.pixels.resize(row_bytes * height);
		for (int y = 0; y < height; y++)
			std::memcpy(item.pixels.data() + y * row_bytes, rgba + static_cast<size_t>(y) * stride,
				    row_bytes);
		item.width = width;
		item.height = height;
		item.capture_ns = capture_ns;
		item.generation = generation != 0 ? generation : generation_;
		item.frame_id = frame_id;
		pending_queue_.push_back(std::move(item));
	}
	wake_.notify_all();
}

bool DetectionWorker::take_result(DetectionBatch &batch)
{
	std::lock_guard lock(mutex_);
	if (results_queue_.empty())
		return false;
	batch = std::move(results_queue_.front());
	results_queue_.pop_front();
	return true;
}

void DetectionWorker::run()
{
	std::unique_ptr<MediaPipeFaceDetector> face_detector;
	std::unique_ptr<PoseHeadFallback> pose_fallback;
	std::unique_ptr<HandKeepMaskDetector> hand_detector;
	std::unique_ptr<PrivacySegmenter> segmenter;
	std::unique_ptr<OnnxScrfdDetector> scrfd_detector;
	std::unique_ptr<OnnxTextDetector> text_detector;

	std::string loaded_face_model;
	std::string loaded_pose_model;
	std::string loaded_hand_model;
	std::string loaded_seg_model;
	std::string loaded_scrfd_model;
	std::string loaded_scrfd_ort_dll;
	bool loaded_scrfd_use_dml = true;
	std::string loaded_text_model;
	std::string loaded_text_ort_dll;
	bool loaded_text_use_dml = true;
	uint64_t text_frame_counter = 0;
	TextMaskBuffer last_text_mask;
	std::vector<TextDetectionBox> last_text_boxes;
	SegmentationMode loaded_seg_mode = SegmentationMode::SelfieLandscape;

	ScenarioWorkerConfig active_cfg{};
	bool models_ready = false;

	PendingFrame current;
	std::vector<FaceDetection> faces;
	std::vector<FaceDetection> rot_faces;
	std::vector<PoseHeadRegion> pose_regions;
	std::vector<HandDetection> prev_hands;
	std::vector<uint8_t> rotated_buf;
	uint64_t prev_hands_generation = 0;
	std::string reported_error;

	const auto report = [&](const std::string &error) {
		{
			std::lock_guard lock(error_mutex_);
			last_error_ = error;
		}
		if (error != reported_error) {
			reported_error = error;
			log_error_(error);
		}
	};
	const auto clear_error = [&]() {
		reported_error.clear();
		std::lock_guard lock(error_mutex_);
		last_error_.clear();
	};
	const auto set_provider_telemetry = [&](const std::string &provider, const std::string &fallback) {
		std::lock_guard lock(error_mutex_);
		active_provider_ = provider;
		provider_fallback_reason_ = fallback;
	};

	for (;;) {
		bool reload_models = false;
		bool run_detection = false;
		{
			std::unique_lock lock(mutex_);
			wake_.wait(lock, [&] { return stopping_ || config_changed_ || !pending_queue_.empty(); });
			if (stopping_)
				return;
			active_cfg = scenario_config_;
			if (config_changed_) {
				reload_models = true;
				config_changed_ = false;
			} else {
				current = std::move(pending_queue_.front());
				pending_queue_.pop_front();
				run_detection = true;
			}
		}

		if (reload_models) {
			prev_hands.clear();
			const bool need_face = (active_cfg.mode == ScenarioMode::FaceMask) ||
					       (active_cfg.mode == ScenarioMode::HandcamGuard &&
						(active_cfg.intrusion_latch || !active_cfg.keep_hands_only));
			const bool need_pose = (active_cfg.mode == ScenarioMode::FaceMask && active_cfg.pose_fallback);
			const bool need_hand =
				(active_cfg.mode == ScenarioMode::HandcamGuard && active_cfg.keep_hands_only);
			const bool need_head_seg = (active_cfg.mode == ScenarioMode::HeadSegmentation);
			const bool need_person_seg = (active_cfg.mode == ScenarioMode::PersonSilhouette);
			const bool need_seg = need_head_seg || need_person_seg;
			const bool need_scrfd = (active_cfg.mode == ScenarioMode::OutdoorIrl);
			const bool need_text = active_cfg.blur_text;

			// Release models not needed by the active scenario mode immediately.
			if (!need_face) {
				face_detector.reset();
				loaded_face_model.clear();
			}
			if (!need_pose) {
				pose_fallback.reset();
				loaded_pose_model.clear();
			}
			if (!need_hand) {
				hand_detector.reset();
				loaded_hand_model.clear();
			}
			if (!need_seg) {
				segmenter.reset();
				loaded_seg_model.clear();
			}
			if (!need_scrfd) {
				scrfd_detector.reset();
				loaded_scrfd_model.clear();
				loaded_scrfd_ort_dll.clear();
				set_provider_telemetry("", "");
			}
			if (!need_text) {
				text_detector.reset();
				loaded_text_model.clear();
				loaded_text_ort_dll.clear();
				text_frame_counter = 0;
				last_text_mask.clear();
				last_text_boxes.clear();
			}

			bool all_ok = true;
			std::string first_err;
			const auto record_err = [&](const std::string &err) {
				all_ok = false;
				if (first_err.empty())
					first_err = err;
			};

			if (need_face && (!face_detector || loaded_face_model != active_cfg.face_model_path)) {
				face_detector.reset();
				loaded_face_model.clear();
				if (active_cfg.face_model_path.empty()) {
					record_err("face detection model file is missing");
				} else {
					std::string err;
					face_detector =
						MediaPipeFaceDetector::create(dll_path_, active_cfg.face_model_path, err);
					if (face_detector)
						loaded_face_model = active_cfg.face_model_path;
					else
						record_err(err);
				}
			}

			if (need_pose && (!pose_fallback || loaded_pose_model != active_cfg.pose_model_path)) {
				pose_fallback.reset();
				loaded_pose_model.clear();
				if (active_cfg.pose_model_path.empty()) {
					record_err("pose_landmarker_lite.task is missing");
				} else {
					PoseHeadFallbackOptions opts{};
					opts.max_poses = 2;
					opts.head_padding = 1.45f;
					std::string err;
					pose_fallback = PoseHeadFallback::create(dll_path_, active_cfg.pose_model_path,
										 opts, err);
					if (pose_fallback)
						loaded_pose_model = active_cfg.pose_model_path;
					else
						record_err(err);
				}
			}

			if (need_hand && (!hand_detector || loaded_hand_model != active_cfg.hand_model_path)) {
				hand_detector.reset();
				loaded_hand_model.clear();
				if (active_cfg.hand_model_path.empty()) {
					record_err("hand_landmarker.task is missing");
				} else {
					HandKeepMaskOptions opts{};
					opts.max_hands = 2;
					opts.mask_width = 160;
					opts.mask_height = 90;
					opts.dilation_ratio = active_cfg.hand_dilation_ratio;
					opts.min_dilation_px = 3.0f;
					opts.roi_mode = active_cfg.workspace_roi_mode;
					opts.workspace_roi = active_cfg.workspace_roi;
					std::string err;
					hand_detector = HandKeepMaskDetector::create(
						dll_path_, active_cfg.hand_model_path, opts, err);
					if (hand_detector)
						loaded_hand_model = active_cfg.hand_model_path;
					else
						record_err(err);
				}
			}

			if (need_seg) {
				const SegmentationMode wanted_seg_mode = need_head_seg
										 ? SegmentationMode::SelfieMulticlass
										 : SegmentationMode::SelfieLandscape;
				const std::string &wanted_seg_path = need_head_seg ? active_cfg.head_seg_model_path
										   : active_cfg.person_seg_model_path;
				if (!segmenter || loaded_seg_mode != wanted_seg_mode ||
				    loaded_seg_model != wanted_seg_path) {
					segmenter.reset();
					loaded_seg_model.clear();
					if (wanted_seg_path.empty()) {
						record_err(need_head_seg ? "selfie_multiclass_256x256.tflite is missing"
									 : "selfie_segmenter_landscape.tflite is missing");
					} else {
						PrivacySegmenterOptions opts{};
						opts.mode = wanted_seg_mode;
						opts.multiclass_flags = active_cfg.multiclass_flags;
						opts.use_video_mode = false;
						opts.binary_threshold = 0.0f;
						std::string err;
						segmenter = PrivacySegmenter::create(dll_path_, wanted_seg_path, opts,
										     err);
						if (segmenter) {
							loaded_seg_mode = wanted_seg_mode;
							loaded_seg_model = wanted_seg_path;
						} else {
							record_err(err);
						}
					}
				}
			}

			if (need_scrfd) {
				const std::string ort_dll = resolve_ort_dll_path(active_cfg.ort_dll_path, dll_path_);
				if (!scrfd_detector || loaded_scrfd_model != active_cfg.scrfd_model_path ||
				    loaded_scrfd_ort_dll != ort_dll ||
				    loaded_scrfd_use_dml != active_cfg.scrfd_use_directml) {
					scrfd_detector.reset();
					loaded_scrfd_model.clear();
					loaded_scrfd_ort_dll.clear();
					if (active_cfg.scrfd_model_path.empty()) {
						set_provider_telemetry("", "");
						record_err("SCRFD ONNX model file is missing");
					} else {
						ScrfdDetectorOptions opts{};
						opts.use_gpu = active_cfg.scrfd_use_directml;
						opts.device_id = 0;
						opts.input_long_side = active_cfg.scrfd_long_side;
						opts.score_threshold = kDetectorFloorConfidence;
						opts.iou_threshold = kScrfdIouThreshold;
						std::string err;
						scrfd_detector = OnnxScrfdDetector::create(
							ort_dll, active_cfg.scrfd_model_path, opts, err);
						if (scrfd_detector) {
							loaded_scrfd_model = active_cfg.scrfd_model_path;
							loaded_scrfd_ort_dll = ort_dll;
							loaded_scrfd_use_dml = active_cfg.scrfd_use_directml;
							set_provider_telemetry(scrfd_detector->active_provider(),
									       scrfd_detector->fallback_reason());
						} else {
							set_provider_telemetry("", "");
							record_err(err);
						}
					}
				}
			}

			if (need_text) {
				const std::string ort_dll = resolve_ort_dll_path(active_cfg.ort_dll_path, dll_path_);
				if (!text_detector || loaded_text_model != active_cfg.text_model_path ||
				    loaded_text_ort_dll != ort_dll ||
				    loaded_text_use_dml != active_cfg.text_use_directml) {
					text_detector.reset();
					loaded_text_model.clear();
					loaded_text_ort_dll.clear();
					text_frame_counter = 0;
					last_text_mask.clear();
					last_text_boxes.clear();
					if (active_cfg.text_model_path.empty()) {
						record_err("DBNet text ONNX model file is missing");
					} else {
						TextDetectorOptions opts{};
						opts.use_gpu = active_cfg.text_use_directml;
						opts.device_id = 0;
						opts.input_long_side = active_cfg.text_long_side;
						opts.prob_threshold = active_cfg.text_threshold;
						opts.mask_padding = active_cfg.text_mask_padding;
						std::string err;
						text_detector = OnnxTextDetector::create(
							ort_dll, active_cfg.text_model_path, opts, err);
						if (text_detector) {
							loaded_text_model = active_cfg.text_model_path;
							loaded_text_ort_dll = ort_dll;
							loaded_text_use_dml = active_cfg.text_use_directml;
						} else {
							record_err(err);
						}
					}
				}
			}

			models_ready = all_ok;
			model_error_.store(!all_ok, std::memory_order_release);
			if (all_ok)
				clear_error();
			else
				report(first_err);
			bool still_reloading = false;
			{
				std::lock_guard lock(mutex_);
				still_reloading = config_changed_;
				if (!still_reloading)
					reloading_.store(false, std::memory_order_release);
			}
			if (!still_reloading)
				status_revision_.fetch_add(1, std::memory_order_release);
			continue;
		}

		if (!run_detection)
			continue;

		if (!models_ready) {
			// Emit an explicit fail-closed batch so the filter never silently passes through.
			std::lock_guard lock(mutex_);
			if (current.generation != generation_ || config_changed_)
				continue;
			if (results_queue_.size() >= kMaxCompletedBatches)
				results_queue_.pop_front();
			DetectionBatch batch;
			batch.capture_ns = current.capture_ns;
			batch.generation = current.generation;
			batch.frame_id = current.frame_id;
			batch.scenario = active_cfg.mode;
			batch.model_ready = false;
			results_queue_.push_back(std::move(batch));
			continue;
		}

		if (prev_hands_generation != current.generation) {
			prev_hands.clear();
			text_frame_counter = 0;
			last_text_mask.clear();
			last_text_boxes.clear();
			prev_hands_generation = current.generation;
		}

		const auto start = std::chrono::steady_clock::now();
		faces.clear();
		DetectionBatch batch;
		batch.capture_ns = current.capture_ns;
		batch.generation = current.generation;
		batch.frame_id = current.frame_id;
		batch.scenario = active_cfg.mode;
		batch.model_ready = true;

		bool ok = true;
		std::string error;
		const float min_confidence = min_confidence_;

		switch (active_cfg.mode) {
		case ScenarioMode::FaceMask: {
			if (!face_detector) {
				ok = false;
				error = "face detector not initialized";
				break;
			}
			ok = face_detector->detect(current.pixels.data(), current.width, current.height, faces, error);
			if (!ok)
				break;
			faces.erase(std::remove_if(faces.begin(), faces.end(),
						   [&](const FaceDetection &face) {
							   return face.score < min_confidence;
						   }),
				    faces.end());

			// Conditional PoseHeadFallback: invoked ONLY when BlazeFace drops
			// (0 faces) or max confidence is marginal / high side-profile risk.
			if (active_cfg.pose_fallback && pose_fallback) {
				float max_score = 0.0f;
				float max_risk = 0.0f;
				for (const FaceDetection &d : faces) {
					max_score = std::max(max_score, d.score);
					max_risk = std::max(max_risk, d.profile_risk);
				}
				const float fallback_threshold = std::clamp(min_confidence + 0.15f, 0.45f, 0.85f);
				if (faces.empty() || max_score < fallback_threshold || max_risk >= 0.70f) {
					pose_regions.clear();
					std::string pose_err;
					if (pose_fallback->detect_heads(current.pixels.data(), current.width,
									current.height, pose_regions, pose_err)) {
						if (!pose_regions.empty()) {
							batch.pose_fallback_used = true;
							for (const PoseHeadRegion &r : pose_regions) {
								bool merged = false;
								for (FaceDetection &d : faces) {
									const float dist = std::hypot(d.cx - r.cx,
												      d.cy - r.cy);
									const float span = std::max({d.width, d.height,
												     r.width, r.height});
									if (dist < 0.65f * span) {
										const float x0 = std::min(
											d.cx - 0.5f * d.width,
											r.cx - 0.5f * r.width);
										const float y0 = std::min(
											d.cy - 0.5f * d.height,
											r.cy - 0.5f * r.height);
										const float x1 = std::max(
											d.cx + 0.5f * d.width,
											r.cx + 0.5f * r.width);
										const float y1 = std::max(
											d.cy + 0.5f * d.height,
											r.cy + 0.5f * r.height);
										d.cx = 0.5f * (x0 + x1);
										d.cy = 0.5f * (y0 + y1);
										d.width = x1 - x0;
										d.height = y1 - y0;
										merged = true;
										break;
									}
								}
								if (!merged) {
									FaceDetection synthetic{};
									synthetic.cx = r.cx;
									synthetic.cy = r.cy;
									synthetic.width = r.width;
									synthetic.height = r.height;
									synthetic.score =
										std::max(r.confidence, min_confidence);
									synthetic.angle = 0.0f;
									synthetic.profile_risk = 0.35f;
									faces.push_back(synthetic);
								}
							}
						}
					} else {
						report(pose_err);
					}
				}
			}
			break;
		}

		case ScenarioMode::HandcamGuard: {
			if (active_cfg.keep_hands_only) {
				if (!hand_detector) {
					ok = false;
					error = "hand landmarker not initialized";
					break;
				}
				hand_detector->set_dilation(active_cfg.hand_dilation_ratio, 3.0f);
				hand_detector->set_workspace_roi(active_cfg.workspace_roi_mode,
								 active_cfg.workspace_roi);
				HandKeepMaskResult hand_res{};
				ok = hand_detector->detect(current.pixels.data(), current.width, current.height,
							   hand_res, error);
				if (!ok)
					break;

				// 1-frame temporal hand union prevents brief flicker during fast hand motion
				// while remaining strictly fail-closed once hands leave frame.
				if (!prev_hands.empty()) {
					std::vector<HandDetection> union_hands = hand_res.hands;
					union_hands.insert(union_hands.end(), prev_hands.begin(), prev_hands.end());
					rasterize_hand_keep_mask(union_hands, hand_res.mask_width, hand_res.mask_height,
								 active_cfg.hand_dilation_ratio, 3.0f,
								 active_cfg.workspace_roi_mode,
								 active_cfg.workspace_roi, hand_res.keep_mask);
				}
				prev_hands = std::move(hand_res.hands);
				batch.mask_kind = RasterMaskKind::KeepMask;
				batch.mask_width = hand_res.mask_width;
				batch.mask_height = hand_res.mask_height;
				batch.raster_mask = std::move(hand_res.keep_mask);
			}

			if (active_cfg.intrusion_latch || !active_cfg.keep_hands_only) {
				if (!face_detector) {
					ok = false;
					error = "face detector not initialized for HandcamGuard";
					break;
				}
				ok = face_detector->detect(current.pixels.data(), current.width, current.height, faces,
							   error);
				if (!ok)
					break;
				faces.erase(std::remove_if(faces.begin(), faces.end(),
							   [&](const FaceDetection &face) {
								   return face.score < min_confidence;
							   }),
					    faces.end());

				// Overhead 180-degree rotated pass catches faces leaning under a top-down cam.
				// In intrusion-latch mode, skip the 180 pass if upright already caught a face.
				if (active_cfg.overhead_180_detect && (!active_cfg.intrusion_latch || faces.empty())) {
					const size_t byte_count = static_cast<size_t>(current.width) *
								  static_cast<size_t>(current.height) * 4u;
					rotated_buf.resize(byte_count);
					rotate_rgba_180(current.pixels.data(), current.width, current.height, 0,
							rotated_buf.data());
					rot_faces.clear();
					if (face_detector->detect(rotated_buf.data(), current.width, current.height,
								  rot_faces, error)) {
						for (FaceDetection &rf : rot_faces) {
							if (rf.score < min_confidence)
								continue;
							map_box_from_rotated_180(rf.cx, rf.cy, rf.angle);
							faces.push_back(rf);
						}
					} else {
						ok = false;
						break;
					}
				}

				if (active_cfg.intrusion_latch && !faces.empty())
					batch.intrusion_detected = true;
			}
			break;
		}

		case ScenarioMode::HeadSegmentation:
		case ScenarioMode::PersonSilhouette: {
			if (!segmenter) {
				ok = false;
				error = "privacy segmenter not initialized";
				break;
			}
			if (active_cfg.mode == ScenarioMode::HeadSegmentation)
				segmenter->set_multiclass_flags(active_cfg.multiclass_flags);
			SegmentationMask seg_mask{};
			ok = segmenter->segment(current.pixels.data(), current.width, current.height, seg_mask, error);
			if (!ok)
				break;
			batch.mask_kind = RasterMaskKind::ObscureMask;
			batch.mask_width = seg_mask.width;
			batch.mask_height = seg_mask.height;
			batch.raster_mask = std::move(seg_mask.data);
			break;
		}

		case ScenarioMode::OutdoorIrl: {
			if (!scrfd_detector) {
				ok = false;
				error = "SCRFD detector not initialized";
				break;
			}
			scrfd_detector->set_input_long_side(active_cfg.scrfd_long_side);
			ok = scrfd_detector->detect(current.pixels.data(), current.width, current.height, faces, error);
			if (!ok)
				break;
			faces.erase(std::remove_if(faces.begin(), faces.end(),
						   [&](const FaceDetection &face) {
							   return face.score < min_confidence;
						   }),
				    faces.end());
			break;
		}
		}

		// Optional ONNX DBNet text detector (opt-in; zero overhead when blur_text == false).
		if (ok && active_cfg.blur_text) {
			batch.text_enabled = true;
			if (!text_detector) {
				ok = false;
				batch.text_model_ready = false;
				error = "DBNet text detector not initialized";
			} else {
				batch.text_model_ready = true;
				const int stride = std::max(active_cfg.text_stride, 1);
				const bool run_text_now =
					(text_frame_counter % static_cast<uint64_t>(stride) == 0) ||
					!last_text_mask.valid();
				text_frame_counter++;
				if (run_text_now) {
					text_detector->set_prob_threshold(active_cfg.text_threshold);
					text_detector->set_mask_padding(active_cfg.text_mask_padding);
					text_detector->set_input_long_side(active_cfg.text_long_side);
					TextDetectionResult text_res{};
					ok = text_detector->detect(current.pixels.data(), current.width, current.height,
								   text_res, error);
					if (ok) {
						last_text_mask = std::move(text_res.mask);
						last_text_boxes = std::move(text_res.boxes);
					}
				}
				if (ok) {
					batch.text_mask = last_text_mask;
					batch.text_boxes = last_text_boxes;
				}
			}
		}

		const auto elapsed = std::chrono::steady_clock::now() - start;
		if (!ok) {
			report(error);
			continue;
		}
		const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
		batch.inference_ms = static_cast<float>(elapsed_ns) / 1e6f;
		detect_count_++;
		detect_total_ns_ += elapsed_ns;
		batch.faces = faces;

		std::lock_guard lock(mutex_);
		if (current.generation != generation_ || config_changed_)
			continue;
		if (results_queue_.size() >= kMaxCompletedBatches)
			results_queue_.pop_front();
		results_queue_.push_back(std::move(batch));
	}
}
