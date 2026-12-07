/*
 * MediaPipe BlazeFace detection, independent of OBS.
 *
 * MediaPipeFaceDetector is the synchronous wrapper around libmediapipe.dll.
 * DetectionWorker runs one on its own thread so the graphics thread never waits
 * for inference.
 */

#pragma once

#include "hand-pose-guard.hpp"
#include "privacy-segmenter.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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

// Estimates side-profile risk in [0, 1] from BlazeFace keypoint horizontal asymmetry
// along the inter-eye axis (roll-invariant).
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

struct ScenarioWorkerConfig {
	ScenarioMode mode = ScenarioMode::FaceMask;

	std::string face_model_path;
	std::string pose_model_path;
	std::string hand_model_path;
	std::string head_seg_model_path;
	std::string person_seg_model_path;

	// FaceMask mode: conditional pose head/neck fallback.
	bool pose_fallback = false;

	// HandcamGuard mode options.
	bool keep_hands_only = true;
	bool intrusion_latch = true;
	bool overhead_180_detect = true;
	float hand_dilation_ratio = 0.22f;
	WorkspaceRoiMode workspace_roi_mode = WorkspaceRoiMode::None;
	NormalizedBox workspace_roi{};

	// HeadSegmentation mode options.
	uint32_t multiclass_flags = MulticlassMaskFlags::kHeadHairFace;

	// OutdoorIrl mode (ONNX Runtime DirectML GPU + InsightFace SCRFD) options.
	std::string ort_dll_path;
	std::string scrfd_model_path;
	int scrfd_long_side = 960;
	bool scrfd_use_directml = true;
};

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
};

class MediaPipeFaceDetector {
public:
	// Returns nullptr and fills `error` on failure. All paths are UTF-8.
	static std::unique_ptr<MediaPipeFaceDetector> create(const std::string &dll_path, const std::string &model_path,
							     std::string &error);
	~MediaPipeFaceDetector();

	MediaPipeFaceDetector(const MediaPipeFaceDetector &) = delete;
	MediaPipeFaceDetector &operator=(const MediaPipeFaceDetector &) = delete;

	// `rgba` is tightly packed, width * height * 4 bytes.
	bool detect(const uint8_t *rgba, int width, int height, std::vector<FaceDetection> &faces, std::string &error);

private:
	MediaPipeFaceDetector() = default;

	void *handle_ = nullptr;
	std::vector<char> model_;
};

class DetectionWorker {
public:
	// `log_error` is called on the worker thread, once per distinct error.
	using ErrorLog = std::function<void(const std::string &)>;

	DetectionWorker(std::string dll_path, ErrorLog log_error);
	~DetectionWorker();

	DetectionWorker(const DetectionWorker &) = delete;
	DetectionWorker &operator=(const DetectionWorker &) = delete;

	// The detector is (re)created on the worker thread, so this never blocks.
	// Returns true when the model path actually changed (which also invalidates in-flight frames).
	bool set_model(const std::string &model_path);

	// Configures the active P2 scenario mode, model paths, and runtime parameters.
	// Returns true when the scenario mode or required primary model(s) changed
	// (invalidating in-flight frames so the filter latches fail-closed).
	bool set_scenario_config(const ScenarioWorkerConfig &config);

	void set_min_confidence(float value) { min_confidence_ = value; }

	// True when the active scenario is missing a required model or failed to initialize it.
	bool has_model_error() const { return model_error_.load(std::memory_order_acquire); }
	std::string last_error_message() const;

	// Execution provider telemetry for OutdoorIrl ("DirectML" / "CPU", or empty).
	std::string active_provider() const;
	std::string provider_fallback_reason() const;
	bool is_reloading() const { return reloading_.load(std::memory_order_acquire); }
	uint64_t status_revision() const { return status_revision_.load(std::memory_order_acquire); }

	// Drops pending/ready frames and advances the generation epoch so in-flight
	// pre-transition detections are discarded. Returns the new generation id.
	uint64_t invalidate();

	// Replaces any frame still waiting when `frame_id == 0` (zero-latency mode)
	// or when running a sub-framerate / newest-frame-wins scenario (`HeadSegmentation`
	// or `OutdoorIrl`, preserving `frame_id`/`capture_ns` to prevent queue backlogs),
	// or queues into a small bounded FIFO for fast lookahead modes.
	void submit(const uint8_t *rgba, int width, int height, uint32_t stride, uint64_t capture_ns,
		    uint64_t generation = 0, uint64_t frame_id = 0);

	// Moves out the next completed result since the last call, if any.
	bool take_result(DetectionBatch &batch);

	uint64_t detect_count() const { return detect_count_; }
	uint64_t detect_total_ns() const { return detect_total_ns_; }

private:
	void run();

	std::string dll_path_;
	ErrorLog log_error_;
	std::thread thread_;
	std::mutex mutex_;
	std::condition_variable wake_;
	bool stopping_ = false;

	struct PendingFrame {
		std::vector<uint8_t> pixels;
		int width = 0;
		int height = 0;
		uint64_t capture_ns = 0;
		uint64_t generation = 1;
		uint64_t frame_id = 0;
	};

	ScenarioWorkerConfig scenario_config_{};
	bool config_changed_ = false;
	uint64_t generation_ = 1;

	std::deque<PendingFrame> pending_queue_;
	std::deque<DetectionBatch> results_queue_;

	std::atomic<float> min_confidence_{0.5f};
	std::atomic<bool> model_error_{false};
	std::atomic<bool> reloading_{false};
	std::atomic<uint64_t> status_revision_{0};
	mutable std::mutex error_mutex_;
	std::string last_error_;
	std::string active_provider_;
	std::string provider_fallback_reason_;
	std::atomic<uint64_t> detect_count_{0};
	std::atomic<uint64_t> detect_total_ns_{0};
};
