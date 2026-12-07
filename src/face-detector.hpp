/*
 * MediaPipe BlazeFace detection, independent of OBS.
 *
 * MediaPipeFaceDetector is the synchronous wrapper around libmediapipe.dll.
 * DetectionWorker runs one on its own thread so the graphics thread never waits
 * for inference.
 */

#pragma once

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

struct DetectionBatch {
	uint64_t capture_ns = 0;
	uint64_t generation = 0;
	uint64_t frame_id = 0;
	float inference_ms = 0.0f;
	std::vector<FaceDetection> faces;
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
	void set_min_confidence(float value) { min_confidence_ = value; }

	// Drops pending/ready frames and advances the generation epoch so in-flight
	// pre-transition detections are discarded. Returns the new generation id.
	uint64_t invalidate();

	// Replaces any frame still waiting when `frame_id == 0` (zero-latency mode),
	// or queues into a small bounded FIFO when `frame_id != 0` (lookahead mode).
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

	std::string model_path_;
	bool model_changed_ = false;
	uint64_t generation_ = 1;

	std::deque<PendingFrame> pending_queue_;
	std::deque<DetectionBatch> results_queue_;

	std::atomic<float> min_confidence_{0.5f};
	std::atomic<uint64_t> detect_count_{0};
	std::atomic<uint64_t> detect_total_ns_{0};
};
