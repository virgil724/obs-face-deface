/*
 * MediaPipe BlazeFace detection, independent of OBS.
 *
 * MediaPipeFaceDetector is the synchronous wrapper around libmediapipe.dll.
 * DetectionWorker runs one on its own thread so the graphics thread never waits
 * for inference.
 */

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct FaceDetection {
	// Normalized to the image, origin top-left.
	float cx;
	float cy;
	float width;
	float height;
	float score;
	// Roll in radians, in pixel space, from the eye keypoints. Positive is
	// clockwise on screen.
	float angle;
};

struct DetectionBatch {
	uint64_t capture_ns = 0;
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
	void set_model(const std::string &model_path);
	void set_min_confidence(float value) { min_confidence_ = value; }

	// Replaces any frame still waiting: only the newest frame matters.
	void submit(const uint8_t *rgba, int width, int height, uint32_t stride, uint64_t capture_ns);

	// Moves out the newest result since the last call, if any.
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

	std::string model_path_;
	bool model_changed_ = false;

	std::vector<uint8_t> pending_;
	int pending_width_ = 0;
	int pending_height_ = 0;
	uint64_t pending_capture_ns_ = 0;
	bool has_pending_ = false;

	DetectionBatch result_;
	bool has_result_ = false;

	std::atomic<float> min_confidence_{0.5f};
	std::atomic<uint64_t> detect_count_{0};
	std::atomic<uint64_t> detect_total_ns_{0};
};
