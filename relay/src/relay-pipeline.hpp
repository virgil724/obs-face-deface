/*
 * Thread-safe, zero-leak video anonymization pipeline for deface-relay.
 *
 * Bridges raw RGBA input frames -> masked RGBA output frames:
 *   - Runs OnnxScrfdDetector asynchronously on a dedicated worker thread
 *     (single-slot newest-frame-wins queue, never builds backlog).
 *   - Runs FaceTracker (crowd_mode, hold_ms, coast_ms, coast_damping).
 *   - Runs MotionTripwire (passive global pan velocity brake + optional
 *     full-frame blackout tripwire).
 *   - Runs LookaheadRing with a RAM-backed RGBA frame ring buffer
 *     (0..500 ms configurable, default 150 ms, allow_subframerate_bracketing,
 *     lookahead_union, strict fail-closed on warmup/stall/model error).
 *   - Exposes atomic live runtime controls & telemetry snapshots for HTTP UI.
 */

#pragma once

#include "face-tracker.hpp"
#include "frame-masker.hpp"
#include "lookahead-ring.hpp"
#include "motion-tripwire.hpp"
#include "onnx-scrfd-detector.hpp"
#include "onnx-text-detector.hpp"
#include "static-zones.hpp"
#include "text-detector.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace relay {

enum class StatusFlag : uint32_t {
	None = 0,
	Safe = 1u << 0,
	Panic = 1u << 1,
	FailClosed = 1u << 2,
	MotionTrip = 1u << 3,
	ModelErr = 1u << 4,
	Reconnecting = 1u << 5,
};

enum class StreamState : int {
	Streaming = 0,
	Waiting = 1,
	Reconnecting = 2,
};

const char *stream_state_name(StreamState state);

inline uint32_t operator|(StatusFlag a, StatusFlag b)
{
	return static_cast<uint32_t>(a) | static_cast<uint32_t>(b);
}

struct LiveConfig {
	float confidence = 0.35f;
	MaskStyle mask_type = MaskStyle::Blur;
	float strength = 1.0f;
	float mask_scale = 1.0f;
	bool adaptive_floor = true;
	uint32_t hold_ms = 500;
	uint32_t coast_ms = 1500;
	float coast_damping = 0.25f;
	bool motion_tripwire = false;
	float motion_threshold = 0.14f;
	uint32_t motion_recovery_frames = 4;
	bool crowd_mode = true;
	CoverAllStyle cover_all_style = CoverAllStyle::Solid;
	RgbaColor solid_color{0, 0, 0, 255};
	RgbaColor panic_color{0, 0, 0, 255};
	StaticZonesConfig static_zones{};

	// Optional ONNX DBNet text blur (opt-in, disabled by default for zero overhead).
	bool blur_text = false;
	float text_threshold = 0.30f;
	float text_mask_padding = 0.25f;
	uint32_t text_stride = 2;
};

struct PipelineConfig {
	// ONNX Runtime + SCRFD detector configuration.
	std::string ort_lib_path;
	std::string model_path;
	bool use_gpu = true;
	int device_id = 0;
	int detect_long_side = 960;
	float iou_threshold = 0.40f;
	int cpu_threads = 4;

	// Optional ONNX DBNet text detector configuration (loaded only when blur_text == true).
	std::string text_model_path;
	int text_detect_long_side = 640;

	// Stream / Lookahead configuration.
	float nominal_fps = 30.0f;
	uint32_t target_delay_ms = 150; // Configurable 0..500 ms (default 150 ms).
	bool lookahead_union = true;
	bool allow_subframerate_bracketing = true;
	uint32_t stale_detection_ms = 1200;

	// Initial live controls & optional atomic state file persistence.
	LiveConfig initial_live{};
	bool initial_panic = false;
	std::string state_file_path;
};

struct TelemetrySnapshot {
	double fps = 0.0;
	std::string active_provider = "None";
	std::string fallback_reason;
	std::string last_error;
	float inference_ms = 0.0f;
	uint32_t face_count = 0;
	uint32_t text_box_count = 0;
	float effective_delay_ms = 0.0f;
	uint32_t effective_delay_frames = 0;
	uint64_t frames_processed = 0;
	uint64_t detections_completed = 0;
	uint64_t missed_deadlines = 0;

	uint32_t status_flags = static_cast<uint32_t>(StatusFlag::FailClosed);
	std::string status_label = "FAIL_CLOSED";
	bool panic = false;
	bool fail_closed = true;
	bool motion_trip = false;
	bool model_err = false;
	bool text_model_err = false;

	StreamState stream_state = StreamState::Streaming;
	std::string stream_state_label = "streaming";
	bool reconnecting = false;
	uint64_t reconnect_attempts = 0;
	uint32_t next_retry_ms = 0;
	std::string stream_error;

	LiveConfig config{};
};

// Optional custom detector callbacks for unit testing without ONNX models.
using CustomDetectorFn = std::function<bool(const uint8_t *rgba, int width, int height,
					    std::vector<FaceDetection> &faces, std::string &error)>;
using CustomTextDetectorFn = std::function<bool(const uint8_t *rgba, int width, int height, float threshold,
						float mask_padding, TextDetectionResult &out, std::string &error)>;

class RelayPipeline {
public:
	static constexpr uint32_t kMaxRelayDelayMs = 500;
	static constexpr uint32_t kMaxRelayDelayFrames = 30;

	explicit RelayPipeline(const PipelineConfig &config, CustomDetectorFn custom_detector = nullptr,
			       std::string custom_provider_name = "Mock",
			       CustomTextDetectorFn custom_text_detector = nullptr);
	~RelayPipeline();

	RelayPipeline(const RelayPipeline &) = delete;
	RelayPipeline &operator=(const RelayPipeline &) = delete;

	// Starts the async detector worker thread and waits for detector initialization.
	// Returns true when the detector initialized cleanly; returns false if model/ORT
	// failed to load (pipeline remains operational in strict MODEL_ERR fail-closed mode).
	bool start();

	// Stops the worker thread cleanly.
	void stop();

	// Processes one tightly-packed RGBA frame (width * height * 4 bytes) and writes
	// the anonymized output RGBA frame to `out_rgba` (may alias `in_rgba`).
	// `capture_ns` must be monotonically increasing (nanoseconds).
	bool process_frame(const uint8_t *in_rgba, uint8_t *out_rgba, uint32_t width, uint32_t height,
			   uint64_t capture_ns);

	// Waits until the async worker has no pending or in-flight frame (useful for tests).
	bool wait_for_idle(uint32_t timeout_ms = 2000);

	// Updates nominal FPS (e.g. after ffprobe resolves stream geometry).
	void set_nominal_fps(float fps);

	// Resets per-stream LookaheadRing, FaceTracker, MotionTripwire, and queued
	// detections between reconnect sessions without clearing panic_, live_config_,
	// or the loaded ONNX Runtime detector session.
	// If `new_nominal_fps > 0`, also updates nominal FPS for the next stream.
	void reset_stream_state(float new_nominal_fps = 0.0f);

	// Updates stream connection state reported by telemetry & HTTP dashboard.
	void set_stream_state(StreamState state, uint64_t reconnect_attempts = 0, uint32_t next_retry_ms = 0,
			      const std::string &stream_error = {});

	// Atomic live runtime controls (safe to call from HTTP control thread).
	void set_panic(bool enabled);
	bool is_panic() const;

	void update_live_config(const LiveConfig &cfg);
	LiveConfig live_config() const;

	// Atomically persists current panic + live_config to config_.state_file_path (if set).
	bool persist_state(std::string *error_out = nullptr) const;

	TelemetrySnapshot snapshot_telemetry() const;

	float effective_delay_ms() const;
	uint32_t effective_delay_frames() const;

private:
	struct PendingFrame {
		std::vector<uint8_t> pixels;
		int width = 0;
		int height = 0;
		uint64_t capture_ns = 0;
		uint64_t frame_id = 0;
		uint64_t generation = 0;
	};

	void worker_loop();
	void configure_ring_for_resolution(uint32_t width, uint32_t height);
	void drain_results(const LiveConfig &cfg);
	void recompute_status_locked();
	void update_telemetry(const LiveConfig &cfg, uint32_t face_count, uint32_t text_box_count, bool panic,
			      bool fail_closed, bool motion_trip, bool model_err, bool text_model_err);

	PipelineConfig config_{};
	CustomDetectorFn custom_detector_;
	std::string custom_provider_name_;
	CustomTextDetectorFn custom_text_detector_;

	// Live config & panic controls.
	std::atomic<bool> panic_{false};
	std::atomic<float> worker_confidence_{0.35f};
	std::atomic<bool> worker_blur_text_{false};
	std::atomic<float> worker_text_threshold_{0.30f};
	std::atomic<float> worker_text_mask_padding_{0.25f};
	std::atomic<uint32_t> worker_text_stride_{2};
	mutable std::mutex config_mutex_;
	LiveConfig live_config_{};
	mutable std::mutex state_file_mutex_;

	// Async detector worker state (single-slot newest-frame-wins queue).
	std::thread worker_thread_;
	std::mutex worker_mutex_;
	std::condition_variable worker_cv_;
	std::condition_variable idle_cv_;
	std::condition_variable init_cv_;
	bool started_ = false;
	bool stopping_ = false;
	bool worker_busy_ = false;
	bool has_pending_ = false;
	bool text_reload_requested_ = false;
	PendingFrame pending_{};
	std::deque<DetectionBatch> results_queue_;

	std::atomic<bool> worker_initialized_{false};
	std::atomic<bool> model_error_{false};
	std::atomic<bool> text_model_error_{false};

	// Pipeline thread state (accessed on process_frame thread).
	uint32_t frame_width_ = 0;
	uint32_t frame_height_ = 0;
	uint64_t generation_ = 1;
	LookaheadRing ring_;
	std::vector<std::vector<uint8_t>> ring_frames_;
	FaceTracker tracker_;
	TextMaskTemporalHold text_hold_;
	MotionTripwire motion_tripwire_;
	FrameMasker masker_;
	std::vector<TrackedFace> faces_to_mask_scratch_;
	std::vector<BoxClusterMeta> merge_meta_scratch_;

	bool has_ever_detected_ = false;
	uint64_t last_detection_capture_ns_ = 0;
	float last_inference_ms_ = 0.0f;
	uint64_t frames_processed_ = 0;
	uint64_t detections_completed_ = 0;

	// FPS meter (wall-clock sliding window).
	std::chrono::steady_clock::time_point fps_window_start_{};
	uint64_t fps_window_frames_ = 0;
	double measured_fps_ = 0.0;

	// Shared telemetry snapshot (protected by telemetry_mutex_).
	mutable std::mutex telemetry_mutex_;
	TelemetrySnapshot telemetry_{};
	std::string provider_name_ = "None";
	std::string provider_fallback_;
	std::string last_error_;
};

} // namespace relay
