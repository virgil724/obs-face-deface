#include "relay-pipeline.hpp"
#include "relay-state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace relay {
namespace {

LiveConfig sanitize_live_config(const LiveConfig &in)
{
	LiveConfig out = in;
	out.confidence = std::isfinite(in.confidence) ? std::clamp(in.confidence, 0.05f, 0.95f) : 0.35f;
	out.strength = std::isfinite(in.strength) ? std::clamp(in.strength, 0.05f, 3.0f) : 1.0f;
	out.mask_scale = std::isfinite(in.mask_scale) ? std::clamp(in.mask_scale, 0.30f, 3.0f) : 1.0f;
	out.hold_ms = std::min(in.hold_ms, 10000u);
	out.coast_ms = std::min(in.coast_ms, 10000u);
	out.coast_damping = std::isfinite(in.coast_damping) ? std::clamp(in.coast_damping, 0.0f, 1.0f) : 0.25f;
	out.motion_threshold =
		std::isfinite(in.motion_threshold) ? std::clamp(in.motion_threshold, 0.02f, 0.90f) : 0.14f;
	out.motion_recovery_frames = std::clamp(in.motion_recovery_frames, 1u, 60u);
	out.text_threshold =
		std::isfinite(in.text_threshold) ? std::clamp(in.text_threshold, 0.05f, 0.95f) : 0.30f;
	out.text_mask_padding =
		std::isfinite(in.text_mask_padding) ? std::clamp(in.text_mask_padding, 0.0f, 1.0f) : 0.25f;
	out.text_stride = std::clamp(in.text_stride, 1u, 8u);
	return out;
}

void merge_detection_union(std::vector<TrackedFace> &out, const std::vector<FaceDetection> &detections)
{
	for (const FaceDetection &d : detections) {
		bool duplicate = false;
		for (const TrackedFace &existing : out) {
			const float dx = existing.cx - d.cx;
			const float dy = existing.cy - d.cy;
			const float dist_sq = dx * dx + dy * dy;
			const float max_s = std::max(existing.width, existing.height);
			const float d_s = std::max(d.width, d.height);
			const float size_diff = std::fabs(max_s - d_s);
			if (dist_sq < 0.00025f && size_diff < std::max(0.015f, max_s * 0.20f)) {
				duplicate = true;
				break;
			}
		}
		if (!duplicate) {
			TrackedFace tf;
			tf.cx = d.cx;
			tf.cy = d.cy;
			tf.width = d.width;
			tf.height = d.height;
			tf.angle = d.angle;
			tf.profile_risk = d.profile_risk;
			out.push_back(tf);
		}
	}
}

} // namespace

const char *stream_state_name(StreamState state)
{
	switch (state) {
	case StreamState::Waiting:
		return "waiting";
	case StreamState::Reconnecting:
		return "reconnecting";
	case StreamState::Streaming:
	default:
		return "streaming";
	}
}

RelayPipeline::RelayPipeline(const PipelineConfig &config, CustomDetectorFn custom_detector,
			     std::string custom_provider_name, CustomTextDetectorFn custom_text_detector)
	: config_(config),
	  custom_detector_(std::move(custom_detector)),
	  custom_provider_name_(std::move(custom_provider_name)),
	  custom_text_detector_(std::move(custom_text_detector))
{
	config_.nominal_fps =
		std::isfinite(config_.nominal_fps) ? std::clamp(config_.nominal_fps, 1.0f, 240.0f) : 30.0f;
	config_.target_delay_ms = std::min(config_.target_delay_ms, kMaxRelayDelayMs);
	config_.detect_long_side = std::clamp(config_.detect_long_side, 160, 2560);
	config_.text_detect_long_side = std::clamp(config_.text_detect_long_side, 160, 1920);
	config_.cpu_threads = std::clamp(config_.cpu_threads, 1, 32);

	live_config_ = sanitize_live_config(config_.initial_live);
	worker_confidence_.store(live_config_.confidence, std::memory_order_relaxed);
	panic_.store(config_.initial_panic, std::memory_order_relaxed);
	worker_blur_text_.store(live_config_.blur_text, std::memory_order_relaxed);
	worker_text_threshold_.store(live_config_.text_threshold, std::memory_order_relaxed);
	worker_text_mask_padding_.store(live_config_.text_mask_padding, std::memory_order_relaxed);
	worker_text_stride_.store(live_config_.text_stride, std::memory_order_relaxed);

	tracker_.set_crowd_mode(live_config_.crowd_mode);
	tracker_.set_hold_ms(live_config_.hold_ms);
	tracker_.set_coast_ms(live_config_.coast_ms);
	tracker_.set_coast_damping(live_config_.coast_damping);

	MotionTripwireConfig mt_cfg{};
	mt_cfg.enabled = true; // Always run passive camera-pan detector.
	mt_cfg.threshold = live_config_.motion_threshold;
	mt_cfg.stable_frames_required = live_config_.motion_recovery_frames;
	motion_tripwire_.configure(mt_cfg);

	telemetry_.config = live_config_;
	telemetry_.panic = config_.initial_panic;
	recompute_status_locked();
}

RelayPipeline::~RelayPipeline()
{
	stop();
}

bool RelayPipeline::start()
{
	std::unique_lock<std::mutex> lock(worker_mutex_);
	if (started_)
		return !model_error_.load(std::memory_order_acquire);

	stopping_ = false;
	worker_initialized_.store(false, std::memory_order_release);
	model_error_.store(false, std::memory_order_release);
	text_model_error_.store(false, std::memory_order_release);
	text_reload_requested_ = false;
	started_ = true;

	worker_thread_ = std::thread(&RelayPipeline::worker_loop, this);
	init_cv_.wait(lock, [this]() { return worker_initialized_.load(std::memory_order_acquire) || stopping_; });
	return !model_error_.load(std::memory_order_acquire) &&
	       !(worker_blur_text_.load(std::memory_order_acquire) &&
		 text_model_error_.load(std::memory_order_acquire));
}

void RelayPipeline::stop()
{
	{
		std::lock_guard<std::mutex> lock(worker_mutex_);
		if (!started_)
			return;
		stopping_ = true;
	}
	worker_cv_.notify_all();
	init_cv_.notify_all();
	if (worker_thread_.joinable())
		worker_thread_.join();

	std::lock_guard<std::mutex> lock(worker_mutex_);
	started_ = false;
	stopping_ = false;
	has_pending_ = false;
	worker_busy_ = false;
	results_queue_.clear();
}

void RelayPipeline::worker_loop()
{
	std::unique_ptr<OnnxScrfdDetector> scrfd;
	std::unique_ptr<OnnxTextDetector> text_det;
	std::string init_error;
	std::string text_error;
	std::string active_provider = "None";
	std::string fallback_reason;
	bool face_init_ok = false;
	bool text_ready = false;
	bool text_attempted = false;
	uint64_t text_frame_counter = 0;
	uint64_t text_generation = 0;
	TextMaskBuffer last_text_mask;
	std::vector<TextDetectionBox> last_text_boxes;

	if (custom_detector_) {
		active_provider = custom_provider_name_.empty() ? "Mock" : custom_provider_name_;
		face_init_ok = true;
	} else if (config_.model_path.empty()) {
		init_error = "SCRFD model path is empty";
		face_init_ok = false;
	} else {
		ScrfdDetectorOptions opts{};
		opts.use_gpu = config_.use_gpu;
		opts.device_id = config_.device_id;
		opts.input_long_side = config_.detect_long_side;
		// Decode with a slightly lower floor so live confidence slider changes
		// apply immediately on the pipeline thread without dropping borderline faces.
		opts.score_threshold = std::min(0.15f, worker_confidence_.load(std::memory_order_relaxed));
		opts.iou_threshold = config_.iou_threshold;
		opts.cpu_threads = config_.cpu_threads;

		scrfd = OnnxScrfdDetector::create(config_.ort_lib_path, config_.model_path, opts, init_error);
		if (scrfd) {
			active_provider = scrfd->active_provider();
			fallback_reason = scrfd->fallback_reason();
			face_init_ok = true;
		} else {
			face_init_ok = false;
		}
	}

	auto sync_text_detector = [&]() {
		const bool want_text = worker_blur_text_.load(std::memory_order_acquire);
		if (!want_text) {
			text_det.reset();
			text_ready = false;
			text_attempted = false;
			text_error.clear();
			text_frame_counter = 0;
			last_text_mask.clear();
			last_text_boxes.clear();
			text_model_error_.store(false, std::memory_order_release);
			return;
		}
		if (text_ready || text_attempted)
			return;

		text_attempted = true;
		text_error.clear();
		if (custom_text_detector_) {
			text_ready = true;
			text_model_error_.store(false, std::memory_order_release);
		} else if (config_.text_model_path.empty()) {
			text_ready = false;
			text_error = "DBNet text model path is empty (configure --text-model)";
			text_model_error_.store(true, std::memory_order_release);
		} else {
			TextDetectorOptions topts{};
			topts.use_gpu = config_.use_gpu;
			topts.device_id = config_.device_id;
			topts.input_long_side = config_.text_detect_long_side;
			topts.prob_threshold = worker_text_threshold_.load(std::memory_order_relaxed);
			topts.mask_padding = worker_text_mask_padding_.load(std::memory_order_relaxed);
			topts.cpu_threads = config_.cpu_threads;

			text_det = OnnxTextDetector::create(config_.ort_lib_path, config_.text_model_path, topts,
							    text_error);
			if (text_det) {
				text_ready = true;
				text_model_error_.store(false, std::memory_order_release);
			} else {
				text_ready = false;
				text_model_error_.store(true, std::memory_order_release);
			}
		}
	};

	sync_text_detector();
	const bool text_err_now = worker_blur_text_.load(std::memory_order_acquire) &&
				  text_model_error_.load(std::memory_order_acquire);
	const bool any_model_err = !face_init_ok || text_err_now;
	const std::string combined_err = !face_init_ok ? init_error : text_error;

	{
		std::lock_guard<std::mutex> tlock(telemetry_mutex_);
		provider_name_ = active_provider;
		provider_fallback_ = fallback_reason;
		last_error_ = combined_err;
		telemetry_.active_provider = active_provider;
		telemetry_.fallback_reason = fallback_reason;
		telemetry_.last_error = combined_err;
		telemetry_.model_err = any_model_err;
		telemetry_.text_model_err = text_err_now;
		recompute_status_locked();
	}

	model_error_.store(!face_init_ok, std::memory_order_release);
	worker_initialized_.store(true, std::memory_order_release);
	init_cv_.notify_all();

	for (;;) {
		PendingFrame job{};
		bool have_job = false;
		bool reload = false;
		{
			std::unique_lock<std::mutex> lock(worker_mutex_);
			worker_cv_.wait(lock,
					[this]() { return stopping_ || has_pending_ || text_reload_requested_; });
			if (stopping_)
				break;
			if (text_reload_requested_) {
				text_reload_requested_ = false;
				reload = true;
				worker_busy_ = true;
			}
			if (has_pending_) {
				job = std::move(pending_);
				has_pending_ = false;
				have_job = true;
				worker_busy_ = true;
			}
		}

		// A blur_text toggle can turn off and back on before this thread wakes, so
		// it may never observe want_text == false. Retry a failed load on every
		// toggle instead of relying on that reset.
		if (reload && !text_ready)
			text_attempted = false;
		sync_text_detector();
		const bool want_text = worker_blur_text_.load(std::memory_order_acquire);
		const bool txt_err = want_text && text_model_error_.load(std::memory_order_acquire);
		{
			std::lock_guard<std::mutex> tlock(telemetry_mutex_);
			telemetry_.text_model_err = txt_err;
			telemetry_.model_err = !face_init_ok || txt_err;
			if (!face_init_ok)
				last_error_ = init_error;
			else if (txt_err)
				last_error_ = text_error;
			else if (!want_text && last_error_ == text_error)
				last_error_.clear();
			telemetry_.last_error = last_error_;
		}

		if (have_job && face_init_ok && !txt_err && !job.pixels.empty() && job.width > 0 && job.height > 0) {
			const auto t0 = std::chrono::steady_clock::now();
			std::vector<FaceDetection> faces;
			std::string det_err;
			bool ok = false;

			if (custom_detector_) {
				ok = custom_detector_(job.pixels.data(), job.width, job.height, faces, det_err);
			} else if (scrfd) {
				const float conf = worker_confidence_.load(std::memory_order_relaxed);
				scrfd->set_score_threshold(std::min(0.15f, conf));
				ok = scrfd->detect(job.pixels.data(), job.width, job.height, faces, det_err);
			}

			bool text_ok = true;
			TextMaskBuffer batch_text_mask;
			std::vector<TextDetectionBox> batch_text_boxes;
			if (ok && want_text) {
				if (!text_ready) {
					text_ok = false;
					det_err = text_error.empty() ? "DBNet text detector not ready" : text_error;
				} else {
					// A resolution change bumps the generation; never reuse the
					// previous source's mask on a stride-skipped frame.
					if (job.generation != text_generation) {
						text_generation = job.generation;
						text_frame_counter = 0;
						last_text_mask.clear();
						last_text_boxes.clear();
					}
					const uint32_t stride =
						std::max(worker_text_stride_.load(std::memory_order_relaxed), 1u);
					const bool run_text_now =
						(text_frame_counter % static_cast<uint64_t>(stride) == 0) ||
						!last_text_mask.valid();
					++text_frame_counter;
					if (run_text_now) {
						const float thr =
							worker_text_threshold_.load(std::memory_order_relaxed);
						const float pad =
							worker_text_mask_padding_.load(std::memory_order_relaxed);
						TextDetectionResult tres{};
						if (custom_text_detector_) {
							text_ok = custom_text_detector_(job.pixels.data(), job.width,
											job.height, thr, pad, tres,
											det_err);
						} else if (text_det) {
							text_det->set_prob_threshold(thr);
							text_det->set_mask_padding(pad);
							text_ok = text_det->detect(job.pixels.data(), job.width,
										   job.height, tres, det_err);
						}
						if (text_ok) {
							last_text_mask = std::move(tres.mask);
							last_text_boxes = std::move(tres.boxes);
						}
					}
					if (text_ok) {
						batch_text_mask = last_text_mask;
						batch_text_boxes = last_text_boxes;
					}
				}
			}

			const auto t1 = std::chrono::steady_clock::now();
			const float infer_ms =
				std::chrono::duration<float, std::milli>(t1 - t0).count();

			if (ok && text_ok) {
				DetectionBatch batch{};
				batch.capture_ns = job.capture_ns;
				batch.generation = job.generation;
				batch.frame_id = job.frame_id;
				batch.inference_ms = infer_ms;
				batch.faces = std::move(faces);
				batch.model_ready = true;
				batch.text_enabled = want_text;
				batch.text_model_ready = !want_text || text_ready;
				if (want_text) {
					batch.text_mask = std::move(batch_text_mask);
					batch.text_boxes = std::move(batch_text_boxes);
				}

				std::lock_guard<std::mutex> lock(worker_mutex_);
				if (results_queue_.size() >= 32)
					results_queue_.pop_front();
				results_queue_.push_back(std::move(batch));
			} else if (!det_err.empty()) {
				std::lock_guard<std::mutex> tlock(telemetry_mutex_);
				last_error_ = det_err;
				telemetry_.last_error = det_err;
			}
		}

		{
			std::lock_guard<std::mutex> lock(worker_mutex_);
			worker_busy_ = false;
		}
		idle_cv_.notify_all();
	}
}

void RelayPipeline::configure_ring_for_resolution(uint32_t width, uint32_t height)
{
	frame_width_ = width;
	frame_height_ = height;

	LookaheadConfig rcfg{};
	rcfg.frame_width = width;
	rcfg.frame_height = height;
	rcfg.bytes_per_pixel = 4;
	rcfg.max_delay_frames = kMaxRelayDelayFrames;
	rcfg.lookahead_union = config_.lookahead_union;
	rcfg.fail_closed_on_missing = true;
	rcfg.allow_subframerate_bracketing = config_.allow_subframerate_bracketing;

	const size_t frame_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
	// Generous RAM budget so relay never VRAM-clamps 1080p/4K lookahead up to 500 ms.
	rcfg.max_vram_bytes = std::max<size_t>(512ull * 1024ull * 1024ull, frame_bytes * (kMaxRelayDelayFrames + 2u));

	const uint32_t delay_ms = std::min(config_.target_delay_ms, kMaxRelayDelayMs);
	if (delay_ms == 0) {
		rcfg.target_delay_ms = 0;
		rcfg.fps = config_.nominal_fps;
	} else if (delay_ms <= LookaheadConfig::kMaxDelayMs) {
		rcfg.target_delay_ms = delay_ms;
		rcfg.fps = config_.nominal_fps;
	} else {
		// LookaheadRing clamps target_delay_ms to kMaxDelayMs (150 ms) while allowing
		// up to 30 buffered delay frames. Scale its internal fps parameter so the
		// exact desired frame count for 151..500 ms (up to 30 frames) is allocated.
		const uint32_t desired_frames = std::clamp(
			static_cast<uint32_t>(std::lround(static_cast<double>(delay_ms) *
							  static_cast<double>(config_.nominal_fps) / 1000.0)),
			1u, kMaxRelayDelayFrames);
		rcfg.target_delay_ms = LookaheadConfig::kMaxDelayMs;
		rcfg.fps = std::clamp(static_cast<float>(desired_frames) * 1000.0f /
					      static_cast<float>(LookaheadConfig::kMaxDelayMs),
				      1.0f, 240.0f);
	}

	ring_.configure(rcfg);

	const uint32_t slots = ring_.slot_count();
	ring_frames_.resize(slots);
	for (std::vector<uint8_t> &slot_buf : ring_frames_)
		slot_buf.resize(frame_bytes);

	tracker_.reset();
	text_hold_.reset();
	motion_tripwire_.reset();
	has_ever_detected_ = false;
	last_detection_capture_ns_ = 0;
	++generation_;
}

void RelayPipeline::drain_results(const LiveConfig &cfg)
{
	std::deque<DetectionBatch> ready;
	{
		std::lock_guard<std::mutex> lock(worker_mutex_);
		ready.swap(results_queue_);
	}

	for (DetectionBatch &batch : ready) {
		if (batch.generation != generation_)
			continue;

		std::vector<FaceDetection> filtered;
		filtered.reserve(batch.faces.size());
		for (const FaceDetection &f : batch.faces) {
			if (f.score >= cfg.confidence)
				filtered.push_back(f);
		}

		if (cfg.blur_text && batch.text_enabled)
			text_hold_.update(batch.capture_ns, batch.text_mask, batch.text_boxes);

		if (!ring_.is_bypassed() && batch.frame_id != 0)
			ring_.submit_detection(batch.frame_id, filtered, std::move(batch.text_mask),
					       std::move(batch.text_boxes));

		DetectionBatch tracker_batch;
		tracker_batch.capture_ns = batch.capture_ns;
		tracker_batch.generation = batch.generation;
		tracker_batch.frame_id = batch.frame_id;
		tracker_batch.inference_ms = batch.inference_ms;
		tracker_batch.faces = std::move(filtered);
		tracker_.update(tracker_batch);

		has_ever_detected_ = true;
		if (batch.capture_ns >= last_detection_capture_ns_)
			last_detection_capture_ns_ = batch.capture_ns;
		last_inference_ms_ = batch.inference_ms;
		++detections_completed_;
	}
}

bool RelayPipeline::process_frame(const uint8_t *in_rgba, uint8_t *out_rgba, uint32_t width, uint32_t height,
				  uint64_t capture_ns)
{
	if (!in_rgba || !out_rgba || width == 0 || height == 0)
		return false;

	const LiveConfig cfg = live_config();
	tracker_.set_crowd_mode(cfg.crowd_mode);
	tracker_.set_hold_ms(cfg.hold_ms);
	tracker_.set_coast_ms(cfg.coast_ms);
	tracker_.set_coast_damping(cfg.coast_damping);

	MotionTripwireConfig mt_cfg = motion_tripwire_.config();
	if (mt_cfg.threshold != cfg.motion_threshold || mt_cfg.stable_frames_required != cfg.motion_recovery_frames) {
		mt_cfg.enabled = true;
		mt_cfg.threshold = cfg.motion_threshold;
		mt_cfg.stable_frames_required = cfg.motion_recovery_frames;
		motion_tripwire_.configure(mt_cfg);
	}

	if (width != frame_width_ || height != frame_height_)
		configure_ring_for_resolution(width, height);

	const size_t frame_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;

	// 1. Evaluate MotionTripwire on incoming frame:
	//    - Always applies passive camera-pan velocity brake on whip-pans / cuts.
	//    - Activates full-frame blackout tripwire when cfg.motion_tripwire is enabled.
	const MotionTripwireResult motion =
		motion_tripwire_.update(in_rgba, static_cast<int>(width), static_cast<int>(height), width * 4u, 4);
	if (motion.tripped_this_frame || motion.latched)
		tracker_.dampen_unmatched_velocities(0.25f);
	const bool motion_trip_active = cfg.motion_tripwire && motion.latched;

	// 2. Drain completed detections from async worker before deciding release.
	drain_results(cfg);

	// 3. Push incoming frame into LookaheadRing RAM slot.
	const LookaheadPushResult push = ring_.push_frame(capture_ns);
	if (!push.bypass && push.gpu_slot < ring_frames_.size())
		std::memcpy(ring_frames_[push.gpu_slot].data(), in_rgba, frame_bytes);

	// 4. Submit incoming frame to async detector worker (single-slot newest-frame-wins).
	const bool face_model_err = model_error_.load(std::memory_order_acquire);
	const bool text_model_err = cfg.blur_text && text_model_error_.load(std::memory_order_acquire);
	if (started_ && !face_model_err && !text_model_err) {
		{
			std::lock_guard<std::mutex> lock(worker_mutex_);
			pending_.pixels.resize(frame_bytes);
			std::memcpy(pending_.pixels.data(), in_rgba, frame_bytes);
			pending_.width = static_cast<int>(width);
			pending_.height = static_cast<int>(height);
			pending_.capture_ns = capture_ns;
			pending_.frame_id = push.frame_id;
			pending_.generation = generation_;
			has_pending_ = true;
		}
		worker_cv_.notify_one();
	}

	// 5. Decide released frame & fail-closed status.
	const bool panic = panic_.load(std::memory_order_acquire);
	const bool model_err = face_model_err || text_model_err;
	const bool not_ready = !started_ || !worker_initialized_.load(std::memory_order_acquire);
	const uint64_t stale_ns = static_cast<uint64_t>(config_.stale_detection_ms) * 1000000ULL;
	const bool detector_stalled = has_ever_detected_ && (capture_ns > last_detection_capture_ns_) &&
				      ((capture_ns - last_detection_capture_ns_) > stale_ns);

	const float fps = measured_fps_ > 0.0 ? static_cast<float>(measured_fps_) : config_.nominal_fps;
	const uint32_t text_hold_ms =
		std::max(cfg.hold_ms, text_mask_min_hold_ms(cfg.text_stride, fps > 0.0f ? 1000.0f / fps : 33.3f,
							    last_inference_ms_));

	bool fail_closed = false;
	std::vector<TrackedFace> faces_to_mask;
	TextMaskBuffer active_text_mask;
	std::vector<TextDetectionBox> active_text_boxes;

	if (!push.bypass) {
		const LookaheadReleaseDecision dec = ring_.pop_release();
		if (!dec.ready) {
			// Ring warmup: strict fail-closed cover so no raw frame leaks.
			fail_closed = true;
			if (out_rgba != in_rgba)
				std::memcpy(out_rgba, in_rgba, frame_bytes);
		} else {
			if (dec.gpu_slot < ring_frames_.size())
				std::memcpy(out_rgba, ring_frames_[dec.gpu_slot].data(), frame_bytes);
			fail_closed = dec.fail_closed || model_err || not_ready || detector_stalled;
			if (!fail_closed) {
				faces_to_mask = tracker_.predict(dec.capture_ns);
				merge_detection_union(faces_to_mask, dec.faces);
				if (cfg.blur_text) {
					text_hold_.resolve(dec.capture_ns, text_hold_ms, active_text_mask,
							   active_text_boxes);
					if (dec.text_mask.valid()) {
						if (active_text_mask.valid())
							union_r8_masks(active_text_mask, dec.text_mask);
						else
							active_text_mask = dec.text_mask;
					}
					if (!dec.text_boxes.empty() && dec.text_boxes.size() > active_text_boxes.size())
						active_text_boxes = dec.text_boxes;
				}
			}
		}
	} else {
		if (out_rgba != in_rgba)
			std::memcpy(out_rgba, in_rgba, frame_bytes);
		fail_closed = model_err || not_ready || !has_ever_detected_ || detector_stalled;
		if (!fail_closed) {
			faces_to_mask = tracker_.predict(capture_ns);
			if (cfg.blur_text)
				text_hold_.resolve(capture_ns, text_hold_ms, active_text_mask, active_text_boxes);
		}
	}
	if (!cfg.blur_text)
		text_hold_.reset();

	// 6. Apply masking / cover-all in-place on out_rgba.
	MaskConfig mask_cfg{};
	mask_cfg.style = cfg.mask_type;
	mask_cfg.strength = cfg.strength;
	mask_cfg.mask_scale = cfg.mask_scale;
	mask_cfg.adaptive_floor = cfg.adaptive_floor;
	mask_cfg.solid_color = cfg.solid_color;
	mask_cfg.cover_all_style = cfg.cover_all_style;
	mask_cfg.panic_color = cfg.panic_color;

	const bool cover_all = panic || fail_closed || motion_trip_active;
	if (cover_all) {
		masker_.apply_cover_all(out_rgba, width, height, width * 4u, mask_cfg);
	} else {
		const StaticZonesConfig *zones_ptr = cfg.static_zones.has_active_zones() ? &cfg.static_zones : nullptr;
		const TextMaskBuffer *text_ptr =
			(cfg.blur_text && active_text_mask.valid()) ? &active_text_mask : nullptr;
		masker_.apply(out_rgba, width, height, width * 4u, faces_to_mask, mask_cfg, zones_ptr, text_ptr);
	}

	// 7. Update wall-clock FPS & telemetry snapshot.
	++frames_processed_;
	const auto now = std::chrono::steady_clock::now();
	if (fps_window_frames_ == 0) {
		fps_window_start_ = now;
		fps_window_frames_ = 1;
	} else {
		++fps_window_frames_;
		const double elapsed_s = std::chrono::duration<double>(now - fps_window_start_).count();
		if (elapsed_s >= 0.5) {
			measured_fps_ = static_cast<double>(fps_window_frames_ - 1) / elapsed_s;
			fps_window_start_ = now;
			fps_window_frames_ = 1;
		}
	}

	update_telemetry(cfg, static_cast<uint32_t>(faces_to_mask.size()),
			 static_cast<uint32_t>(active_text_boxes.size()), panic, fail_closed, motion_trip_active,
			 model_err, text_model_err);
	return true;
}

bool RelayPipeline::wait_for_idle(uint32_t timeout_ms)
{
	std::unique_lock<std::mutex> lock(worker_mutex_);
	if (!started_)
		return true;
	return idle_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
				 [this]() { return (!has_pending_ && !worker_busy_ && !text_reload_requested_) || stopping_; });
}

void RelayPipeline::set_nominal_fps(float fps)
{
	if (std::isfinite(fps) && fps > 0.0f)
		config_.nominal_fps = std::clamp(fps, 1.0f, 240.0f);
}

void RelayPipeline::reset_stream_state(float new_nominal_fps)
{
	if (new_nominal_fps > 0.0f)
		set_nominal_fps(new_nominal_fps);

	// Bump generation so any in-flight async detection from the previous stream is ignored.
	++generation_;
	{
		std::lock_guard<std::mutex> lock(worker_mutex_);
		has_pending_ = false;
		pending_ = PendingFrame{};
		results_queue_.clear();
	}

	// Clearing the ring and frame dimensions guarantees strict fail-closed lookahead
	// warmup on the very first frames of a reconnected stream, even at the same resolution.
	ring_.clear();
	frame_width_ = 0;
	frame_height_ = 0;
	ring_frames_.clear();
	tracker_.reset();
	text_hold_.reset();
	motion_tripwire_.reset();
	has_ever_detected_ = false;
	last_detection_capture_ns_ = 0;
	fps_window_frames_ = 0;
	measured_fps_ = 0.0;

	{
		std::lock_guard<std::mutex> tlock(telemetry_mutex_);
		telemetry_.fps = 0.0;
		telemetry_.face_count = 0;
		telemetry_.text_box_count = 0;
		telemetry_.fail_closed = true;
		telemetry_.motion_trip = false;
		recompute_status_locked();
	}
}

void RelayPipeline::set_stream_state(StreamState state, uint64_t reconnect_attempts, uint32_t next_retry_ms,
				     const std::string &stream_error)
{
	std::lock_guard<std::mutex> tlock(telemetry_mutex_);
	telemetry_.stream_state = state;
	telemetry_.stream_state_label = stream_state_name(state);
	telemetry_.reconnecting = (state != StreamState::Streaming);
	telemetry_.reconnect_attempts = reconnect_attempts;
	telemetry_.next_retry_ms = next_retry_ms;
	telemetry_.stream_error = stream_error;
	if (state != StreamState::Streaming) {
		telemetry_.fps = 0.0;
		telemetry_.face_count = 0;
		telemetry_.text_box_count = 0;
	}
	recompute_status_locked();
}

void RelayPipeline::set_panic(bool enabled)
{
	panic_.store(enabled, std::memory_order_release);
	{
		std::lock_guard<std::mutex> tlock(telemetry_mutex_);
		telemetry_.panic = enabled;
		recompute_status_locked();
	}
	std::string err;
	if (!config_.state_file_path.empty() && !persist_state(&err)) {
		std::fprintf(stderr, "[deface-relay] Warning: failed to persist panic state to '%s': %s\n",
			     config_.state_file_path.c_str(), err.c_str());
	}
}

bool RelayPipeline::is_panic() const
{
	return panic_.load(std::memory_order_acquire);
}

void RelayPipeline::update_live_config(const LiveConfig &cfg)
{
	const LiveConfig sanitized = sanitize_live_config(cfg);
	bool blur_text_changed = false;
	{
		std::lock_guard<std::mutex> lock(config_mutex_);
		blur_text_changed = (live_config_.blur_text != sanitized.blur_text);
		live_config_ = sanitized;
	}
	worker_confidence_.store(sanitized.confidence, std::memory_order_relaxed);
	worker_blur_text_.store(sanitized.blur_text, std::memory_order_release);
	worker_text_threshold_.store(sanitized.text_threshold, std::memory_order_relaxed);
	worker_text_mask_padding_.store(sanitized.text_mask_padding, std::memory_order_relaxed);
	worker_text_stride_.store(sanitized.text_stride, std::memory_order_relaxed);
	// text_model_error_ is owned by the worker; readers already gate it on
	// blur_text, so a stale error just keeps re-enabling fail-closed until the
	// worker retries the load.
	if (blur_text_changed) {
		{
			std::lock_guard<std::mutex> lock(worker_mutex_);
			text_reload_requested_ = true;
		}
		worker_cv_.notify_one();
	}
	{
		std::lock_guard<std::mutex> tlock(telemetry_mutex_);
		telemetry_.config = sanitized;
		if (!sanitized.blur_text) {
			telemetry_.text_model_err = false;
			telemetry_.model_err = model_error_.load(std::memory_order_acquire);
		}
		recompute_status_locked();
	}
	std::string err;
	if (!config_.state_file_path.empty() && !persist_state(&err)) {
		std::fprintf(stderr, "[deface-relay] Warning: failed to persist live config to '%s': %s\n",
			     config_.state_file_path.c_str(), err.c_str());
	}
}

LiveConfig RelayPipeline::live_config() const
{
	std::lock_guard<std::mutex> lock(config_mutex_);
	return live_config_;
}

bool RelayPipeline::persist_state(std::string *error_out) const
{
	if (config_.state_file_path.empty())
		return true;
	std::lock_guard<std::mutex> slock(state_file_mutex_);
	PersistedState st{};
	st.panic = panic_.load(std::memory_order_acquire);
	st.config = live_config();
	std::string local_err;
	const bool ok = save_state_file_atomic(config_.state_file_path, st, local_err);
	if (!ok && error_out)
		*error_out = local_err;
	return ok;
}

float RelayPipeline::effective_delay_ms() const
{
	const uint32_t delay_frames = ring_.effective_delay_frames();
	if (delay_frames == 0 || config_.nominal_fps <= 0.0f)
		return 0.0f;
	return (static_cast<float>(delay_frames) * 1000.0f) / config_.nominal_fps;
}

uint32_t RelayPipeline::effective_delay_frames() const
{
	return ring_.effective_delay_frames();
}

void RelayPipeline::recompute_status_locked()
{
	uint32_t flags = 0;
	if (telemetry_.panic)
		flags |= static_cast<uint32_t>(StatusFlag::Panic);
	if (telemetry_.fail_closed)
		flags |= static_cast<uint32_t>(StatusFlag::FailClosed);
	if (telemetry_.motion_trip)
		flags |= static_cast<uint32_t>(StatusFlag::MotionTrip);
	if (telemetry_.model_err)
		flags |= static_cast<uint32_t>(StatusFlag::ModelErr);
	if (telemetry_.stream_state != StreamState::Streaming)
		flags |= static_cast<uint32_t>(StatusFlag::Reconnecting);
	if (flags == 0)
		flags = static_cast<uint32_t>(StatusFlag::Safe);

	const char *label = "SAFE";
	if (telemetry_.panic)
		label = "PANIC";
	else if (telemetry_.stream_state == StreamState::Reconnecting)
		label = "RECONNECTING";
	else if (telemetry_.stream_state == StreamState::Waiting)
		label = "WAITING";
	else if (telemetry_.model_err)
		label = "MODEL_ERR";
	else if (telemetry_.motion_trip)
		label = "MOTION_TRIP";
	else if (telemetry_.fail_closed)
		label = "FAIL_CLOSED";

	telemetry_.status_flags = flags;
	telemetry_.status_label = label;
}

void RelayPipeline::update_telemetry(const LiveConfig &cfg, uint32_t face_count, uint32_t text_box_count, bool panic,
				     bool fail_closed, bool motion_trip, bool model_err, bool text_model_err)
{
	std::lock_guard<std::mutex> tlock(telemetry_mutex_);
	telemetry_.fps = measured_fps_;
	telemetry_.active_provider = provider_name_;
	telemetry_.fallback_reason = provider_fallback_;
	telemetry_.last_error = last_error_;
	telemetry_.inference_ms = last_inference_ms_;
	telemetry_.face_count = face_count;
	telemetry_.text_box_count = text_box_count;
	telemetry_.effective_delay_ms = effective_delay_ms();
	telemetry_.effective_delay_frames = effective_delay_frames();
	telemetry_.frames_processed = frames_processed_;
	telemetry_.detections_completed = detections_completed_;
	telemetry_.missed_deadlines = ring_.missed_deadlines();
	telemetry_.panic = panic;
	telemetry_.fail_closed = fail_closed;
	telemetry_.motion_trip = motion_trip;
	telemetry_.model_err = model_err;
	telemetry_.text_model_err = text_model_err;
	telemetry_.config = cfg;
	recompute_status_locked();
}

TelemetrySnapshot RelayPipeline::snapshot_telemetry() const
{
	std::lock_guard<std::mutex> tlock(telemetry_mutex_);
	return telemetry_;
}

} // namespace relay
