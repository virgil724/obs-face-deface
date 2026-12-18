#include "lookahead-ring.hpp"

#include <algorithm>
#include <cmath>

LookaheadRing::LookaheadRing(const LookaheadConfig &config)
{
	configure(config);
}

void LookaheadRing::configure(const LookaheadConfig &config)
{
	LookaheadConfig sanitized = config;
	sanitized.target_delay_ms = std::min(sanitized.target_delay_ms, LookaheadConfig::kMaxDelayMs);
	sanitized.fps = std::isfinite(sanitized.fps) ? std::clamp(sanitized.fps, 1.0f, 240.0f) : 60.0f;
	sanitized.bytes_per_pixel = std::clamp(sanitized.bytes_per_pixel, 1u, 16u);
	sanitized.max_delay_frames = std::min(sanitized.max_delay_frames, 30u);

	const uint32_t requested =
		sanitized.target_delay_ms == 0
			? 0u
			: std::min(static_cast<uint32_t>(std::lround(static_cast<double>(sanitized.target_delay_ms) *
								     static_cast<double>(sanitized.fps) / 1000.0)),
				   sanitized.max_delay_frames);

	const uint64_t frame_bytes = static_cast<uint64_t>(sanitized.frame_width) *
				     static_cast<uint64_t>(sanitized.frame_height) *
				     static_cast<uint64_t>(sanitized.bytes_per_pixel);

	uint32_t max_delay_by_vram = sanitized.max_delay_frames;
	if (frame_bytes > 0) {
		const uint64_t max_slots = static_cast<uint64_t>(sanitized.max_vram_bytes) / frame_bytes;
		// Need at least 2 slots (1 incoming + 1 delayed) to sustain a 1-frame delay.
		max_delay_by_vram = max_slots >= 2 ? static_cast<uint32_t>(std::min<uint64_t>(
							     max_slots - 1, sanitized.max_delay_frames))
						   : 0u;
	} else {
		max_delay_by_vram = 0u;
	}

	const uint32_t effective = std::min(requested, max_delay_by_vram);
	const uint32_t new_slot_count = effective == 0 ? 0u : effective + 1u;

	const bool res_changed =
		(sanitized.frame_width != config_.frame_width) || (sanitized.frame_height != config_.frame_height);
	const bool geometry_changed =
		(new_slot_count != slot_count_) || (effective != effective_delay_frames_) || res_changed;

	config_ = sanitized;
	requested_delay_frames_ = requested;
	effective_delay_frames_ = effective;
	slot_count_ = new_slot_count;
	vram_clamped_ = (effective < requested);
	estimated_vram_bytes_ = static_cast<size_t>(frame_bytes * static_cast<uint64_t>(slot_count_));

	if (geometry_changed) {
		slots_.assign(slot_count_, SlotEntry{});
		head_ = 0;
		tail_ = 0;
		count_ = 0;
		min_valid_frame_id_ = next_frame_id_;
		last_completed_frame_id_ = 0;
		last_completed_capture_ns_ = 0;
	}
}

void LookaheadRing::clear()
{
	for (SlotEntry &s : slots_) {
		s.frame_id = 0;
		s.capture_ns = 0;
		s.occupied = false;
		s.has_detection = false;
		s.detections.clear();
		s.text_mask.clear();
		s.text_boxes.clear();
	}
	head_ = 0;
	tail_ = 0;
	count_ = 0;
	min_valid_frame_id_ = next_frame_id_;
	last_completed_frame_id_ = 0;
	last_completed_capture_ns_ = 0;
}

LookaheadPushResult LookaheadRing::push_frame(uint64_t capture_ns)
{
	LookaheadPushResult out{};
	out.frame_id = next_frame_id_++;

	if (slot_count_ == 0) {
		out.bypass = true;
		return out;
	}

	// If caller pushed at full capacity without popping, evict the oldest slot
	// cleanly rather than corrupting head/tail invariants.
	if (count_ == slot_count_) {
		SlotEntry &oldest = slots_[head_];
		oldest.occupied = false;
		oldest.has_detection = false;
		oldest.detections.clear();
		oldest.text_mask.clear();
		oldest.text_boxes.clear();
		head_ = (head_ + 1) % slot_count_;
		--count_;
		out.evicted = true;
	}

	const size_t write_idx = tail_;
	SlotEntry &slot = slots_[write_idx];
	slot.frame_id = out.frame_id;
	slot.capture_ns = capture_ns;
	slot.occupied = true;
	slot.has_detection = false;
	slot.detections.clear();
	slot.text_mask.clear();
	slot.text_boxes.clear();

	tail_ = (tail_ + 1) % slot_count_;
	++count_;

	out.gpu_slot = static_cast<uint32_t>(write_idx);
	out.bypass = false;
	return out;
}

bool LookaheadRing::submit_detection(uint64_t frame_id, std::vector<FaceDetection> faces)
{
	return submit_detection(frame_id, std::move(faces), TextMaskBuffer{}, {});
}

bool LookaheadRing::submit_detection(uint64_t frame_id, std::vector<FaceDetection> faces, TextMaskBuffer text_mask,
				     std::vector<TextDetectionBox> text_boxes)
{
	if (frame_id == 0 || frame_id < min_valid_frame_id_ || frame_id >= next_frame_id_ || count_ == 0 ||
	    slot_count_ == 0) {
		++late_detections_;
		return false;
	}

	for (size_t i = 0; i < count_; ++i) {
		const size_t idx = (head_ + i) % slot_count_;
		SlotEntry &slot = slots_[idx];
		if (slot.occupied && slot.frame_id == frame_id) {
			slot.detections = std::move(faces);
			slot.text_mask = std::move(text_mask);
			slot.text_boxes = std::move(text_boxes);
			slot.has_detection = true;
			if (frame_id >= last_completed_frame_id_) {
				last_completed_frame_id_ = frame_id;
				last_completed_capture_ns_ = slot.capture_ns;
			}
			return true;
		}
	}

	++late_detections_;
	if (config_.allow_subframerate_bracketing && frame_id > last_completed_frame_id_)
		last_completed_frame_id_ = frame_id;
	return false;
}

bool LookaheadRing::can_release() const
{
	return slot_count_ > 0 && count_ > effective_delay_frames_;
}

LookaheadReleaseDecision LookaheadRing::pop_release()
{
	LookaheadReleaseDecision out{};
	if (slot_count_ == 0) {
		// Bypass mode: caller uses immediate pipeline.
		out.ready = false;
		out.fail_closed = false;
		return out;
	}

	if (!can_release()) {
		// Ring is still priming: enforce fail-closed so no raw frame leaks
		// before the lookahead delay is established.
		out.ready = false;
		out.fail_closed = true;
		return out;
	}

	const size_t release_idx = head_;
	SlotEntry &oldest = slots_[release_idx];

	out.ready = true;
	out.gpu_slot = static_cast<uint32_t>(release_idx);
	out.frame_id = oldest.frame_id;
	out.capture_ns = oldest.capture_ns;
	out.exact_detection_arrived = oldest.has_detection;

	if (oldest.has_detection) {
		out.faces = oldest.detections;
		out.exact_face_count = static_cast<uint32_t>(oldest.detections.size());
		out.union_frames_used = 1;
		if (oldest.text_mask.valid())
			union_r8_masks(out.text_mask, oldest.text_mask);
		out.text_boxes = oldest.text_boxes;
	}

	bool has_future_detection = false;
	const box_merge::FrameSize fs{static_cast<float>(std::max(1u, config_.frame_width)),
				      static_cast<float>(std::max(1u, config_.frame_height))};
	if (config_.lookahead_union) {
		future_merge_scratch_.clear();
		future_meta_scratch_.clear();
	}
	for (size_t i = 1; i < count_; ++i) {
		const size_t future_idx = (head_ + i) % slot_count_;
		const SlotEntry &future = slots_[future_idx];
		if (future.occupied && future.has_detection) {
			has_future_detection = true;
			if (config_.lookahead_union) {
				// Union detections from buffered future frames (t + 1 .. t + L) that
				// already completed inference, merging overlapping face boxes into
				// conservative bounding envelopes so emerging or fast-moving faces and text
				// are pre-covered without O(L * F) duplicate masking work.
				for (const FaceDetection &d : future.detections)
					box_merge::merge_candidate(future_merge_scratch_, future_meta_scratch_, d, fs);
				if (future.text_mask.valid())
					union_r8_masks(out.text_mask, future.text_mask);
				out.text_boxes.insert(out.text_boxes.end(), future.text_boxes.begin(),
						      future.text_boxes.end());
				++out.union_frames_used;
			}
		}
	}
	if (config_.lookahead_union && !future_merge_scratch_.empty()) {
		if (future_merge_scratch_.size() > 1)
			box_merge::consolidate_clusters(future_merge_scratch_, future_meta_scratch_, fs);
		const size_t exact_n = out.exact_face_count;
		out.faces.reserve(exact_n + future_merge_scratch_.size());
		for (const FaceDetection &merged : future_merge_scratch_) {
			bool covered_by_exact = false;
			for (size_t e = 0; e < exact_n; ++e) {
				if (box_merge::strictly_encloses(out.faces[e], merged, fs)) {
					covered_by_exact = true;
					break;
				}
			}
			if (!covered_by_exact)
				out.faces.push_back(merged);
		}
	}

	if (out.exact_detection_arrived) {
		out.fail_closed = false;
	} else if (config_.allow_subframerate_bracketing) {
		const uint64_t freshness_window =
			std::max<uint64_t>(static_cast<uint64_t>(effective_delay_frames_) + 4ULL, 8ULL);
		const bool has_recent_completed =
			(last_completed_frame_id_ > 0) &&
			(last_completed_frame_id_ >= out.frame_id ||
			 (out.frame_id - last_completed_frame_id_) <= freshness_window);
		const bool covered_by_bracketing = has_future_detection || has_recent_completed;
		if (!covered_by_bracketing) {
			++missed_deadlines_;
			out.fail_closed = config_.fail_closed_on_missing;
		} else {
			out.fail_closed = false;
		}
	} else {
		// Strict fail-closed: even if future frames arrived, missing the exact
		// detection for releasing frame `t` must still trigger fail-closed.
		++missed_deadlines_;
		out.fail_closed = config_.fail_closed_on_missing;
	}

	// Pop oldest slot. Its GPU texture remains intact until the next push_frame().
	oldest.occupied = false;
	oldest.has_detection = false;
	oldest.detections.clear();
	oldest.text_mask.clear();
	oldest.text_boxes.clear();
	head_ = (head_ + 1) % slot_count_;
	--count_;

	return out;
}

float LookaheadRing::effective_delay_ms() const
{
	if (effective_delay_frames_ == 0 || config_.fps <= 0.0f)
		return 0.0f;
	return (static_cast<float>(effective_delay_frames_) * 1000.0f) / config_.fps;
}

float LookaheadRing::fill_ratio() const
{
	if (slot_count_ == 0)
		return 0.0f;
	return std::clamp(static_cast<float>(count_) / static_cast<float>(slot_count_), 0.0f, 1.0f);
}
