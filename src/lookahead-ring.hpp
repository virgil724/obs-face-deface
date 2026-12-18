/*
 * Zero-leak lookahead frame ring buffer coordinator (OBS-free core state machine
 * plus a header-only generic GPU slot pool wrapper).
 *
 * By buffering `D` frames (0..150 ms, up to 9 frames @ 60 fps) on the GPU while
 * BlazeFace runs asynchronously, frame `t` is only composited and released once
 * exact detection for frame `t` (and optionally future frames `[t, t + L]`) has
 * arrived. If detection for releasing frame `t` misses its deadline, the ring
 * emits `fail_closed = true` so the filter covers the frame rather than leaking
 * unmasked video.
 *
 * On high-resolution canvases (e.g. 4K), the delay is automatically clamped to
 * stay inside `max_vram_bytes` (default 128 MB) so VRAM usage remains bounded.
 */

#pragma once

#include "face-detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

struct BoxClusterMeta {
	float max_member_w = 0.0f;
	float max_member_h = 0.0f;
};

namespace box_merge {

constexpr float kIouThreshold = 0.15f;
constexpr float kIosThreshold = 0.30f;
constexpr float kCenterDistRatio = 0.70f;
constexpr float kMaxClusterWidthRatio = 2.25f;
constexpr float kMaxClusterHeightRatio = 2.25f;
constexpr float kMaxClusterAreaRatio = 3.50f;

template<typename BoxA, typename BoxB>
inline bool strictly_encloses(const BoxA &outer, const BoxB &inner, float eps = 1e-5f)
{
	if (!std::isfinite(outer.cx) || !std::isfinite(outer.cy) || !std::isfinite(outer.width) ||
	    !std::isfinite(outer.height) || !std::isfinite(inner.cx) || !std::isfinite(inner.cy) ||
	    !std::isfinite(inner.width) || !std::isfinite(inner.height)) {
		return false;
	}
	const float ow = std::max(0.0f, outer.width);
	const float oh = std::max(0.0f, outer.height);
	const float iw = std::max(0.0f, inner.width);
	const float ih = std::max(0.0f, inner.height);

	const float ox0 = outer.cx - 0.5f * ow;
	const float ox1 = outer.cx + 0.5f * ow;
	const float oy0 = outer.cy - 0.5f * oh;
	const float oy1 = outer.cy + 0.5f * oh;

	const float ix0 = inner.cx - 0.5f * iw;
	const float ix1 = inner.cx + 0.5f * iw;
	const float iy0 = inner.cy - 0.5f * ih;
	const float iy1 = inner.cy + 0.5f * ih;

	return ox0 <= ix0 + eps && ox1 >= ix1 - eps && oy0 <= iy0 + eps && oy1 >= iy1 - eps &&
	       outer.profile_risk >= inner.profile_risk - eps;
}

template<typename BoxA, typename BoxB>
inline bool can_merge(const BoxA &a, const BoxB &b, const BoxClusterMeta &meta_a, const BoxClusterMeta &meta_b,
		      float &out_score)
{
	if (!std::isfinite(a.cx) || !std::isfinite(a.cy) || !std::isfinite(a.width) || !std::isfinite(a.height) ||
	    !std::isfinite(b.cx) || !std::isfinite(b.cy) || !std::isfinite(b.width) || !std::isfinite(b.height)) {
		return false;
	}
	const float aw = std::max(0.0f, a.width);
	const float ah = std::max(0.0f, a.height);
	const float bw = std::max(0.0f, b.width);
	const float bh = std::max(0.0f, b.height);
	if (aw <= 0.0f || ah <= 0.0f || bw <= 0.0f || bh <= 0.0f)
		return false;

	const float ax0 = a.cx - 0.5f * aw;
	const float ax1 = a.cx + 0.5f * aw;
	const float ay0 = a.cy - 0.5f * ah;
	const float ay1 = a.cy + 0.5f * ah;

	const float bx0 = b.cx - 0.5f * bw;
	const float bx1 = b.cx + 0.5f * bw;
	const float by0 = b.cy - 0.5f * bh;
	const float by1 = b.cy + 0.5f * bh;

	const float ix0 = std::max(ax0, bx0);
	const float iy0 = std::max(ay0, by0);
	const float ix1 = std::min(ax1, bx1);
	const float iy1 = std::min(ay1, by1);
	const float iw = std::max(0.0f, ix1 - ix0);
	const float ih = std::max(0.0f, iy1 - iy0);
	const float inter = iw * ih;

	const float area_a = aw * ah;
	const float area_b = bw * bh;
	const float uni = area_a + area_b - inter;
	const float iou = (uni > 1e-9f) ? (inter / uni) : 0.0f;
	const float min_area = std::min(area_a, area_b);
	const float ios = (min_area > 1e-9f) ? (inter / min_area) : 0.0f;

	const float half_w = std::max(0.5f * (aw + bw), 1e-5f);
	const float half_h = std::max(0.5f * (ah + bh), 1e-5f);
	const float nx = std::fabs(a.cx - b.cx) / half_w;
	const float ny = std::fabs(a.cy - b.cy) / half_h;

	const bool spatial_overlap =
		(iou >= kIouThreshold) || (ios >= kIosThreshold) ||
		(nx <= kCenterDistRatio && ny <= kCenterDistRatio);
	if (!spatial_overlap)
		return false;

	// If one box already encloses the other, merging adds zero area expansion.
	const bool one_encloses_other =
		(ax0 <= bx0 + 1e-5f && ax1 >= bx1 - 1e-5f && ay0 <= by0 + 1e-5f && ay1 >= by1 - 1e-5f) ||
		(bx0 <= ax0 + 1e-5f && bx1 >= ax1 - 1e-5f && by0 <= ay0 + 1e-5f && by1 >= ay1 - 1e-5f);
	if (!one_encloses_other) {
		const float mw = std::max(ax1, bx1) - std::min(ax0, bx0);
		const float mh = std::max(ay1, by1) - std::min(ay0, by0);
		const float ref_w = std::max({meta_a.max_member_w, meta_b.max_member_w, 1e-5f});
		const float ref_h = std::max({meta_a.max_member_h, meta_b.max_member_h, 1e-5f});

		if (mw > ref_w * kMaxClusterWidthRatio || mh > ref_h * kMaxClusterHeightRatio)
			return false;
		if ((mw * mh) > (ref_w * ref_h) * kMaxClusterAreaRatio)
			return false;
	}

	out_score = std::max(iou, ios * 0.9f) + (1.0f - std::min(1.0f, std::max(nx, ny))) * 0.1f;
	return true;
}

template<typename BoxDst, typename BoxSrc>
inline void merge_envelope(BoxDst &dst, const BoxSrc &src, BoxClusterMeta &dst_meta, const BoxClusterMeta &src_meta)
{
	const float dw = std::max(0.0f, dst.width);
	const float dh = std::max(0.0f, dst.height);
	const float sw = std::max(0.0f, src.width);
	const float sh = std::max(0.0f, src.height);

	const float x0 = std::min(dst.cx - 0.5f * dw, src.cx - 0.5f * sw);
	const float y0 = std::min(dst.cy - 0.5f * dh, src.cy - 0.5f * sh);
	const float x1 = std::max(dst.cx + 0.5f * dw, src.cx + 0.5f * sw);
	const float y1 = std::max(dst.cy + 0.5f * dh, src.cy + 0.5f * sh);

	dst.cx = 0.5f * (x0 + x1);
	dst.cy = 0.5f * (y0 + y1);
	dst.width = x1 - x0;
	dst.height = y1 - y0;
	dst.profile_risk = std::max(dst.profile_risk, src.profile_risk);
	if constexpr (requires { dst.score; src.score; }) {
		if (src.score > dst.score) {
			dst.score = src.score;
			dst.angle = src.angle;
		}
	}

	dst_meta.max_member_w = std::max(dst_meta.max_member_w, src_meta.max_member_w);
	dst_meta.max_member_h = std::max(dst_meta.max_member_h, src_meta.max_member_h);
}

template<typename Box, typename SrcBox>
inline void merge_candidate(std::vector<Box> &clusters, std::vector<BoxClusterMeta> &meta, const SrcBox &cand)
{
	const BoxClusterMeta cand_meta{std::max(0.0f, cand.width), std::max(0.0f, cand.height)};
	size_t best_idx = clusters.size();
	float best_score = -1.0f;
	for (size_t i = 0; i < clusters.size(); ++i) {
		float score = 0.0f;
		if (can_merge(clusters[i], cand, meta[i], cand_meta, score) && score > best_score) {
			best_score = score;
			best_idx = i;
		}
	}
	if (best_idx < clusters.size()) {
		merge_envelope(clusters[best_idx], cand, meta[best_idx], cand_meta);
	} else {
		Box b{};
		b.cx = cand.cx;
		b.cy = cand.cy;
		b.width = cand.width;
		b.height = cand.height;
		b.angle = cand.angle;
		b.profile_risk = cand.profile_risk;
		if constexpr (requires { b.score; cand.score; }) {
			b.score = cand.score;
		}
		if constexpr (requires { b.keypoints; cand.keypoints; b.has_keypoints; cand.has_keypoints; }) {
			b.keypoints = cand.keypoints;
			b.has_keypoints = cand.has_keypoints;
		}
		clusters.push_back(b);
		meta.push_back(cand_meta);
	}
}

template<typename Box>
inline void consolidate_clusters(std::vector<Box> &clusters, std::vector<BoxClusterMeta> &meta)
{
	bool merged_any = true;
	while (merged_any) {
		merged_any = false;
		for (size_t i = 0; i < clusters.size(); ++i) {
			for (size_t j = i + 1; j < clusters.size();) {
				float score = 0.0f;
				if (can_merge(clusters[i], clusters[j], meta[i], meta[j], score)) {
					merge_envelope(clusters[i], clusters[j], meta[i], meta[j]);
					clusters.erase(clusters.begin() + static_cast<ptrdiff_t>(j));
					meta.erase(meta.begin() + static_cast<ptrdiff_t>(j));
					merged_any = true;
				} else {
					++j;
				}
			}
		}
	}
}

template<typename TrackedBox>
inline void merge_detections_into_tracked(std::vector<TrackedBox> &out, std::vector<BoxClusterMeta> &meta_scratch,
					  const std::vector<FaceDetection> &detections, size_t start_index = 0)
{
	meta_scratch.clear();
	const size_t incoming = start_index < detections.size() ? (detections.size() - start_index) : 0;
	meta_scratch.reserve(out.size() + incoming);
	for (const TrackedBox &existing : out)
		meta_scratch.push_back({std::max(0.0f, existing.width), std::max(0.0f, existing.height)});

	for (size_t i = start_index; i < detections.size(); ++i)
		merge_candidate(out, meta_scratch, detections[i]);

	if (out.size() > 1)
		consolidate_clusters(out, meta_scratch);
}

} // namespace box_merge

struct LookaheadConfig {
	static constexpr uint32_t kMaxDelayMs = 150;
	static constexpr uint32_t kDefaultMaxDelayFrames = 9;
	static constexpr size_t kDefaultMaxVramBytes = 128ull * 1024ull * 1024ull;

	// Desired video delay in milliseconds, clamped to [0, 150].
	// 0 disables the ring buffer (zero-latency bypass mode).
	uint32_t target_delay_ms = 0;

	// Nominal video framerate (e.g. 30.0f or 60.0f), clamped to [1, 240].
	float fps = 60.0f;

	// Canvas dimensions and pixel format byte size (GS_RGBA = 4, GS_RGBA16F = 8).
	uint32_t frame_width = 1920;
	uint32_t frame_height = 1080;
	uint32_t bytes_per_pixel = 4;

	// Hard VRAM budget for ring textures. Default 128 MB.
	size_t max_vram_bytes = kDefaultMaxVramBytes;

	// Hard frame-count ceiling (default 9 frames = 150 ms @ 60 fps).
	uint32_t max_delay_frames = kDefaultMaxDelayFrames;

	// When true, releasing frame `t` unions detections from `[t, t + L]` across
	// all buffered future slots that already have detections.
	bool lookahead_union = true;

	// When true, if frame `t` is due for release before its exact detection has
	// arrived, ReleaseDecision::fail_closed is asserted.
	bool fail_closed_on_missing = true;

	// When true, allows sub-framerate models (e.g. ~25 Hz HeadSegmentation on a
	// 60 Hz canvas) to release without tripping fail_closed while a future buffered
	// slot or a recently completed detection brackets frame `t` within a bounded
	// freshness window. Still strictly fails closed during warmup or worker stall.
	bool allow_subframerate_bracketing = false;
};

struct LookaheadPushResult {
	uint64_t frame_id = 0;  // Monotonic non-zero ID assigned to this incoming frame.
	uint32_t gpu_slot = 0;  // Index into caller's GPU texture pool [0, slot_count).
	bool bypass = false;    // True when effective_delay_frames() == 0.
	bool evicted = false;   // True only if caller pushed without popping at full capacity.
};

struct LookaheadReleaseDecision {
	// False during initial ring warmup (buffered <= effective_delay_frames) or
	// in bypass mode. During warmup, `fail_closed` is true so callers cover the
	// output rather than emitting unbuffered raw video.
	bool ready = false;
	bool fail_closed = false;
	bool exact_detection_arrived = false;

	uint32_t gpu_slot = 0;
	uint64_t frame_id = 0;
	uint64_t capture_ns = 0;

	// Exact detections for frame `t`, or union of `[t, t + L]` when
	// `lookahead_union` is enabled. The first `exact_face_count` elements are
	// always the detections from releasing frame `t` itself.
	std::vector<FaceDetection> faces;
	uint32_t exact_face_count = 0;
	// Number of slots in `[t, t + L]` whose detections contributed to `faces`.
	uint32_t union_frames_used = 0;

	// Dynamic text detection mask & boxes (union of `[t, t + L]` when
	// `lookahead_union` is enabled, empty when text blur is disabled).
	TextMaskBuffer text_mask;
	std::vector<TextDetectionBox> text_boxes;
};

class LookaheadRing {
public:
	LookaheadRing() = default;
	explicit LookaheadRing(const LookaheadConfig &config);

	// Applies new configuration and recomputes VRAM-clamped capacity.
	// If capacity changes, queued slots are cleared while `next_frame_id_`
	// remains strictly monotonic so in-flight detections cannot alias new frames.
	void configure(const LookaheadConfig &config);
	const LookaheadConfig &config() const { return config_; }

	// Clears buffered entries without resetting the monotonic `frame_id` counter.
	void clear();

	// Registers a newly captured input frame and returns the GPU slot index the
	// caller should render/copy the input texture into.
	LookaheadPushResult push_frame(uint64_t capture_ns);

	// Attaches detection results to the exact buffered frame `frame_id`.
	// Returns false if `frame_id` is no longer in the ring (late or pre-reset).
	bool submit_detection(uint64_t frame_id, std::vector<FaceDetection> faces);
	bool submit_detection(uint64_t frame_id, std::vector<FaceDetection> faces, TextMaskBuffer text_mask,
			      std::vector<TextDetectionBox> text_boxes = {});

	// True when enough frames are buffered to release the oldest frame `t`
	// while keeping `effective_delay_frames()` future frames ahead of it.
	bool can_release() const;

	// Pops the oldest frame `t` when `can_release()` is true, or returns a
	// fail-closed warmup decision while filling. The popped `gpu_slot` stays
	// untouched until the next `push_frame()`, so it is safe to composite from
	// it during the current render pass.
	LookaheadReleaseDecision pop_release();

	bool is_bypassed() const { return effective_delay_frames_ == 0; }
	uint32_t requested_delay_frames() const { return requested_delay_frames_; }
	uint32_t effective_delay_frames() const { return effective_delay_frames_; }
	float effective_delay_ms() const;
	uint32_t slot_count() const { return slot_count_; }
	uint32_t buffered_frames() const { return static_cast<uint32_t>(count_); }
	float fill_ratio() const;

	bool vram_clamped() const { return vram_clamped_; }
	size_t estimated_vram_bytes() const { return estimated_vram_bytes_; }

	uint64_t last_frame_id() const { return next_frame_id_ > 1 ? next_frame_id_ - 1 : 0; }
	uint64_t last_completed_frame_id() const { return last_completed_frame_id_; }
	uint64_t last_completed_capture_ns() const { return last_completed_capture_ns_; }
	uint64_t late_detections() const { return late_detections_; }
	uint64_t missed_deadlines() const { return missed_deadlines_; }

private:
	struct SlotEntry {
		uint64_t frame_id = 0;
		uint64_t capture_ns = 0;
		bool occupied = false;
		bool has_detection = false;
		std::vector<FaceDetection> detections;
		TextMaskBuffer text_mask;
		std::vector<TextDetectionBox> text_boxes;
	};

	LookaheadConfig config_{};
	uint32_t requested_delay_frames_ = 0;
	uint32_t effective_delay_frames_ = 0;
	uint32_t slot_count_ = 0;
	bool vram_clamped_ = false;
	size_t estimated_vram_bytes_ = 0;

	std::vector<SlotEntry> slots_;
	size_t head_ = 0;
	size_t tail_ = 0;
	size_t count_ = 0;
	uint64_t next_frame_id_ = 1;
	uint64_t min_valid_frame_id_ = 1;
	uint64_t last_completed_frame_id_ = 0;
	uint64_t last_completed_capture_ns_ = 0;

	uint64_t late_detections_ = 0;
	uint64_t missed_deadlines_ = 0;

	// Reusable scratch buffers for lookahead union deduplication (avoids per-frame heap allocs).
	std::vector<FaceDetection> future_merge_scratch_;
	std::vector<BoxClusterMeta> future_meta_scratch_;
};

/*
 * Documented GPU slot pool wrapper (OBS-free template).
 *
 * In `face-deface-filter.cpp` (on the OBS graphics thread), instantiate with:
 *
 *   LookaheadSlotPool<gs_texrender_t *> gpu_ring(
 *       []() -> gs_texrender_t * { return gs_texrender_create(GS_RGBA, GS_ZS_NONE); },
 *       [](gs_texrender_t *r) { gs_texrender_destroy(r); });
 *
 * On each render tick:
 *   1. `gpu_ring.configure(cfg)` — automatically destroys/reallocates slots when
 *      resolution or VRAM-clamped slot count changes.
 *   2. `auto push = gpu_ring.ring().push_frame(now_ns);`
 *      If `!push.bypass`, render/copy `input` into `gpu_ring.slot(push.gpu_slot)`.
 *   3. Stage detection frame tagged with `push.frame_id`; forward completed
 *      `DetectionBatch`es to `gpu_ring.ring().submit_detection(batch.frame_id, batch.faces)`.
 *   4. `auto dec = gpu_ring.ring().pop_release();`
 *      If `dec.ready`, read delayed texture from `gpu_ring.slot(dec.gpu_slot)`
 *      and cover full frame whenever `dec.fail_closed` is true.
 *   5. In `filter_destroy` (inside `obs_enter_graphics()`): call `gpu_ring.release_all()`.
 */
template<typename Handle, typename CreateFn, typename DestroyFn> class LookaheadSlotPool {
public:
	LookaheadSlotPool(CreateFn create_fn, DestroyFn destroy_fn)
		: create_fn_(std::move(create_fn)), destroy_fn_(std::move(destroy_fn))
	{
	}

	~LookaheadSlotPool() { release_all(); }

	LookaheadSlotPool(const LookaheadSlotPool &) = delete;
	LookaheadSlotPool &operator=(const LookaheadSlotPool &) = delete;

	void configure(const LookaheadConfig &config)
	{
		const uint32_t prev_w = width_;
		const uint32_t prev_h = height_;
		const uint32_t prev_slots = static_cast<uint32_t>(handles_.size());

		ring_.configure(config);

		const uint32_t new_slots = ring_.slot_count();
		const bool res_changed = (prev_w != config.frame_width || prev_h != config.frame_height);
		width_ = config.frame_width;
		height_ = config.frame_height;

		if (res_changed) {
			release_handles();
			ring_.clear();
		} else if (new_slots == prev_slots) {
			return;
		} else if (new_slots < prev_slots) {
			for (size_t i = new_slots; i < handles_.size(); ++i) {
				if (handles_[i])
					destroy_fn_(handles_[i]);
			}
			handles_.resize(new_slots);
			return;
		}

		handles_.reserve(new_slots);
		while (handles_.size() < new_slots)
			handles_.push_back(create_fn_());
	}

	Handle slot(uint32_t index) const
	{
		return index < handles_.size() ? handles_[index] : Handle{};
	}

	size_t handle_count() const { return handles_.size(); }

	LookaheadRing &ring() { return ring_; }
	const LookaheadRing &ring() const { return ring_; }

	void release_all()
	{
		release_handles();
		ring_.clear();
	}

private:
	void release_handles()
	{
		for (Handle &h : handles_) {
			if (h)
				destroy_fn_(h);
		}
		handles_.clear();
	}

	CreateFn create_fn_;
	DestroyFn destroy_fn_;
	LookaheadRing ring_;
	std::vector<Handle> handles_;
	uint32_t width_ = 0;
	uint32_t height_ = 0;
};
