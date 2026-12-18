/*
 * OBS video filter that masks faces, following Moblin's FaceEffect:
 *
 *   input -> optional GPU lookahead ring -> privacy image (blur / pixellate /
 *            solid / solid-core / clean-plate / replacement)
 *   input + privacy + union(dynamic face mask, static exclusion zones) -> output
 *
 * Detection runs on a worker thread from a small, asynchronously read back copy
 * of the input, so the graphics thread never waits for the CPU or the model.
 */

#include "face-detector.hpp"
#include "face-tracker.hpp"
#include "lookahead-ring.hpp"
#include "mask-geometry.hpp"
#include "motion-tripwire.hpp"
#include "safety-monitor.hpp"
#include "static-zones.hpp"
#include "text-detector.hpp"

#include <obs-module.h>
#include <graphics/image-file.h>
#include <graphics/vec2.h>
#include <graphics/vec4.h>
#include <util/platform.h>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#define LOG_PREFIX "[face-deface] "

namespace {

enum class MaskType : long long {
	Blur = 0,
	Pixelate = 1,
	Solid = 2,
	Icon = 3,
	Background = 4,
	Source = 5,
	SolidCore = 6,
	CleanPlate = 7,
	Silhouette = 8,
};

enum class HeadSegCoverage : long long {
	HeadHairFace = 0,
	HeadAndSkin = 1,
	FullPerson = 2,
};

bool is_sticker(MaskType type)
{
	return type == MaskType::Icon || type == MaskType::Source;
}

bool scenario_uses_raster_mask(ScenarioMode mode, bool keep_hands_only)
{
	return mode == ScenarioMode::HeadSegmentation || mode == ScenarioMode::PersonSilhouette ||
	       (mode == ScenarioMode::HandcamGuard && keep_hands_only);
}

const char *scenario_monitor_label(ScenarioMode mode)
{
	switch (mode) {
	case ScenarioMode::HandcamGuard:
		return "HANDCAM GUARD";
	case ScenarioMode::HeadSegmentation:
		return "HEAD SEG";
	case ScenarioMode::PersonSilhouette:
		return "PERSON SILH";
	case ScenarioMode::OutdoorIrl:
		return "OUTDOOR IRL";
	case ScenarioMode::FaceMask:
	default:
		return "FACE MASK";
	}
}

uint32_t multiclass_flags_for_coverage(HeadSegCoverage cov)
{
	switch (cov) {
	case HeadSegCoverage::HeadAndSkin:
		return MulticlassMaskFlags::kHeadAndSkin;
	case HeadSegCoverage::FullPerson:
		return MulticlassMaskFlags::kFullPerson;
	case HeadSegCoverage::HeadHairFace:
	default:
		return MulticlassMaskFlags::kHeadHairFace;
	}
}

constexpr const char *kModelFull = "full";
constexpr const char *kModelShort = "short";
constexpr const char *kScrfdModel10g = "scrfd_10g";
constexpr const char *kScrfdModel25g = "scrfd_2.5g";

constexpr uint32_t kDetectLongSide = 640;
constexpr uint32_t kHeadSegLongSide = 256;
constexpr uint32_t kMaskDivisor = 2;
constexpr int kMaxBlurLevels = 6;
constexpr float kMaxBlurSigmaTexels = 4.0f;
constexpr float kFallbackBlurStrength = 1.0f;
constexpr uint64_t kStaleDetectionNs = 1000000000ULL;
constexpr uint64_t kSourceLookupIntervalNs = 1000000000ULL;
// Fresh post-transition detections required before clearing a transition cover_all latch.
constexpr uint32_t kPostTransitionRequiredDetections = 2;
constexpr uint32_t kOpaqueBlackRgba = 0xFF000000u;
constexpr uint32_t kDefaultSilhouetteColor = 0xFF221412u; // Deep obsidian (#121422 in OBS ABGR)
constexpr uint32_t kDefaultRimColor = 0xFFFFD800u;        // Neon cyan (#00D8FF in OBS ABGR)
constexpr size_t kMaxCachedRasterMasks = 16;

// A staged texture is ready to map without stalling after two frames (or one frame
// for short lookahead windows so detection finishes before the ring deadline).
constexpr uint64_t kReadbackDelayFrames = 2;

using GpuLookaheadPool =
	LookaheadSlotPool<gs_texrender_t *, gs_texrender_t *(*)(), void (*)(gs_texrender_t *)>;

struct StageSlot {
	gs_stagesurf_t *surface = nullptr;
	uint64_t frame = 0;
	uint64_t capture_ns = 0;
	uint64_t generation = 0;
	uint64_t frame_id = 0;
	bool pending = false;
};

struct FrameRasterMask {
	uint64_t frame_id = 0;
	RasterMaskKind kind = RasterMaskKind::None;
	uint32_t width = 0;
	uint32_t height = 0;
	std::vector<uint8_t> data;
	uint64_t seq = 0;

	bool valid() const
	{
		return kind != RasterMaskKind::None && width > 0 && height > 0 &&
		       data.size() >= static_cast<size_t>(width) * static_cast<size_t>(height);
	}
};

// Snapshot of UI settings written by filter_update (UI thread) under settings_mutex
// and copied onto the video/graphics thread at the start of tick/render.
struct FilterSettings {
	// P2: Scenario mode & options.
	ScenarioMode scenario_mode = ScenarioMode::FaceMask;
	bool pose_fallback = false;
	bool keep_hands_only = true;
	float hand_dilation_ratio = 0.22f;
	bool workspace_roi_enabled = false;
	NormalizedBox workspace_roi = {0.20f, 0.45f, 0.60f, 0.50f};
	bool intrusion_latch = true;
	bool overhead_180_detect = true;
	uint32_t intrusion_cooldown_ms = 5000;
	HeadSegCoverage head_seg_coverage = HeadSegCoverage::HeadHairFace;

	// v0.5.0: Outdoor IRL Crowd Mode (ONNX Runtime DirectML + SCRFD) & Crowd Tracker.
	int irl_detect_res = 960;
	bool scrfd_use_directml = true;
	bool crowd_tracker_mode = false;

	// Optional ONNX DBNet text blur (opt-in, disabled by default).
	bool blur_text = false;
	float text_threshold = 0.30f;
	float text_mask_padding = 0.25f;
	int text_stride = 2;
	bool text_use_directml = true;

	MaskType mask_type = MaskType::Blur;
	float strength = 1.0f;
	bool adaptive_floor = true;
	uint32_t solid_color = kOpaqueBlackRgba;
	uint32_t silhouette_color = kDefaultSilhouetteColor;
	uint32_t rim_color = kDefaultRimColor;
	float rim_width = 4.0f;
	float rim_intensity = 1.2f;
	float core_threshold = 0.45f;
	float mask_scale = 1.0f;
	bool invert = false;
	bool fail_closed = true;
	bool cover_no_face = false;
	bool backing_mask = true;
	float min_confidence = 0.5f;
	uint64_t interval_ns = 0;
	uint32_t hold_ms = 500;
	uint32_t coast_ms = 1500;
	float coast_damping = 0.25f;
	float sticker_offset_x = 0.0f;
	float sticker_offset_y = 0.0f;
	bool sticker_rotate = true;
	std::string sticker_wanted_uuid;
	std::string icon_wanted_path;
	std::string background_wanted_path;

	// P1: Lookahead ring buffer.
	uint32_t lookahead_delay_ms = 0;
	bool lookahead_union = true;

	// P1: Motion tripwire.
	bool motion_tripwire = false;
	int motion_sensitivity = 50;
	uint32_t motion_recovery_frames = 4;

	// P1: Static exclusion zones & static PNG mask.
	StaticZonesConfig static_zones;
	std::string static_mask_wanted_path;

	uint64_t revision = 0;
};

struct Filter {
	obs_source_t *source = nullptr;

	gs_effect_t *effect = nullptr;
	gs_eparam_t *param_image = nullptr;
	gs_eparam_t *param_privacy = nullptr;
	gs_eparam_t *param_mask = nullptr;
	gs_eparam_t *param_texel = nullptr;
	gs_eparam_t *param_sigma = nullptr;
	gs_eparam_t *param_image_size = nullptr;
	gs_eparam_t *param_block_size = nullptr;
	gs_eparam_t *param_inner_ratio = nullptr;
	gs_eparam_t *param_invert = nullptr;

	// P1 effect uniforms.
	gs_eparam_t *param_clean_plate = nullptr;
	gs_eparam_t *param_static_mask_tex = nullptr;
	gs_eparam_t *param_solid_core_color = nullptr;
	gs_eparam_t *param_core_threshold = nullptr;
	gs_eparam_t *param_max_face_px = nullptr;
	gs_eparam_t *param_min_block_face_ratio = nullptr;
	gs_eparam_t *param_clean_plate_opacity = nullptr;
	std::array<gs_eparam_t *, kMaxStaticZones> param_zone_rects{};
	gs_eparam_t *param_has_static_mask_tex = nullptr;
	gs_eparam_t *param_static_mask_use_alpha = nullptr;
	gs_eparam_t *param_static_mask_threshold = nullptr;
	gs_eparam_t *param_static_mask_invert = nullptr;
	gs_eparam_t *param_invert_dynamic = nullptr;
	gs_eparam_t *param_text_mask_tex = nullptr;
	gs_eparam_t *param_has_text_mask_tex = nullptr;

	// P2 effect uniforms.
	gs_eparam_t *param_raster_mask_tex = nullptr;
	gs_eparam_t *param_raster_mask_texel = nullptr;
	gs_eparam_t *param_raster_mask_invert_src = nullptr;
	gs_eparam_t *param_raster_mask_dilate = nullptr;
	gs_eparam_t *param_silhouette_color = nullptr;
	gs_eparam_t *param_rim_color = nullptr;
	gs_eparam_t *param_rim_width = nullptr;
	gs_eparam_t *param_rim_intensity = nullptr;

	gs_texrender_t *input_render = nullptr;
	gs_texrender_t *detect_render = nullptr;
	gs_texrender_t *mask_render = nullptr;
	gs_texrender_t *mask_union_render = nullptr;
	gs_texrender_t *privacy_render = nullptr;
	gs_texrender_t *blur_horizontal = nullptr;
	gs_texrender_t *output_render = nullptr;
	gs_texrender_t *clean_plate_render = nullptr;
	std::array<gs_texrender_t *, kMaxBlurLevels> blur_levels{};

	// P2: Dynamic R8 GPU texture for segmentation / hand keep-masks (graphics thread only).
	gs_texture_t *raster_mask_tex = nullptr;
	uint32_t raster_mask_tex_w = 0;
	uint32_t raster_mask_tex_h = 0;
	FrameRasterMask latest_raster_mask;
	FrameRasterMask last_released_raster_mask;
	FrameRasterMask union_raster_mask;
	std::array<uint64_t, kMaxCachedRasterMasks + 1> union_input_seqs{};
	size_t union_input_count = 0;
	std::deque<FrameRasterMask> lookahead_raster_masks;
	uint64_t raster_mask_seq_counter = 0;
	uint64_t uploaded_raster_mask_seq = 0;

	// Dynamic R8 GPU texture & temporal hold for optional DBNet text blur (graphics thread only).
	gs_texture_t *text_mask_tex = nullptr;
	uint32_t text_mask_tex_w = 0;
	uint32_t text_mask_tex_h = 0;
	TextMaskTemporalHold text_hold;

	// Per-tick output cache for Studio Mode (Preview + Program) so a single tick
	// never double-renders, double-stages, or double-advances the lookahead ring.
	bool processed_frame = false;
	uint32_t output_width = 0;
	uint32_t output_height = 0;

	std::array<StageSlot, 4> stages;
	size_t stage_write = 0;
	uint32_t stage_width = 0;
	uint32_t stage_height = 0;
	uint64_t frame = 0;
	uint64_t last_stage_ns = 0;

	// P1: GPU lookahead ring buffer (graphics thread only).
	std::unique_ptr<GpuLookaheadPool> lookahead_pool;
	uint64_t last_ring_frame = 0;
	LookaheadReleaseDecision last_release_dec{};
	std::vector<BoxClusterMeta> merge_meta_scratch;
	bool was_lookahead_active = false;
	std::atomic<float> effective_delay_ms{0.0f};
	std::atomic<bool> vram_clamped{false};
	std::atomic<uint32_t> live_width{0};
	std::atomic<uint32_t> live_height{0};

	// P1: Motion tripwire (graphics thread only).
	MotionTripwire tripwire;

	// P1: Clean-plate inpainting snapshot (graphics thread, triggered by UI buttons).
	bool clean_plate_valid = false;
	uint32_t clean_plate_width = 0;
	uint32_t clean_plate_height = 0;
	std::atomic<bool> capture_clean_plate_pending{false};
	std::atomic<bool> clear_clean_plate_pending{false};
	std::atomic<bool> clean_plate_info_valid{false};
	std::atomic<uint32_t> clean_plate_info_width{0};
	std::atomic<uint32_t> clean_plate_info_height{0};

	// State-transition tracking (graphics thread, signaled via atomic from UI callbacks).
	uint32_t last_width = 0;
	uint32_t last_height = 0;
	obs_source_t *last_target = nullptr;
	bool was_enabled = true;
	bool was_panic = false;
	bool transition_latched = true;
	uint32_t fresh_detections = 0;
	uint64_t expected_generation = 1;
	std::atomic<bool> transition_reset_pending{true};

	std::unique_ptr<DetectionWorker> worker;
	FaceTracker tracker;
	FaceTracker release_tracker;

	// P1/P2: Safety Monitor & scenario runtime state (graphics thread).
	float last_inference_ms = 0.0f;
	float last_min_face_score = 1.0f;
	bool last_batch_model_ready = true;
	bool pose_fallback_active = false;
	std::string last_published_name;
	std::string last_logged_provider;
	uint64_t last_worker_status_rev = 0;

	// P2: HandcamGuard face-intrusion blackout latch.
	std::atomic<bool> intrusion_latched{false};
	std::atomic<bool> intrusion_dirty{false};
	std::atomic<bool> intrusion_unlock_requested{false};
	uint64_t intrusion_last_seen_ns = 0;
	uint32_t intrusion_clean_frames = 0;

	// Loaded images are owned exclusively by the video/graphics thread so
	// gs_image_file_tick / filter_render never race with filter_update.
	gs_image_file_t icon = {};
	gs_image_file_t background = {};
	gs_image_file_t static_mask_image = {};
	std::string icon_path;
	std::string background_path;
	std::string static_mask_path;

	// Another OBS source drawn on each face. Only the video/graphics thread touches
	// the reference.
	std::string sticker_uuid;
	obs_weak_source_t *sticker_source = nullptr;
	bool sticker_showing = false;
	bool sticker_rendering = false;
	uint64_t sticker_lookup_ns = 0;
	gs_texrender_t *sticker_render = nullptr;

	// Synchronized UI -> video/graphics settings handoff.
	std::mutex settings_mutex;
	FilterSettings pending_settings;
	FilterSettings active_settings;

	// Instant panic blackout & intrusion unlock hotkeys (registered on parent source in filter_add).
	std::mutex hotkey_mutex;
	obs_hotkey_id panic_hotkey = OBS_INVALID_HOTKEY_ID;
	obs_hotkey_id unlock_intrusion_hotkey = OBS_INVALID_HOTKEY_ID;
	std::atomic<bool> panic_latched{false};
	std::atomic<bool> panic_dirty{false};
};

// Resolves a companion DLL (libmediapipe.dll / onnxruntime.dll) next to obs-face-deface.dll.
std::string plugin_sibling_dll_path(const wchar_t *dll_name)
{
	HMODULE module = nullptr;
	GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			   reinterpret_cast<LPCWSTR>(&plugin_sibling_dll_path), &module);
	std::wstring path(MAX_PATH, L'\0');
	for (;;) {
		const DWORD length = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
		if (length < path.size()) {
			path.resize(length);
			break;
		}
		path.resize(path.size() * 2);
	}
	path.resize(path.find_last_of(L"\\/") + 1);
	path += dll_name;

	const int size = WideCharToMultiByte(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), nullptr, 0,
					     nullptr, nullptr);
	std::string utf8(size, '\0');
	WideCharToMultiByte(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), utf8.data(), size, nullptr,
			    nullptr);
	return utf8;
}

std::string mediapipe_dll_path()
{
	return plugin_sibling_dll_path(L"libmediapipe.dll");
}

std::string onnxruntime_dll_path()
{
	return plugin_sibling_dll_path(L"onnxruntime.dll");
}

std::string format_outdoor_irl_note(const Filter *f, bool use_directml)
{
	std::string provider_label;
	if (f && f->worker && !f->worker->is_reloading()) {
		const std::string active = f->worker->active_provider();
		const std::string fallback = f->worker->provider_fallback_reason();
		if (active == "DirectML" && use_directml) {
			provider_label = obs_module_text("OutdoorIrl.ProviderDml");
		} else if (active == "CPU") {
			if (!use_directml) {
				provider_label = obs_module_text("OutdoorIrl.ProviderCpu");
			} else if (!fallback.empty()) {
				provider_label = obs_module_text("OutdoorIrl.ProviderCpuFallback");
			}
		}
	}
	if (provider_label.empty()) {
		provider_label = obs_module_text(use_directml ? "OutdoorIrl.ProviderPendingDml"
							      : "OutdoorIrl.ProviderPendingCpu");
	}
	char buf[512];
	std::snprintf(buf, sizeof(buf), obs_module_text("OutdoorIrl.Note"), provider_label.c_str());
	return buf;
}

float current_video_fps()
{
	obs_video_info ovi = {};
	if (obs_get_video_info(&ovi) && ovi.fps_den > 0 && ovi.fps_num > 0)
		return static_cast<float>(ovi.fps_num) / static_cast<float>(ovi.fps_den);
	return 60.0f;
}

std::string format_delay_info(uint32_t target_delay_ms, uint32_t width, uint32_t height)
{
	LookaheadConfig cfg;
	cfg.target_delay_ms = target_delay_ms;
	cfg.fps = current_video_fps();
	cfg.frame_width = width > 0 ? width : 1920u;
	cfg.frame_height = height > 0 ? height : 1080u;
	cfg.bytes_per_pixel = 4;
	cfg.max_vram_bytes = LookaheadConfig::kDefaultMaxVramBytes;

	LookaheadRing preview(cfg);
	const float eff_ms = preview.effective_delay_ms();
	char buf[256];
	if (preview.is_bypassed()) {
		if (preview.vram_clamped()) {
			std::snprintf(buf, sizeof(buf), obs_module_text("LookaheadDelay.InfoClampedZero"),
				      cfg.frame_width, cfg.frame_height);
		} else {
			std::snprintf(buf, sizeof(buf), "%s", obs_module_text("LookaheadDelay.InfoZero"));
		}
	} else if (preview.vram_clamped()) {
		std::snprintf(buf, sizeof(buf), obs_module_text("LookaheadDelay.InfoClamped"),
			      static_cast<double>(eff_ms), preview.effective_delay_frames(),
			      static_cast<int>(std::lround(eff_ms)));
	} else {
		std::snprintf(buf, sizeof(buf), obs_module_text("LookaheadDelay.InfoActive"),
			      static_cast<double>(eff_ms), preview.effective_delay_frames(),
			      static_cast<int>(std::lround(eff_ms)));
	}
	return buf;
}

std::string format_clean_plate_status(const Filter *f)
{
	if (f && f->clean_plate_info_valid.load(std::memory_order_acquire)) {
		char buf[160];
		std::snprintf(buf, sizeof(buf), obs_module_text("CleanPlate.StatusReady"),
			      f->clean_plate_info_width.load(std::memory_order_relaxed),
			      f->clean_plate_info_height.load(std::memory_order_relaxed));
		return buf;
	}
	return obs_module_text("CleanPlate.StatusMissing");
}

gs_texrender_t *ensure_texrender(gs_texrender_t *&render)
{
	if (!render)
		render = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
	gs_texrender_reset(render);
	return render;
}

// Runs `draw` with `render` as an orthographic width x height target.
template<typename Draw> gs_texture_t *render_to(gs_texrender_t *&render, uint32_t width, uint32_t height, Draw &&draw)
{
	ensure_texrender(render);
	if (!gs_texrender_begin(render, width, height))
		return nullptr;
	gs_ortho(0.0f, static_cast<float>(width), 0.0f, static_cast<float>(height), -100.0f, 100.0f);
	draw();
	gs_texrender_end(render);
	return gs_texrender_get_texture(render);
}

void draw_technique(gs_effect_t *effect, const char *technique, gs_texture_t *texture, uint32_t width, uint32_t height)
{
	while (gs_effect_loop(effect, technique))
		gs_draw_sprite(texture, 0, width, height);
}

void set_float2(gs_eparam_t *param, float x, float y)
{
	vec2 value;
	vec2_set(&value, x, y);
	gs_effect_set_vec2(param, &value);
}

gs_texture_t *downscale(gs_texrender_t *&render, gs_texture_t *source, uint32_t width, uint32_t height)
{
	gs_effect_t *base = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	return render_to(render, width, height, [&] {
		gs_effect_set_texture(gs_effect_get_param_by_name(base, "image"), source);
		draw_technique(base, "Draw", source, width, height);
	});
}

gs_texture_t *copy_texture_to(gs_texrender_t *render, gs_texture_t *source, uint32_t width, uint32_t height)
{
	if (!render || !source)
		return nullptr;
	gs_texrender_reset(render);
	if (!gs_texrender_begin(render, width, height))
		return nullptr;
	gs_ortho(0.0f, static_cast<float>(width), 0.0f, static_cast<float>(height), -100.0f, 100.0f);
	gs_effect_t *base = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	gs_effect_set_texture(gs_effect_get_param_by_name(base, "image"), source);
	draw_technique(base, "Draw", source, width, height);
	gs_texrender_end(render);
	return gs_texrender_get_texture(render);
}

// Halves until the remaining sigma fits the shader's fixed kernel, then blurs
// each axis at that low resolution. The composite upsamples bilinearly.
gs_texture_t *render_blur(Filter *f, gs_texture_t *input, uint32_t width, uint32_t height, float strength,
			  float max_face_px, bool adaptive_floor)
{
	float sigma = adaptive_blur_sigma_pixels(width, strength, max_face_px, adaptive_floor);
	gs_texture_t *current = input;
	uint32_t w = width;
	uint32_t h = height;

	for (int level = 0; level < kMaxBlurLevels && sigma > kMaxBlurSigmaTexels; level++) {
		const uint32_t next_w = std::max(w / 2, 1u);
		const uint32_t next_h = std::max(h / 2, 1u);
		gs_texture_t *source = current;
		const float texel_x = 0.5f / w;
		const float texel_y = 0.5f / h;
		current = render_to(f->blur_levels[level], next_w, next_h, [&] {
			gs_effect_set_texture(f->param_image, source);
			set_float2(f->param_texel, texel_x, texel_y);
			draw_technique(f->effect, "Downsample", source, next_w, next_h);
		});
		if (!current)
			return nullptr;
		w = next_w;
		h = next_h;
		sigma *= 0.5f;
	}

	sigma = std::max(sigma, 0.5f);

	gs_texture_t *blurred_x = render_to(f->blur_horizontal, w, h, [&] {
		gs_effect_set_texture(f->param_image, current);
		set_float2(f->param_texel, 1.0f / w, 0.0f);
		gs_effect_set_float(f->param_sigma, sigma);
		draw_technique(f->effect, "Gaussian", current, w, h);
	});
	if (!blurred_x)
		return nullptr;

	return render_to(f->privacy_render, w, h, [&] {
		gs_effect_set_texture(f->param_image, blurred_x);
		set_float2(f->param_texel, 0.0f, 1.0f / h);
		gs_effect_set_float(f->param_sigma, sigma);
		draw_technique(f->effect, "Gaussian", blurred_x, w, h);
	});
}

gs_texture_t *render_pixelate(Filter *f, gs_texture_t *input, uint32_t width, uint32_t height, float max_face_px)
{
	return render_to(f->privacy_render, width, height, [&] {
		gs_effect_set_texture(f->param_image, input);
		set_float2(f->param_image_size, static_cast<float>(width), static_cast<float>(height));
		gs_effect_set_float(f->param_block_size,
				    pixellate_block_pixels(width, height, f->active_settings.strength));
		if (f->active_settings.adaptive_floor && f->param_max_face_px && f->param_min_block_face_ratio) {
			gs_effect_set_float(f->param_max_face_px, max_face_px);
			gs_effect_set_float(f->param_min_block_face_ratio, kMinMosaicBlockFaceRatio);
			draw_technique(f->effect, "PixellateAdaptive", input, width, height);
		} else {
			draw_technique(f->effect, "Pixellate", input, width, height);
		}
	});
}

gs_texture_t *render_solid_to(gs_texrender_t *&target, uint32_t rgba_color)
{
	return render_to(target, 1, 1, [&] {
		vec4 color;
		vec4_from_rgba(&color, rgba_color | 0xFF000000u);
		gs_clear(GS_CLEAR_COLOR, &color, 0.0f, 0);
	});
}

// Scaled to fill, as in Moblin's background image mode.
gs_texture_t *render_background_to(gs_texrender_t *&target, const gs_image_file_t &bg, uint32_t width, uint32_t height)
{
	if (!bg.texture || bg.cx == 0 || bg.cy == 0)
		return nullptr;
	gs_texture_t *image = bg.texture;
	const float image_w = static_cast<float>(bg.cx);
	const float image_h = static_cast<float>(bg.cy);
	const float scale = std::max(width / image_w, height / image_h);
	const float draw_w = image_w * scale;
	const float draw_h = image_h * scale;
	gs_effect_t *base = obs_get_base_effect(OBS_EFFECT_DEFAULT);

	return render_to(target, width, height, [&] {
		gs_blend_state_push();
		gs_enable_blending(true);
		gs_blend_function_separate(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA, GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
		vec4 black;
		vec4_set(&black, 0.0f, 0.0f, 0.0f, 1.0f);
		gs_clear(GS_CLEAR_COLOR, &black, 0.0f, 0);
		gs_matrix_translate3f((width - draw_w) * 0.5f, (height - draw_h) * 0.5f, 0.0f);
		gs_effect_set_texture(gs_effect_get_param_by_name(base, "image"), image);
		draw_technique(base, "Draw", image, static_cast<uint32_t>(draw_w), static_cast<uint32_t>(draw_h));
		gs_blend_state_pop();
	});
}

gs_texture_t *render_privacy(Filter *f, gs_texture_t *input, uint32_t width, uint32_t height, float max_face_px)
{
	switch (f->active_settings.mask_type) {
	case MaskType::Pixelate:
		return render_pixelate(f, input, width, height, max_face_px);
	case MaskType::Solid:
	case MaskType::SolidCore:
		return render_solid_to(f->privacy_render, f->active_settings.solid_color);
	case MaskType::Silhouette:
		return render_solid_to(f->privacy_render, f->active_settings.silhouette_color);
	case MaskType::Background:
		if (f->background.texture && f->background.cx > 0 && f->background.cy > 0)
			return render_background_to(f->privacy_render, f->background, width, height);
		return render_blur(f, input, width, height, kFallbackBlurStrength, max_face_px, true);
	case MaskType::CleanPlate:
	case MaskType::Icon:
	case MaskType::Source:
		// Fallback protective blur (CleanPlate enters here only if no clean plate is captured).
		return render_blur(f, input, width, height, kFallbackBlurStrength, max_face_px, true);
	case MaskType::Blur:
		break;
	}
	return render_blur(f, input, width, height, f->active_settings.strength, max_face_px,
			   f->active_settings.adaptive_floor);
}

float mask_feather(MaskType type)
{
	return type == MaskType::Background || is_sticker(type) ? kFeatherTight : kFeatherSoft;
}

gs_texture_t *upload_raster_mask(Filter *f, const FrameRasterMask &rm)
{
	if (!rm.valid())
		return nullptr;
	if (f->raster_mask_tex && (f->raster_mask_tex_w != rm.width || f->raster_mask_tex_h != rm.height)) {
		gs_texture_destroy(f->raster_mask_tex);
		f->raster_mask_tex = nullptr;
		f->raster_mask_tex_w = 0;
		f->raster_mask_tex_h = 0;
		f->uploaded_raster_mask_seq = 0;
	}
	if (!f->raster_mask_tex) {
		f->raster_mask_tex = gs_texture_create(rm.width, rm.height, GS_R8, 1, nullptr, GS_DYNAMIC);
		if (!f->raster_mask_tex)
			return nullptr;
		f->raster_mask_tex_w = rm.width;
		f->raster_mask_tex_h = rm.height;
		f->uploaded_raster_mask_seq = 0;
	}
	if (f->uploaded_raster_mask_seq != rm.seq) {
		gs_texture_set_image(f->raster_mask_tex, rm.data.data(), rm.width, false);
		f->uploaded_raster_mask_seq = rm.seq;
	}
	return f->raster_mask_tex;
}

gs_texture_t *upload_text_mask(Filter *f, const TextMaskBuffer &tm)
{
	if (!tm.valid())
		return nullptr;
	const uint32_t w = static_cast<uint32_t>(tm.width);
	const uint32_t h = static_cast<uint32_t>(tm.height);
	if (f->text_mask_tex && (f->text_mask_tex_w != w || f->text_mask_tex_h != h)) {
		gs_texture_destroy(f->text_mask_tex);
		f->text_mask_tex = nullptr;
		f->text_mask_tex_w = 0;
		f->text_mask_tex_h = 0;
	}
	if (!f->text_mask_tex) {
		f->text_mask_tex = gs_texture_create(w, h, GS_R8, 1, nullptr, GS_DYNAMIC);
		if (!f->text_mask_tex)
			return nullptr;
		f->text_mask_tex_w = w;
		f->text_mask_tex_h = h;
	}
	gs_texture_set_image(f->text_mask_tex, tm.data.data(), w, false);
	return f->text_mask_tex;
}

gs_texture_t *render_mask(Filter *f, const std::vector<TrackedFace> &faces, const FrameRasterMask *raster_mask,
			  const TextMaskBuffer *text_mask, bool cover_all, bool invert_dynamic, bool has_static_zones,
			  bool has_static_tex, uint32_t width, uint32_t height, bool &out_invert_applied)
{
	out_invert_applied = false;
	const bool high_res_mask = (f->active_settings.mask_type == MaskType::Silhouette);
	const uint32_t mask_w = high_res_mask ? width : std::max(width / kMaskDivisor, 1u);
	const uint32_t mask_h = high_res_mask ? height : std::max(height / kMaskDivisor, 1u);
	const float mask_scale_x = static_cast<float>(mask_w) / static_cast<float>(width);
	const float mask_scale_y = static_cast<float>(mask_h) / static_cast<float>(height);
	const float feather = mask_feather(f->active_settings.mask_type);

	gs_texture_t *dynamic_mask = nullptr;
	if (!cover_all && raster_mask && raster_mask->valid() && f->param_raster_mask_tex) {
		gs_texture_t *r8_tex = upload_raster_mask(f, *raster_mask);
		if (!r8_tex)
			return nullptr;
		const bool is_keep_mask = (raster_mask->kind == RasterMaskKind::KeepMask);
		const float dilate = is_keep_mask
					     ? 1.25f
					     : std::clamp((f->active_settings.mask_scale - 0.5f) * 3.0f, 0.0f, 4.0f);
		dynamic_mask = render_to(f->mask_render, mask_w, mask_h, [&] {
			gs_effect_set_texture(f->param_raster_mask_tex, r8_tex);
			set_float2(f->param_raster_mask_texel, 1.0f / static_cast<float>(raster_mask->width),
				   1.0f / static_cast<float>(raster_mask->height));
			gs_effect_set_float(f->param_raster_mask_invert_src, is_keep_mask ? 1.0f : 0.0f);
			gs_effect_set_float(f->param_raster_mask_dilate, dilate);
			draw_technique(f->effect, "RasterMaskPrepare", r8_tex, mask_w, mask_h);
		});
	} else {
		dynamic_mask = render_to(f->mask_render, mask_w, mask_h, [&] {
			vec4 clear;
			vec4_set(&clear, cover_all ? 1.0f : 0.0f, 0.0f, 0.0f, 1.0f);
			gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
			if (cover_all || faces.empty())
				return;

			gs_blend_state_push();
			gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
			gs_enable_blending(true);
			gs_effect_set_float(f->param_inner_ratio, 1.0f / feather);
			for (const TrackedFace &face : faces) {
				const FaceCircle circle =
					face_circle(face, width, height, feather, f->active_settings.mask_scale);
				const float rx = circle.outer_radius * mask_scale_x;
				const float ry = circle.outer_radius * mask_scale_y;
				const uint32_t side_w = static_cast<uint32_t>(std::ceil(rx * 2.0f));
				const uint32_t side_h = static_cast<uint32_t>(std::ceil(ry * 2.0f));
				if (side_w == 0 || side_h == 0)
					continue;
				gs_matrix_push();
				gs_matrix_translate3f(circle.cx * mask_scale_x - side_w * 0.5f,
						      circle.cy * mask_scale_y - side_h * 0.5f, 0.0f);
				draw_technique(f->effect, "FaceMask", nullptr, side_w, side_h);
				gs_matrix_pop();
			}
			gs_blend_state_pop();
		});
	}

	gs_texture_t *uploaded_text_tex = nullptr;
	if (!cover_all && text_mask && text_mask->valid() && f->param_text_mask_tex && f->param_has_text_mask_tex)
		uploaded_text_tex = upload_text_mask(f, *text_mask);
	const bool has_text_mask = (uploaded_text_tex != nullptr);

	if (!dynamic_mask || cover_all || (!has_static_zones && !has_text_mask))
		return dynamic_mask;

	out_invert_applied = true;
	const PackedStaticZoneUniforms u = f->active_settings.static_zones.pack_uniforms();
	const StaticMaskImageConfig &img_cfg = f->active_settings.static_zones.mask_image();
	return render_to(f->mask_union_render, width, height, [&] {
		gs_effect_set_texture(f->param_mask, dynamic_mask);
		if (f->param_invert_dynamic)
			gs_effect_set_float(f->param_invert_dynamic, invert_dynamic ? 1.0f : 0.0f);
		for (size_t i = 0; i < kMaxStaticZones; ++i) {
			vec4 rect;
			vec4_set(&rect, u.rects[i][0], u.rects[i][1], u.rects[i][2], u.rects[i][3]);
			gs_effect_set_vec4(f->param_zone_rects[i], &rect);
		}
		gs_effect_set_texture(f->param_static_mask_tex,
				      has_static_tex ? f->static_mask_image.texture : dynamic_mask);
		gs_effect_set_float(f->param_has_static_mask_tex, has_static_tex ? 1.0f : 0.0f);
		gs_effect_set_float(f->param_static_mask_use_alpha, img_cfg.use_alpha_channel ? 1.0f : 0.0f);
		gs_effect_set_float(f->param_static_mask_threshold, img_cfg.alpha_threshold);
		gs_effect_set_float(f->param_static_mask_invert, img_cfg.invert ? 1.0f : 0.0f);
		if (f->param_text_mask_tex)
			gs_effect_set_texture(f->param_text_mask_tex, has_text_mask ? uploaded_text_tex : dynamic_mask);
		if (f->param_has_text_mask_tex)
			gs_effect_set_float(f->param_has_text_mask_tex, has_text_mask ? 1.0f : 0.0f);
		draw_technique(f->effect, "StaticZonesUnion", dynamic_mask, width, height);
	});
}

// Draws to the active render target with sRGB handling like obs_source_process_filter_end.
void draw_output(Filter *f, gs_texture_t *input, gs_texture_t *privacy, gs_texture_t *clean_plate, gs_texture_t *mask,
		 bool use_solid_core, bool use_clean_plate, bool use_silhouette, bool invert, uint32_t width,
		 uint32_t height)
{
	const bool previous_srgb = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(true);

	gs_effect_set_texture_srgb(f->param_image, input);
	gs_effect_set_texture(f->param_mask, mask);
	gs_effect_set_float(f->param_invert, invert ? 1.0f : 0.0f);

	if (use_solid_core) {
		vec4 core_color;
		vec4_from_rgba_srgb(&core_color, f->active_settings.solid_color | 0xFF000000u);
		gs_effect_set_vec4(f->param_solid_core_color, &core_color);
		gs_effect_set_float(f->param_core_threshold, f->active_settings.core_threshold);
		draw_technique(f->effect, "SolidCoreFeathered", input, width, height);
	} else if (use_silhouette) {
		vec4 sil_color;
		vec4 rim_col;
		vec4_from_rgba_srgb(&sil_color, f->active_settings.silhouette_color | 0xFF000000u);
		vec4_from_rgba_srgb(&rim_col, f->active_settings.rim_color | 0xFF000000u);
		gs_effect_set_vec4(f->param_silhouette_color, &sil_color);
		gs_effect_set_vec4(f->param_rim_color, &rim_col);
		set_float2(f->param_image_size, static_cast<float>(width), static_cast<float>(height));
		gs_effect_set_float(f->param_core_threshold, f->active_settings.core_threshold);
		gs_effect_set_float(f->param_rim_width, f->active_settings.rim_width);
		gs_effect_set_float(f->param_rim_intensity, f->active_settings.rim_intensity);
		draw_technique(f->effect, "SilhouetteComposite", input, width, height);
	} else if (use_clean_plate && clean_plate) {
		gs_effect_set_texture_srgb(f->param_clean_plate, clean_plate);
		gs_effect_set_float(f->param_core_threshold, f->active_settings.core_threshold);
		gs_effect_set_float(f->param_clean_plate_opacity, 1.0f);
		draw_technique(f->effect, "CleanPlateComposite", input, width, height);
	} else {
		gs_effect_set_texture_srgb(f->param_privacy, privacy);
		draw_technique(f->effect, "Composite", input, width, height);
	}

	gs_enable_framebuffer_srgb(previous_srgb);
}

void draw_texture_srgb(gs_texture_t *texture, uint32_t width, uint32_t height)
{
	const bool previous_srgb = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(true);
	gs_effect_t *base = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	gs_effect_set_texture_srgb(gs_effect_get_param_by_name(base, "image"), texture);
	draw_technique(base, "Draw", texture, width, height);
	gs_enable_framebuffer_srgb(previous_srgb);
}

// Last-resort fail-closed cover when texrender allocation itself fails.
void draw_solid_fallback(uint32_t width, uint32_t height, uint32_t rgba_color)
{
	gs_effect_t *solid = obs_get_base_effect(OBS_EFFECT_SOLID);
	if (solid) {
		const bool previous_srgb = gs_framebuffer_srgb_enabled();
		gs_enable_framebuffer_srgb(true);
		vec4 color;
		vec4_from_rgba_srgb(&color, rgba_color | 0xFF000000u);
		gs_effect_set_vec4(gs_effect_get_param_by_name(solid, "color"), &color);
		while (gs_effect_loop(solid, "Solid"))
			gs_draw_sprite(nullptr, 0, width, height);
		gs_enable_framebuffer_srgb(previous_srgb);
		return;
	}
	vec4 black;
	vec4_from_rgba(&black, rgba_color | 0xFF000000u);
	gs_clear(GS_CLEAR_COLOR, &black, 0.0f, 0);
}

void draw_blackout_cached(Filter *f, uint32_t width, uint32_t height, uint32_t rgba_color)
{
	gs_texture_t *tex = render_solid_to(f->output_render, rgba_color);
	if (tex) {
		f->output_width = width;
		f->output_height = height;
		f->processed_frame = true;
		draw_texture_srgb(tex, width, height);
	} else {
		draw_solid_fallback(width, height, rgba_color);
	}
}

void draw_panic_cached(Filter *f, uint32_t width, uint32_t height)
{
	gs_texture_t *tex = nullptr;
	if (f->active_settings.mask_type == MaskType::Background && f->background.texture && f->background.cx > 0 &&
	    f->background.cy > 0) {
		tex = render_background_to(f->output_render, f->background, width, height);
	}
	if (tex) {
		f->output_width = width;
		f->output_height = height;
		f->processed_frame = true;
		draw_texture_srgb(tex, width, height);
		return;
	}
	draw_blackout_cached(f, width, height, f->active_settings.solid_color);
}

struct Sticker {
	gs_texture_t *texture = nullptr;
	uint32_t width = 0;
	uint32_t height = 0;
	// Rendered sources come out premultiplied; gs_image_file_init keeps straight alpha.
	bool premultiplied = false;
};

void draw_stickers(Filter *f, const Sticker &sticker, const std::vector<TrackedFace> &faces, uint32_t width,
		   uint32_t height)
{
	if (!sticker.texture || sticker.width == 0 || sticker.height == 0 || faces.empty())
		return;

	const bool previous_srgb = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(true);
	gs_blend_state_push();
	gs_enable_blending(true);
	gs_blend_function_separate(sticker.premultiplied ? GS_BLEND_ONE : GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA,
				   GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);

	gs_effect_t *base = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	gs_effect_set_texture_srgb(gs_effect_get_param_by_name(base, "image"), sticker.texture);

	const float aspect = static_cast<float>(sticker.width) / static_cast<float>(sticker.height);
	for (const TrackedFace &face : faces) {
		const IconPlacement placement = icon_placement(face, width, height, f->active_settings.mask_scale);
		const float draw_h = placement.height;
		const float draw_w = draw_h * aspect;
		gs_matrix_push();
		gs_matrix_translate3f(placement.cx, placement.cy, 0.0f);
		if (f->active_settings.sticker_rotate)
			gs_matrix_rotaa4f(0.0f, 0.0f, 1.0f, placement.angle);
		// Offsets are fractions of the drawn height, along the sticker's own axes.
		gs_matrix_translate3f(-draw_w * 0.5f + f->active_settings.sticker_offset_x * draw_h,
				      -draw_h * 0.5f + f->active_settings.sticker_offset_y * draw_h, 0.0f);
		draw_technique(base, "Draw", sticker.texture, static_cast<uint32_t>(draw_w),
			       static_cast<uint32_t>(draw_h));
		gs_matrix_pop();
	}

	gs_blend_state_pop();
	gs_enable_framebuffer_srgb(previous_srgb);
}

void release_sticker_source(Filter *f)
{
	if (!f->sticker_source)
		return;
	if (f->sticker_showing) {
		if (obs_source_t *source = obs_weak_source_get_source(f->sticker_source)) {
			obs_source_dec_showing(source);
			obs_source_release(source);
		}
		f->sticker_showing = false;
	}
	obs_weak_source_release(f->sticker_source);
	f->sticker_source = nullptr;
}

// Resolves the chosen source on the video/graphics thread. The source may not exist
// yet while a scene collection loads, or may be deleted later, so a missing
// source is looked up again periodically.
void tick_sticker_source(Filter *f)
{
	const std::string &wanted = f->active_settings.sticker_wanted_uuid;

	if (wanted != f->sticker_uuid) {
		release_sticker_source(f);
		f->sticker_uuid = wanted;
		f->sticker_lookup_ns = 0;
	}

	if (f->sticker_source) {
		// A removed source can outlive its removal while something still holds it.
		obs_source_t *source = obs_weak_source_get_source(f->sticker_source);
		const bool gone = !source || obs_source_removed(source);
		obs_source_release(source);
		if (gone)
			release_sticker_source(f);
	}

	if (f->sticker_source || f->sticker_uuid.empty())
		return;

	const uint64_t now_ns = os_gettime_ns();
	if (f->sticker_lookup_ns != 0 && now_ns - f->sticker_lookup_ns < kSourceLookupIntervalNs)
		return;
	f->sticker_lookup_ns = now_ns;

	obs_source_t *source = obs_get_source_by_uuid(f->sticker_uuid.c_str());
	if (!source)
		return;
	if (source != obs_filter_get_parent(f->source)) {
		f->sticker_source = obs_source_get_weak_source(source);
		// Some sources, such as browser and game capture, only update while shown.
		obs_source_inc_showing(source);
		f->sticker_showing = true;
	}
	obs_source_release(source);
}

// The guard stops recursion when the chosen source shows this filter's parent.
Sticker render_source_sticker(Filter *f)
{
	Sticker sticker;
	if (!f->sticker_source || f->sticker_rendering)
		return sticker;
	obs_source_t *source = obs_weak_source_get_source(f->sticker_source);
	if (!source)
		return sticker;

	const uint32_t width = obs_source_get_width(source);
	const uint32_t height = obs_source_get_height(source);
	if (width > 0 && height > 0) {
		f->sticker_rendering = true;
		gs_blend_state_push();
		gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
		sticker.texture = render_to(f->sticker_render, width, height, [&] {
			vec4 clear;
			vec4_zero(&clear);
			gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
			obs_source_video_render(source);
		});
		gs_blend_state_pop();
		f->sticker_rendering = false;
		sticker.width = width;
		sticker.height = height;
		sticker.premultiplied = true;
	}
	obs_source_release(source);
	return sticker;
}

void release_stages(Filter *f)
{
	for (StageSlot &slot : f->stages) {
		if (slot.surface)
			gs_stagesurface_destroy(slot.surface);
		slot = StageSlot();
	}
	f->stage_write = 0;
}

void invalidate_clean_plate(Filter *f)
{
	f->clean_plate_valid = false;
	f->clean_plate_width = 0;
	f->clean_plate_height = 0;
	f->clean_plate_info_valid.store(false, std::memory_order_release);
	f->clean_plate_info_width.store(0, std::memory_order_relaxed);
	f->clean_plate_info_height.store(0, std::memory_order_relaxed);
}

// Immediately flushes staging buffers, lookahead ring, tracker & worker epoch,
// and latches fail-closed cover_all until K fresh post-transition detections arrive.
void reset_detection_pipeline(Filter *f)
{
	release_stages(f);
	f->stage_width = 0;
	f->stage_height = 0;
	f->last_stage_ns = 0;
	f->tracker.reset();
	f->release_tracker.reset();
	f->latest_raster_mask = {};
	f->last_released_raster_mask = {};
	f->union_raster_mask.frame_id = 0;
	f->union_raster_mask.kind = RasterMaskKind::None;
	f->union_raster_mask.width = 0;
	f->union_raster_mask.height = 0;
	f->union_raster_mask.data.clear();
	f->union_raster_mask.seq = 0;
	f->union_input_count = 0;
	f->lookahead_raster_masks.clear();
	f->uploaded_raster_mask_seq = 0;
	f->text_hold.reset();
	f->last_batch_model_ready = true;
	f->pose_fallback_active = false;
	f->last_logged_provider.clear();
	f->intrusion_clean_frames = 0;
	if (f->lookahead_pool)
		f->lookahead_pool->ring().clear();
	f->last_release_dec = {};
	f->last_ring_frame = 0;
	f->expected_generation = f->worker->invalidate();
	f->fresh_detections = 0;
	f->transition_latched = true;
	f->transition_reset_pending.store(false, std::memory_order_release);
}

void submit_ready_stages(Filter *f, uint64_t readback_delay)
{
	// Iterate oldest-to-newest so frame_id submission remains strictly monotonic
	// even if readback_delay shortens from 2 -> 1 between ticks.
	for (size_t i = 0; i < f->stages.size(); ++i) {
		StageSlot &slot = f->stages[(f->stage_write + i) % f->stages.size()];
		if (!slot.pending || f->frame < slot.frame + readback_delay)
			continue;
		if (slot.generation == f->expected_generation && slot.surface) {
			uint8_t *data = nullptr;
			uint32_t stride = 0;
			if (gs_stagesurface_map(slot.surface, &data, &stride)) {
				// Evaluate motion-spike tripwire directly on the staged frame (<0.01 ms).
				const MotionTripwireResult tw = f->tripwire.update(data, static_cast<int>(f->stage_width),
										   static_cast<int>(f->stage_height), stride, 4);
				// Global camera-pan velocity brake: if the whole frame shifts sharply (whip-pan
				// or scene cut), brake unmatched coasting vectors immediately instead of letting
				// old masks glide backward across the scene.
				constexpr float kCameraPanBrakeDiffThreshold = 0.14f;
				constexpr float kCameraPanVelocityBrakeFactor = 0.25f;
				if (tw.tripped_this_frame || tw.diff >= kCameraPanBrakeDiffThreshold) {
					f->tracker.dampen_unmatched_velocities(kCameraPanVelocityBrakeFactor);
					f->release_tracker.dampen_unmatched_velocities(kCameraPanVelocityBrakeFactor);
				}
				f->worker->submit(data, static_cast<int>(f->stage_width),
						  static_cast<int>(f->stage_height), stride, slot.capture_ns,
						  slot.generation, slot.frame_id);
				gs_stagesurface_unmap(slot.surface);
			}
		}
		slot.pending = false;
	}
}

// Copies a small version of the input toward the CPU. The result is picked up by
// submit_ready_stages on a later frame, so no call here waits on the GPU.
void stage_detection_frame(Filter *f, gs_texture_t *input, uint32_t width, uint32_t height, uint64_t now_ns,
			   uint64_t frame_id, bool bypass_interval)
{
	// Bypass interval throttling during post-transition latch, motion-trip recovery,
	// or active lookahead buffering (every ring frame requires an exact detection).
	if (!bypass_interval && !f->transition_latched && f->last_stage_ns != 0 &&
	    now_ns - f->last_stage_ns < f->active_settings.interval_ns)
		return;

	uint32_t target_long_side = kDetectLongSide;
	if (f->active_settings.scenario_mode == ScenarioMode::HeadSegmentation)
		target_long_side = kHeadSegLongSide;
	else if (f->active_settings.scenario_mode == ScenarioMode::OutdoorIrl)
		target_long_side = static_cast<uint32_t>(std::clamp(f->active_settings.irl_detect_res, 640, 1280));
	const float scale = std::min(1.0f, static_cast<float>(target_long_side) / std::max(width, height));
	const uint32_t detect_w = std::max(static_cast<uint32_t>(width * scale), 1u);
	const uint32_t detect_h = std::max(static_cast<uint32_t>(height * scale), 1u);

	if (detect_w != f->stage_width || detect_h != f->stage_height) {
		release_stages(f);
		f->stage_width = detect_w;
		f->stage_height = detect_h;
	}

	StageSlot &slot = f->stages[f->stage_write];
	if (slot.pending)
		return;
	if (!slot.surface)
		slot.surface = gs_stagesurface_create(detect_w, detect_h, GS_RGBA);

	gs_texture_t *scaled = downscale(f->detect_render, input, detect_w, detect_h);
	if (!scaled || !slot.surface)
		return;

	gs_stage_texture(slot.surface, scaled);
	slot.frame = f->frame;
	slot.capture_ns = now_ns;
	slot.generation = f->expected_generation;
	slot.frame_id = frame_id;
	slot.pending = true;
	f->stage_write = (f->stage_write + 1) % f->stages.size();
	f->last_stage_ns = now_ns;
}

gs_texture_t *capture_input(Filter *f, uint32_t width, uint32_t height)
{
	if (!obs_source_process_filter_begin(f->source, GS_RGBA, OBS_NO_DIRECT_RENDERING))
		return nullptr;

	ensure_texrender(f->input_render);
	gs_texture_t *result = nullptr;
	if (gs_texrender_begin(f->input_render, width, height)) {
		gs_ortho(0.0f, static_cast<float>(width), 0.0f, static_cast<float>(height), -100.0f, 100.0f);
		obs_source_process_filter_end(f->source, obs_get_base_effect(OBS_EFFECT_DEFAULT), width, height);
		gs_texrender_end(f->input_render);
		result = gs_texrender_get_texture(f->input_render);
	}
	return result;
}

void load_image(gs_image_file_t &image, std::string &loaded_path, const std::string &path, bool in_graphics)
{
	if (path == loaded_path)
		return;
	loaded_path = path;

	if (!in_graphics)
		obs_enter_graphics();
	gs_image_file_free(&image);
	if (!in_graphics)
		obs_leave_graphics();
	image = {};

	if (path.empty())
		return;

	gs_image_file_init(&image, path.c_str());
	if (!in_graphics)
		obs_enter_graphics();
	gs_image_file_init_texture(&image);
	if (!in_graphics)
		obs_leave_graphics();
	if (!image.texture)
		blog(LOG_WARNING, LOG_PREFIX "cannot load image %s", path.c_str());
}

void apply_motion_tripwire_settings(Filter *f)
{
	MotionTripwireConfig tw_cfg;
	tw_cfg.enabled = f->active_settings.motion_tripwire;
	tw_cfg.threshold = MotionTripwireConfig::threshold_from_sensitivity(
		static_cast<float>(f->active_settings.motion_sensitivity) / 100.0f);
	tw_cfg.stable_frames_required = f->active_settings.motion_recovery_frames;
	f->tripwire.configure(tw_cfg);
}

bool sync_settings(Filter *f)
{
	{
		std::lock_guard<std::mutex> lock(f->settings_mutex);
		if (f->pending_settings.revision == f->active_settings.revision)
			return false;
		f->active_settings = f->pending_settings;
	}
	apply_motion_tripwire_settings(f);
	return true;
}

void ensure_images_loaded(Filter *f, bool in_graphics)
{
	load_image(f->icon, f->icon_path, f->active_settings.icon_wanted_path, in_graphics);
	load_image(f->background, f->background_path, f->active_settings.background_wanted_path, in_graphics);
	load_image(f->static_mask_image, f->static_mask_path, f->active_settings.static_mask_wanted_path, in_graphics);
}

void tick_animated_image(gs_image_file_t &image, uint64_t elapsed_ns)
{
	if (elapsed_ns == 0 || !image.loaded || !image.is_animated_gif)
		return;
	if (gs_image_file_tick(&image, elapsed_ns)) {
		obs_enter_graphics();
		gs_image_file_update_texture(&image);
		obs_leave_graphics();
	}
}

void publish_safety_snapshot(Filter *f, uint32_t width, uint32_t height, uint64_t now_ns, bool panic_active,
			     bool intrusion_active, bool model_missing, bool pose_fallback_used, bool cover_all,
			     bool detection_stale, bool ring_fail_closed, bool has_static_zones, bool mask_active,
			     const std::vector<TrackedFace> &faces)
{
	obs_source_t *parent = obs_filter_get_parent(f->source);
	const char *raw_name = parent ? obs_source_get_name(parent) : obs_source_get_name(f->source);
	std::string name = (raw_name && *raw_name) ? raw_name : "Face Deface";
	if (!f->last_published_name.empty() && f->last_published_name != name)
		SafetyMonitorHub::instance().remove(f->last_published_name);
	f->last_published_name = name;

	bool edge_warning = false;
	for (const TrackedFace &face : faces) {
		const float half_w = face.width * 0.5f;
		const float half_h = face.height * 0.5f;
		if (face.profile_risk >= 0.65f || face.cx - half_w < 0.04f || face.cx + half_w > 0.96f ||
		    face.cy - half_h < 0.04f || face.cy + half_h > 0.96f) {
			edge_warning = true;
			break;
		}
	}
	const bool low_conf = !faces.empty() && (f->last_min_face_score < f->active_settings.min_confidence + 0.12f);

	uint32_t flags = kSafetyFlagNone;
	if (!panic_active && !intrusion_active && !model_missing && !cover_all && !detection_stale && !ring_fail_closed)
		flags |= kSafetyFlagLocked;
	if (panic_active)
		flags |= kSafetyFlagPanic;
	if (intrusion_active)
		flags |= kSafetyFlagIntrusionLatched;
	if (model_missing)
		flags |= kSafetyFlagModelMissing | kSafetyFlagFailClosed;
	if (f->tripwire.is_latched())
		flags |= kSafetyFlagMotionTrip;
	if (ring_fail_closed || (f->active_settings.fail_closed && (detection_stale || f->transition_latched)))
		flags |= kSafetyFlagFailClosed;
	if (!panic_active && !intrusion_active && !model_missing && !f->active_settings.fail_closed && detection_stale)
		flags |= kSafetyFlagUnmasked;
	if (!panic_active && !intrusion_active && !cover_all && pose_fallback_used)
		flags |= kSafetyFlagPoseFallback;
	if (!panic_active && !intrusion_active && !cover_all && low_conf)
		flags |= kSafetyFlagLowConfidence;
	if (!panic_active && !intrusion_active && !cover_all && edge_warning)
		flags |= kSafetyFlagEdgeWarning;
	if (f->lookahead_pool && f->lookahead_pool->ring().vram_clamped())
		flags |= kSafetyFlagVramClamped;
	if (has_static_zones)
		flags |= kSafetyFlagStaticZones;

	FilterSafetySnapshot snap;
	snap.instance_name = std::move(name);
	snap.scenario_label = scenario_monitor_label(f->active_settings.scenario_mode);
	snap.flags = flags;
	snap.state = compute_safety_state(flags);
	snap.face_count = static_cast<uint32_t>(faces.size());
	snap.effective_delay_ms = f->lookahead_pool ? f->lookahead_pool->ring().effective_delay_ms() : 0.0f;
	snap.ring_fill_ratio = f->lookahead_pool ? f->lookahead_pool->ring().fill_ratio() : 0.0f;
	snap.inference_ms = f->last_inference_ms;
	snap.min_confidence = f->last_min_face_score;
	snap.motion_diff = f->tripwire.last_diff();
	snap.frame_width = width;
	snap.frame_height = height;
	snap.mask_active = mask_active;
	snap.updated_ns = now_ns;

	SafetyMonitorHub::instance().publish(snap);
}

std::string module_file(const char *name)
{
	char *path = obs_module_file(name);
	std::string result = path ? path : "";
	bfree(path);
	return result;
}

bool toggle_panic_latch(Filter *f)
{
	bool expected = f->panic_latched.load(std::memory_order_relaxed);
	while (!f->panic_latched.compare_exchange_weak(expected, !expected, std::memory_order_acq_rel,
						       std::memory_order_relaxed)) {
	}
	const bool now_latched = !expected;
	f->panic_dirty.store(true, std::memory_order_release);
	blog(LOG_INFO, LOG_PREFIX "panic blackout %s", now_latched ? "ENABLED" : "DISABLED");
	return now_latched;
}

void request_intrusion_unlock(Filter *f)
{
	f->intrusion_unlock_requested.store(true, std::memory_order_release);
	f->intrusion_dirty.store(true, std::memory_order_release);
	blog(LOG_INFO, LOG_PREFIX "intrusion latch unlock requested");
}

void panic_hotkey_callback(void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed)
{
	if (!pressed)
		return;
	Filter *f = static_cast<Filter *>(data);
	const bool now_latched = toggle_panic_latch(f);
	if (!now_latched && f->intrusion_latched.load(std::memory_order_acquire))
		request_intrusion_unlock(f);
}

void unlock_intrusion_hotkey_callback(void *data, obs_hotkey_id, obs_hotkey_t *, bool pressed)
{
	if (!pressed)
		return;
	Filter *f = static_cast<Filter *>(data);
	if (f->intrusion_latched.load(std::memory_order_acquire))
		request_intrusion_unlock(f);
}

void unregister_panic_hotkey(Filter *f)
{
	obs_hotkey_id panic_id = OBS_INVALID_HOTKEY_ID;
	obs_hotkey_id unlock_id = OBS_INVALID_HOTKEY_ID;
	{
		std::lock_guard<std::mutex> lock(f->hotkey_mutex);
		panic_id = f->panic_hotkey;
		f->panic_hotkey = OBS_INVALID_HOTKEY_ID;
		unlock_id = f->unlock_intrusion_hotkey;
		f->unlock_intrusion_hotkey = OBS_INVALID_HOTKEY_ID;
	}
	if (panic_id != OBS_INVALID_HOTKEY_ID)
		obs_hotkey_unregister(panic_id);
	if (unlock_id != OBS_INVALID_HOTKEY_ID)
		obs_hotkey_unregister(unlock_id);
}

std::string zone_prop_key(size_t index, const char *suffix)
{
	char buf[48];
	std::snprintf(buf, sizeof(buf), "static_zone_%zu_%s", index + 1, suffix);
	return buf;
}

// ---- obs_source_info callbacks ----

const char *filter_get_name(void *)
{
	return obs_module_text("FaceDeface");
}

void filter_add(void *data, obs_source_t *parent)
{
	Filter *f = static_cast<Filter *>(data);
	unregister_panic_hotkey(f);
	if (!parent)
		return;

	const obs_hotkey_id id = obs_hotkey_register_source(parent, "obs_face_deface.panic_blackout",
							    obs_module_text("PanicBlackout"), panic_hotkey_callback, f);
	if (id == OBS_INVALID_HOTKEY_ID)
		blog(LOG_WARNING, LOG_PREFIX "failed to register panic blackout hotkey on parent source");

	const obs_hotkey_id unlock_id = obs_hotkey_register_source(parent, "obs_face_deface.unlock_intrusion",
								   obs_module_text("IntrusionUnlockHotkey"),
								   unlock_intrusion_hotkey_callback, f);
	if (unlock_id == OBS_INVALID_HOTKEY_ID)
		blog(LOG_WARNING, LOG_PREFIX "failed to register intrusion unlock hotkey on parent source");

	std::lock_guard<std::mutex> lock(f->hotkey_mutex);
	f->panic_hotkey = id;
	f->unlock_intrusion_hotkey = unlock_id;
}

void filter_remove(void *data, obs_source_t *)
{
	Filter *f = static_cast<Filter *>(data);
	unregister_panic_hotkey(f);
}

void filter_show(void *data)
{
	Filter *f = static_cast<Filter *>(data);
	f->worker->invalidate();
	f->transition_reset_pending.store(true, std::memory_order_release);
}

void filter_update(void *data, obs_data_t *settings)
{
	Filter *f = static_cast<Filter *>(data);

	FilterSettings next;
	const long long raw_scenario = std::clamp<long long>(obs_data_get_int(settings, "scenario_mode"), 0,
							     static_cast<long long>(ScenarioMode::OutdoorIrl));
	next.scenario_mode = static_cast<ScenarioMode>(raw_scenario);
	next.pose_fallback = obs_data_get_bool(settings, "pose_fallback");
	next.keep_hands_only = obs_data_get_bool(settings, "keep_hands_only");
	next.hand_dilation_ratio =
		std::clamp(static_cast<float>(obs_data_get_int(settings, "hand_dilation")) / 100.0f, 0.05f, 0.50f);
	next.workspace_roi_enabled = obs_data_get_bool(settings, "workspace_roi_enabled");
	next.workspace_roi.x =
		std::clamp(static_cast<float>(obs_data_get_int(settings, "workspace_roi_x")) / 100.0f, 0.0f, 1.0f);
	next.workspace_roi.y =
		std::clamp(static_cast<float>(obs_data_get_int(settings, "workspace_roi_y")) / 100.0f, 0.0f, 1.0f);
	next.workspace_roi.width =
		std::clamp(static_cast<float>(obs_data_get_int(settings, "workspace_roi_w")) / 100.0f, 0.01f, 1.0f);
	next.workspace_roi.height =
		std::clamp(static_cast<float>(obs_data_get_int(settings, "workspace_roi_h")) / 100.0f, 0.01f, 1.0f);
	next.intrusion_latch = obs_data_get_bool(settings, "intrusion_latch");
	next.overhead_180_detect = obs_data_get_bool(settings, "overhead_180_detect");
	next.intrusion_cooldown_ms = static_cast<uint32_t>(
		std::clamp<long long>(obs_data_get_int(settings, "intrusion_cooldown_ms"), 0, 60000));
	next.head_seg_coverage = static_cast<HeadSegCoverage>(
		std::clamp<long long>(obs_data_get_int(settings, "head_seg_coverage"), 0, 2));

	const long long raw_irl_res = obs_data_get_int(settings, "irl_detect_res");
	next.irl_detect_res = (raw_irl_res == 640 || raw_irl_res == 960 || raw_irl_res == 1280)
				      ? static_cast<int>(raw_irl_res)
				      : 960;
	next.scrfd_use_directml = obs_data_get_bool(settings, "scrfd_use_directml");
	next.crowd_tracker_mode = obs_data_get_bool(settings, "crowd_tracker_mode");

	next.blur_text = obs_data_get_bool(settings, "blur_text");
	next.text_threshold =
		std::clamp(static_cast<float>(obs_data_get_int(settings, "text_threshold")) / 100.0f, 0.05f, 0.95f);
	next.text_mask_padding =
		std::clamp(static_cast<float>(obs_data_get_int(settings, "text_mask_padding")) / 100.0f, 0.0f, 1.0f);
	next.text_stride = static_cast<int>(std::clamp<long long>(obs_data_get_int(settings, "text_stride"), 1, 8));
	next.text_use_directml = obs_data_get_bool(settings, "text_use_directml");

	next.mask_type = static_cast<MaskType>(obs_data_get_int(settings, "mask_type"));
	next.strength = static_cast<float>(obs_data_get_int(settings, "strength")) / 100.0f;
	next.adaptive_floor = obs_data_get_bool(settings, "adaptive_floor");
	next.solid_color = static_cast<uint32_t>(obs_data_get_int(settings, "solid_color"));
	next.silhouette_color = static_cast<uint32_t>(obs_data_get_int(settings, "silhouette_color"));
	next.rim_color = static_cast<uint32_t>(obs_data_get_int(settings, "rim_color"));
	next.rim_width = static_cast<float>(std::clamp<long long>(obs_data_get_int(settings, "rim_width"), 0, 20));
	next.rim_intensity =
		static_cast<float>(std::clamp<long long>(obs_data_get_int(settings, "rim_intensity"), 0, 200)) / 100.0f;
	next.core_threshold =
		std::clamp(static_cast<float>(obs_data_get_int(settings, "core_threshold")) / 100.0f, 0.05f, 0.95f);
	next.mask_scale = static_cast<float>(obs_data_get_int(settings, "mask_scale")) / 100.0f;
	next.invert = obs_data_get_bool(settings, "invert");
	next.fail_closed = obs_data_get_bool(settings, "fail_closed");
	next.cover_no_face = obs_data_get_bool(settings, "cover_no_face");
	next.backing_mask = obs_data_get_bool(settings, "backing_mask");
	next.min_confidence = static_cast<float>(obs_data_get_int(settings, "confidence")) / 100.0f;
	next.interval_ns = static_cast<uint64_t>(obs_data_get_int(settings, "detection_interval")) * 1000000ULL;
	next.hold_ms = static_cast<uint32_t>(std::clamp<long long>(obs_data_get_int(settings, "hold_ms"), 0, 5000));
	next.coast_ms = static_cast<uint32_t>(std::clamp<long long>(obs_data_get_int(settings, "coast_ms"), 0, 5000));
	next.coast_damping =
		std::clamp(static_cast<float>(obs_data_get_int(settings, "coast_damping")) / 100.0f, 0.0f, 1.0f);
	next.sticker_offset_x = static_cast<float>(obs_data_get_int(settings, "sticker_offset_x")) / 100.0f;
	next.sticker_offset_y = static_cast<float>(obs_data_get_int(settings, "sticker_offset_y")) / 100.0f;
	next.sticker_rotate = obs_data_get_bool(settings, "sticker_rotate");

	// P1: Lookahead ring buffer.
	next.lookahead_delay_ms = static_cast<uint32_t>(std::clamp<long long>(
		obs_data_get_int(settings, "lookahead_delay_ms"), 0, LookaheadConfig::kMaxDelayMs));
	next.lookahead_union = obs_data_get_bool(settings, "lookahead_union");

	// P1: Motion tripwire.
	next.motion_tripwire = obs_data_get_bool(settings, "motion_tripwire");
	next.motion_sensitivity = static_cast<int>(
		std::clamp<long long>(obs_data_get_int(settings, "motion_tripwire_sensitivity"), 0, 100));
	next.motion_recovery_frames = static_cast<uint32_t>(
		std::clamp<long long>(obs_data_get_int(settings, "motion_tripwire_recovery"), 1, 30));

	// P1: Static exclusion zones (4 rects + optional PNG mask).
	for (size_t i = 0; i < kMaxStaticZones; ++i) {
		StaticZone z;
		z.enabled = obs_data_get_bool(settings, zone_prop_key(i, "enabled").c_str());
		z.x = static_cast<float>(obs_data_get_int(settings, zone_prop_key(i, "x").c_str())) / 100.0f;
		z.y = static_cast<float>(obs_data_get_int(settings, zone_prop_key(i, "y").c_str())) / 100.0f;
		z.w = static_cast<float>(obs_data_get_int(settings, zone_prop_key(i, "w").c_str())) / 100.0f;
		z.h = static_cast<float>(obs_data_get_int(settings, zone_prop_key(i, "h").c_str())) / 100.0f;
		next.static_zones.set_zone(i, z);
	}
	const char *static_mask = obs_data_get_string(settings, "static_mask_path");
	next.static_mask_wanted_path = static_mask ? static_mask : "";
	StaticMaskImageConfig img_cfg;
	img_cfg.enabled = !next.static_mask_wanted_path.empty();
	img_cfg.file_path = next.static_mask_wanted_path;
	img_cfg.use_alpha_channel = obs_data_get_bool(settings, "static_mask_use_alpha");
	img_cfg.invert = obs_data_get_bool(settings, "static_mask_invert");
	next.static_zones.set_mask_image(img_cfg);

	if (next.mask_type == MaskType::Icon) {
		std::string icon_path = obs_data_get_string(settings, "icon_path");
		if (icon_path.empty())
			icon_path = module_file("icons/default.png");
		next.icon_wanted_path = std::move(icon_path);
	}
	if (next.mask_type == MaskType::Source)
		next.sticker_wanted_uuid = obs_data_get_string(settings, "sticker_source");
	if (next.mask_type == MaskType::Background)
		next.background_wanted_path = obs_data_get_string(settings, "background_path");

	f->tracker.set_hold_ms(next.hold_ms);
	f->release_tracker.set_hold_ms(next.hold_ms);
	f->tracker.set_coast_ms(next.coast_ms);
	f->release_tracker.set_coast_ms(next.coast_ms);
	f->tracker.set_coast_damping(next.coast_damping);
	f->release_tracker.set_coast_damping(next.coast_damping);
	const bool enable_crowd = (next.scenario_mode == ScenarioMode::OutdoorIrl) || next.crowd_tracker_mode;
	f->tracker.set_crowd_mode(enable_crowd);
	f->release_tracker.set_crowd_mode(enable_crowd);
	f->worker->set_min_confidence(next.min_confidence);

	const bool use_short = std::strcmp(obs_data_get_string(settings, "model"), kModelShort) == 0;
	const char *raw_scrfd = obs_data_get_string(settings, "scrfd_model");
	const bool use_scrfd_25g = raw_scrfd && std::strcmp(raw_scrfd, kScrfdModel25g) == 0;
	ScenarioWorkerConfig worker_cfg;
	worker_cfg.mode = next.scenario_mode;
	worker_cfg.face_model_path =
		module_file(use_short ? "models/blaze_face_short_range.tflite" : "models/blaze_face_full_range.tflite");
	worker_cfg.pose_model_path = module_file("models/pose_landmarker_lite.task");
	worker_cfg.hand_model_path = module_file("models/hand_landmarker.task");
	worker_cfg.head_seg_model_path = module_file("models/selfie_multiclass_256x256.tflite");
	worker_cfg.person_seg_model_path = module_file("models/selfie_segmenter_landscape.tflite");
	worker_cfg.pose_fallback = next.pose_fallback;
	worker_cfg.keep_hands_only = next.keep_hands_only;
	worker_cfg.intrusion_latch = next.intrusion_latch;
	worker_cfg.overhead_180_detect = next.overhead_180_detect;
	worker_cfg.hand_dilation_ratio = next.hand_dilation_ratio;
	worker_cfg.workspace_roi_mode =
		next.workspace_roi_enabled ? WorkspaceRoiMode::Union : WorkspaceRoiMode::None;
	worker_cfg.workspace_roi = next.workspace_roi;
	worker_cfg.multiclass_flags = multiclass_flags_for_coverage(next.head_seg_coverage);
	worker_cfg.ort_dll_path = onnxruntime_dll_path();
	worker_cfg.scrfd_model_path = module_file(use_scrfd_25g ? "models/scrfd_2.5g.onnx" : "models/scrfd_10g.onnx");
	worker_cfg.scrfd_long_side = next.irl_detect_res;
	worker_cfg.scrfd_use_directml = next.scrfd_use_directml;
	worker_cfg.blur_text = next.blur_text;
	worker_cfg.text_model_path = module_file("models/ch_PP-OCRv4_det_infer.onnx");
	worker_cfg.text_threshold = next.text_threshold;
	worker_cfg.text_mask_padding = next.text_mask_padding;
	worker_cfg.text_stride = next.text_stride;
	worker_cfg.text_long_side = 640;
	worker_cfg.text_use_directml = next.text_use_directml;

	if (f->worker->set_scenario_config(worker_cfg))
		f->transition_reset_pending.store(true, std::memory_order_release);

	{
		std::lock_guard<std::mutex> lock(f->settings_mutex);
		next.revision = f->pending_settings.revision + 1;
		f->pending_settings = std::move(next);
	}
}

void *filter_create(obs_data_t *settings, obs_source_t *source)
{
	Filter *f = new Filter();
	f->source = source;
	f->worker = std::make_unique<DetectionWorker>(mediapipe_dll_path(), [](const std::string &error) {
		blog(LOG_ERROR, LOG_PREFIX "%s", error.c_str());
	});
	f->lookahead_pool = std::make_unique<GpuLookaheadPool>(
		[]() -> gs_texrender_t * { return gs_texrender_create(GS_RGBA, GS_ZS_NONE); },
		[](gs_texrender_t *r) { gs_texrender_destroy(r); });

	const std::string effect_path = module_file("effects/face-mask.effect");
	obs_enter_graphics();
	char *errors = nullptr;
	f->effect = gs_effect_create_from_file(effect_path.c_str(), &errors);
	if (f->effect) {
		f->param_image = gs_effect_get_param_by_name(f->effect, "image");
		f->param_privacy = gs_effect_get_param_by_name(f->effect, "privacy");
		f->param_mask = gs_effect_get_param_by_name(f->effect, "mask");
		f->param_texel = gs_effect_get_param_by_name(f->effect, "texel");
		f->param_sigma = gs_effect_get_param_by_name(f->effect, "sigma");
		f->param_image_size = gs_effect_get_param_by_name(f->effect, "image_size");
		f->param_block_size = gs_effect_get_param_by_name(f->effect, "block_size");
		f->param_inner_ratio = gs_effect_get_param_by_name(f->effect, "inner_ratio");
		f->param_invert = gs_effect_get_param_by_name(f->effect, "invert");

		f->param_clean_plate = gs_effect_get_param_by_name(f->effect, "clean_plate");
		f->param_static_mask_tex = gs_effect_get_param_by_name(f->effect, "static_mask_tex");
		f->param_solid_core_color = gs_effect_get_param_by_name(f->effect, "solid_core_color");
		f->param_core_threshold = gs_effect_get_param_by_name(f->effect, "core_threshold");
		f->param_max_face_px = gs_effect_get_param_by_name(f->effect, "max_face_px");
		f->param_min_block_face_ratio = gs_effect_get_param_by_name(f->effect, "min_block_face_ratio");
		f->param_clean_plate_opacity = gs_effect_get_param_by_name(f->effect, "clean_plate_opacity");
		f->param_zone_rects[0] = gs_effect_get_param_by_name(f->effect, "zone_rect_0");
		f->param_zone_rects[1] = gs_effect_get_param_by_name(f->effect, "zone_rect_1");
		f->param_zone_rects[2] = gs_effect_get_param_by_name(f->effect, "zone_rect_2");
		f->param_zone_rects[3] = gs_effect_get_param_by_name(f->effect, "zone_rect_3");
		f->param_has_static_mask_tex = gs_effect_get_param_by_name(f->effect, "has_static_mask_tex");
		f->param_static_mask_use_alpha = gs_effect_get_param_by_name(f->effect, "static_mask_use_alpha");
		f->param_static_mask_threshold = gs_effect_get_param_by_name(f->effect, "static_mask_threshold");
		f->param_static_mask_invert = gs_effect_get_param_by_name(f->effect, "static_mask_invert");
		f->param_invert_dynamic = gs_effect_get_param_by_name(f->effect, "invert_dynamic");
		f->param_text_mask_tex = gs_effect_get_param_by_name(f->effect, "text_mask_tex");
		f->param_has_text_mask_tex = gs_effect_get_param_by_name(f->effect, "has_text_mask_tex");

		f->param_raster_mask_tex = gs_effect_get_param_by_name(f->effect, "raster_mask_tex");
		f->param_raster_mask_texel = gs_effect_get_param_by_name(f->effect, "raster_mask_texel");
		f->param_raster_mask_invert_src = gs_effect_get_param_by_name(f->effect, "raster_mask_invert_src");
		f->param_raster_mask_dilate = gs_effect_get_param_by_name(f->effect, "raster_mask_dilate");
		f->param_silhouette_color = gs_effect_get_param_by_name(f->effect, "silhouette_color");
		f->param_rim_color = gs_effect_get_param_by_name(f->effect, "rim_color");
		f->param_rim_width = gs_effect_get_param_by_name(f->effect, "rim_width");
		f->param_rim_intensity = gs_effect_get_param_by_name(f->effect, "rim_intensity");
	} else {
		blog(LOG_ERROR, LOG_PREFIX "cannot load %s: %s", effect_path.c_str(), errors ? errors : "unknown");
	}
	bfree(errors);
	obs_leave_graphics();

	filter_update(f, settings);
	return f;
}

void filter_destroy(void *data)
{
	Filter *f = static_cast<Filter *>(data);
	unregister_panic_hotkey(f);

	if (!f->last_published_name.empty()) {
		SafetyMonitorHub::instance().remove(f->last_published_name);
		f->last_published_name.clear();
	}

	const uint64_t count = f->worker->detect_count();
	if (count > 0)
		blog(LOG_INFO, LOG_PREFIX "%llu detections, average %.2f ms", static_cast<unsigned long long>(count),
		     static_cast<double>(f->worker->detect_total_ns()) / static_cast<double>(count) / 1e6);
	f->worker.reset();

	obs_enter_graphics();
	release_stages(f);
	if (f->lookahead_pool)
		f->lookahead_pool->release_all();
	gs_texrender_destroy(f->input_render);
	gs_texrender_destroy(f->detect_render);
	gs_texrender_destroy(f->mask_render);
	gs_texrender_destroy(f->mask_union_render);
	gs_texrender_destroy(f->privacy_render);
	gs_texrender_destroy(f->blur_horizontal);
	gs_texrender_destroy(f->sticker_render);
	gs_texrender_destroy(f->output_render);
	gs_texrender_destroy(f->clean_plate_render);
	gs_texture_destroy(f->raster_mask_tex);
	f->raster_mask_tex = nullptr;
	gs_texture_destroy(f->text_mask_tex);
	f->text_mask_tex = nullptr;
	for (gs_texrender_t *render : f->blur_levels)
		gs_texrender_destroy(render);
	gs_effect_destroy(f->effect);
	gs_image_file_free(&f->icon);
	gs_image_file_free(&f->background);
	gs_image_file_free(&f->static_mask_image);
	obs_leave_graphics();

	// Must run outside obs_enter_graphics() to avoid OBS source/graphics lock inversion.
	release_sticker_source(f);
	delete f;
}

void filter_tick(void *data, float seconds)
{
	Filter *f = static_cast<Filter *>(data);
	f->frame++;
	f->processed_frame = false;

	sync_settings(f);
	ensure_images_loaded(f, /*in_graphics=*/false);
	tick_sticker_source(f);

	const uint64_t status_rev = f->worker ? f->worker->status_revision() : 0;
	if (status_rev != f->last_worker_status_rev) {
		f->last_worker_status_rev = status_rev;
		obs_source_update_properties(f->source);
	}

	const bool enabled = obs_source_enabled(f->source);
	if (enabled && !f->was_enabled) {
		f->worker->invalidate();
		f->transition_reset_pending.store(true, std::memory_order_release);
	}
	f->was_enabled = enabled;

	const float clamped_seconds = std::clamp(seconds, 0.0f, 1.0f);
	const uint64_t elapsed_ns = static_cast<uint64_t>(clamped_seconds * 1e9f);
	tick_animated_image(f->icon, elapsed_ns);
	tick_animated_image(f->background, elapsed_ns);
}

void filter_render(void *data, gs_effect_t *)
{
	Filter *f = static_cast<Filter *>(data);

	const bool settings_changed = sync_settings(f);
	ensure_images_loaded(f, /*in_graphics=*/true);
	if (settings_changed || f->panic_dirty.exchange(false, std::memory_order_acq_rel) ||
	    f->intrusion_dirty.exchange(false, std::memory_order_acq_rel) ||
	    f->capture_clean_plate_pending.load(std::memory_order_acquire) ||
	    f->clear_clean_plate_pending.load(std::memory_order_acquire))
		f->processed_frame = false;

	const bool panic_active = f->panic_latched.load(std::memory_order_acquire);
	if (!panic_active && f->was_panic) {
		// Panic was just released: flush pre-panic state and wait for fresh detections.
		f->intrusion_latched.store(false, std::memory_order_release);
		f->intrusion_clean_frames = 0;
		f->transition_reset_pending.store(true, std::memory_order_release);
		f->was_panic = false;
		f->processed_frame = false;
	}
	if (f->intrusion_unlock_requested.exchange(false, std::memory_order_acq_rel)) {
		f->intrusion_latched.store(false, std::memory_order_release);
		f->intrusion_clean_frames = 0;
		f->transition_reset_pending.store(true, std::memory_order_release);
		f->processed_frame = false;
	}
	if (f->active_settings.scenario_mode != ScenarioMode::HandcamGuard || !f->active_settings.intrusion_latch) {
		if (f->intrusion_latched.exchange(false, std::memory_order_acq_rel)) {
			f->intrusion_clean_frames = 0;
			f->processed_frame = false;
		}
	}

	obs_source_t *target = obs_filter_get_target(f->source);
	const uint32_t width = target ? obs_source_get_base_width(target) : 0;
	const uint32_t height = target ? obs_source_get_base_height(target) : 0;
	const uint64_t now_ns = os_gettime_ns();

	const bool has_static_tex = f->active_settings.static_zones.has_active_mask_image() &&
				    f->static_mask_image.texture != nullptr && f->static_mask_image.cx > 0 &&
				    f->static_mask_image.cy > 0;
	const bool has_static_zones = f->active_settings.static_zones.has_active_zones() || has_static_tex;

	if (!target || width == 0 || height == 0) {
		if (f->last_width != 0 || f->last_height != 0 || f->last_target != nullptr) {
			reset_detection_pipeline(f);
			invalidate_clean_plate(f);
			f->last_width = 0;
			f->last_height = 0;
			f->last_target = nullptr;
			f->live_width.store(0, std::memory_order_relaxed);
			f->live_height.store(0, std::memory_order_relaxed);
		}
		f->processed_frame = false;
		if (!panic_active && !f->active_settings.fail_closed)
			obs_source_skip_video_filter(f->source);
		return;
	}

	if (width != f->last_width || height != f->last_height || target != f->last_target) {
		const bool had_previous = (f->last_width != 0 || f->last_height != 0 || f->last_target != nullptr);
		const bool res_changed = (width != f->last_width || height != f->last_height);
		if (had_previous) {
			reset_detection_pipeline(f);
			if (res_changed) {
				invalidate_clean_plate(f);
				if (f->tripwire.config().enabled)
					f->tripwire.force_latch();
			}
		}
		f->last_width = width;
		f->last_height = height;
		f->last_target = target;
		f->live_width.store(width, std::memory_order_relaxed);
		f->live_height.store(height, std::memory_order_relaxed);
		f->processed_frame = false;
	}

	if (f->transition_reset_pending.exchange(false, std::memory_order_acq_rel)) {
		reset_detection_pipeline(f);
		f->processed_frame = false;
	}

	// Studio Mode per-tick cache: reuse this tick's already-rendered output.
	if (f->processed_frame && f->output_width == width && f->output_height == height) {
		if (gs_texture_t *cached = f->output_render ? gs_texrender_get_texture(f->output_render) : nullptr) {
			draw_texture_srgb(cached, width, height);
			return;
		}
	}

	// Panic blackout takes immediate precedence even if effect/input are unavailable.
	if (panic_active) {
		if (!f->was_panic && f->lookahead_pool)
			f->lookahead_pool->ring().clear();
		f->was_panic = true;
		publish_safety_snapshot(f, width, height, now_ns, /*panic=*/true,
					/*intrusion=*/f->intrusion_latched.load(std::memory_order_acquire),
					/*model_missing=*/f->worker->has_model_error(), /*pose_fallback=*/false,
					/*cover_all=*/true, /*detection_stale=*/false, /*ring_fail_closed=*/false,
					has_static_zones, /*mask_active=*/true, {});
		draw_panic_cached(f, width, height);
		return;
	}

	if (!f->effect) {
		publish_safety_snapshot(f, width, height, now_ns, /*panic=*/false,
					/*intrusion=*/f->intrusion_latched.load(std::memory_order_acquire),
					/*model_missing=*/true, /*pose_fallback=*/false, f->active_settings.fail_closed,
					/*detection_stale=*/true, /*ring_fail_closed=*/false, has_static_zones,
					f->active_settings.fail_closed, {});
		if (f->active_settings.fail_closed)
			draw_blackout_cached(f, width, height, kOpaqueBlackRgba);
		else
			obs_source_skip_video_filter(f->source);
		return;
	}

	// Configure GPU lookahead ring buffer for current delay / FPS / resolution.
	LookaheadConfig ring_cfg;
	ring_cfg.target_delay_ms = f->active_settings.lookahead_delay_ms;
	ring_cfg.fps = current_video_fps();
	ring_cfg.frame_width = width;
	ring_cfg.frame_height = height;
	ring_cfg.bytes_per_pixel = 4;
	ring_cfg.max_vram_bytes = LookaheadConfig::kDefaultMaxVramBytes;
	ring_cfg.lookahead_union = f->active_settings.lookahead_union;
	ring_cfg.fail_closed_on_missing = true;
	ring_cfg.allow_subframerate_bracketing =
		(f->active_settings.scenario_mode == ScenarioMode::HeadSegmentation ||
		 f->active_settings.scenario_mode == ScenarioMode::OutdoorIrl);
	f->lookahead_pool->configure(ring_cfg);
	const bool bypass = f->lookahead_pool->ring().is_bypassed();
	if (f->was_lookahead_active != !bypass) {
		f->was_lookahead_active = !bypass;
		f->release_tracker.reset();
		f->last_release_dec = {};
		f->lookahead_raster_masks.clear();
		f->last_released_raster_mask = {};
		f->union_raster_mask.kind = RasterMaskKind::None;
		f->union_raster_mask.seq = 0;
		f->union_input_count = 0;
	}
	f->effective_delay_ms.store(f->lookahead_pool->ring().effective_delay_ms(), std::memory_order_relaxed);
	f->vram_clamped.store(f->lookahead_pool->ring().vram_clamped(), std::memory_order_relaxed);

	// Intermediate passes replace their target's contents, alpha included.
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

	gs_texture_t *input = capture_input(f, width, height);
	if (!input) {
		gs_blend_state_pop();
		reset_detection_pipeline(f);
		publish_safety_snapshot(f, width, height, now_ns, /*panic=*/false,
					/*intrusion=*/f->intrusion_latched.load(std::memory_order_acquire),
					/*model_missing=*/f->worker->has_model_error(), /*pose_fallback=*/false,
					f->active_settings.fail_closed, /*detection_stale=*/true,
					/*ring_fail_closed=*/false, has_static_zones, f->active_settings.fail_closed,
					{});
		if (f->active_settings.fail_closed)
			draw_blackout_cached(f, width, height, kOpaqueBlackRgba);
		else
			obs_source_skip_video_filter(f->source);
		return;
	}

	// Handle Clean-Plate capture / clear requests on the graphics thread.
	if (f->clear_clean_plate_pending.exchange(false, std::memory_order_acq_rel))
		invalidate_clean_plate(f);
	if (f->capture_clean_plate_pending.exchange(false, std::memory_order_acq_rel)) {
		if (downscale(f->clean_plate_render, input, width, height)) {
			f->clean_plate_valid = true;
			f->clean_plate_width = width;
			f->clean_plate_height = height;
			f->clean_plate_info_valid.store(true, std::memory_order_release);
			f->clean_plate_info_width.store(width, std::memory_order_relaxed);
			f->clean_plate_info_height.store(height, std::memory_order_relaxed);
			blog(LOG_INFO, LOG_PREFIX "captured clean plate (%ux%u)", width, height);
		} else {
			invalidate_clean_plate(f);
		}
	}

	// Advance staging + lookahead ring at most once per video tick even if a
	// mid-tick settings edit invalidated the Studio Mode output cache.
	const bool new_tick = (f->last_ring_frame != f->frame);
	if (new_tick) {
		const uint64_t readback_delay =
			(!bypass && (f->lookahead_pool->ring().effective_delay_frames() <= 3 ||
				     f->active_settings.scenario_mode == ScenarioMode::HeadSegmentation ||
				     f->active_settings.scenario_mode == ScenarioMode::OutdoorIrl))
				? 1ULL
				: kReadbackDelayFrames;
		submit_ready_stages(f, readback_delay);

		uint64_t stage_frame_id = 0;
		bool ring_copy_failed = false;
		if (!bypass) {
			const LookaheadPushResult pushed = f->lookahead_pool->ring().push_frame(now_ns);
			stage_frame_id = pushed.frame_id;
			gs_texrender_t *slot_rt = f->lookahead_pool->slot(pushed.gpu_slot);
			if (!slot_rt || !copy_texture_to(slot_rt, input, width, height))
				ring_copy_failed = true;
		}
		stage_detection_frame(
			f, input, width, height, now_ns, stage_frame_id,
			/*bypass_interval=*/!bypass || f->tripwire.is_latched() ||
				f->intrusion_latched.load(std::memory_order_acquire));

		DetectionBatch batch;
		while (f->worker->take_result(batch)) {
			if (batch.generation != f->expected_generation)
				continue;
			f->last_batch_model_ready = batch.model_ready;
			if (!batch.model_ready)
				continue;

			f->last_inference_ms = batch.inference_ms;
			f->pose_fallback_active = batch.pose_fallback_used;
			if (batch.scenario == ScenarioMode::OutdoorIrl) {
				const std::string provider = f->worker->active_provider();
				if (!provider.empty() && provider != f->last_logged_provider) {
					f->last_logged_provider = provider;
					const std::string fallback = f->worker->provider_fallback_reason();
					if (!fallback.empty()) {
						blog(LOG_WARNING,
						     LOG_PREFIX "Outdoor IRL SCRFD using %s provider (DirectML fallback: %s)",
						     provider.c_str(), fallback.c_str());
					} else {
						blog(LOG_INFO, LOG_PREFIX "Outdoor IRL SCRFD active provider: %s",
						     provider.c_str());
					}
				}
			}
			if (!batch.faces.empty()) {
				float min_s = 1.0f;
				for (const FaceDetection &d : batch.faces)
					min_s = std::min(min_s, d.score);
				f->last_min_face_score = min_s;
			} else {
				f->last_min_face_score = 1.0f;
			}

			// HandcamGuard face-intrusion latch with configurable clean cooldown.
			if (batch.scenario == ScenarioMode::HandcamGuard && f->active_settings.intrusion_latch) {
				if (batch.intrusion_detected) {
					if (!f->intrusion_latched.exchange(true, std::memory_order_acq_rel))
						blog(LOG_WARNING,
						     LOG_PREFIX "HandcamGuard face intrusion detected — blackout latched");
					f->intrusion_last_seen_ns = now_ns;
					f->intrusion_clean_frames = 0;
				} else if (f->intrusion_latched.load(std::memory_order_acquire)) {
					f->intrusion_clean_frames++;
					if (f->active_settings.intrusion_cooldown_ms > 0 &&
					    f->intrusion_clean_frames >= kPostTransitionRequiredDetections) {
						const uint64_t cooldown_ns =
							static_cast<uint64_t>(f->active_settings.intrusion_cooldown_ms) *
							1000000ULL;
						if (now_ns >= f->intrusion_last_seen_ns &&
						    (now_ns - f->intrusion_last_seen_ns) >= cooldown_ns) {
							f->intrusion_latched.store(false, std::memory_order_release);
							f->intrusion_clean_frames = 0;
							blog(LOG_INFO,
							     LOG_PREFIX "HandcamGuard intrusion latch cleared after cooldown");
						}
					}
				}
			}

			if (batch.mask_kind != RasterMaskKind::None && batch.mask_width > 0 && batch.mask_height > 0 &&
			    batch.raster_mask.size() >=
				    static_cast<size_t>(batch.mask_width) * static_cast<size_t>(batch.mask_height)) {
				FrameRasterMask rm;
				rm.frame_id = batch.frame_id;
				rm.kind = batch.mask_kind;
				rm.width = static_cast<uint32_t>(batch.mask_width);
				rm.height = static_cast<uint32_t>(batch.mask_height);
				rm.data = std::move(batch.raster_mask);
				rm.seq = ++f->raster_mask_seq_counter;
				if (!bypass && batch.frame_id != 0) {
					if (f->lookahead_raster_masks.size() >= kMaxCachedRasterMasks)
						f->lookahead_raster_masks.pop_front();
					f->lookahead_raster_masks.push_back(rm);
				}
				f->latest_raster_mask = std::move(rm);
			}

			if (f->active_settings.blur_text && batch.text_enabled)
				f->text_hold.update(batch.capture_ns, batch.text_mask, batch.text_boxes);

			f->tracker.update(batch);
			if (!bypass && batch.frame_id != 0)
				f->lookahead_pool->ring().submit_detection(batch.frame_id, std::move(batch.faces),
									   std::move(batch.text_mask),
									   std::move(batch.text_boxes));
			if (f->transition_latched) {
				f->fresh_detections++;
				if (f->fresh_detections >= kPostTransitionRequiredDetections)
					f->transition_latched = false;
			}
		}

		if (!bypass) {
			f->last_release_dec = f->lookahead_pool->ring().pop_release();
			if (ring_copy_failed)
				f->last_release_dec.fail_closed = true;
			if (f->last_release_dec.ready && !f->last_release_dec.fail_closed &&
			    f->last_release_dec.exact_detection_arrived) {
				DetectionBatch rel_batch;
				rel_batch.capture_ns = f->last_release_dec.capture_ns;
				rel_batch.generation = f->expected_generation;
				rel_batch.frame_id = f->last_release_dec.frame_id;
				const size_t exact_n = std::min<size_t>(f->last_release_dec.exact_face_count,
									f->last_release_dec.faces.size());
				rel_batch.faces.assign(
					f->last_release_dec.faces.begin(),
					f->last_release_dec.faces.begin() + static_cast<ptrdiff_t>(exact_n));
				f->release_tracker.update(rel_batch);
			}
		} else {
			f->last_release_dec = {};
		}
		f->last_ring_frame = f->frame;
	}

	gs_texture_t *render_input = input;
	bool ring_fail_closed = false;
	std::vector<TrackedFace> sticker_faces;
	std::vector<TrackedFace> mask_faces;

	if (bypass) {
		sticker_faces = f->tracker.predict(now_ns);
		mask_faces = sticker_faces;
	} else {
		const LookaheadReleaseDecision &dec = f->last_release_dec;
		if (!dec.ready) {
			ring_fail_closed = true;
		} else {
			gs_texrender_t *rel_rt = f->lookahead_pool->slot(dec.gpu_slot);
			gs_texture_t *rel_tex = rel_rt ? gs_texrender_get_texture(rel_rt) : nullptr;
			if (!rel_tex) {
				ring_fail_closed = true;
			} else {
				render_input = rel_tex;
				ring_fail_closed = dec.fail_closed;
			}
			sticker_faces = (f->release_tracker.last_capture_ns() != 0)
						? f->release_tracker.predict(dec.capture_ns)
						: f->tracker.predict(dec.capture_ns);
			mask_faces = sticker_faces;
			// Conservatively merge future [t+1..t+L] lookahead-union detections into mask_faces
			// so fast emerging motion is pre-masked without duplicating stickers or GPU draw work.
			const size_t exact_n = std::min<size_t>(dec.exact_face_count, dec.faces.size());
			if (exact_n < dec.faces.size()) {
				box_merge::merge_detections_into_tracked(
					mask_faces, f->merge_meta_scratch, dec.faces,
					{static_cast<float>(width), static_cast<float>(height)}, exact_n);
			}
		}
	}

	const bool intrusion_active = f->intrusion_latched.load(std::memory_order_acquire);
	const bool model_missing = f->worker->has_model_error() || !f->last_batch_model_ready;
	if (intrusion_active) {
		gs_blend_state_pop();
		publish_safety_snapshot(f, width, height, now_ns, /*panic=*/false, /*intrusion=*/true, model_missing,
					/*pose_fallback=*/false, /*cover_all=*/true, /*detection_stale=*/false,
					/*ring_fail_closed=*/false, has_static_zones, /*mask_active=*/true, {});
		draw_panic_cached(f, width, height);
		return;
	}

	const bool expects_raster_mask =
		scenario_uses_raster_mask(f->active_settings.scenario_mode, f->active_settings.keep_hands_only);
	const FrameRasterMask *active_raster_mask = nullptr;
	if (expects_raster_mask) {
		if (!bypass && f->last_release_dec.ready && !f->last_release_dec.fail_closed) {
			const uint64_t rel_id = f->last_release_dec.frame_id;
			while (!f->lookahead_raster_masks.empty() &&
			       f->lookahead_raster_masks.front().frame_id <= rel_id) {
				f->last_released_raster_mask = std::move(f->lookahead_raster_masks.front());
				f->lookahead_raster_masks.pop_front();
			}

			const FrameRasterMask *base = nullptr;
			if (f->last_released_raster_mask.valid()) {
				base = &f->last_released_raster_mask;
			} else {
				for (const FrameRasterMask &rm : f->lookahead_raster_masks) {
					if (rm.valid()) {
						base = &rm;
						break;
					}
				}
			}

			if (base) {
				if (f->active_settings.lookahead_union && base->kind == RasterMaskKind::ObscureMask) {
					std::array<const FrameRasterMask *, kMaxCachedRasterMasks + 1> contrib{};
					size_t contrib_count = 0;
					if (f->last_released_raster_mask.valid() &&
					    f->last_released_raster_mask.width == base->width &&
					    f->last_released_raster_mask.height == base->height &&
					    f->last_released_raster_mask.kind == base->kind) {
						contrib[contrib_count++] = &f->last_released_raster_mask;
					}
					for (const FrameRasterMask &rm : f->lookahead_raster_masks) {
						if (contrib_count >= contrib.size())
							break;
						if (rm.valid() && rm.width == base->width &&
						    rm.height == base->height && rm.kind == base->kind) {
							contrib[contrib_count++] = &rm;
						}
					}

					if (contrib_count == 1) {
						active_raster_mask = contrib[0];
					} else if (contrib_count > 1) {
						bool inputs_unchanged =
							f->union_raster_mask.valid() &&
							f->union_input_count == contrib_count &&
							f->union_raster_mask.width == base->width &&
							f->union_raster_mask.height == base->height &&
							f->union_raster_mask.kind == base->kind;
						if (inputs_unchanged) {
							for (size_t m = 0; m < contrib_count; ++m) {
								if (f->union_input_seqs[m] != contrib[m]->seq) {
									inputs_unchanged = false;
									break;
								}
							}
						}

						if (!inputs_unchanged) {
							const size_t pixel_count = static_cast<size_t>(base->width) *
										   static_cast<size_t>(base->height);
							f->union_raster_mask.frame_id = rel_id;
							f->union_raster_mask.kind = base->kind;
							f->union_raster_mask.width = base->width;
							f->union_raster_mask.height = base->height;
							f->union_raster_mask.data.resize(pixel_count);
							std::memcpy(f->union_raster_mask.data.data(),
								    contrib[0]->data.data(), pixel_count);
							uint8_t *dst = f->union_raster_mask.data.data();
							for (size_t m = 1; m < contrib_count; ++m) {
								const uint8_t *src = contrib[m]->data.data();
								for (size_t i = 0; i < pixel_count; ++i) {
									if (src[i] > dst[i])
										dst[i] = src[i];
								}
							}
							for (size_t m = 0; m < contrib_count; ++m)
								f->union_input_seqs[m] = contrib[m]->seq;
							f->union_input_count = contrib_count;
							f->union_raster_mask.seq = ++f->raster_mask_seq_counter;
						}
						active_raster_mask = &f->union_raster_mask;
					}
				} else {
					active_raster_mask = base;
				}
			}
		}
		if (!active_raster_mask && f->latest_raster_mask.valid())
			active_raster_mask = &f->latest_raster_mask;
	}

	const uint64_t last_capture_ns = f->tracker.last_capture_ns();
	const bool detection_stale =
		last_capture_ns == 0 || (now_ns > last_capture_ns && now_ns - last_capture_ns > kStaleDetectionNs);
	const bool motion_tripped = f->tripwire.is_latched();
	const bool raster_missing =
		expects_raster_mask && (detection_stale || !active_raster_mask || !active_raster_mask->valid());
	const bool face_box_mode = !expects_raster_mask;
	// The tracker keeps lost faces for the hold time, so `mask_faces` empties only after it.
	// Missing/failed scenario models ALWAYS fail closed (never fail open).
	const bool cover_all = model_missing || ring_fail_closed || motion_tripped || raster_missing ||
			       (f->active_settings.fail_closed && (detection_stale || f->transition_latched)) ||
			       (face_box_mode && f->active_settings.cover_no_face && mask_faces.empty());
	gs_blend_state_pop();

	// Resolve sticker texture before deciding use_mask so a missing/0x0/recursive
	// sticker falls back to a protective blur mask instead of raw passthrough.
	Sticker sticker;
	if (!cover_all && !expects_raster_mask && !sticker_faces.empty() && is_sticker(f->active_settings.mask_type)) {
		if (f->active_settings.mask_type == MaskType::Icon)
			sticker = {f->icon.texture, f->icon.cx, f->icon.cy, false};
		else if (f->active_settings.mask_type == MaskType::Source)
			sticker = render_source_sticker(f);
	}
	const bool has_valid_sticker = sticker.texture && sticker.width > 0 && sticker.height > 0;
	const bool sticker_needs_mask = is_sticker(f->active_settings.mask_type) && !mask_faces.empty() &&
					(!has_valid_sticker || f->active_settings.backing_mask);

	TextMaskBuffer active_text_mask;
	if (f->active_settings.blur_text) {
		std::vector<TextDetectionBox> held_boxes;
		const uint64_t text_ts =
			(!bypass && f->last_release_dec.ready) ? f->last_release_dec.capture_ns : now_ns;
		const float fps = current_video_fps();
		const uint32_t text_hold_ms = std::max(
			f->active_settings.hold_ms,
			text_mask_min_hold_ms(static_cast<uint32_t>(std::max(f->active_settings.text_stride, 1)),
					      fps > 0.0f ? 1000.0f / fps : 33.3f, f->last_inference_ms));
		f->text_hold.resolve(text_ts, text_hold_ms, active_text_mask, held_boxes);
		if (!bypass && f->last_release_dec.ready && !f->last_release_dec.fail_closed &&
		    f->last_release_dec.text_mask.valid()) {
			if (active_text_mask.valid())
				union_r8_masks(active_text_mask, f->last_release_dec.text_mask);
			else
				active_text_mask = f->last_release_dec.text_mask;
		}
	} else {
		f->text_hold.reset();
	}
	const bool has_active_text_mask = f->active_settings.blur_text && active_text_mask.valid();

	const bool invert_dynamic =
		f->active_settings.invert &&
		!(f->active_settings.scenario_mode == ScenarioMode::HandcamGuard && f->active_settings.keep_hands_only);
	const bool use_mask = cover_all || invert_dynamic || has_static_zones || has_active_text_mask ||
			      expects_raster_mask || (!is_sticker(f->active_settings.mask_type) && !mask_faces.empty()) ||
			      sticker_needs_mask;

	gs_texture_t *clean_plate_tex =
		(f->clean_plate_valid && f->clean_plate_width == width && f->clean_plate_height == height &&
		 f->clean_plate_render)
			? gs_texrender_get_texture(f->clean_plate_render)
			: nullptr;
	const bool use_solid_core_shader =
		(f->active_settings.mask_type == MaskType::SolidCore) && f->param_solid_core_color &&
		f->param_core_threshold;
	const bool use_silhouette_shader =
		(f->active_settings.mask_type == MaskType::Silhouette) && f->param_silhouette_color &&
		f->param_rim_color && f->param_rim_width && f->param_rim_intensity && f->param_core_threshold;
	const bool use_clean_plate_shader =
		(f->active_settings.mask_type == MaskType::CleanPlate) && (clean_plate_tex != nullptr) &&
		f->param_clean_plate && f->param_core_threshold && f->param_clean_plate_opacity;
	const bool needs_privacy_tex = !use_solid_core_shader && !use_silhouette_shader && !use_clean_plate_shader;

	gs_texture_t *privacy = nullptr;
	gs_texture_t *mask = nullptr;
	bool invert_applied_in_mask = false;
	if (use_mask) {
		gs_blend_state_push();
		gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
		float max_face_px = max_face_size_pixels(mask_faces, width, height);
		if ((cover_all || expects_raster_mask) && f->active_settings.adaptive_floor)
			max_face_px = std::max(max_face_px, static_cast<float>(std::min(width, height)) * 0.45f);
		if (needs_privacy_tex)
			privacy = render_privacy(f, render_input, width, height, max_face_px);
		mask = render_mask(f, mask_faces, expects_raster_mask ? active_raster_mask : nullptr,
				   has_active_text_mask ? &active_text_mask : nullptr, cover_all, invert_dynamic,
				   has_static_zones, has_static_tex, width, height, invert_applied_in_mask);
		gs_blend_state_pop();
	}

	const bool mask_pipeline_ok = mask && (!needs_privacy_tex || privacy);
	if (use_mask && !mask_pipeline_ok && (f->active_settings.fail_closed || model_missing)) {
		publish_safety_snapshot(f, width, height, now_ns, /*panic=*/false, /*intrusion=*/false, model_missing,
					f->pose_fallback_active, /*cover_all=*/true, detection_stale,
					/*ring_fail_closed=*/true, has_static_zones, /*mask_active=*/true,
					sticker_faces);
		draw_blackout_cached(f, width, height, kOpaqueBlackRgba);
		return;
	}

	const bool composite_ready = use_mask && mask_pipeline_ok;
	const bool effective_invert = invert_dynamic && !cover_all && !invert_applied_in_mask;

	gs_texture_t *final_tex = render_to(f->output_render, width, height, [&] {
		gs_blend_state_push();
		gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
		if (composite_ready)
			draw_output(f, render_input, privacy, clean_plate_tex, mask, use_solid_core_shader,
				    use_clean_plate_shader, use_silhouette_shader, effective_invert, width, height);
		else
			draw_texture_srgb(render_input, width, height);
		gs_blend_state_pop();

		if (has_valid_sticker)
			draw_stickers(f, sticker, sticker_faces, width, height);
	});

	publish_safety_snapshot(f, width, height, now_ns, /*panic=*/false, /*intrusion=*/false, model_missing,
				f->pose_fallback_active, cover_all, detection_stale, ring_fail_closed, has_static_zones,
				use_mask || !sticker_faces.empty(), sticker_faces);

	if (final_tex) {
		f->output_width = width;
		f->output_height = height;
		f->processed_frame = true;
		draw_texture_srgb(final_tex, width, height);
	} else if ((f->active_settings.fail_closed || model_missing) && use_mask) {
		draw_solid_fallback(width, height, kOpaqueBlackRgba);
	} else {
		if (composite_ready)
			draw_output(f, render_input, privacy, clean_plate_tex, mask, use_solid_core_shader,
				    use_clean_plate_shader, use_silhouette_shader, effective_invert, width, height);
		else
			draw_texture_srgb(render_input, width, height);
		if (has_valid_sticker)
			draw_stickers(f, sticker, sticker_faces, width, height);
	}
}

bool mask_type_modified(obs_properties_t *props, obs_property_t *, obs_data_t *settings)
{
	const MaskType type = static_cast<MaskType>(obs_data_get_int(settings, "mask_type"));
	const bool is_blur_or_px = (type == MaskType::Blur || type == MaskType::Pixelate);
	const bool has_solid_color = (type == MaskType::Solid || type == MaskType::SolidCore);
	const bool is_silhouette = (type == MaskType::Silhouette);
	const bool has_core_thresh =
		(type == MaskType::SolidCore || type == MaskType::CleanPlate || type == MaskType::Silhouette);
	const bool is_clean_plate = (type == MaskType::CleanPlate);

	obs_property_set_visible(obs_properties_get(props, "strength"), is_blur_or_px);
	obs_property_set_visible(obs_properties_get(props, "adaptive_floor"), is_blur_or_px);
	obs_property_set_visible(obs_properties_get(props, "solid_color"), has_solid_color);
	obs_property_set_visible(obs_properties_get(props, "silhouette_color"), is_silhouette);
	obs_property_set_visible(obs_properties_get(props, "rim_color"), is_silhouette);
	obs_property_set_visible(obs_properties_get(props, "rim_width"), is_silhouette);
	obs_property_set_visible(obs_properties_get(props, "rim_intensity"), is_silhouette);
	obs_property_set_visible(obs_properties_get(props, "core_threshold"), has_core_thresh);
	obs_property_set_visible(obs_properties_get(props, "clean_plate_status"), is_clean_plate);
	obs_property_set_visible(obs_properties_get(props, "capture_clean_plate"), is_clean_plate);
	obs_property_set_visible(obs_properties_get(props, "clear_clean_plate"), is_clean_plate);
	obs_property_set_visible(obs_properties_get(props, "icon_path"), type == MaskType::Icon);
	obs_property_set_visible(obs_properties_get(props, "background_path"), type == MaskType::Background);
	obs_property_set_visible(obs_properties_get(props, "sticker_source"), type == MaskType::Source);
	obs_property_set_visible(obs_properties_get(props, "sticker_offset_x"), is_sticker(type));
	obs_property_set_visible(obs_properties_get(props, "sticker_offset_y"), is_sticker(type));
	obs_property_set_visible(obs_properties_get(props, "sticker_rotate"), is_sticker(type));
	obs_property_set_visible(obs_properties_get(props, "backing_mask"), is_sticker(type));
	return true;
}

bool scenario_mode_modified(void *priv, obs_properties_t *props, obs_property_t *, obs_data_t *settings)
{
	Filter *f = static_cast<Filter *>(priv);
	const ScenarioMode mode = static_cast<ScenarioMode>(std::clamp<long long>(
		obs_data_get_int(settings, "scenario_mode"), 0, static_cast<long long>(ScenarioMode::OutdoorIrl)));
	const bool is_face = (mode == ScenarioMode::FaceMask);
	const bool is_handcam = (mode == ScenarioMode::HandcamGuard);
	const bool is_head_seg = (mode == ScenarioMode::HeadSegmentation);
	const bool is_person_seg = (mode == ScenarioMode::PersonSilhouette);
	const bool is_outdoor_irl = (mode == ScenarioMode::OutdoorIrl);

	const bool keep_hands = obs_data_get_bool(settings, "keep_hands_only");
	const bool roi_enabled = obs_data_get_bool(settings, "workspace_roi_enabled");
	const bool intr_latch = obs_data_get_bool(settings, "intrusion_latch");
	const bool intr_active = f && f->intrusion_latched.load(std::memory_order_acquire);
	const bool use_dml = obs_data_get_bool(settings, "scrfd_use_directml");

	obs_property_set_visible(obs_properties_get(props, "pose_fallback"), is_face);
	obs_property_set_visible(obs_properties_get(props, "keep_hands_only"), is_handcam);
	obs_property_set_visible(obs_properties_get(props, "hand_dilation"), is_handcam && keep_hands);
	obs_property_set_visible(obs_properties_get(props, "workspace_roi_enabled"), is_handcam && keep_hands);
	obs_property_set_visible(obs_properties_get(props, "workspace_roi_x"), is_handcam && keep_hands && roi_enabled);
	obs_property_set_visible(obs_properties_get(props, "workspace_roi_y"), is_handcam && keep_hands && roi_enabled);
	obs_property_set_visible(obs_properties_get(props, "workspace_roi_w"), is_handcam && keep_hands && roi_enabled);
	obs_property_set_visible(obs_properties_get(props, "workspace_roi_h"), is_handcam && keep_hands && roi_enabled);
	obs_property_set_visible(obs_properties_get(props, "intrusion_latch"), is_handcam);
	obs_property_set_visible(obs_properties_get(props, "overhead_180_detect"), is_handcam);
	obs_property_set_visible(obs_properties_get(props, "intrusion_cooldown_ms"), is_handcam && intr_latch);
	obs_property_set_visible(obs_properties_get(props, "intrusion_unlock"),
				 (is_handcam && intr_latch) || intr_active);

	obs_property_set_visible(obs_properties_get(props, "head_seg_coverage"), is_head_seg);
	obs_property_set_visible(obs_properties_get(props, "head_seg_note"), is_head_seg);
	obs_property_set_visible(obs_properties_get(props, "person_seg_note"), is_person_seg);

	obs_property_set_visible(obs_properties_get(props, "scrfd_model"), is_outdoor_irl);
	obs_property_set_visible(obs_properties_get(props, "irl_detect_res"), is_outdoor_irl);
	obs_property_set_visible(obs_properties_get(props, "scrfd_use_directml"), is_outdoor_irl);
	if (obs_property_t *irl_note = obs_properties_get(props, "outdoor_irl_note")) {
		obs_property_set_visible(irl_note, is_outdoor_irl);
		const std::string note_text = format_outdoor_irl_note(f, use_dml);
		obs_property_set_description(irl_note, note_text.c_str());
	}

	const bool uses_blazeface = is_face || (is_handcam && (intr_latch || !keep_hands));
	const bool uses_face_boxes = is_face || is_outdoor_irl || (is_handcam && !keep_hands);
	obs_property_set_visible(obs_properties_get(props, "invert"), !(is_handcam && keep_hands));
	obs_property_set_visible(obs_properties_get(props, "model"), uses_blazeface);
	obs_property_set_visible(obs_properties_get(props, "confidence"), uses_blazeface || is_outdoor_irl);
	const bool coast_enabled = obs_data_get_int(settings, "coast_ms") > 0;
	obs_property_set_visible(obs_properties_get(props, "hold_ms"), uses_face_boxes);
	obs_property_set_visible(obs_properties_get(props, "coast_ms"), uses_face_boxes);
	obs_property_set_visible(obs_properties_get(props, "coast_damping"), uses_face_boxes && coast_enabled);
	obs_property_set_visible(obs_properties_get(props, "crowd_tracker_mode"), is_face);
	obs_property_set_visible(obs_properties_get(props, "cover_no_face"), uses_face_boxes);
	return true;
}

bool unlock_intrusion_clicked(obs_properties_t *props, obs_property_t *, void *data)
{
	if (!data)
		return false;
	Filter *f = static_cast<Filter *>(data);
	request_intrusion_unlock(f);
	if (obs_property_t *status = obs_properties_get(props, "intrusion_status"))
		obs_property_set_visible(status, false);
	return true;
}

bool lookahead_delay_modified(void *priv, obs_properties_t *props, obs_property_t *, obs_data_t *settings)
{
	Filter *f = static_cast<Filter *>(priv);
	const uint32_t target_ms = static_cast<uint32_t>(std::clamp<long long>(
		obs_data_get_int(settings, "lookahead_delay_ms"), 0, LookaheadConfig::kMaxDelayMs));
	const uint32_t w = f ? f->live_width.load(std::memory_order_relaxed) : 0;
	const uint32_t h = f ? f->live_height.load(std::memory_order_relaxed) : 0;
	if (obs_property_t *info = obs_properties_get(props, "lookahead_delay_info")) {
		const std::string text = format_delay_info(target_ms, w, h);
		obs_property_set_description(info, text.c_str());
	}
	if (obs_property_t *u = obs_properties_get(props, "lookahead_union"))
		obs_property_set_visible(u, target_ms > 0);
	return true;
}

bool motion_tripwire_modified(obs_properties_t *props, obs_property_t *, obs_data_t *settings)
{
	const bool enabled = obs_data_get_bool(settings, "motion_tripwire");
	obs_property_set_visible(obs_properties_get(props, "motion_tripwire_sensitivity"), enabled);
	obs_property_set_visible(obs_properties_get(props, "motion_tripwire_recovery"), enabled);
	return true;
}

bool blur_text_modified(obs_properties_t *props, obs_property_t *, obs_data_t *settings)
{
	const bool enabled = obs_data_get_bool(settings, "blur_text");
	obs_property_set_visible(obs_properties_get(props, "text_threshold"), enabled);
	obs_property_set_visible(obs_properties_get(props, "text_mask_padding"), enabled);
	obs_property_set_visible(obs_properties_get(props, "text_stride"), enabled);
	obs_property_set_visible(obs_properties_get(props, "text_use_directml"), enabled);
	return true;
}

bool static_zone_modified(obs_properties_t *props, obs_property_t *, obs_data_t *settings)
{
	for (size_t i = 0; i < kMaxStaticZones; ++i) {
		const bool enabled = obs_data_get_bool(settings, zone_prop_key(i, "enabled").c_str());
		obs_property_set_visible(obs_properties_get(props, zone_prop_key(i, "x").c_str()), enabled);
		obs_property_set_visible(obs_properties_get(props, zone_prop_key(i, "y").c_str()), enabled);
		obs_property_set_visible(obs_properties_get(props, zone_prop_key(i, "w").c_str()), enabled);
		obs_property_set_visible(obs_properties_get(props, zone_prop_key(i, "h").c_str()), enabled);
	}
	return true;
}

bool panic_toggle_clicked(obs_properties_t *props, obs_property_t *property, void *data)
{
	if (!data)
		return false;
	Filter *f = static_cast<Filter *>(data);
	const bool active = toggle_panic_latch(f);
	if (!active && f->intrusion_latched.load(std::memory_order_acquire)) {
		request_intrusion_unlock(f);
		if (obs_property_t *intr = obs_properties_get(props, "intrusion_status"))
			obs_property_set_visible(intr, false);
	}
	obs_property_set_description(property,
				     obs_module_text(active ? "PanicBlackout.Disable" : "PanicBlackout.Enable"));
	if (obs_property_t *status = obs_properties_get(props, "panic_status"))
		obs_property_set_visible(status, active);
	return true;
}

bool capture_clean_plate_clicked(obs_properties_t *props, obs_property_t *, void *data)
{
	if (!data)
		return false;
	Filter *f = static_cast<Filter *>(data);
	f->capture_clean_plate_pending.store(true, std::memory_order_release);
	if (obs_property_t *status = obs_properties_get(props, "clean_plate_status"))
		obs_property_set_description(status, obs_module_text("CleanPlate.StatusPending"));
	return true;
}

bool clear_clean_plate_clicked(obs_properties_t *props, obs_property_t *, void *data)
{
	if (!data)
		return false;
	Filter *f = static_cast<Filter *>(data);
	f->clear_clean_plate_pending.store(true, std::memory_order_release);
	if (obs_property_t *status = obs_properties_get(props, "clean_plate_status"))
		obs_property_set_description(status, obs_module_text("CleanPlate.StatusMissing"));
	return true;
}

struct SourceListContext {
	obs_property_t *list;
	obs_source_t *parent;
};

bool add_source_to_list(void *data, obs_source_t *source)
{
	SourceListContext *context = static_cast<SourceListContext *>(data);
	if (source == context->parent || (obs_source_get_output_flags(source) & OBS_SOURCE_VIDEO) == 0)
		return true;
	obs_property_list_add_string(context->list, obs_source_get_name(source), obs_source_get_uuid(source));
	return true;
}

obs_properties_t *filter_properties(void *data)
{
	Filter *f = static_cast<Filter *>(data);
	obs_properties_t *props = obs_properties_create();

	const bool panic_active = f && f->panic_latched.load(std::memory_order_acquire);
	obs_property_t *panic_status =
		obs_properties_add_text(props, "panic_status", obs_module_text("PanicBlackout.Active"), OBS_TEXT_INFO);
	obs_property_text_set_info_type(panic_status, OBS_TEXT_INFO_WARNING);
	obs_property_set_visible(panic_status, panic_active);

	const bool intrusion_active = f && f->intrusion_latched.load(std::memory_order_acquire);
	obs_property_t *intrusion_status = obs_properties_add_text(
		props, "intrusion_status", obs_module_text("Handcam.IntrusionActive"), OBS_TEXT_INFO);
	obs_property_text_set_info_type(intrusion_status, OBS_TEXT_INFO_WARNING);
	obs_property_set_visible(intrusion_status, intrusion_active);

	const bool has_model_err = f && f->worker && f->worker->has_model_error();
	std::string model_err_text = obs_module_text("ModelStatus.Missing");
	if (has_model_err) {
		const std::string detail = f->worker->last_error_message();
		if (!detail.empty())
			model_err_text += " (" + detail + ")";
	}
	obs_property_t *model_status =
		obs_properties_add_text(props, "model_status", model_err_text.c_str(), OBS_TEXT_INFO);
	obs_property_text_set_info_type(model_status, OBS_TEXT_INFO_ERROR);
	obs_property_set_visible(model_status, has_model_err);

	obs_property_t *panic_button = obs_properties_add_button(
		props, "panic_toggle",
		obs_module_text(panic_active ? "PanicBlackout.Disable" : "PanicBlackout.Enable"), panic_toggle_clicked);
	obs_property_set_long_description(panic_button, obs_module_text("PanicBlackout.Help"));

	obs_property_t *unlock_btn = obs_properties_add_button(
		props, "intrusion_unlock", obs_module_text("Handcam.UnlockIntrusion"), unlock_intrusion_clicked);
	obs_property_set_long_description(unlock_btn, obs_module_text("Handcam.UnlockIntrusion.Help"));

	// P2: Scenario Mode Selector & Scenario Options
	obs_property_t *scenario = obs_properties_add_list(props, "scenario_mode", obs_module_text("ScenarioMode"),
							   OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(scenario, obs_module_text("ScenarioMode.FaceMask"),
				  static_cast<long long>(ScenarioMode::FaceMask));
	obs_property_list_add_int(scenario, obs_module_text("ScenarioMode.HandcamGuard"),
				  static_cast<long long>(ScenarioMode::HandcamGuard));
	obs_property_list_add_int(scenario, obs_module_text("ScenarioMode.HeadSegmentation"),
				  static_cast<long long>(ScenarioMode::HeadSegmentation));
	obs_property_list_add_int(scenario, obs_module_text("ScenarioMode.PersonSilhouette"),
				  static_cast<long long>(ScenarioMode::PersonSilhouette));
	obs_property_list_add_int(scenario, obs_module_text("ScenarioMode.OutdoorIrl"),
				  static_cast<long long>(ScenarioMode::OutdoorIrl));
	obs_property_set_long_description(scenario, obs_module_text("ScenarioMode.Help"));
	obs_property_set_modified_callback2(scenario, scenario_mode_modified, f);

	obs_property_t *pose_fb = obs_properties_add_bool(props, "pose_fallback", obs_module_text("PoseFallback"));
	obs_property_set_long_description(pose_fb, obs_module_text("PoseFallback.Help"));

	obs_property_t *keep_hands =
		obs_properties_add_bool(props, "keep_hands_only", obs_module_text("Handcam.KeepHandsOnly"));
	obs_property_set_long_description(keep_hands, obs_module_text("Handcam.KeepHandsOnly.Help"));
	obs_property_set_modified_callback2(keep_hands, scenario_mode_modified, f);

	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "hand_dilation",
								  obs_module_text("Handcam.HandDilation"), 5, 50, 1),
				    " %");

	obs_property_t *roi_en =
		obs_properties_add_bool(props, "workspace_roi_enabled", obs_module_text("Handcam.WorkspaceRoi"));
	obs_property_set_long_description(roi_en, obs_module_text("Handcam.WorkspaceRoi.Help"));
	obs_property_set_modified_callback2(roi_en, scenario_mode_modified, f);
	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "workspace_roi_x",
								  obs_module_text("StaticZone.X"), 0, 100, 1),
				    " %");
	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "workspace_roi_y",
								  obs_module_text("StaticZone.Y"), 0, 100, 1),
				    " %");
	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "workspace_roi_w",
								  obs_module_text("StaticZone.W"), 1, 100, 1),
				    " %");
	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "workspace_roi_h",
								  obs_module_text("StaticZone.H"), 1, 100, 1),
				    " %");

	obs_property_t *intr_prop =
		obs_properties_add_bool(props, "intrusion_latch", obs_module_text("Handcam.IntrusionLatch"));
	obs_property_set_long_description(intr_prop, obs_module_text("Handcam.IntrusionLatch.Help"));
	obs_property_set_modified_callback2(intr_prop, scenario_mode_modified, f);

	obs_property_t *over_180 =
		obs_properties_add_bool(props, "overhead_180_detect", obs_module_text("Handcam.Overhead180"));
	obs_property_set_long_description(over_180, obs_module_text("Handcam.Overhead180.Help"));

	obs_property_t *cd_prop = obs_properties_add_int_slider(
		props, "intrusion_cooldown_ms", obs_module_text("Handcam.IntrusionCooldown"), 0, 30000, 500);
	obs_property_int_set_suffix(cd_prop, " ms");
	obs_property_set_long_description(cd_prop, obs_module_text("Handcam.IntrusionCooldown.Help"));

	obs_property_t *head_cov = obs_properties_add_list(props, "head_seg_coverage",
							   obs_module_text("HeadSeg.Coverage"), OBS_COMBO_TYPE_LIST,
							   OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(head_cov, obs_module_text("HeadSeg.Coverage.HeadHairFace"),
				  static_cast<long long>(HeadSegCoverage::HeadHairFace));
	obs_property_list_add_int(head_cov, obs_module_text("HeadSeg.Coverage.HeadAndSkin"),
				  static_cast<long long>(HeadSegCoverage::HeadAndSkin));
	obs_property_list_add_int(head_cov, obs_module_text("HeadSeg.Coverage.FullPerson"),
				  static_cast<long long>(HeadSegCoverage::FullPerson));

	obs_property_t *head_note =
		obs_properties_add_text(props, "head_seg_note", obs_module_text("HeadSeg.Note"), OBS_TEXT_INFO);
	obs_property_text_set_info_type(head_note, OBS_TEXT_INFO_NORMAL);

	obs_property_t *person_note =
		obs_properties_add_text(props, "person_seg_note", obs_module_text("PersonSilh.Note"), OBS_TEXT_INFO);
	obs_property_text_set_info_type(person_note, OBS_TEXT_INFO_NORMAL);

	// v0.5.0: Outdoor IRL Crowd Mode controls (ONNX Runtime DirectML GPU + SCRFD).
	obs_property_t *scrfd_model = obs_properties_add_list(props, "scrfd_model", obs_module_text("OutdoorIrl.Model"),
							      OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(scrfd_model, obs_module_text("OutdoorIrl.Model.10g"), kScrfdModel10g);
	obs_property_list_add_string(scrfd_model, obs_module_text("OutdoorIrl.Model.25g"), kScrfdModel25g);

	obs_property_t *irl_res = obs_properties_add_list(props, "irl_detect_res", obs_module_text("OutdoorIrl.Res"),
							  OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(irl_res, obs_module_text("OutdoorIrl.Res.640"), 640);
	obs_property_list_add_int(irl_res, obs_module_text("OutdoorIrl.Res.960"), 960);
	obs_property_list_add_int(irl_res, obs_module_text("OutdoorIrl.Res.1280"), 1280);

	obs_property_t *use_dml =
		obs_properties_add_bool(props, "scrfd_use_directml", obs_module_text("OutdoorIrl.UseDirectML"));
	obs_property_set_long_description(use_dml, obs_module_text("OutdoorIrl.UseDirectML.Help"));
	obs_property_set_modified_callback2(use_dml, scenario_mode_modified, f);

	bool use_dml_initial = true;
	if (f && f->source) {
		obs_data_t *cur_settings = obs_source_get_settings(f->source);
		if (cur_settings) {
			use_dml_initial = obs_data_get_bool(cur_settings, "scrfd_use_directml");
			obs_data_release(cur_settings);
		}
	}
	const std::string irl_note_text = format_outdoor_irl_note(f, use_dml_initial);
	obs_property_t *irl_note =
		obs_properties_add_text(props, "outdoor_irl_note", irl_note_text.c_str(), OBS_TEXT_INFO);
	obs_property_text_set_info_type(irl_note, OBS_TEXT_INFO_NORMAL);

	obs_property_t *type = obs_properties_add_list(props, "mask_type", obs_module_text("MaskType"),
						       OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(type, obs_module_text("MaskType.Blur"), static_cast<long long>(MaskType::Blur));
	obs_property_list_add_int(type, obs_module_text("MaskType.Pixelate"),
				  static_cast<long long>(MaskType::Pixelate));
	obs_property_list_add_int(type, obs_module_text("MaskType.Solid"), static_cast<long long>(MaskType::Solid));
	obs_property_list_add_int(type, obs_module_text("MaskType.SolidCoreFeathered"),
				  static_cast<long long>(MaskType::SolidCore));
	obs_property_list_add_int(type, obs_module_text("MaskType.Silhouette"),
				  static_cast<long long>(MaskType::Silhouette));
	obs_property_list_add_int(type, obs_module_text("MaskType.CleanPlate"),
				  static_cast<long long>(MaskType::CleanPlate));
	obs_property_list_add_int(type, obs_module_text("MaskType.Icon"), static_cast<long long>(MaskType::Icon));
	obs_property_list_add_int(type, obs_module_text("MaskType.Background"),
				  static_cast<long long>(MaskType::Background));
	obs_property_list_add_int(type, obs_module_text("MaskType.Source"), static_cast<long long>(MaskType::Source));
	obs_property_set_modified_callback(type, mask_type_modified);

	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "strength", obs_module_text("Strength"), 20,
								  200, 5),
				    " %");
	obs_property_set_long_description(
		obs_properties_add_bool(props, "adaptive_floor", obs_module_text("AdaptivePrivacyFloor")),
		obs_module_text("AdaptivePrivacyFloor.Help"));
	obs_properties_add_color(props, "solid_color", obs_module_text("SolidColor"));
	obs_properties_add_color(props, "silhouette_color", obs_module_text("SilhouetteColor"));
	obs_properties_add_color(props, "rim_color", obs_module_text("RimColor"));
	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "rim_width", obs_module_text("RimWidth"), 0,
								  20, 1),
				    " px");
	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "rim_intensity",
								  obs_module_text("RimIntensity"), 0, 200, 5),
				    " %");
	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "core_threshold",
								  obs_module_text("CoreThreshold"), 10, 95, 5),
				    " %");

	const std::string plate_status_text = format_clean_plate_status(f);
	obs_property_t *plate_status =
		obs_properties_add_text(props, "clean_plate_status", plate_status_text.c_str(), OBS_TEXT_INFO);
	obs_property_text_set_info_type(plate_status, OBS_TEXT_INFO_NORMAL);
	obs_property_t *capture_btn = obs_properties_add_button(
		props, "capture_clean_plate", obs_module_text("CaptureCleanPlate"), capture_clean_plate_clicked);
	obs_property_set_long_description(capture_btn, obs_module_text("CaptureCleanPlate.Help"));
	obs_properties_add_button(props, "clear_clean_plate", obs_module_text("ClearCleanPlate"),
				  clear_clean_plate_clicked);

	obs_properties_add_path(props, "icon_path", obs_module_text("IconPath"), OBS_PATH_FILE,
				obs_module_text("ImageFilter"), nullptr);
	obs_properties_add_path(props, "background_path", obs_module_text("BackgroundPath"), OBS_PATH_FILE,
				obs_module_text("ImageFilter"), nullptr);
	obs_property_t *sticker_source = obs_properties_add_list(props, "sticker_source", obs_module_text("StickerSource"),
								 OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(sticker_source, "", "");
	SourceListContext context = {sticker_source, f ? obs_filter_get_parent(f->source) : nullptr};
	obs_enum_sources(add_source_to_list, &context);
	obs_enum_scenes(
		[](void *param, obs_source_t *source) {
			return obs_source_is_scene(source) ? add_source_to_list(param, source) : true;
		},
		&context);
	obs_property_set_long_description(sticker_source, obs_module_text("StickerSource.Help"));
	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "sticker_offset_x",
								  obs_module_text("StickerOffsetX"), -100, 100, 1),
				    " %");
	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "sticker_offset_y",
								  obs_module_text("StickerOffsetY"), -100, 100, 1),
				    " %");
	obs_properties_add_bool(props, "sticker_rotate", obs_module_text("StickerRotate"));
	obs_property_set_long_description(
		obs_properties_add_bool(props, "backing_mask", obs_module_text("BackingMask")),
		obs_module_text("BackingMask.Help"));
	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "mask_scale", obs_module_text("MaskScale"), 50,
								  300, 5),
				    " %");
	obs_properties_add_bool(props, "invert", obs_module_text("BlurBackground"));

	// Group: Detection
	obs_properties_t *detection = obs_properties_create();
	obs_property_t *model = obs_properties_add_list(detection, "model", obs_module_text("Model"),
							OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(model, obs_module_text("Model.Full"), kModelFull);
	obs_property_list_add_string(model, obs_module_text("Model.Short"), kModelShort);
	obs_property_int_set_suffix(obs_properties_add_int_slider(detection, "confidence",
								  obs_module_text("Confidence"), 20, 95, 5),
				    " %");
	obs_property_int_set_suffix(obs_properties_add_int_slider(detection, "detection_interval",
								  obs_module_text("DetectionInterval"), 0, 200, 1),
				    " ms");
	obs_property_int_set_suffix(obs_properties_add_int_slider(detection, "hold_ms", obs_module_text("HoldTime"), 0,
								  5000, 50),
				    " ms");
	obs_property_t *coast_prop = obs_properties_add_int_slider(detection, "coast_ms", obs_module_text("CoastTime"),
								   0, 5000, 100);
	obs_property_int_set_suffix(coast_prop, " ms");
	obs_property_set_long_description(coast_prop, obs_module_text("CoastTime.Help"));
	obs_property_set_modified_callback2(coast_prop, scenario_mode_modified, f);
	obs_property_t *coast_damp_prop = obs_properties_add_int_slider(
		detection, "coast_damping", obs_module_text("CoastDamping"), 0, 100, 5);
	obs_property_int_set_suffix(coast_damp_prop, " %");
	obs_property_set_long_description(coast_damp_prop, obs_module_text("CoastDamping.Help"));
	obs_property_set_long_description(
		obs_properties_add_bool(detection, "crowd_tracker_mode", obs_module_text("CrowdTrackerMode")),
		obs_module_text("CrowdTrackerMode.Help"));
	obs_properties_add_bool(detection, "fail_closed", obs_module_text("FailClosed"));
	obs_property_set_long_description(
		obs_properties_add_bool(detection, "cover_no_face", obs_module_text("CoverNoFace")),
		obs_module_text("CoverNoFace.Help"));
	obs_properties_add_group(props, "detection", obs_module_text("Detection"), OBS_GROUP_NORMAL, detection);

	// Group: Zero-Leak Lookahead & Motion Tripwire
	obs_properties_t *privacy_sync = obs_properties_create();
	obs_property_t *delay_prop = obs_properties_add_int_slider(
		privacy_sync, "lookahead_delay_ms", obs_module_text("LookaheadDelay"), 0, LookaheadConfig::kMaxDelayMs,
		5);
	obs_property_int_set_suffix(delay_prop, " ms");
	obs_property_set_long_description(delay_prop, obs_module_text("LookaheadDelay.Help"));
	obs_property_set_modified_callback2(delay_prop, lookahead_delay_modified, f);

	const uint32_t w = f ? f->live_width.load(std::memory_order_relaxed) : 0;
	const uint32_t h = f ? f->live_height.load(std::memory_order_relaxed) : 0;
	const std::string delay_info = format_delay_info(0, w, h);
	obs_property_t *delay_info_prop =
		obs_properties_add_text(privacy_sync, "lookahead_delay_info", delay_info.c_str(), OBS_TEXT_INFO);
	obs_property_text_set_info_type(delay_info_prop, OBS_TEXT_INFO_NORMAL);

	obs_property_set_long_description(
		obs_properties_add_bool(privacy_sync, "lookahead_union", obs_module_text("LookaheadUnion")),
		obs_module_text("LookaheadUnion.Help"));

	obs_property_t *tw_prop =
		obs_properties_add_bool(privacy_sync, "motion_tripwire", obs_module_text("MotionTripwire"));
	obs_property_set_long_description(tw_prop, obs_module_text("MotionTripwire.Help"));
	obs_property_set_modified_callback(tw_prop, motion_tripwire_modified);
	obs_property_int_set_suffix(obs_properties_add_int_slider(privacy_sync, "motion_tripwire_sensitivity",
								  obs_module_text("MotionTripwire.Sensitivity"), 0, 100,
								  5),
				    " %");
	obs_properties_add_int_slider(privacy_sync, "motion_tripwire_recovery",
				      obs_module_text("MotionTripwire.RecoveryFrames"), 1, 30, 1);
	obs_properties_add_group(props, "privacy_sync", obs_module_text("ZeroLeakGroup"), OBS_GROUP_NORMAL,
				 privacy_sync);

	// Group: Static Exclusion Zones
	obs_properties_t *zones_group = obs_properties_create();
	obs_property_t *static_mask_prop =
		obs_properties_add_path(zones_group, "static_mask_path", obs_module_text("StaticMaskImage"),
					OBS_PATH_FILE, obs_module_text("ImageFilter"), nullptr);
	obs_property_set_long_description(static_mask_prop, obs_module_text("StaticMaskImage.Help"));
	obs_properties_add_bool(zones_group, "static_mask_use_alpha", obs_module_text("StaticMaskImage.UseAlpha"));
	obs_properties_add_bool(zones_group, "static_mask_invert", obs_module_text("StaticMaskImage.Invert"));

	static constexpr const char *kZoneEnableLocale[kMaxStaticZones] = {
		"StaticZone1", "StaticZone2", "StaticZone3", "StaticZone4",
	};
	for (size_t i = 0; i < kMaxStaticZones; ++i) {
		obs_property_t *z_en = obs_properties_add_bool(zones_group, zone_prop_key(i, "enabled").c_str(),
							       obs_module_text(kZoneEnableLocale[i]));
		obs_property_set_modified_callback(z_en, static_zone_modified);
		obs_property_int_set_suffix(obs_properties_add_int_slider(zones_group, zone_prop_key(i, "x").c_str(),
									  obs_module_text("StaticZone.X"), 0, 100, 1),
					    " %");
		obs_property_int_set_suffix(obs_properties_add_int_slider(zones_group, zone_prop_key(i, "y").c_str(),
									  obs_module_text("StaticZone.Y"), 0, 100, 1),
					    " %");
		obs_property_int_set_suffix(obs_properties_add_int_slider(zones_group, zone_prop_key(i, "w").c_str(),
									  obs_module_text("StaticZone.W"), 1, 100, 1),
					    " %");
		obs_property_int_set_suffix(obs_properties_add_int_slider(zones_group, zone_prop_key(i, "h").c_str(),
									  obs_module_text("StaticZone.H"), 1, 100, 1),
					    " %");
	}
	obs_properties_add_group(props, "static_zones", obs_module_text("StaticZones"), OBS_GROUP_NORMAL, zones_group);

	// Group: Optional ONNX DBNet Text Blur (disabled by default)
	obs_properties_t *text_group = obs_properties_create();
	obs_property_t *blur_text_prop =
		obs_properties_add_bool(text_group, "blur_text", obs_module_text("TextBlur.Enable"));
	obs_property_set_long_description(blur_text_prop, obs_module_text("TextBlur.Enable.Help"));
	obs_property_set_modified_callback(blur_text_prop, blur_text_modified);
	obs_property_t *text_thresh = obs_properties_add_int_slider(
		text_group, "text_threshold", obs_module_text("TextBlur.Threshold"), 10, 90, 5);
	obs_property_int_set_suffix(text_thresh, " %");
	obs_property_set_long_description(text_thresh, obs_module_text("TextBlur.Threshold.Help"));
	obs_property_t *text_pad = obs_properties_add_int_slider(
		text_group, "text_mask_padding", obs_module_text("TextBlur.MaskPadding"), 0, 100, 5);
	obs_property_int_set_suffix(text_pad, " %");
	obs_property_set_long_description(text_pad, obs_module_text("TextBlur.MaskPadding.Help"));
	obs_property_t *text_stride =
		obs_properties_add_int_slider(text_group, "text_stride", obs_module_text("TextBlur.Stride"), 1, 8, 1);
	obs_property_set_long_description(text_stride, obs_module_text("TextBlur.Stride.Help"));
	obs_properties_add_bool(text_group, "text_use_directml", obs_module_text("TextBlur.UseDirectML"));
	obs_properties_add_group(props, "text_blur", obs_module_text("TextBlur"), OBS_GROUP_NORMAL, text_group);

	return props;
}

void filter_defaults(obs_data_t *settings)
{
	// P2 Scenario defaults.
	obs_data_set_default_int(settings, "scenario_mode", static_cast<long long>(ScenarioMode::FaceMask));
	obs_data_set_default_bool(settings, "pose_fallback", false);
	obs_data_set_default_bool(settings, "keep_hands_only", true);
	obs_data_set_default_int(settings, "hand_dilation", 22);
	obs_data_set_default_bool(settings, "workspace_roi_enabled", false);
	obs_data_set_default_int(settings, "workspace_roi_x", 20);
	obs_data_set_default_int(settings, "workspace_roi_y", 45);
	obs_data_set_default_int(settings, "workspace_roi_w", 60);
	obs_data_set_default_int(settings, "workspace_roi_h", 50);
	obs_data_set_default_bool(settings, "intrusion_latch", true);
	obs_data_set_default_bool(settings, "overhead_180_detect", true);
	obs_data_set_default_int(settings, "intrusion_cooldown_ms", 5000);
	obs_data_set_default_int(settings, "head_seg_coverage",
				 static_cast<long long>(HeadSegCoverage::HeadHairFace));
	obs_data_set_default_string(settings, "scrfd_model", kScrfdModel10g);
	obs_data_set_default_int(settings, "irl_detect_res", 960);
	obs_data_set_default_bool(settings, "scrfd_use_directml", true);
	obs_data_set_default_bool(settings, "crowd_tracker_mode", false);

	// Optional ONNX DBNet text blur defaults (OFF by default).
	obs_data_set_default_bool(settings, "blur_text", false);
	obs_data_set_default_int(settings, "text_threshold", 30);
	obs_data_set_default_int(settings, "text_mask_padding", 25);
	obs_data_set_default_int(settings, "text_stride", 2);
	obs_data_set_default_bool(settings, "text_use_directml", true);

	obs_data_set_default_int(settings, "mask_type", static_cast<long long>(MaskType::Blur));
	obs_data_set_default_int(settings, "strength", 100);
	obs_data_set_default_bool(settings, "adaptive_floor", true);
	obs_data_set_default_int(settings, "solid_color", kOpaqueBlackRgba);
	obs_data_set_default_int(settings, "silhouette_color", kDefaultSilhouetteColor);
	obs_data_set_default_int(settings, "rim_color", kDefaultRimColor);
	obs_data_set_default_int(settings, "rim_width", 4);
	obs_data_set_default_int(settings, "rim_intensity", 120);
	obs_data_set_default_int(settings, "core_threshold", 45);
	obs_data_set_default_int(settings, "mask_scale", 100);
	obs_data_set_default_bool(settings, "invert", false);
	obs_data_set_default_int(settings, "sticker_offset_x", 0);
	obs_data_set_default_int(settings, "sticker_offset_y", 0);
	obs_data_set_default_bool(settings, "sticker_rotate", true);
	obs_data_set_default_bool(settings, "backing_mask", true);
	obs_data_set_default_string(settings, "model", kModelFull);
	obs_data_set_default_int(settings, "confidence", 50);
	obs_data_set_default_int(settings, "detection_interval", 0);
	obs_data_set_default_int(settings, "hold_ms", 500);
	obs_data_set_default_int(settings, "coast_ms", 1500);
	obs_data_set_default_int(settings, "coast_damping", 25);
	obs_data_set_default_bool(settings, "fail_closed", true);
	obs_data_set_default_bool(settings, "cover_no_face", false);

	// P1 defaults.
	obs_data_set_default_int(settings, "lookahead_delay_ms", 0);
	obs_data_set_default_bool(settings, "lookahead_union", true);
	obs_data_set_default_bool(settings, "motion_tripwire", false);
	obs_data_set_default_int(settings, "motion_tripwire_sensitivity", 50);
	obs_data_set_default_int(settings, "motion_tripwire_recovery", 4);
	obs_data_set_default_string(settings, "static_mask_path", "");
	obs_data_set_default_bool(settings, "static_mask_use_alpha", true);
	obs_data_set_default_bool(settings, "static_mask_invert", false);
	for (size_t i = 0; i < kMaxStaticZones; ++i) {
		obs_data_set_default_bool(settings, zone_prop_key(i, "enabled").c_str(), false);
		obs_data_set_default_int(settings, zone_prop_key(i, "x").c_str(), 0);
		obs_data_set_default_int(settings, zone_prop_key(i, "y").c_str(), 0);
		obs_data_set_default_int(settings, zone_prop_key(i, "w").c_str(), 20);
		obs_data_set_default_int(settings, zone_prop_key(i, "h").c_str(), 20);
	}
}

obs_source_info make_filter_info()
{
	obs_source_info info = {};
	info.id = "face_deface_filter";
	info.type = OBS_SOURCE_TYPE_FILTER;
	info.output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_SRGB;
	info.get_name = filter_get_name;
	info.create = filter_create;
	info.destroy = filter_destroy;
	info.update = filter_update;
	info.show = filter_show;
	info.filter_add = filter_add;
	info.filter_remove = filter_remove;
	info.get_defaults = filter_defaults;
	info.get_properties = filter_properties;
	info.video_tick = filter_tick;
	info.video_render = filter_render;
	return info;
}

} // namespace

obs_source_info face_deface_filter_info = make_filter_info();
