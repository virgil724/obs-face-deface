/*
 * OBS video filter that masks faces, following Moblin's FaceEffect:
 *
 *   input -> privacy image (blur / pixellate / solid / replacement)
 *   input + privacy + radial face mask -> output
 *
 * Detection runs on a worker thread from a small, asynchronously read back copy
 * of the input, so the graphics thread never waits for the CPU or the model.
 */

#include "face-detector.hpp"
#include "face-tracker.hpp"
#include "mask-geometry.hpp"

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
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#define LOG_PREFIX "[face-deface] "

namespace {

enum class MaskType : long long { Blur = 0, Pixelate = 1, Solid = 2, Icon = 3, Background = 4, Source = 5 };

bool is_sticker(MaskType type)
{
	return type == MaskType::Icon || type == MaskType::Source;
}

constexpr const char *kModelFull = "full";
constexpr const char *kModelShort = "short";

constexpr uint32_t kDetectLongSide = 640;
constexpr uint32_t kMaskDivisor = 2;
constexpr int kMaxBlurLevels = 6;
constexpr float kMaxBlurSigmaTexels = 4.0f;
constexpr float kFallbackBlurStrength = 1.0f;
constexpr uint64_t kStaleDetectionNs = 1000000000ULL;
constexpr uint64_t kSourceLookupIntervalNs = 1000000000ULL;

// A staged texture is ready to map without stalling after two frames.
constexpr uint64_t kReadbackDelayFrames = 2;

struct StageSlot {
	gs_stagesurf_t *surface = nullptr;
	uint64_t frame = 0;
	uint64_t capture_ns = 0;
	bool pending = false;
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

	gs_texrender_t *input_render = nullptr;
	gs_texrender_t *detect_render = nullptr;
	gs_texrender_t *mask_render = nullptr;
	gs_texrender_t *privacy_render = nullptr;
	gs_texrender_t *blur_horizontal = nullptr;
	std::array<gs_texrender_t *, kMaxBlurLevels> blur_levels{};

	std::array<StageSlot, 3> stages;
	size_t stage_write = 0;
	uint32_t stage_width = 0;
	uint32_t stage_height = 0;
	uint64_t frame = 0;
	uint64_t last_stage_ns = 0;

	std::unique_ptr<DetectionWorker> worker;
	FaceTracker tracker;

	gs_image_file_t icon = {};
	gs_image_file_t background = {};
	std::string icon_path;
	std::string background_path;

	// Another OBS source drawn on each face. Only the graphics thread touches
	// the reference; filter_update hands over the wanted UUID through the mutex.
	std::mutex sticker_mutex;
	std::string sticker_wanted_uuid;
	std::string sticker_uuid;
	obs_weak_source_t *sticker_source = nullptr;
	bool sticker_showing = false;
	bool sticker_rendering = false;
	uint64_t sticker_lookup_ns = 0;
	gs_texrender_t *sticker_render = nullptr;

	float sticker_offset_x = 0.0f;
	float sticker_offset_y = 0.0f;
	bool sticker_rotate = true;

	MaskType mask_type = MaskType::Blur;
	float strength = 1.0f;
	uint32_t solid_color = 0;
	float mask_scale = 1.0f;
	bool invert = false;
	bool fail_closed = true;
	bool cover_no_face = false;
	uint64_t interval_ns = 0;
};

// The plugin DLL's directory, where libmediapipe.dll is installed next to it.
std::string mediapipe_dll_path()
{
	HMODULE module = nullptr;
	GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			   reinterpret_cast<LPCWSTR>(&mediapipe_dll_path), &module);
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
	path += L"libmediapipe.dll";

	const int size = WideCharToMultiByte(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), nullptr, 0,
					     nullptr, nullptr);
	std::string utf8(size, '\0');
	WideCharToMultiByte(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), utf8.data(), size, nullptr,
			    nullptr);
	return utf8;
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

// Halves until the remaining sigma fits the shader's fixed kernel, then blurs
// each axis at that low resolution. The composite upsamples bilinearly.
gs_texture_t *render_blur(Filter *f, gs_texture_t *input, uint32_t width, uint32_t height, float strength)
{
	float sigma = blur_sigma_pixels(width, strength);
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

gs_texture_t *render_pixelate(Filter *f, gs_texture_t *input, uint32_t width, uint32_t height)
{
	return render_to(f->privacy_render, width, height, [&] {
		gs_effect_set_texture(f->param_image, input);
		set_float2(f->param_image_size, static_cast<float>(width), static_cast<float>(height));
		gs_effect_set_float(f->param_block_size, pixellate_block_pixels(width, height, f->strength));
		draw_technique(f->effect, "Pixellate", input, width, height);
	});
}

gs_texture_t *render_solid(Filter *f)
{
	return render_to(f->privacy_render, 1, 1, [&] {
		vec4 color;
		vec4_from_rgba(&color, f->solid_color | 0xFF000000u);
		gs_clear(GS_CLEAR_COLOR, &color, 0.0f, 0);
	});
}

// Scaled to fill, as in Moblin's background image mode.
gs_texture_t *render_background(Filter *f, uint32_t width, uint32_t height)
{
	gs_texture_t *image = f->background.texture;
	const float image_w = static_cast<float>(f->background.cx);
	const float image_h = static_cast<float>(f->background.cy);
	const float scale = std::max(width / image_w, height / image_h);
	const float draw_w = image_w * scale;
	const float draw_h = image_h * scale;
	gs_effect_t *base = obs_get_base_effect(OBS_EFFECT_DEFAULT);

	return render_to(f->privacy_render, width, height, [&] {
		gs_matrix_translate3f((width - draw_w) * 0.5f, (height - draw_h) * 0.5f, 0.0f);
		gs_effect_set_texture(gs_effect_get_param_by_name(base, "image"), image);
		draw_technique(base, "Draw", image, static_cast<uint32_t>(draw_w), static_cast<uint32_t>(draw_h));
	});
}

gs_texture_t *render_privacy(Filter *f, gs_texture_t *input, uint32_t width, uint32_t height)
{
	switch (f->mask_type) {
	case MaskType::Pixelate:
		return render_pixelate(f, input, width, height);
	case MaskType::Solid:
		return render_solid(f);
	case MaskType::Background:
		if (f->background.texture)
			return render_background(f, width, height);
		return render_blur(f, input, width, height, kFallbackBlurStrength);
	case MaskType::Icon:
	case MaskType::Source:
		return render_blur(f, input, width, height, kFallbackBlurStrength);
	case MaskType::Blur:
		break;
	}
	return render_blur(f, input, width, height, f->strength);
}

float mask_feather(MaskType type)
{
	return type == MaskType::Background || is_sticker(type) ? kFeatherTight : kFeatherSoft;
}

gs_texture_t *render_mask(Filter *f, const std::vector<TrackedFace> &faces, bool cover_all, uint32_t width,
			  uint32_t height)
{
	const uint32_t mask_w = std::max(width / kMaskDivisor, 1u);
	const uint32_t mask_h = std::max(height / kMaskDivisor, 1u);
	const float feather = mask_feather(f->mask_type);

	return render_to(f->mask_render, mask_w, mask_h, [&] {
		vec4 clear;
		vec4_set(&clear, cover_all ? 1.0f : 0.0f, 0.0f, 0.0f, 1.0f);
		gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
		if (cover_all)
			return;

		gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
		gs_enable_blending(true);
		gs_effect_set_float(f->param_inner_ratio, 1.0f / feather);
		for (const TrackedFace &face : faces) {
			const FaceCircle circle = face_circle(face, width, height, feather, f->mask_scale);
			const float radius = circle.outer_radius / kMaskDivisor;
			const uint32_t side = static_cast<uint32_t>(std::ceil(radius * 2.0f));
			if (side == 0)
				continue;
			gs_matrix_push();
			gs_matrix_translate3f(circle.cx / kMaskDivisor - side * 0.5f,
					      circle.cy / kMaskDivisor - side * 0.5f, 0.0f);
			draw_technique(f->effect, "FaceMask", nullptr, side, side);
			gs_matrix_pop();
		}
	});
}

// Draws to the filter's real target, so colors go through sRGB handling like
// obs_source_process_filter_end would.
void draw_output(Filter *f, gs_texture_t *input, gs_texture_t *privacy, gs_texture_t *mask, bool invert, uint32_t width,
		 uint32_t height)
{
	const bool previous_srgb = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(true);

	gs_effect_set_texture_srgb(f->param_image, input);
	gs_effect_set_texture_srgb(f->param_privacy, privacy);
	gs_effect_set_texture(f->param_mask, mask);
	gs_effect_set_float(f->param_invert, invert ? 1.0f : 0.0f);
	draw_technique(f->effect, "Composite", input, width, height);

	gs_enable_framebuffer_srgb(previous_srgb);
}

void draw_passthrough(gs_texture_t *input, uint32_t width, uint32_t height)
{
	const bool previous_srgb = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(true);
	gs_effect_t *base = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	gs_effect_set_texture_srgb(gs_effect_get_param_by_name(base, "image"), input);
	draw_technique(base, "Draw", input, width, height);
	gs_enable_framebuffer_srgb(previous_srgb);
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
	gs_blend_function(sticker.premultiplied ? GS_BLEND_ONE : GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA);

	gs_effect_t *base = obs_get_base_effect(OBS_EFFECT_DEFAULT);
	gs_effect_set_texture_srgb(gs_effect_get_param_by_name(base, "image"), sticker.texture);

	const float aspect = static_cast<float>(sticker.width) / static_cast<float>(sticker.height);
	for (const TrackedFace &face : faces) {
		const IconPlacement placement = icon_placement(face, width, height, f->mask_scale);
		const float draw_h = placement.height;
		const float draw_w = draw_h * aspect;
		gs_matrix_push();
		gs_matrix_translate3f(placement.cx, placement.cy, 0.0f);
		if (f->sticker_rotate)
			gs_matrix_rotaa4f(0.0f, 0.0f, 1.0f, placement.angle);
		// Offsets are fractions of the drawn height, along the sticker's own axes.
		gs_matrix_translate3f(-draw_w * 0.5f + f->sticker_offset_x * draw_h,
				      -draw_h * 0.5f + f->sticker_offset_y * draw_h, 0.0f);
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

// Resolves the chosen source on the graphics thread. The source may not exist
// yet while a scene collection loads, or may be deleted later, so a missing
// source is looked up again periodically.
void tick_sticker_source(Filter *f)
{
	std::string wanted;
	{
		std::lock_guard<std::mutex> lock(f->sticker_mutex);
		wanted = f->sticker_wanted_uuid;
	}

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

void submit_ready_stages(Filter *f)
{
	for (StageSlot &slot : f->stages) {
		if (!slot.pending || f->frame < slot.frame + kReadbackDelayFrames)
			continue;
		uint8_t *data = nullptr;
		uint32_t stride = 0;
		if (gs_stagesurface_map(slot.surface, &data, &stride)) {
			f->worker->submit(data, static_cast<int>(f->stage_width), static_cast<int>(f->stage_height),
					  stride, slot.capture_ns);
			gs_stagesurface_unmap(slot.surface);
		}
		slot.pending = false;
	}
}

// Copies a small version of the input toward the CPU. The result is picked up by
// submit_ready_stages on a later frame, so no call here waits on the GPU.
void stage_detection_frame(Filter *f, gs_texture_t *input, uint32_t width, uint32_t height, uint64_t now_ns)
{
	if (now_ns - f->last_stage_ns < f->interval_ns)
		return;

	const float scale = std::min(1.0f, static_cast<float>(kDetectLongSide) / std::max(width, height));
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

void load_image(gs_image_file_t &image, std::string &loaded_path, const std::string &path)
{
	if (path == loaded_path)
		return;
	loaded_path = path;

	obs_enter_graphics();
	gs_image_file_free(&image);
	obs_leave_graphics();
	image = {};

	if (path.empty())
		return;

	gs_image_file_init(&image, path.c_str());
	obs_enter_graphics();
	gs_image_file_init_texture(&image);
	obs_leave_graphics();
	if (!image.texture)
		blog(LOG_WARNING, LOG_PREFIX "cannot load image %s", path.c_str());
}

std::string module_file(const char *name)
{
	char *path = obs_module_file(name);
	std::string result = path ? path : "";
	bfree(path);
	return result;
}

// ---- obs_source_info callbacks ----

const char *filter_get_name(void *)
{
	return obs_module_text("FaceDeface");
}

void filter_update(void *data, obs_data_t *settings)
{
	Filter *f = static_cast<Filter *>(data);

	f->mask_type = static_cast<MaskType>(obs_data_get_int(settings, "mask_type"));
	f->strength = static_cast<float>(obs_data_get_int(settings, "strength")) / 100.0f;
	f->solid_color = static_cast<uint32_t>(obs_data_get_int(settings, "solid_color"));
	f->mask_scale = static_cast<float>(obs_data_get_int(settings, "mask_scale")) / 100.0f;
	f->invert = obs_data_get_bool(settings, "invert");
	f->fail_closed = obs_data_get_bool(settings, "fail_closed");
	f->cover_no_face = obs_data_get_bool(settings, "cover_no_face");
	f->interval_ns = static_cast<uint64_t>(obs_data_get_int(settings, "detection_interval")) * 1000000ULL;
	f->tracker.set_hold_ms(static_cast<uint32_t>(obs_data_get_int(settings, "hold_ms")));
	f->worker->set_min_confidence(static_cast<float>(obs_data_get_int(settings, "confidence")) / 100.0f);

	const bool use_short = strcmp(obs_data_get_string(settings, "model"), kModelShort) == 0;
	const std::string model =
		module_file(use_short ? "models/blaze_face_short_range.tflite" : "models/blaze_face_full_range.tflite");
	if (model.empty())
		blog(LOG_ERROR, LOG_PREFIX "model file is missing from the plugin data directory");
	else
		f->worker->set_model(model);

	std::string icon_path = obs_data_get_string(settings, "icon_path");
	if (icon_path.empty())
		icon_path = module_file("icons/default.png");
	load_image(f->icon, f->icon_path, f->mask_type == MaskType::Icon ? icon_path : std::string());

	f->sticker_offset_x = static_cast<float>(obs_data_get_int(settings, "sticker_offset_x")) / 100.0f;
	f->sticker_offset_y = static_cast<float>(obs_data_get_int(settings, "sticker_offset_y")) / 100.0f;
	f->sticker_rotate = obs_data_get_bool(settings, "sticker_rotate");
	{
		std::lock_guard<std::mutex> lock(f->sticker_mutex);
		f->sticker_wanted_uuid = f->mask_type == MaskType::Source
						 ? std::string(obs_data_get_string(settings, "sticker_source"))
						 : std::string();
	}
	load_image(f->background, f->background_path,
		   f->mask_type == MaskType::Background ? std::string(obs_data_get_string(settings, "background_path"))
							: std::string());
}

void *filter_create(obs_data_t *settings, obs_source_t *source)
{
	Filter *f = new Filter();
	f->source = source;
	f->worker = std::make_unique<DetectionWorker>(mediapipe_dll_path(), [](const std::string &error) {
		blog(LOG_ERROR, LOG_PREFIX "%s", error.c_str());
	});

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

	const uint64_t count = f->worker->detect_count();
	if (count > 0)
		blog(LOG_INFO, LOG_PREFIX "%llu detections, average %.2f ms", static_cast<unsigned long long>(count),
		     static_cast<double>(f->worker->detect_total_ns()) / static_cast<double>(count) / 1e6);
	f->worker.reset();

	obs_enter_graphics();
	release_stages(f);
	gs_texrender_destroy(f->input_render);
	gs_texrender_destroy(f->detect_render);
	gs_texrender_destroy(f->mask_render);
	gs_texrender_destroy(f->privacy_render);
	gs_texrender_destroy(f->blur_horizontal);
	gs_texrender_destroy(f->sticker_render);
	release_sticker_source(f);
	for (gs_texrender_t *render : f->blur_levels)
		gs_texrender_destroy(render);
	gs_effect_destroy(f->effect);
	gs_image_file_free(&f->icon);
	gs_image_file_free(&f->background);
	obs_leave_graphics();

	delete f;
}

void filter_tick(void *data, float)
{
	Filter *f = static_cast<Filter *>(data);
	f->frame++;
	tick_sticker_source(f);
}

void filter_render(void *data, gs_effect_t *)
{
	Filter *f = static_cast<Filter *>(data);
	obs_source_t *target = obs_filter_get_target(f->source);
	const uint32_t width = target ? obs_source_get_base_width(target) : 0;
	const uint32_t height = target ? obs_source_get_base_height(target) : 0;
	if (!f->effect || width == 0 || height == 0) {
		obs_source_skip_video_filter(f->source);
		return;
	}

	// Intermediate passes replace their target's contents, alpha included.
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);

	gs_texture_t *input = capture_input(f, width, height);
	if (!input) {
		gs_blend_state_pop();
		obs_source_skip_video_filter(f->source);
		return;
	}

	const uint64_t now_ns = os_gettime_ns();
	submit_ready_stages(f);
	stage_detection_frame(f, input, width, height, now_ns);

	DetectionBatch batch;
	if (f->worker->take_result(batch))
		f->tracker.update(batch);
	const std::vector<TrackedFace> &faces = f->tracker.predict(now_ns);

	const uint64_t last_capture_ns = f->tracker.last_capture_ns();
	const bool detection_stale = last_capture_ns == 0 || now_ns - last_capture_ns > kStaleDetectionNs;
	// The tracker keeps lost faces for the hold time, so `faces` empties only after it.
	const bool cover_all = (f->fail_closed && detection_stale) || (f->cover_no_face && faces.empty());

	const bool use_mask = cover_all || f->invert || (!is_sticker(f->mask_type) && !faces.empty());

	gs_texture_t *privacy = nullptr;
	gs_texture_t *mask = nullptr;
	if (use_mask) {
		privacy = render_privacy(f, input, width, height);
		mask = render_mask(f, faces, cover_all, width, height);
	}
	gs_blend_state_pop();

	Sticker sticker;
	if (!cover_all && !faces.empty()) {
		if (f->mask_type == MaskType::Icon)
			sticker = {f->icon.texture, f->icon.cx, f->icon.cy, false};
		else if (f->mask_type == MaskType::Source)
			sticker = render_source_sticker(f);
	}

	if (privacy && mask)
		draw_output(f, input, privacy, mask, f->invert && !cover_all, width, height);
	else
		draw_passthrough(input, width, height);

	draw_stickers(f, sticker, faces, width, height);
}

bool mask_type_modified(obs_properties_t *props, obs_property_t *, obs_data_t *settings)
{
	const MaskType type = static_cast<MaskType>(obs_data_get_int(settings, "mask_type"));
	obs_property_set_visible(obs_properties_get(props, "strength"),
				 type == MaskType::Blur || type == MaskType::Pixelate);
	obs_property_set_visible(obs_properties_get(props, "solid_color"), type == MaskType::Solid);
	obs_property_set_visible(obs_properties_get(props, "icon_path"), type == MaskType::Icon);
	obs_property_set_visible(obs_properties_get(props, "background_path"), type == MaskType::Background);
	obs_property_set_visible(obs_properties_get(props, "sticker_source"), type == MaskType::Source);
	obs_property_set_visible(obs_properties_get(props, "sticker_offset_x"), is_sticker(type));
	obs_property_set_visible(obs_properties_get(props, "sticker_offset_y"), is_sticker(type));
	obs_property_set_visible(obs_properties_get(props, "sticker_rotate"), is_sticker(type));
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

	obs_property_t *type = obs_properties_add_list(props, "mask_type", obs_module_text("MaskType"),
						       OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(type, obs_module_text("MaskType.Blur"), static_cast<long long>(MaskType::Blur));
	obs_property_list_add_int(type, obs_module_text("MaskType.Pixelate"),
				  static_cast<long long>(MaskType::Pixelate));
	obs_property_list_add_int(type, obs_module_text("MaskType.Solid"), static_cast<long long>(MaskType::Solid));
	obs_property_list_add_int(type, obs_module_text("MaskType.Icon"), static_cast<long long>(MaskType::Icon));
	obs_property_list_add_int(type, obs_module_text("MaskType.Background"),
				  static_cast<long long>(MaskType::Background));
	obs_property_list_add_int(type, obs_module_text("MaskType.Source"), static_cast<long long>(MaskType::Source));
	obs_property_set_modified_callback(type, mask_type_modified);

	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "strength", obs_module_text("Strength"), 20,
								  200, 5),
				    " %");
	obs_properties_add_color(props, "solid_color", obs_module_text("SolidColor"));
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
	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "mask_scale", obs_module_text("MaskScale"), 50,
								  300, 5),
				    " %");
	obs_properties_add_bool(props, "invert", obs_module_text("BlurBackground"));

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
								  3000, 50),
				    " ms");
	obs_properties_add_bool(detection, "fail_closed", obs_module_text("FailClosed"));
	obs_property_set_long_description(obs_properties_add_bool(detection, "cover_no_face", obs_module_text("CoverNoFace")),
					  obs_module_text("CoverNoFace.Help"));
	obs_properties_add_group(props, "detection", obs_module_text("Detection"), OBS_GROUP_NORMAL, detection);

	return props;
}

void filter_defaults(obs_data_t *settings)
{
	obs_data_set_default_int(settings, "mask_type", static_cast<long long>(MaskType::Blur));
	obs_data_set_default_int(settings, "strength", 100);
	obs_data_set_default_int(settings, "solid_color", 0xFF000000);
	obs_data_set_default_int(settings, "mask_scale", 100);
	obs_data_set_default_bool(settings, "invert", false);
	obs_data_set_default_int(settings, "sticker_offset_x", 0);
	obs_data_set_default_int(settings, "sticker_offset_y", 0);
	obs_data_set_default_bool(settings, "sticker_rotate", true);
	obs_data_set_default_string(settings, "model", kModelFull);
	obs_data_set_default_int(settings, "confidence", 50);
	obs_data_set_default_int(settings, "detection_interval", 0);
	obs_data_set_default_int(settings, "hold_ms", 500);
	obs_data_set_default_bool(settings, "fail_closed", true);
	obs_data_set_default_bool(settings, "cover_no_face", false);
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
	info.get_defaults = filter_defaults;
	info.get_properties = filter_properties;
	info.video_tick = filter_tick;
	info.video_render = filter_render;
	return info;
}

} // namespace

obs_source_info face_deface_filter_info = make_filter_info();
