/*
 * Companion OBS video source ("obs_face_deface_monitor") rendering a pure-libobs
 * privacy status HUD for OBS Windowed Projector on a second monitor.
 *
 * Security invariant: this source holds NO reference to any camera source or
 * video texture. Even if accidentally placed in a live broadcast scene, it can
 * only render abstract status tiles and telemetry meters.
 */

#include "safety-monitor.hpp"

#include <obs-module.h>
#include <graphics/graphics.h>
#include <graphics/srgb.h>
#include <graphics/vec4.h>
#include <util/platform.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kDefaultWidth = 640;
constexpr uint32_t kDefaultHeight = 360;
constexpr uint32_t kMinWidth = 320;
constexpr uint32_t kMaxWidth = 1920;
constexpr uint32_t kMinHeight = 180;
constexpr uint32_t kMaxHeight = 1080;
constexpr uint32_t kDefaultStaleTimeoutMs = 2000;

// OBS immediate_vertbuffer holds IMMEDIATE_COUNT = 512 vertices.
// 80 quads * 6 vertices = 480 <= 512.
constexpr size_t kMaxQuadsPerBatch = 80;

struct ColorRgba {
	float r;
	float g;
	float b;
	float a;
};

constexpr ColorRgba kColBg = {0.063f, 0.078f, 0.106f, 1.0f};       // #10141B
constexpr ColorRgba kColCard = {0.106f, 0.133f, 0.180f, 1.0f};     // #1B222E
constexpr ColorRgba kColCardBorder = {0.200f, 0.247f, 0.325f, 1.0f};
constexpr ColorRgba kColMeterBg = {0.165f, 0.204f, 0.271f, 1.0f};
constexpr ColorRgba kColText = {0.933f, 0.949f, 0.973f, 1.0f};     // #EEF2F8
constexpr ColorRgba kColTextDim = {0.600f, 0.659f, 0.745f, 1.0f};  // #99A8BE
constexpr ColorRgba kColSafe = {0.086f, 0.639f, 0.290f, 1.0f};     // #16A34A
constexpr ColorRgba kColWarn = {0.851f, 0.467f, 0.024f, 1.0f};     // #D97706
constexpr ColorRgba kColCrit = {0.863f, 0.149f, 0.149f, 1.0f};     // #DC2626
constexpr ColorRgba kColCritHi = {0.980f, 0.280f, 0.280f, 1.0f};
constexpr ColorRgba kColOffline = {0.278f, 0.333f, 0.412f, 1.0f};  // #475569
constexpr ColorRgba kColAccent = {0.220f, 0.561f, 0.949f, 1.0f};   // #388FF2
constexpr ColorRgba kColLedOff = {0.180f, 0.216f, 0.278f, 1.0f};

bool color_eq(const ColorRgba &a, const ColorRgba &b)
{
	return a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a;
}

vec4 to_gs_color(const ColorRgba &c, bool linear_srgb)
{
	vec4 v;
	if (linear_srgb) {
		v.x = gs_srgb_nonlinear_to_linear(c.r);
		v.y = gs_srgb_nonlinear_to_linear(c.g);
		v.z = gs_srgb_nonlinear_to_linear(c.b);
	} else {
		v.x = c.r;
		v.y = c.g;
		v.z = c.b;
	}
	v.w = c.a;
	return v;
}

ColorRgba severity_color(SafetySeverity sev, bool pulse_high)
{
	switch (sev) {
	case SafetySeverity::Safe:
		return kColSafe;
	case SafetySeverity::Warning:
		return kColWarn;
	case SafetySeverity::Critical:
		return pulse_high ? kColCritHi : kColCrit;
	case SafetySeverity::Offline:
	default:
		return kColOffline;
	}
}

// Minimal 5x7 uppercase ASCII bitmap font (each row uses bits 4..0, MSB left).
struct Glyph5x7 {
	char ch;
	uint8_t rows[7];
};

constexpr Glyph5x7 kFont5x7[] = {
	{' ', {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
	{'0', {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}},
	{'1', {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}},
	{'2', {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F}},
	{'3', {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E}},
	{'4', {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}},
	{'5', {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}},
	{'6', {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}},
	{'7', {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}},
	{'8', {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}},
	{'9', {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}},
	{'A', {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}},
	{'B', {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E}},
	{'C', {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E}},
	{'D', {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C}},
	{'E', {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F}},
	{'F', {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10}},
	{'G', {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F}},
	{'H', {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}},
	{'I', {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}},
	{'J', {0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C}},
	{'K', {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11}},
	{'L', {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F}},
	{'M', {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11}},
	{'N', {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11}},
	{'O', {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}},
	{'P', {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10}},
	{'Q', {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D}},
	{'R', {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11}},
	{'S', {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}},
	{'T', {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}},
	{'U', {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}},
	{'V', {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04}},
	{'W', {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11}},
	{'X', {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11}},
	{'Y', {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04}},
	{'Z', {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F}},
	{':', {0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00}},
	{'.', {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C}},
	{'-', {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00}},
	{'_', {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F}},
	{'/', {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10}},
	{'%', {0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03}},
	{'!', {0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04}},
	{'[', {0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E}},
	{']', {0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E}},
	{'(', {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02}},
	{')', {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08}},
};

const uint8_t *find_glyph(char raw)
{
	const char c = static_cast<char>(std::toupper(static_cast<unsigned char>(raw)));
	for (const Glyph5x7 &g : kFont5x7) {
		if (g.ch == c)
			return g.rows;
	}
	return kFont5x7[0].rows;
}

class HudRenderer {
public:
	HudRenderer(gs_effect_t *solid, gs_eparam_t *color_param, gs_technique_t *tech, bool linear_srgb)
		: solid_(solid), color_param_(color_param), tech_(tech), linear_srgb_(linear_srgb)
	{
	}

	~HudRenderer() { flush(); }

	void rect(float x, float y, float w, float h, const ColorRgba &color)
	{
		if (w <= 0.0f || h <= 0.0f)
			return;
		if (count_ > 0 && (!color_eq(color, active_color_) || count_ >= kMaxQuadsPerBatch))
			flush();
		if (count_ == 0)
			active_color_ = color;
		quads_[count_++] = {x, y, x + w, y + h};
	}

	void outline(float x, float y, float w, float h, float thickness, const ColorRgba &color)
	{
		rect(x, y, w, thickness, color);
		rect(x, y + h - thickness, w, thickness, color);
		rect(x, y + thickness, thickness, std::max(0.0f, h - 2.0f * thickness), color);
		rect(x + w - thickness, y + thickness, thickness, std::max(0.0f, h - 2.0f * thickness), color);
	}

	void text(float x, float y, float scale, const std::string &str, const ColorRgba &color, size_t max_chars = 64)
	{
		if (scale <= 0.0f || str.empty())
			return;
		const size_t limit = std::min(str.size(), max_chars);
		const float step_x = 6.0f * scale;
		for (size_t i = 0; i < limit; ++i) {
			const uint8_t *rows = find_glyph(str[i]);
			const float gx = x + static_cast<float>(i) * step_x;
			for (int r = 0; r < 7; ++r) {
				const uint8_t bits = rows[r];
				if (bits == 0)
					continue;
				const float py = y + static_cast<float>(r) * scale;
				int c = 0;
				while (c < 5) {
					if ((bits & (1u << (4 - c))) == 0) {
						++c;
						continue;
					}
					const int start = c;
					while (c < 5 && (bits & (1u << (4 - c))) != 0)
						++c;
					rect(gx + static_cast<float>(start) * scale, py,
					     static_cast<float>(c - start) * scale, scale, color);
				}
			}
		}
	}

	void flush()
	{
		if (count_ == 0 || !solid_ || !color_param_ || !tech_)
			return;
		const vec4 c = to_gs_color(active_color_, linear_srgb_);
		gs_effect_set_vec4(color_param_, &c);

		gs_technique_begin(tech_);
		gs_technique_begin_pass(tech_, 0);
		gs_render_start(false);
		for (size_t i = 0; i < count_; ++i) {
			const Quad &q = quads_[i];
			gs_vertex2f(q.x0, q.y0);
			gs_vertex2f(q.x1, q.y0);
			gs_vertex2f(q.x0, q.y1);

			gs_vertex2f(q.x1, q.y0);
			gs_vertex2f(q.x1, q.y1);
			gs_vertex2f(q.x0, q.y1);
		}
		gs_render_stop(GS_TRIS);
		gs_technique_end_pass(tech_);
		gs_technique_end(tech_);
		count_ = 0;
	}

private:
	struct Quad {
		float x0, y0, x1, y1;
	};

	gs_effect_t *solid_ = nullptr;
	gs_eparam_t *color_param_ = nullptr;
	gs_technique_t *tech_ = nullptr;
	bool linear_srgb_ = false;

	std::array<Quad, kMaxQuadsPerBatch> quads_{};
	size_t count_ = 0;
	ColorRgba active_color_{};
};

struct MonitorSource {
	obs_source_t *source = nullptr;

	std::mutex config_mutex;
	uint32_t width = kDefaultWidth;
	uint32_t height = kDefaultHeight;
	std::string target_filter;
	uint64_t stale_timeout_ns = static_cast<uint64_t>(kDefaultStaleTimeoutMs) * 1000000ULL;

	// Only touched on the graphics / tick thread.
	float pulse_phase = 0.0f;
};

void draw_meter(HudRenderer &hud, float x, float y, float w, float h, float ratio, const ColorRgba &fill_col,
		const std::string &label, const std::string &value_text, float font_scale)
{
	hud.text(x, y, font_scale, label, kColTextDim, 14);
	const float val_w = static_cast<float>(value_text.size()) * 6.0f * font_scale;
	hud.text(std::max(x, x + w - val_w), y, font_scale, value_text, kColText, 16);

	const float bar_y = y + 9.0f * font_scale;
	const float bar_h = std::max(4.0f, h - 9.0f * font_scale);
	hud.rect(x, bar_y, w, bar_h, kColMeterBg);
	const float clamped = std::clamp(ratio, 0.0f, 1.0f);
	if (clamped > 0.0f)
		hud.rect(x, bar_y, w * clamped, bar_h, fill_col);
}

void draw_filter_tile(HudRenderer &hud, float x, float y, float w, float h, const FilterSafetySnapshot &s,
		      bool pulse_high)
{
	const SafetySeverity sev = safety_state_severity(s.state);
	const ColorRgba state_col = severity_color(sev, pulse_high);

	hud.rect(x, y, w, h, kColCard);
	hud.outline(x, y, w, h, 1.5f, sev == SafetySeverity::Critical ? state_col : kColCardBorder);

	// Left status accent stripe.
	const float stripe_w = std::max(6.0f, w * 0.022f);
	hud.rect(x, y, stripe_w, h, state_col);

	const float pad = std::clamp(h * 0.06f, 6.0f, 14.0f);
	const float inner_x = x + stripe_w + pad;
	const float inner_w = std::max(10.0f, w - stripe_w - 2.0f * pad);
	const float font_sm = std::clamp(h / 115.0f, 1.0f, 2.5f);
	const float font_md = std::clamp(h / 90.0f, 1.2f, 3.0f);

	// Header: instance name + status badge.
	const std::string badge = safety_state_label(s.state);
	const float badge_pad_x = 4.0f * font_sm;
	const float badge_w = static_cast<float>(badge.size()) * 6.0f * font_sm + 2.0f * badge_pad_x;
	const float badge_h = 7.0f * font_sm + 6.0f;
	const float badge_x = std::max(inner_x, inner_x + inner_w - badge_w);

	const size_t max_name_chars =
		static_cast<size_t>(std::max(4.0f, (badge_x - inner_x - pad) / (6.0f * font_md)));
	hud.text(inner_x, y + pad, font_md, s.instance_name, kColText, max_name_chars);

	hud.rect(badge_x, y + pad - 2.0f, badge_w, badge_h, state_col);
	hud.text(badge_x + badge_pad_x, y + pad + 1.0f, font_sm, badge, kColText, 20);

	// Scenario mode, resolution & mask status line.
	const std::string mode_str = s.scenario_label.empty() ? "FACE MASK" : s.scenario_label;
	char meta_buf[96];
	std::snprintf(meta_buf, sizeof(meta_buf), "%s  %uX%u  F:%u  %s", mode_str.c_str(), s.frame_width,
		      s.frame_height, s.face_count,
		      (s.flags & kSafetyFlagModelMissing) ? "MODEL ERR" : (s.mask_active ? "MASK ON" : "MASK IDLE"));
	const float meta_y = y + pad + 10.0f * font_md;
	hud.text(inner_x, meta_y, font_sm, meta_buf, kColTextDim, 48);

	// 8 status flag LEDs: LCK, PAN, INT, POS, MOT, FCL, EDG, ZON.
	struct LedSpec {
		const char *label;
		uint32_t flag;
		ColorRgba active_color;
	};
	const LedSpec leds[8] = {
		{"LCK", kSafetyFlagLocked, kColSafe},
		{"PAN", kSafetyFlagPanic, kColCrit},
		{"INT", kSafetyFlagIntrusionLatched, kColCrit},
		{"POS", kSafetyFlagPoseFallback, kColWarn},
		{"MOT", kSafetyFlagMotionTrip, kColCrit},
		{"FCL", kSafetyFlagFailClosed | kSafetyFlagModelMissing, kColCrit},
		{"EDG", kSafetyFlagEdgeWarning, kColWarn},
		{"ZON", kSafetyFlagStaticZones, kColAccent},
	};
	const float led_y = meta_y + 10.0f * font_sm;
	const float led_gap = 3.0f;
	const float led_w = std::max(10.0f, (inner_w - 7.0f * led_gap) / 8.0f);
	const float led_h = std::max(12.0f, 7.0f * font_sm + 6.0f);
	for (int i = 0; i < 8; ++i) {
		const float lx = inner_x + static_cast<float>(i) * (led_w + led_gap);
		const bool lit = (s.flags & leds[i].flag) != 0u && s.state != SafetyState::Offline;
		hud.rect(lx, led_y, led_w, led_h, lit ? leds[i].active_color : kColLedOff);
		hud.text(lx + 2.0f, led_y + 3.0f, font_sm, leds[i].label, lit ? kColText : kColTextDim, 3);
	}

	// Telemetry meters stacked cleanly in the remaining vertical space.
	const float meters_top = led_y + led_h + pad;
	const float avail_h = std::max(24.0f, (y + h - pad) - meters_top);
	const float meter_gap = std::clamp(avail_h * 0.08f, 3.0f, 8.0f);
	const float meter_h = std::max(10.0f, (avail_h - 2.0f * meter_gap) / 3.0f);

	char inf_buf[32];
	std::snprintf(inf_buf, sizeof(inf_buf), "%.1fMS", static_cast<double>(s.inference_ms));
	const ColorRgba inf_col =
		s.inference_ms > 20.0f ? kColCrit : (s.inference_ms > 10.0f ? kColWarn : kColSafe);
	draw_meter(hud, inner_x, meters_top, inner_w, meter_h, s.inference_ms / 33.3f, inf_col, "INFER", inf_buf,
		   font_sm);

	char delay_buf[48];
	std::snprintf(delay_buf, sizeof(delay_buf), "%.0fMS (%u%%)%s", static_cast<double>(s.effective_delay_ms),
		      static_cast<unsigned>(std::lround(s.ring_fill_ratio * 100.0f)),
		      (s.flags & kSafetyFlagVramClamped) ? " CAP" : "");
	const ColorRgba ring_col = (s.flags & kSafetyFlagVramClamped) ? kColWarn : kColAccent;
	draw_meter(hud, inner_x, meters_top + meter_h + meter_gap, inner_w, meter_h, s.ring_fill_ratio, ring_col,
		   "RING", delay_buf, font_sm);

	char mot_buf[32];
	std::snprintf(mot_buf, sizeof(mot_buf), "%.0f%%", static_cast<double>(s.motion_diff * 100.0f));
	const ColorRgba mot_col = (s.flags & kSafetyFlagMotionTrip) ? kColCrit : kColSafe;
	draw_meter(hud, inner_x, meters_top + 2.0f * (meter_h + meter_gap), inner_w, meter_h,
		   std::min(1.0f, s.motion_diff * 4.0f), mot_col, "MOTION", mot_buf, font_sm);
}

// ---- obs_source_info callbacks ----

const char *monitor_get_name(void *)
{
	return obs_module_text("SafetyMonitor");
}

uint32_t monitor_get_width(void *data)
{
	auto *m = static_cast<MonitorSource *>(data);
	std::lock_guard<std::mutex> lock(m->config_mutex);
	return m->width;
}

uint32_t monitor_get_height(void *data)
{
	auto *m = static_cast<MonitorSource *>(data);
	std::lock_guard<std::mutex> lock(m->config_mutex);
	return m->height;
}

void monitor_update(void *data, obs_data_t *settings)
{
	auto *m = static_cast<MonitorSource *>(data);
	const uint32_t w = static_cast<uint32_t>(
		std::clamp<long long>(obs_data_get_int(settings, "width"), kMinWidth, kMaxWidth));
	const uint32_t h = static_cast<uint32_t>(
		std::clamp<long long>(obs_data_get_int(settings, "height"), kMinHeight, kMaxHeight));
	const uint32_t stale_ms = static_cast<uint32_t>(
		std::clamp<long long>(obs_data_get_int(settings, "stale_timeout_ms"), 500, 10000));
	const char *target = obs_data_get_string(settings, "target_filter");

	std::lock_guard<std::mutex> lock(m->config_mutex);
	m->width = w;
	m->height = h;
	m->stale_timeout_ns = static_cast<uint64_t>(stale_ms) * 1000000ULL;
	m->target_filter = target ? target : "";
}

void *monitor_create(obs_data_t *settings, obs_source_t *source)
{
	auto *m = new MonitorSource();
	m->source = source;
	monitor_update(m, settings);
	return m;
}

void monitor_destroy(void *data)
{
	delete static_cast<MonitorSource *>(data);
}

void monitor_tick(void *data, float seconds)
{
	auto *m = static_cast<MonitorSource *>(data);
	m->pulse_phase += seconds;
	if (m->pulse_phase > 1000.0f)
		m->pulse_phase = std::fmod(m->pulse_phase, 1.0f);
}

void monitor_render(void *data, gs_effect_t *effect)
{
	UNUSED_PARAMETER(effect);

	auto *m = static_cast<MonitorSource *>(data);

	uint32_t width = kDefaultWidth;
	uint32_t height = kDefaultHeight;
	std::string target_filter;
	uint64_t stale_timeout_ns = SafetyMonitorHub::kDefaultStaleTimeoutNs;
	{
		std::lock_guard<std::mutex> lock(m->config_mutex);
		width = m->width;
		height = m->height;
		target_filter = m->target_filter;
		stale_timeout_ns = m->stale_timeout_ns;
	}

	gs_effect_t *solid = obs_get_base_effect(OBS_EFFECT_SOLID);
	if (!solid)
		return;
	gs_eparam_t *color_param = gs_effect_get_param_by_name(solid, "color");
	gs_technique_t *tech = gs_effect_get_technique(solid, "Solid");
	if (!color_param || !tech)
		return;

	const uint64_t now_ns = os_gettime_ns();
	std::vector<FilterSafetySnapshot> snapshots;
	if (!target_filter.empty()) {
		FilterSafetySnapshot single;
		if (SafetyMonitorHub::instance().snapshot_one(target_filter, single, now_ns, stale_timeout_ns))
			snapshots.push_back(std::move(single));
	} else {
		snapshots = SafetyMonitorHub::instance().snapshot_all(now_ns, stale_timeout_ns);
	}

	const SafetySeverity overall = SafetyMonitorHub::overall_severity(snapshots);
	const bool pulse_high = std::fmod(m->pulse_phase, 0.7f) < 0.35f;

	const bool linear_srgb = gs_get_linear_srgb();
	const bool prev_srgb = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(linear_srgb);

	gs_blend_state_push();
	gs_blend_function(GS_BLEND_SRCALPHA, GS_BLEND_INVSRCALPHA);

	{
		HudRenderer hud(solid, color_param, tech, linear_srgb);

		const float fw = static_cast<float>(width);
		const float fh = static_cast<float>(height);
		hud.rect(0.0f, 0.0f, fw, fh, kColBg);

		// Master status banner.
		const float banner_h = std::clamp(fh * 0.14f, 32.0f, 64.0f);
		const ColorRgba banner_col = severity_color(overall, pulse_high);
		hud.rect(0.0f, 0.0f, fw, banner_h, banner_col);

		const float banner_font = std::clamp(banner_h / 18.0f, 1.5f, 3.5f);
		const char *overall_str = "OFFLINE";
		if (overall == SafetySeverity::Safe)
			overall_str = "SAFE";
		else if (overall == SafetySeverity::Warning)
			overall_str = "WARNING";
		else if (overall == SafetySeverity::Critical)
			overall_str = "CRITICAL";

		char header_buf[96];
		std::snprintf(header_buf, sizeof(header_buf), "FACE DEFACE MONITOR  [%s]", overall_str);
		const float text_y = (banner_h - 7.0f * banner_font) * 0.5f;
		hud.text(12.0f, text_y, banner_font, header_buf, kColText, 48);

		// Content area below banner.
		const float margin = std::clamp(fh * 0.03f, 8.0f, 16.0f);
		const float body_x = margin;
		const float body_y = banner_h + margin;
		const float body_w = std::max(20.0f, fw - 2.0f * margin);
		const float body_h = std::max(20.0f, fh - banner_h - 2.0f * margin);

		if (snapshots.empty()) {
			hud.rect(body_x, body_y, body_w, body_h, kColCard);
			hud.outline(body_x, body_y, body_w, body_h, 1.5f, kColCardBorder);
			const float msg_scale = std::clamp(fw / 280.0f, 1.5f, 3.0f);
			hud.text(body_x + 16.0f, body_y + body_h * 0.38f, msg_scale,
				 target_filter.empty() ? "NO ACTIVE FILTERS REPORTING" : "TARGET FILTER OFFLINE",
				 kColText, 36);
			hud.text(body_x + 16.0f, body_y + body_h * 0.56f, msg_scale * 0.8f,
				 "STATUS HUD ONLY - NO CAMERA VIDEO", kColTextDim, 40);
		} else {
			const size_t shown = std::min<size_t>(snapshots.size(), 4);
			const size_t cols = shown == 1 ? 1 : 2;
			const size_t rows = shown <= 2 ? 1 : 2;
			const float gap = margin;
			const float tile_w = (body_w - static_cast<float>(cols - 1) * gap) / static_cast<float>(cols);
			const float tile_h = (body_h - static_cast<float>(rows - 1) * gap) / static_cast<float>(rows);

			for (size_t i = 0; i < shown; ++i) {
				const size_t col = i % cols;
				const size_t row = i / cols;
				const float tx = body_x + static_cast<float>(col) * (tile_w + gap);
				const float ty = body_y + static_cast<float>(row) * (tile_h + gap);
				draw_filter_tile(hud, tx, ty, tile_w, tile_h, snapshots[i], pulse_high);
			}
		}
	}

	gs_blend_state_pop();
	gs_enable_framebuffer_srgb(prev_srgb);
}

obs_properties_t *monitor_properties(void *)
{
	obs_properties_t *props = obs_properties_create();
	obs_properties_add_int(props, "width", obs_module_text("SafetyMonitor.Width"), kMinWidth, kMaxWidth, 16);
	obs_properties_add_int(props, "height", obs_module_text("SafetyMonitor.Height"), kMinHeight, kMaxHeight, 16);

	obs_property_t *filter_list =
		obs_properties_add_list(props, "target_filter", obs_module_text("SafetyMonitor.TargetFilter"),
					OBS_COMBO_TYPE_EDITABLE, OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(filter_list, obs_module_text("SafetyMonitor.AllFilters"), "");
	for (const FilterSafetySnapshot &s : SafetyMonitorHub::instance().snapshot_all())
		obs_property_list_add_string(filter_list, s.instance_name.c_str(), s.instance_name.c_str());

	obs_property_int_set_suffix(obs_properties_add_int_slider(props, "stale_timeout_ms",
								  obs_module_text("SafetyMonitor.StaleTimeout"), 500,
								  10000, 250),
				    " ms");
	return props;
}

void monitor_defaults(obs_data_t *settings)
{
	obs_data_set_default_int(settings, "width", kDefaultWidth);
	obs_data_set_default_int(settings, "height", kDefaultHeight);
	obs_data_set_default_string(settings, "target_filter", "");
	obs_data_set_default_int(settings, "stale_timeout_ms", kDefaultStaleTimeoutMs);
}

obs_source_info make_safety_monitor_info()
{
	obs_source_info info = {};
	info.id = "obs_face_deface_monitor";
	info.type = OBS_SOURCE_TYPE_INPUT;
	info.output_flags = OBS_SOURCE_VIDEO | OBS_SOURCE_CUSTOM_DRAW | OBS_SOURCE_SRGB;
	info.get_name = monitor_get_name;
	info.create = monitor_create;
	info.destroy = monitor_destroy;
	info.update = monitor_update;
	info.get_width = monitor_get_width;
	info.get_height = monitor_get_height;
	info.get_defaults = monitor_defaults;
	info.get_properties = monitor_properties;
	info.video_tick = monitor_tick;
	info.video_render = monitor_render;
	return info;
}

} // namespace

obs_source_info safety_monitor_source_info = make_safety_monitor_info();
