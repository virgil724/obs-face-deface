/*
 * Privacy Safety Monitor Hub and companion OBS status HUD source.
 *
 * `SafetyMonitorHub` is a thread-safe, OBS-free telemetry registry mapping each
 * filter instance name to its live privacy safety state. It can be called from
 * `face-deface-filter.cpp` and tested independently of libobs.
 *
 * `safety_monitor_source_info` (implemented in `safety-monitor.cpp`) exposes a
 * pure libobs companion video source ("obs_face_deface_monitor") designed for
 * an OBS Windowed Projector on a second monitor. It renders a graphical color-
 * coded status HUD and NEVER accesses or outputs raw camera video.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

struct obs_source_info;

enum class SafetySeverity : uint8_t {
	Offline = 0,
	Safe = 1,
	Warning = 2,
	Critical = 3,
};

enum class SafetyState : uint8_t {
	Offline = 0,
	Locked = 1,
	EdgeWarning = 2,
	LowConfidence = 3,
	MotionTrip = 4,
	FailClosed = 5,
	Panic = 6,
	Unmasked = 7,
	IntrusionLatched = 8,
	PoseFallback = 9,
};

enum SafetyFlag : uint32_t {
	kSafetyFlagNone = 0u,
	kSafetyFlagLocked = 1u << 0,
	kSafetyFlagUnmasked = 1u << 1,
	kSafetyFlagFailClosed = 1u << 2,
	kSafetyFlagPanic = 1u << 3,
	kSafetyFlagMotionTrip = 1u << 4,
	kSafetyFlagLowConfidence = 1u << 5,
	kSafetyFlagEdgeWarning = 1u << 6,
	kSafetyFlagVramClamped = 1u << 7,
	kSafetyFlagStaticZones = 1u << 8,
	kSafetyFlagIntrusionLatched = 1u << 9,
	kSafetyFlagPoseFallback = 1u << 10,
	kSafetyFlagModelMissing = 1u << 11,
};

struct FilterSafetySnapshot {
	std::string instance_name;
	std::string scenario_label = "FACE MASK";
	SafetyState state = SafetyState::Offline;
	uint32_t flags = kSafetyFlagNone;
	uint32_t face_count = 0;
	float effective_delay_ms = 0.0f;
	float inference_ms = 0.0f;
	float ring_fill_ratio = 0.0f; // [0, 1]
	float min_confidence = 0.0f;  // [0, 1]
	float motion_diff = 0.0f;     // [0, 1]
	uint32_t frame_width = 0;
	uint32_t frame_height = 0;
	bool mask_active = false;
	uint64_t updated_ns = 0;
};

inline SafetyState compute_safety_state(uint32_t flags)
{
	if ((flags & kSafetyFlagUnmasked) != 0u)
		return SafetyState::Unmasked;
	if ((flags & kSafetyFlagPanic) != 0u)
		return SafetyState::Panic;
	if ((flags & kSafetyFlagIntrusionLatched) != 0u)
		return SafetyState::IntrusionLatched;
	if ((flags & (kSafetyFlagFailClosed | kSafetyFlagModelMissing)) != 0u)
		return SafetyState::FailClosed;
	if ((flags & kSafetyFlagMotionTrip) != 0u)
		return SafetyState::MotionTrip;
	if ((flags & kSafetyFlagPoseFallback) != 0u)
		return SafetyState::PoseFallback;
	if ((flags & kSafetyFlagLowConfidence) != 0u)
		return SafetyState::LowConfidence;
	if ((flags & kSafetyFlagEdgeWarning) != 0u)
		return SafetyState::EdgeWarning;
	if ((flags & kSafetyFlagLocked) != 0u)
		return SafetyState::Locked;
	return SafetyState::Offline;
}

inline SafetySeverity safety_state_severity(SafetyState state)
{
	switch (state) {
	case SafetyState::Locked:
		return SafetySeverity::Safe;
	case SafetyState::EdgeWarning:
	case SafetyState::LowConfidence:
	case SafetyState::PoseFallback:
		return SafetySeverity::Warning;
	case SafetyState::MotionTrip:
	case SafetyState::FailClosed:
	case SafetyState::IntrusionLatched:
	case SafetyState::Panic:
	case SafetyState::Unmasked:
		return SafetySeverity::Critical;
	case SafetyState::Offline:
	default:
		return SafetySeverity::Offline;
	}
}

inline const char *safety_state_label(SafetyState state)
{
	switch (state) {
	case SafetyState::Locked:
		return "LOCKED";
	case SafetyState::EdgeWarning:
		return "EDGE WARN";
	case SafetyState::LowConfidence:
		return "LOW CONF";
	case SafetyState::PoseFallback:
		return "POSE FALLBACK";
	case SafetyState::MotionTrip:
		return "MOTION TRIP";
	case SafetyState::FailClosed:
		return "FAIL-CLOSED";
	case SafetyState::IntrusionLatched:
		return "INTRUSION LATCHED";
	case SafetyState::Panic:
		return "PANIC";
	case SafetyState::Unmasked:
		return "UNMASKED";
	case SafetyState::Offline:
	default:
		return "OFFLINE";
	}
}

class SafetyMonitorHub {
public:
	static constexpr uint64_t kDefaultStaleTimeoutNs = 2000000000ULL;

	static SafetyMonitorHub &instance()
	{
		static SafetyMonitorHub hub;
		return hub;
	}

	void publish(const FilterSafetySnapshot &snapshot)
	{
		FilterSafetySnapshot copy = snapshot;
		if (copy.instance_name.empty())
			copy.instance_name = "Face Deface";
		copy.ring_fill_ratio = std::clamp(copy.ring_fill_ratio, 0.0f, 1.0f);
		copy.min_confidence = std::clamp(copy.min_confidence, 0.0f, 1.0f);
		copy.motion_diff = std::clamp(copy.motion_diff, 0.0f, 1.0f);
		if (copy.effective_delay_ms < 0.0f)
			copy.effective_delay_ms = 0.0f;
		if (copy.inference_ms < 0.0f)
			copy.inference_ms = 0.0f;

		std::lock_guard<std::mutex> lock(mutex_);
		entries_[copy.instance_name] = std::move(copy);
	}

	void remove(const std::string &instance_name)
	{
		std::lock_guard<std::mutex> lock(mutex_);
		entries_.erase(instance_name);
	}

	void clear()
	{
		std::lock_guard<std::mutex> lock(mutex_);
		entries_.clear();
	}

	size_t instance_count() const
	{
		std::lock_guard<std::mutex> lock(mutex_);
		return entries_.size();
	}

	std::vector<FilterSafetySnapshot> snapshot_all(uint64_t now_ns = 0,
						       uint64_t stale_timeout_ns = kDefaultStaleTimeoutNs) const
	{
		std::vector<FilterSafetySnapshot> out;
		std::lock_guard<std::mutex> lock(mutex_);
		out.reserve(entries_.size());
		for (const auto &[name, entry] : entries_) {
			FilterSafetySnapshot s = entry;
			apply_staleness(s, now_ns, stale_timeout_ns);
			out.push_back(std::move(s));
		}
		return out;
	}

	bool snapshot_one(const std::string &instance_name, FilterSafetySnapshot &out, uint64_t now_ns = 0,
			  uint64_t stale_timeout_ns = kDefaultStaleTimeoutNs) const
	{
		std::lock_guard<std::mutex> lock(mutex_);
		const auto it = entries_.find(instance_name);
		if (it == entries_.end())
			return false;
		out = it->second;
		apply_staleness(out, now_ns, stale_timeout_ns);
		return true;
	}

	static SafetySeverity overall_severity(const std::vector<FilterSafetySnapshot> &snapshots)
	{
		SafetySeverity worst = SafetySeverity::Offline;
		for (const FilterSafetySnapshot &s : snapshots) {
			const SafetySeverity sev = safety_state_severity(s.state);
			if (static_cast<uint8_t>(sev) > static_cast<uint8_t>(worst))
				worst = sev;
		}
		return worst;
	}

private:
	SafetyMonitorHub() = default;

	static void apply_staleness(FilterSafetySnapshot &s, uint64_t now_ns, uint64_t stale_timeout_ns)
	{
		if (now_ns == 0 || stale_timeout_ns == 0)
			return;
		if (s.updated_ns == 0 || (now_ns > s.updated_ns && (now_ns - s.updated_ns) > stale_timeout_ns)) {
			s.state = SafetyState::Offline;
			s.mask_active = false;
		}
	}

	mutable std::mutex mutex_;
	std::map<std::string, FilterSafetySnapshot> entries_;
};

// Companion OBS video source (id: "obs_face_deface_monitor").
// Register in plugin-main.cpp via: obs_register_source(&safety_monitor_source_info);
extern struct obs_source_info safety_monitor_source_info;
