/*
 * Atomic JSON state file persistence for deface-relay.
 *
 * Persists operator Panic Blackout state and live privacy tuning parameters
 * across in-process reconnects and full process / MediaMTX restarts.
 *
 * Uses a zero-dependency flat JSON format and atomic write-temp-fsync-rename
 * so a crash or power loss mid-write can never corrupt the saved panic state.
 */

#pragma once

#include "relay-pipeline.hpp"

#include <string>
#include <string_view>

namespace relay {

struct PersistedState {
	bool panic = false;
	LiveConfig config{};
};

enum class StateLoadResult {
	Loaded,
	NotFound,
	CorruptOrIoError,
};

// Serializes `state` to a flat JSON object string.
std::string serialize_persisted_state(const PersistedState &state);

// Parses a flat JSON object into `in_out`. Only fields present in the JSON are
// updated; missing fields retain their existing values in `in_out`.
// On syntax error or corrupt/truncated input, returns false without modifying `in_out`.
bool parse_persisted_state(std::string_view json, PersistedState &in_out, std::string &error);

// Loads state from `path` into `in_out`.
// Returns Loaded on success, NotFound if the file does not exist, or
// CorruptOrIoError on read/parse failure (leaving `in_out` unchanged).
StateLoadResult load_state_file(const std::string &path, PersistedState &in_out, std::string &error);

// Atomically persists `state` to `path` via a sibling temporary file, flush/fsync,
// and atomic rename. Cleans up the temporary file on any error.
bool save_state_file_atomic(const std::string &path, const PersistedState &state, std::string &error);

} // namespace relay
