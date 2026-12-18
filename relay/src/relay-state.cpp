#include "relay-state.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <io.h>
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace relay {
namespace {

std::string to_lower_copy(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (char c : s)
		out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
	return out;
}

std::string trim_copy(std::string_view s)
{
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
		s.remove_prefix(1);
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
		s.remove_suffix(1);
	return std::string(s);
}

std::string fmt_float(double v, int prec = 3)
{
	if (!std::isfinite(v))
		v = 0.0;
	char buf[48];
	std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
	return std::string(buf);
}

const char *cover_all_style_name(CoverAllStyle style)
{
	switch (style) {
	case CoverAllStyle::FastBlur:
		return "fast_blur";
	case CoverAllStyle::Solid:
	default:
		return "solid";
	}
}

bool parse_cover_all_style(std::string_view text, CoverAllStyle &out)
{
	const std::string lower = to_lower_copy(trim_copy(text));
	if (lower == "solid") {
		out = CoverAllStyle::Solid;
		return true;
	}
	if (lower == "fast_blur" || lower == "fast-blur" || lower == "blur") {
		out = CoverAllStyle::FastBlur;
		return true;
	}
	return false;
}

std::string format_rgba_hex(const RgbaColor &c)
{
	char buf[16];
	std::snprintf(buf, sizeof(buf), "#%02x%02x%02x%02x", c.r, c.g, c.b, c.a);
	return std::string(buf);
}

int hex_nibble(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return 10 + (c - 'a');
	if (c >= 'A' && c <= 'F')
		return 10 + (c - 'A');
	return -1;
}

bool parse_rgba_hex(std::string_view text, RgbaColor &out)
{
	std::string s = trim_copy(text);
	if (!s.empty() && s.front() == '#')
		s.erase(s.begin());
	if (s.size() != 6 && s.size() != 8)
		return false;
	auto byte_at = [&](size_t idx, uint8_t &dst) -> bool {
		const int hi = hex_nibble(s[idx]);
		const int lo = hex_nibble(s[idx + 1]);
		if (hi < 0 || lo < 0)
			return false;
		dst = static_cast<uint8_t>((hi << 4) | lo);
		return true;
	};
	RgbaColor tmp{};
	if (!byte_at(0, tmp.r) || !byte_at(2, tmp.g) || !byte_at(4, tmp.b))
		return false;
	if (s.size() == 8) {
		if (!byte_at(6, tmp.a))
			return false;
	} else {
		tmp.a = 255;
	}
	out = tmp;
	return true;
}

bool parse_bool_val(std::string_view text, bool &out)
{
	const std::string lower = to_lower_copy(trim_copy(text));
	if (lower == "true" || lower == "1") {
		out = true;
		return true;
	}
	if (lower == "false" || lower == "0") {
		out = false;
		return true;
	}
	return false;
}

bool parse_float_val(std::string_view text, float &out)
{
	const std::string s = trim_copy(text);
	if (s.empty())
		return false;
	char *end = nullptr;
	const float v = std::strtof(s.c_str(), &end);
	if (end == s.c_str() || *end != '\0' || !std::isfinite(v))
		return false;
	out = v;
	return true;
}

bool parse_uint_val(std::string_view text, uint32_t &out)
{
	const std::string s = trim_copy(text);
	if (s.empty())
		return false;
	char *end = nullptr;
	const long long v = std::strtoll(s.c_str(), &end, 10);
	if (end == s.c_str() || *end != '\0' || v < 0)
		return false;
	out = static_cast<uint32_t>(std::min<long long>(v, 1000000LL));
	return true;
}

// Strict flat JSON object parser that rejects truncated or malformed JSON.
bool parse_strict_flat_json(std::string_view body, std::map<std::string, std::string> &out, std::string &error)
{
	out.clear();
	size_t i = 0;
	const size_t n = body.size();

	auto skip_ws = [&]() {
		while (i < n && std::isspace(static_cast<unsigned char>(body[i])))
			++i;
	};
	auto read_quoted = [&](std::string &res) -> bool {
		if (i >= n || body[i] != '"')
			return false;
		++i;
		res.clear();
		while (i < n) {
			const char c = body[i++];
			if (c == '"')
				return true;
			if (c == '\\') {
				if (i >= n)
					return false;
				const char esc = body[i++];
				switch (esc) {
				case '"':
				case '\\':
				case '/':
					res.push_back(esc);
					break;
				case 'n':
					res.push_back('\n');
					break;
				case 'r':
					res.push_back('\r');
					break;
				case 't':
					res.push_back('\t');
					break;
				default:
					res.push_back(esc);
					break;
				}
			} else if (static_cast<unsigned char>(c) < 0x20) {
				return false;
			} else {
				res.push_back(c);
			}
		}
		return false;
	};

	skip_ws();
	if (i >= n || body[i] != '{') {
		error = "State JSON must start with '{'";
		return false;
	}
	++i;

	skip_ws();
	if (i < n && body[i] == '}') {
		++i;
		skip_ws();
		if (i != n) {
			error = "Unexpected trailing characters after '}'";
			return false;
		}
		return true;
	}

	while (i < n) {
		skip_ws();
		std::string key;
		if (!read_quoted(key)) {
			error = "Expected quoted key in state JSON";
			return false;
		}
		skip_ws();
		if (i >= n || body[i] != ':') {
			error = "Expected ':' after key '" + key + "'";
			return false;
		}
		++i;
		skip_ws();
		if (i >= n) {
			error = "Unexpected end of state JSON after ':'";
			return false;
		}

		std::string val;
		if (body[i] == '"') {
			if (!read_quoted(val)) {
				error = "Unterminated string value for key '" + key + "'";
				return false;
			}
		} else if (body[i] == '{' || body[i] == '[') {
			error = "Unsupported nested JSON value for key '" + key + "'";
			return false;
		} else {
			const size_t start = i;
			while (i < n && body[i] != ',' && body[i] != '}' &&
			       !std::isspace(static_cast<unsigned char>(body[i]))) {
				++i;
			}
			val = std::string(body.substr(start, i - start));
			if (val.empty()) {
				error = "Empty value for key '" + key + "'";
				return false;
			}
		}
		out[to_lower_copy(key)] = val;

		skip_ws();
		if (i >= n) {
			error = "Unterminated state JSON object (missing '}')";
			return false;
		}
		if (body[i] == ',') {
			++i;
			continue;
		}
		if (body[i] == '}') {
			++i;
			skip_ws();
			if (i != n) {
				error = "Unexpected trailing characters after '}'";
				return false;
			}
			return true;
		}
		error = "Expected ',' or '}' in state JSON";
		return false;
	}

	error = "Unterminated state JSON object";
	return false;
}

std::atomic<uint64_t> g_tmp_counter{0};

std::string make_temp_sibling_path(const std::string &target_path)
{
#ifdef _WIN32
	const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
	const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
	const uint64_t seq = g_tmp_counter.fetch_add(1, std::memory_order_relaxed);
	return target_path + ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
}

} // namespace

std::string serialize_persisted_state(const PersistedState &state)
{
	const LiveConfig &cfg = state.config;
	std::ostringstream os;
	os << "{\n"
	   << "  \"version\": 1,\n"
	   << "  \"panic\": " << (state.panic ? "true" : "false") << ",\n"
	   << "  \"confidence\": " << fmt_float(cfg.confidence, 3) << ",\n"
	   << "  \"mask_type\": \"" << mask_style_name(cfg.mask_type) << "\",\n"
	   << "  \"strength\": " << fmt_float(cfg.strength, 3) << ",\n"
	   << "  \"mask_scale\": " << fmt_float(cfg.mask_scale, 3) << ",\n"
	   << "  \"adaptive_floor\": " << (cfg.adaptive_floor ? "true" : "false") << ",\n"
	   << "  \"hold_ms\": " << cfg.hold_ms << ",\n"
	   << "  \"coast_ms\": " << cfg.coast_ms << ",\n"
	   << "  \"coast_damping\": " << fmt_float(cfg.coast_damping, 3) << ",\n"
	   << "  \"motion_tripwire\": " << (cfg.motion_tripwire ? "true" : "false") << ",\n"
	   << "  \"motion_threshold\": " << fmt_float(cfg.motion_threshold, 3) << ",\n"
	   << "  \"motion_recovery_frames\": " << cfg.motion_recovery_frames << ",\n"
	   << "  \"crowd_mode\": " << (cfg.crowd_mode ? "true" : "false") << ",\n"
	   << "  \"cover_all_style\": \"" << cover_all_style_name(cfg.cover_all_style) << "\",\n"
	   << "  \"solid_color\": \"" << format_rgba_hex(cfg.solid_color) << "\",\n"
	   << "  \"panic_color\": \"" << format_rgba_hex(cfg.panic_color) << "\",\n"
	   << "  \"blur_text\": " << (cfg.blur_text ? "true" : "false") << ",\n"
	   << "  \"text_threshold\": " << fmt_float(cfg.text_threshold, 3) << ",\n"
	   << "  \"text_mask_padding\": " << fmt_float(cfg.text_mask_padding, 3) << ",\n"
	   << "  \"text_stride\": " << cfg.text_stride << "\n"
	   << "}\n";
	return os.str();
}

bool parse_persisted_state(std::string_view json, PersistedState &in_out, std::string &error)
{
	std::map<std::string, std::string> fields;
	if (!parse_strict_flat_json(json, fields, error))
		return false;

	PersistedState tmp = in_out;
	for (const auto &kv : fields) {
		const std::string &k = kv.first;
		const std::string &v = kv.second;
		if (k == "version") {
			uint32_t ver = 0;
			if (!parse_uint_val(v, ver) || ver == 0) {
				error = "Invalid state version: " + v;
				return false;
			}
		} else if (k == "panic") {
			if (!parse_bool_val(v, tmp.panic)) {
				error = "Invalid boolean for 'panic': " + v;
				return false;
			}
		} else if (k == "confidence") {
			if (!parse_float_val(v, tmp.config.confidence)) {
				error = "Invalid float for 'confidence': " + v;
				return false;
			}
		} else if (k == "mask_type" || k == "mask-type") {
			if (!parse_mask_style(v, tmp.config.mask_type)) {
				error = "Invalid 'mask_type': " + v;
				return false;
			}
		} else if (k == "strength") {
			if (!parse_float_val(v, tmp.config.strength)) {
				error = "Invalid float for 'strength': " + v;
				return false;
			}
		} else if (k == "mask_scale" || k == "mask-scale") {
			if (!parse_float_val(v, tmp.config.mask_scale)) {
				error = "Invalid float for 'mask_scale': " + v;
				return false;
			}
		} else if (k == "adaptive_floor") {
			if (!parse_bool_val(v, tmp.config.adaptive_floor)) {
				error = "Invalid boolean for 'adaptive_floor': " + v;
				return false;
			}
		} else if (k == "hold_ms" || k == "hold-ms") {
			if (!parse_uint_val(v, tmp.config.hold_ms)) {
				error = "Invalid uint for 'hold_ms': " + v;
				return false;
			}
		} else if (k == "coast_ms" || k == "coast-ms") {
			if (!parse_uint_val(v, tmp.config.coast_ms)) {
				error = "Invalid uint for 'coast_ms': " + v;
				return false;
			}
		} else if (k == "coast_damping" || k == "coast-damping") {
			if (!parse_float_val(v, tmp.config.coast_damping)) {
				error = "Invalid float for 'coast_damping': " + v;
				return false;
			}
		} else if (k == "motion_tripwire" || k == "motion-tripwire") {
			if (!parse_bool_val(v, tmp.config.motion_tripwire)) {
				error = "Invalid boolean for 'motion_tripwire': " + v;
				return false;
			}
		} else if (k == "motion_threshold") {
			if (!parse_float_val(v, tmp.config.motion_threshold)) {
				error = "Invalid float for 'motion_threshold': " + v;
				return false;
			}
		} else if (k == "motion_recovery_frames") {
			if (!parse_uint_val(v, tmp.config.motion_recovery_frames)) {
				error = "Invalid uint for 'motion_recovery_frames': " + v;
				return false;
			}
		} else if (k == "crowd_mode" || k == "crowd-mode") {
			if (!parse_bool_val(v, tmp.config.crowd_mode)) {
				error = "Invalid boolean for 'crowd_mode': " + v;
				return false;
			}
		} else if (k == "cover_all_style") {
			if (!parse_cover_all_style(v, tmp.config.cover_all_style)) {
				error = "Invalid 'cover_all_style': " + v;
				return false;
			}
		} else if (k == "solid_color") {
			if (!parse_rgba_hex(v, tmp.config.solid_color)) {
				error = "Invalid 'solid_color': " + v;
				return false;
			}
		} else if (k == "panic_color") {
			if (!parse_rgba_hex(v, tmp.config.panic_color)) {
				error = "Invalid 'panic_color': " + v;
				return false;
			}
		} else if (k == "blur_text" || k == "blur-text") {
			if (!parse_bool_val(v, tmp.config.blur_text)) {
				error = "Invalid boolean for 'blur_text': " + v;
				return false;
			}
		} else if (k == "text_threshold" || k == "text-threshold") {
			if (!parse_float_val(v, tmp.config.text_threshold)) {
				error = "Invalid float for 'text_threshold': " + v;
				return false;
			}
		} else if (k == "text_mask_padding" || k == "text-mask-padding") {
			if (!parse_float_val(v, tmp.config.text_mask_padding)) {
				error = "Invalid float for 'text_mask_padding': " + v;
				return false;
			}
		} else if (k == "text_stride" || k == "text-stride") {
			if (!parse_uint_val(v, tmp.config.text_stride)) {
				error = "Invalid uint for 'text_stride': " + v;
				return false;
			}
		}
		// Unknown fields are ignored for forward compatibility.
	}

	in_out = tmp;
	return true;
}

StateLoadResult load_state_file(const std::string &path, PersistedState &in_out, std::string &error)
{
	if (path.empty()) {
		error = "State file path is empty";
		return StateLoadResult::NotFound;
	}

	std::error_code ec;
	if (!std::filesystem::exists(path, ec)) {
		if (ec) {
			error = "Failed to stat state file: " + ec.message();
			return StateLoadResult::CorruptOrIoError;
		}
		return StateLoadResult::NotFound;
	}

	std::ifstream ifs(path, std::ios::in | std::ios::binary);
	if (!ifs) {
		error = "Failed to open state file for reading: " + path;
		return StateLoadResult::CorruptOrIoError;
	}

	std::ostringstream ss;
	ss << ifs.rdbuf();
	if (ifs.bad()) {
		error = "Failed to read state file: " + path;
		return StateLoadResult::CorruptOrIoError;
	}

	if (!parse_persisted_state(ss.str(), in_out, error))
		return StateLoadResult::CorruptOrIoError;

	return StateLoadResult::Loaded;
}

bool save_state_file_atomic(const std::string &path, const PersistedState &state, std::string &error)
{
	if (path.empty()) {
		error = "State file path is empty";
		return false;
	}

	const std::filesystem::path target_fs(path);
	const std::filesystem::path parent = target_fs.parent_path();
	if (!parent.empty()) {
		std::error_code ec;
		std::filesystem::create_directories(parent, ec);
		if (ec) {
			error = "Failed to create state directory '" + parent.string() + "': " + ec.message();
			return false;
		}
	}

	const std::string payload = serialize_persisted_state(state);
	const std::string tmp_path = make_temp_sibling_path(path);

	auto cleanup_tmp = [&]() {
		std::error_code ec;
		std::filesystem::remove(tmp_path, ec);
	};

	FILE *fp = std::fopen(tmp_path.c_str(), "wb");
	if (!fp) {
		error = "Failed to open temp state file '" + tmp_path + "': " + std::strerror(errno);
		return false;
	}

	const size_t written = std::fwrite(payload.data(), 1, payload.size(), fp);
	if (written != payload.size() || std::fflush(fp) != 0) {
		error = "Failed to write temp state file '" + tmp_path + "': " + std::strerror(errno);
		std::fclose(fp);
		cleanup_tmp();
		return false;
	}

#ifdef _WIN32
	const int fd = _fileno(fp);
	if (fd >= 0)
		(void)_commit(fd);
#else
	const int fd = ::fileno(fp);
	if (fd >= 0 && ::fsync(fd) != 0) {
		// Some virtual filesystems (e.g. tmpfs or FUSE) may return EINVAL; ignore only EINVAL.
		if (errno != EINVAL) {
			error = "fsync() failed on temp state file '" + tmp_path + "': " + std::strerror(errno);
			std::fclose(fp);
			cleanup_tmp();
			return false;
		}
	}
#endif

	if (std::fclose(fp) != 0) {
		error = "Failed to close temp state file '" + tmp_path + "': " + std::strerror(errno);
		cleanup_tmp();
		return false;
	}

#ifdef _WIN32
	if (!MoveFileExA(tmp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
		error = "MoveFileExA failed replacing '" + path + "' (err=" + std::to_string(GetLastError()) + ")";
		cleanup_tmp();
		return false;
	}
#else
	if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
		error = "rename() failed replacing '" + path + "': " + std::strerror(errno);
		cleanup_tmp();
		return false;
	}
#endif

	return true;
}

} // namespace relay
