#include "onnx-scrfd-detector.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#pragma warning(push)
#pragma warning(disable : 4100 4201 4244 4324 4458 4505)
#include <dml_provider_factory.h>
#include <onnxruntime_c_api.h>
#pragma warning(pop)
#else
#include <dlfcn.h>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include <onnxruntime_c_api.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <utility>

namespace {

constexpr float kScrfdMean = 127.5f;
constexpr float kScrfdInvStd = 1.0f / 128.0f;
constexpr float kScrfdPadValue = (0.0f - kScrfdMean) * kScrfdInvStd;
constexpr std::array<int, 3> kScrfdStrides = {8, 16, 32};

// BlazeFace-compatible keypoint indices in FaceDetection::keypoints.
constexpr size_t kKpRightEye = 0;
constexpr size_t kKpLeftEye = 1;
constexpr size_t kKpNoseTip = 2;
constexpr size_t kKpMouthCenter = 3;
constexpr size_t kKpMouthRight = 4;
constexpr size_t kKpMouthLeft = 5;

#ifdef _WIN32
std::wstring to_wide(const std::string &utf8)
{
	if (utf8.empty())
		return {};
	const int length = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
	if (length <= 0)
		return {};
	std::wstring wide(static_cast<size_t>(length), L'\0');
	MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), wide.data(), length);
	return wide;
}

std::string to_utf8(const std::wstring &wide)
{
	if (wide.empty())
		return {};
	const int length = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0,
					       nullptr, nullptr);
	if (length <= 0)
		return {};
	std::string utf8(static_cast<size_t>(length), '\0');
	WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), utf8.data(), length, nullptr,
			    nullptr);
	return utf8;
}

std::wstring current_module_dir()
{
	HMODULE self = nullptr;
	if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				reinterpret_cast<LPCWSTR>(&current_module_dir), &self))
		return {};
	std::wstring path(MAX_PATH, L'\0');
	for (;;) {
		const DWORD copied = GetModuleFileNameW(self, path.data(), static_cast<DWORD>(path.size()));
		if (copied == 0)
			return {};
		if (copied < path.size()) {
			path.resize(copied);
			break;
		}
		path.resize(path.size() * 2);
	}
	return std::filesystem::path(path).parent_path().wstring();
}
#else
std::filesystem::path current_exe_dir()
{
	std::error_code ec;
	const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
	if (!ec && exe.has_parent_path())
		return exe.parent_path();
	return {};
}
#endif

int round_up_32(int v)
{
	if (v <= 32)
		return 32;
	return ((v + 31) / 32) * 32;
}

int clamp_long_side(int long_side)
{
	if (long_side <= 0)
		return 640;
	return round_up_32(std::clamp(long_side, 128, 2048));
}

struct OrtRuntime {
	const OrtApi *api = nullptr;
	OrtEnv *env = nullptr;
	uint32_t api_version = 0;
};

using OrtGetApiBaseFn = const OrtApiBase *(ORT_API_CALL *)();

std::string consume_status(const OrtApi *api, OrtStatus *status)
{
	if (!status)
		return {};
	const char *msg = api->GetErrorMessage(status);
	std::string text = msg ? msg : "unknown ONNX Runtime error";
	api->ReleaseStatus(status);
	return text;
}

// ---- Minimal bounds-checked ONNX protobuf wire helpers ----
// InsightFace's official det_10g.onnx declares dynamic input dims [1, 3, '?', '?']
// but leaves stale 640x640 static row counts ([12800, C], [3200, C], [800, C]) in
// graph.output ValueInfoProto. DirectML validates Reshape output against those
// static annotations and fails with E_INVALIDARG on non-640x640 inputs. Clearing
// dim[0] on graph.output in-memory (matching det_2.5g.onnx's [?, C] schema) enables
// full dynamic aspect-preserving inference on DirectML without altering the file on disk.

bool pb_read_varint(const uint8_t *data, size_t size, size_t &pos, uint64_t &out)
{
	out = 0;
	int shift = 0;
	while (pos < size && shift < 64) {
		const uint8_t b = data[pos++];
		out |= static_cast<uint64_t>(b & 0x7Fu) << shift;
		if ((b & 0x80u) == 0)
			return true;
		shift += 7;
	}
	return false;
}

void pb_write_varint(std::vector<uint8_t> &out, uint64_t val)
{
	while (val >= 0x80u) {
		out.push_back(static_cast<uint8_t>((val & 0x7Fu) | 0x80u));
		val >>= 7;
	}
	out.push_back(static_cast<uint8_t>(val));
}

void pb_write_bytes_field(std::vector<uint8_t> &out, uint32_t field_num, const uint8_t *payload, size_t len)
{
	pb_write_varint(out, (static_cast<uint64_t>(field_num) << 3) | 2u);
	pb_write_varint(out, len);
	if (len > 0 && payload)
		out.insert(out.end(), payload, payload + len);
}

struct PbField {
	uint32_t field_num = 0;
	uint32_t wire_type = 0;
	size_t raw_start = 0;
	size_t raw_end = 0;
	uint64_t varint_val = 0;
	size_t payload_start = 0;
	size_t payload_len = 0;
};

bool pb_parse_message(const uint8_t *data, size_t size, std::vector<PbField> &fields)
{
	fields.clear();
	size_t pos = 0;
	while (pos < size) {
		PbField f{};
		f.raw_start = pos;
		uint64_t tag = 0;
		if (!pb_read_varint(data, size, pos, tag))
			return false;
		f.field_num = static_cast<uint32_t>(tag >> 3);
		f.wire_type = static_cast<uint32_t>(tag & 7u);
		if (f.field_num == 0)
			return false;
		switch (f.wire_type) {
		case 0:
			if (!pb_read_varint(data, size, pos, f.varint_val))
				return false;
			break;
		case 1:
			if (pos + 8 > size)
				return false;
			f.payload_start = pos;
			f.payload_len = 8;
			pos += 8;
			break;
		case 2: {
			uint64_t len = 0;
			if (!pb_read_varint(data, size, pos, len) || len > size - pos)
				return false;
			f.payload_start = pos;
			f.payload_len = static_cast<size_t>(len);
			pos += f.payload_len;
			break;
		}
		case 5:
			if (pos + 4 > size)
				return false;
			f.payload_start = pos;
			f.payload_len = 4;
			pos += 4;
			break;
		default:
			return false;
		}
		f.raw_end = pos;
		fields.push_back(f);
	}
	return true;
}

bool pb_dim_has_positive_value(const uint8_t *data, size_t size, uint64_t &out_val)
{
	std::vector<PbField> df;
	if (!pb_parse_message(data, size, df))
		return false;
	for (const PbField &f : df) {
		if (f.field_num == 1 && f.wire_type == 0 && f.varint_val > 0) {
			out_val = f.varint_val;
			return true;
		}
	}
	return false;
}

bool pb_input_has_dynamic_spatial(const uint8_t *vi_data, size_t vi_size)
{
	std::vector<PbField> vf, tf, ttf, sf;
	if (!pb_parse_message(vi_data, vi_size, vf))
		return false;
	for (const PbField &f : vf) {
		if (f.field_num != 2 || f.wire_type != 2)
			continue;
		if (!pb_parse_message(vi_data + f.payload_start, f.payload_len, tf))
			return false;
		for (const PbField &t : tf) {
			if (t.field_num != 1 || t.wire_type != 2)
				continue;
			const uint8_t *tt_ptr = vi_data + f.payload_start + t.payload_start;
			if (!pb_parse_message(tt_ptr, t.payload_len, ttf))
				return false;
			for (const PbField &tt : ttf) {
				if (tt.field_num != 2 || tt.wire_type != 2)
					continue;
				const uint8_t *sh_ptr = tt_ptr + tt.payload_start;
				if (!pb_parse_message(sh_ptr, tt.payload_len, sf))
					return false;
				std::vector<PbField> dims;
				for (const PbField &s : sf) {
					if (s.field_num == 1 && s.wire_type == 2)
						dims.push_back(s);
				}
				if (dims.size() != 4)
					return false;
				uint64_t h = 0, w = 0;
				const bool h_fixed =
					pb_dim_has_positive_value(sh_ptr + dims[2].payload_start, dims[2].payload_len, h);
				const bool w_fixed =
					pb_dim_has_positive_value(sh_ptr + dims[3].payload_start, dims[3].payload_len, w);
				return !h_fixed || !w_fixed;
			}
		}
	}
	return false;
}

bool pb_clear_output_row_dim(const uint8_t *vi_data, size_t vi_size, std::vector<uint8_t> &rebuilt, bool &changed)
{
	changed = false;
	std::vector<PbField> vf;
	if (!pb_parse_message(vi_data, vi_size, vf))
		return false;

	rebuilt.clear();
	for (const PbField &f : vf) {
		if (f.field_num != 2 || f.wire_type != 2) {
			rebuilt.insert(rebuilt.end(), vi_data + f.raw_start, vi_data + f.raw_end);
			continue;
		}
		const uint8_t *tp_ptr = vi_data + f.payload_start;
		std::vector<PbField> tf;
		if (!pb_parse_message(tp_ptr, f.payload_len, tf))
			return false;
		std::vector<uint8_t> tp_out;
		bool tp_changed = false;
		for (const PbField &t : tf) {
			if (t.field_num != 1 || t.wire_type != 2) {
				tp_out.insert(tp_out.end(), tp_ptr + t.raw_start, tp_ptr + t.raw_end);
				continue;
			}
			const uint8_t *tt_ptr = tp_ptr + t.payload_start;
			std::vector<PbField> ttf;
			if (!pb_parse_message(tt_ptr, t.payload_len, ttf))
				return false;
			std::vector<uint8_t> tt_out;
			bool tt_changed = false;
			for (const PbField &tt : ttf) {
				if (tt.field_num != 2 || tt.wire_type != 2) {
					tt_out.insert(tt_out.end(), tt_ptr + tt.raw_start, tt_ptr + tt.raw_end);
					continue;
				}
				const uint8_t *sh_ptr = tt_ptr + tt.payload_start;
				std::vector<PbField> sf;
				if (!pb_parse_message(sh_ptr, tt.payload_len, sf))
					return false;
				std::vector<size_t> dim_indices;
				for (size_t i = 0; i < sf.size(); ++i) {
					if (sf[i].field_num == 1 && sf[i].wire_type == 2)
						dim_indices.push_back(i);
				}
				uint64_t r0 = 0, c1 = 0;
				const bool match_scrfd_out =
					(dim_indices.size() == 2) &&
					pb_dim_has_positive_value(sh_ptr + sf[dim_indices[0]].payload_start,
								  sf[dim_indices[0]].payload_len, r0) &&
					pb_dim_has_positive_value(sh_ptr + sf[dim_indices[1]].payload_start,
								  sf[dim_indices[1]].payload_len, c1) &&
					(c1 == 1 || c1 == 4 || c1 == 10);
				if (!match_scrfd_out) {
					tt_out.insert(tt_out.end(), tt_ptr + tt.raw_start, tt_ptr + tt.raw_end);
					continue;
				}
				std::vector<uint8_t> sh_out;
				for (size_t i = 0; i < sf.size(); ++i) {
					if (i == dim_indices[0]) {
						// Replace static row count with empty Dimension (dynamic/unknown).
						pb_write_bytes_field(sh_out, 1, nullptr, 0);
					} else {
						sh_out.insert(sh_out.end(), sh_ptr + sf[i].raw_start,
							      sh_ptr + sf[i].raw_end);
					}
				}
				pb_write_bytes_field(tt_out, 2, sh_out.data(), sh_out.size());
				tt_changed = true;
			}
			if (tt_changed) {
				pb_write_bytes_field(tp_out, 1, tt_out.data(), tt_out.size());
				tp_changed = true;
			} else {
				tp_out.insert(tp_out.end(), tp_ptr + t.raw_start, tp_ptr + t.raw_end);
			}
		}
		if (tp_changed) {
			pb_write_bytes_field(rebuilt, 2, tp_out.data(), tp_out.size());
			changed = true;
		} else {
			rebuilt.insert(rebuilt.end(), vi_data + f.raw_start, vi_data + f.raw_end);
		}
	}
	return true;
}

void sanitize_dynamic_scrfd_onnx_outputs(std::vector<uint8_t> &model_bytes)
{
	std::vector<PbField> top;
	if (!pb_parse_message(model_bytes.data(), model_bytes.size(), top))
		return;

	size_t graph_idx = top.size();
	for (size_t i = 0; i < top.size(); ++i) {
		if (top[i].field_num == 7 && top[i].wire_type == 2) {
			graph_idx = i;
			break;
		}
	}
	if (graph_idx == top.size())
		return;

	const uint8_t *g_ptr = model_bytes.data() + top[graph_idx].payload_start;
	const size_t g_len = top[graph_idx].payload_len;
	std::vector<PbField> gf;
	if (!pb_parse_message(g_ptr, g_len, gf))
		return;

	bool has_dynamic_in = false;
	for (const PbField &f : gf) {
		if (f.field_num == 11 && f.wire_type == 2) {
			has_dynamic_in = pb_input_has_dynamic_spatial(g_ptr + f.payload_start, f.payload_len);
			break;
		}
	}
	if (!has_dynamic_in)
		return;

	std::vector<uint8_t> new_graph;
	new_graph.reserve(g_len);
	bool any_changed = false;
	for (const PbField &f : gf) {
		if (f.field_num == 12 && f.wire_type == 2) {
			std::vector<uint8_t> patched_out;
			bool out_changed = false;
			if (pb_clear_output_row_dim(g_ptr + f.payload_start, f.payload_len, patched_out, out_changed) &&
			    out_changed) {
				pb_write_bytes_field(new_graph, 12, patched_out.data(), patched_out.size());
				any_changed = true;
				continue;
			}
		}
		new_graph.insert(new_graph.end(), g_ptr + f.raw_start, g_ptr + f.raw_end);
	}
	if (!any_changed)
		return;

	std::vector<uint8_t> rebuilt;
	rebuilt.reserve(model_bytes.size());
	for (size_t i = 0; i < top.size(); ++i) {
		if (i == graph_idx) {
			pb_write_bytes_field(rebuilt, 7, new_graph.data(), new_graph.size());
		} else {
			rebuilt.insert(rebuilt.end(), model_bytes.data() + top[i].raw_start,
				       model_bytes.data() + top[i].raw_end);
		}
	}
	model_bytes = std::move(rebuilt);
}

// Loads onnxruntime.dll (Windows) or libonnxruntime.so (Linux) dynamically via
// OrtGetApiBase (zero static ORT link dependency). Kept loaded for the lifetime
// of the process so OrtEnv remains safely alive.
const OrtRuntime *load_ort_runtime(const std::string &dll_path, std::string &error)
{
	static std::mutex mutex;
	static OrtRuntime runtime{};
	static bool loaded = false;

	std::lock_guard lock(mutex);

#ifdef _WIN32
	std::filesystem::path explicit_abs;
	if (!dll_path.empty()) {
		std::error_code ec;
		explicit_abs = std::filesystem::absolute(std::filesystem::path(to_wide(dll_path)), ec);
		if (ec || !std::filesystem::exists(explicit_abs, ec)) {
			error = "onnxruntime.dll not found at " + dll_path;
			return nullptr;
		}
	}

	if (loaded)
		return &runtime;

	HMODULE module = GetModuleHandleW(L"onnxruntime.dll");
	if (!module) {
		std::filesystem::path target_path;
		if (!explicit_abs.empty()) {
			target_path = explicit_abs;
		} else {
			const std::wstring dir = current_module_dir();
			if (!dir.empty())
				target_path = std::filesystem::path(dir) / L"onnxruntime.dll";
		}

		if (target_path.empty()) {
			error = "onnxruntime.dll is not loaded and module directory could not be resolved";
			return nullptr;
		}
		std::error_code ec;
		if (!std::filesystem::exists(target_path, ec)) {
			error = "onnxruntime.dll not found at " + to_utf8(target_path.wstring());
			return nullptr;
		}

		// LOAD_WITH_ALTERED_SEARCH_PATH requires an absolute path with backslashes so
		// Windows resolves sibling DirectML.dll from the same directory first.
		std::wstring load_path = target_path.make_preferred().wstring();
		module = LoadLibraryExW(load_path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
		if (!module) {
			error = "cannot load " + to_utf8(load_path) + " (Win32 error " +
				std::to_string(GetLastError()) + ")";
			return nullptr;
		}
	}

	auto get_api_base = reinterpret_cast<OrtGetApiBaseFn>(GetProcAddress(module, "OrtGetApiBase"));
	if (!get_api_base) {
		error = "onnxruntime.dll has no export OrtGetApiBase";
		return nullptr;
	}
#else
	std::filesystem::path explicit_abs;
	if (!dll_path.empty()) {
		std::error_code ec;
		explicit_abs = std::filesystem::absolute(std::filesystem::path(dll_path), ec);
		if (ec || !std::filesystem::exists(explicit_abs, ec)) {
			error = "libonnxruntime.so not found at " + dll_path;
			return nullptr;
		}
	}

	if (loaded)
		return &runtime;

	// Never dlclose() the handle once loaded: ONNX Runtime keeps process-wide static
	// state (and OrtEnv) that is not safe to unload.
	void *module = nullptr;
	std::string last_dlerr;
	if (!explicit_abs.empty()) {
		const std::string so_path = explicit_abs.string();
		module = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (!module) {
			const char *dl_err = dlerror();
			error = "cannot load " + so_path + (dl_err ? (std::string(" (") + dl_err + ")") : "");
			return nullptr;
		}
	} else {
		std::vector<std::string> candidates;
		const std::filesystem::path exe_dir = current_exe_dir();
		if (!exe_dir.empty()) {
			const std::array<std::filesystem::path, 4> local_paths = {
				exe_dir / "libonnxruntime.so",
				exe_dir / "libonnxruntime.so.1",
				exe_dir / "lib" / "libonnxruntime.so",
				exe_dir / "lib" / "libonnxruntime.so.1",
			};
			for (const std::filesystem::path &cand : local_paths) {
				std::error_code ec;
				if (std::filesystem::exists(cand, ec))
					candidates.push_back(cand.string());
			}
		}
		candidates.emplace_back("libonnxruntime.so");
		candidates.emplace_back("libonnxruntime.so.1");

		for (const std::string &so_path : candidates) {
			module = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
			if (module)
				break;
			const char *dl_err = dlerror();
			if (dl_err)
				last_dlerr = dl_err;
		}
		if (!module) {
			error = "cannot load libonnxruntime.so" +
				(last_dlerr.empty() ? std::string() : (" (" + last_dlerr + ")"));
			return nullptr;
		}
	}

	dlerror();
	auto get_api_base = reinterpret_cast<OrtGetApiBaseFn>(dlsym(module, "OrtGetApiBase"));
	if (!get_api_base) {
		const char *dl_err = dlerror();
		error = "libonnxruntime.so has no symbol OrtGetApiBase" +
			(dl_err ? (std::string(" (") + dl_err + ")") : "");
		return nullptr;
	}
#endif

	const OrtApiBase *base = get_api_base();
	if (!base || !base->GetApi) {
		error = "OrtGetApiBase() returned null";
		return nullptr;
	}

	// Negotiate API version starting from compiled ORT_API_VERSION down to 17.
	const OrtApi *api = nullptr;
	uint32_t negotiated = 0;
	for (uint32_t ver = ORT_API_VERSION; ver >= 17; --ver) {
		api = base->GetApi(ver);
		if (api) {
			negotiated = ver;
			break;
		}
	}
	if (!api) {
		const char *ver_str = base->GetVersionString ? base->GetVersionString() : "unknown";
		error = std::string("ONNX Runtime version ") + ver_str + " does not support ORT C API 17.." +
			std::to_string(ORT_API_VERSION);
		return nullptr;
	}

	OrtEnv *env = nullptr;
	OrtStatus *st = api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "obs-face-deface", &env);
	if (st) {
		error = "OrtApi::CreateEnv failed: " + consume_status(api, st);
		return nullptr;
	}

	runtime.api = api;
	runtime.env = env;
	runtime.api_version = negotiated;
	loaded = true;
	return &runtime;
}

struct DecodedCandidate {
	FaceDetection face{};
	float x1 = 0.0f;
	float y1 = 0.0f;
	float x2 = 0.0f;
	float y2 = 0.0f;
};

float box_iou(const DecodedCandidate &a, const DecodedCandidate &b)
{
	const float ix1 = std::max(a.x1, b.x1);
	const float iy1 = std::max(a.y1, b.y1);
	const float ix2 = std::min(a.x2, b.x2);
	const float iy2 = std::min(a.y2, b.y2);
	const float iw = std::max(0.0f, ix2 - ix1);
	const float ih = std::max(0.0f, iy2 - iy1);
	const float inter = iw * ih;
	if (inter <= 0.0f)
		return 0.0f;
	const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
	const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
	const float denom = area_a + area_b - inter;
	return denom > 0.0f ? (inter / denom) : 0.0f;
}

struct StrideTensors {
	int stride = 0;
	int fm_w = 0;
	int fm_h = 0;
	int num_anchors = 0;
	int64_t rows = 0;
	const float *scores = nullptr;
	const float *bboxes = nullptr;
	const float *kps = nullptr;
};

bool parse_tensor_rows_cols(const std::vector<int64_t> &shape, int64_t &rows, int64_t &cols)
{
	if (shape.size() == 2) {
		rows = shape[0];
		cols = shape[1];
		return rows > 0 && cols > 0;
	}
	if (shape.size() == 3 && shape[0] == 1) {
		rows = shape[1];
		cols = shape[2];
		return rows > 0 && cols > 0;
	}
	if (shape.size() == 1) {
		rows = shape[0];
		cols = 1;
		return rows > 0;
	}
	return false;
}

bool match_scrfd_strides(const std::vector<ScrfdTensorView> &outputs, int net_w, int net_h, int num_anchors,
			 std::array<StrideTensors, 3> &matched)
{
	for (size_t i = 0; i < kScrfdStrides.size(); ++i) {
		const int s = kScrfdStrides[i];
		if ((net_w % s) != 0 || (net_h % s) != 0)
			return false;
		matched[i] = {};
		matched[i].stride = s;
		matched[i].fm_w = net_w / s;
		matched[i].fm_h = net_h / s;
		matched[i].num_anchors = num_anchors;
		matched[i].rows = static_cast<int64_t>(matched[i].fm_w) * static_cast<int64_t>(matched[i].fm_h) *
				  static_cast<int64_t>(num_anchors);
	}

	for (const ScrfdTensorView &view : outputs) {
		if (!view.data)
			continue;
		int64_t rows = 0;
		int64_t cols = 0;
		if (!parse_tensor_rows_cols(view.shape, rows, cols))
			continue;
		for (StrideTensors &st : matched) {
			if (rows != st.rows)
				continue;
			if (cols == 1 && !st.scores)
				st.scores = view.data;
			else if (cols == 4 && !st.bboxes)
				st.bboxes = view.data;
			else if (cols == 10 && !st.kps)
				st.kps = view.data;
		}
	}

	for (const StrideTensors &st : matched) {
		if (!st.scores || !st.bboxes)
			return false;
	}
	return true;
}

} // namespace

ScrfdLetterbox compute_scrfd_letterbox(int src_width, int src_height, int target_long_side, int fixed_w, int fixed_h)
{
	ScrfdLetterbox lb{};
	if (src_width <= 0 || src_height <= 0)
		return lb;

	lb.src_width = src_width;
	lb.src_height = src_height;

	if (fixed_w > 0 && fixed_h > 0) {
		const float sx = static_cast<float>(fixed_w) / static_cast<float>(src_width);
		const float sy = static_cast<float>(fixed_h) / static_cast<float>(src_height);
		lb.scale = std::min(sx, sy);
		lb.scaled_width = std::clamp(static_cast<int>(std::lround(src_width * lb.scale)), 1, fixed_w);
		lb.scaled_height = std::clamp(static_cast<int>(std::lround(src_height * lb.scale)), 1, fixed_h);
		lb.net_width = fixed_w;
		lb.net_height = fixed_h;
		return lb;
	}

	const int long_side = clamp_long_side(target_long_side);
	const int src_long = std::max(src_width, src_height);
	lb.scale = static_cast<float>(long_side) / static_cast<float>(src_long);
	lb.scaled_width = std::max(1, static_cast<int>(std::lround(src_width * lb.scale)));
	lb.scaled_height = std::max(1, static_cast<int>(std::lround(src_height * lb.scale)));
	lb.net_width = round_up_32(lb.scaled_width);
	lb.net_height = round_up_32(lb.scaled_height);
	return lb;
}

void preprocess_rgba_to_scrfd_nchw(const uint8_t *rgba, uint32_t stride, const ScrfdLetterbox &lb,
				   std::vector<float> &out_nchw)
{
	if (!rgba || lb.src_width <= 0 || lb.src_height <= 0 || lb.net_width <= 0 || lb.net_height <= 0)
		return;

	const size_t plane = static_cast<size_t>(lb.net_width) * static_cast<size_t>(lb.net_height);
	out_nchw.assign(plane * 3u, kScrfdPadValue);

	float *dst_r = out_nchw.data();
	float *dst_g = dst_r + plane;
	float *dst_b = dst_g + plane;

	const uint32_t row_bytes = stride > 0 ? stride : static_cast<uint32_t>(lb.src_width) * 4u;
	const int sw = lb.src_width;
	const int sh = lb.src_height;
	const int dw = lb.scaled_width;
	const int dh = lb.scaled_height;

	// Precompute X bilinear indices and weights (OpenCV INTER_LINEAR half-pixel alignment).
	std::vector<int> x0_lut(static_cast<size_t>(dw));
	std::vector<int> x1_lut(static_cast<size_t>(dw));
	std::vector<float> wx_lut(static_cast<size_t>(dw));
	const float x_ratio = static_cast<float>(sw) / static_cast<float>(dw);
	for (int dx = 0; dx < dw; ++dx) {
		float fx = (static_cast<float>(dx) + 0.5f) * x_ratio - 0.5f;
		fx = std::clamp(fx, 0.0f, static_cast<float>(sw - 1));
		const int x0 = static_cast<int>(std::floor(fx));
		const int x1 = std::min(x0 + 1, sw - 1);
		x0_lut[static_cast<size_t>(dx)] = x0 * 4;
		x1_lut[static_cast<size_t>(dx)] = x1 * 4;
		wx_lut[static_cast<size_t>(dx)] = fx - static_cast<float>(x0);
	}

	const float y_ratio = static_cast<float>(sh) / static_cast<float>(dh);
	for (int dy = 0; dy < dh; ++dy) {
		float fy = (static_cast<float>(dy) + 0.5f) * y_ratio - 0.5f;
		fy = std::clamp(fy, 0.0f, static_cast<float>(sh - 1));
		const int y0 = static_cast<int>(std::floor(fy));
		const int y1 = std::min(y0 + 1, sh - 1);
		const float wy = fy - static_cast<float>(y0);
		const float iy = 1.0f - wy;

		const uint8_t *row0 = rgba + static_cast<size_t>(y0) * row_bytes;
		const uint8_t *row1 = rgba + static_cast<size_t>(y1) * row_bytes;
		const size_t dst_row = static_cast<size_t>(dy) * static_cast<size_t>(lb.net_width);

		for (int dx = 0; dx < dw; ++dx) {
			const int o0 = x0_lut[static_cast<size_t>(dx)];
			const int o1 = x1_lut[static_cast<size_t>(dx)];
			const float wx = wx_lut[static_cast<size_t>(dx)];
			const float ix = 1.0f - wx;

			const float w00 = iy * ix;
			const float w01 = iy * wx;
			const float w10 = wy * ix;
			const float w11 = wy * wx;

			const uint8_t *p00 = row0 + o0;
			const uint8_t *p01 = row0 + o1;
			const uint8_t *p10 = row1 + o0;
			const uint8_t *p11 = row1 + o1;

			const float r = p00[0] * w00 + p01[0] * w01 + p10[0] * w10 + p11[0] * w11;
			const float g = p00[1] * w00 + p01[1] * w01 + p10[1] * w10 + p11[1] * w11;
			const float b = p00[2] * w00 + p01[2] * w01 + p10[2] * w10 + p11[2] * w11;

			const size_t out_idx = dst_row + static_cast<size_t>(dx);
			dst_r[out_idx] = (r - kScrfdMean) * kScrfdInvStd;
			dst_g[out_idx] = (g - kScrfdMean) * kScrfdInvStd;
			dst_b[out_idx] = (b - kScrfdMean) * kScrfdInvStd;
		}
	}
}

bool decode_scrfd_outputs(const std::vector<ScrfdTensorView> &outputs, const ScrfdLetterbox &lb, float score_threshold,
			  float iou_threshold, std::vector<FaceDetection> &faces, std::string &error)
{
	faces.clear();
	if (lb.src_width <= 0 || lb.src_height <= 0 || lb.net_width <= 0 || lb.net_height <= 0 || lb.scale <= 0.0f) {
		error = "invalid ScrfdLetterbox dimensions";
		return false;
	}

	std::array<StrideTensors, 3> strides{};
	if (!match_scrfd_strides(outputs, lb.net_width, lb.net_height, 2, strides) &&
	    !match_scrfd_strides(outputs, lb.net_width, lb.net_height, 1, strides)) {
		error = "SCRFD output tensor shapes do not match strides {8,16,32} for " +
			std::to_string(lb.net_width) + "x" + std::to_string(lb.net_height);
		return false;
	}

	const float inv_scale_w = 1.0f / (lb.scale * static_cast<float>(lb.src_width));
	const float inv_scale_h = 1.0f / (lb.scale * static_cast<float>(lb.src_height));
	const float frame_w = static_cast<float>(lb.src_width);
	const float frame_h = static_cast<float>(lb.src_height);

	std::vector<DecodedCandidate> candidates;
	candidates.reserve(64);

	for (const StrideTensors &st : strides) {
		const float s = static_cast<float>(st.stride);
		for (int64_t idx = 0; idx < st.rows; ++idx) {
			const float score = st.scores[idx];
			if (!std::isfinite(score) || score < score_threshold)
				continue;

			const int cell = static_cast<int>(idx / st.num_anchors);
			const int gy = cell / st.fm_w;
			const int gx = cell - gy * st.fm_w;
			const float acx = static_cast<float>(gx * st.stride);
			const float acy = static_cast<float>(gy * st.stride);

			const float *bb = st.bboxes + static_cast<size_t>(idx) * 4u;
			const float x1 = std::clamp((acx - bb[0] * s) * inv_scale_w, 0.0f, 1.0f);
			const float y1 = std::clamp((acy - bb[1] * s) * inv_scale_h, 0.0f, 1.0f);
			const float x2 = std::clamp((acx + bb[2] * s) * inv_scale_w, 0.0f, 1.0f);
			const float y2 = std::clamp((acy + bb[3] * s) * inv_scale_h, 0.0f, 1.0f);
			if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2) ||
			    x2 <= x1 || y2 <= y1)
				continue;

			DecodedCandidate cand{};
			cand.x1 = x1;
			cand.y1 = y1;
			cand.x2 = x2;
			cand.y2 = y2;

			FaceDetection &f = cand.face;
			f.cx = 0.5f * (x1 + x2);
			f.cy = 0.5f * (y1 + y2);
			f.width = x2 - x1;
			f.height = y2 - y1;
			f.score = score;

			if (st.kps) {
				const float *kp = st.kps + static_cast<size_t>(idx) * 10u;
				std::array<FaceKeypoint, 5> pts{};
				for (size_t k = 0; k < 5; ++k) {
					pts[k].x = std::clamp((acx + kp[k * 2] * s) * inv_scale_w, 0.0f, 1.0f);
					pts[k].y = std::clamp((acy + kp[k * 2 + 1] * s) * inv_scale_h, 0.0f, 1.0f);
				}
				// Map InsightFace 5-point landmarks (right eye, left eye, nose, right mouth,
				// left mouth in subject anatomical / BlazeFace order) into FaceDetection.
				f.keypoints[kKpRightEye] = pts[0];
				f.keypoints[kKpLeftEye] = pts[1];
				f.keypoints[kKpNoseTip] = pts[2];
				f.keypoints[kKpMouthCenter] = {0.5f * (pts[3].x + pts[4].x),
							       0.5f * (pts[3].y + pts[4].y)};
				f.keypoints[kKpMouthRight] = pts[3];
				f.keypoints[kKpMouthLeft] = pts[4];
				f.has_keypoints = true;

				const FaceKeypoint &r_eye = f.keypoints[kKpRightEye];
				const FaceKeypoint &l_eye = f.keypoints[kKpLeftEye];
				f.angle = std::atan2((l_eye.y - r_eye.y) * frame_h, (l_eye.x - r_eye.x) * frame_w);
				// Pass keypoint_count = 4 so compute_profile_risk uses eyes + nose only
				// (not slots 4..5 which store mouth corners rather than BlazeFace ears).
				f.profile_risk = compute_profile_risk(f.keypoints, 4u, frame_w, frame_h);
			}

			candidates.push_back(cand);
		}
	}

	std::sort(candidates.begin(), candidates.end(),
		  [](const DecodedCandidate &a, const DecodedCandidate &b) { return a.face.score > b.face.score; });

	std::vector<uint8_t> suppressed(candidates.size(), 0);
	faces.reserve(candidates.size());
	for (size_t i = 0; i < candidates.size(); ++i) {
		if (suppressed[i])
			continue;
		faces.push_back(candidates[i].face);
		for (size_t j = i + 1; j < candidates.size(); ++j) {
			if (!suppressed[j] && box_iou(candidates[i], candidates[j]) > iou_threshold)
				suppressed[j] = 1;
		}
	}
	return true;
}

struct OnnxScrfdDetector::Impl {
	const OrtRuntime *rt = nullptr;
	OrtSession *session = nullptr;
	OrtMemoryInfo *cpu_memory_info = nullptr;
	std::vector<uint8_t> model_bytes;
	int device_id = 0;
	int cpu_threads = 4;

	std::string active_provider = "CPU";
	std::string fallback_reason;

	std::string input_name;
	std::vector<std::string> output_names;
	std::vector<const char *> output_name_ptrs;

	bool dynamic_spatial = true;
	int fixed_w = 0;
	int fixed_h = 0;
	int compiled_net_w = 0;
	int compiled_net_h = 0;
	int input_long_side = 640;
	float score_threshold = 0.20f;
	float iou_threshold = 0.40f;

	std::vector<float> input_buffer;

	bool create_session(bool try_gpu, OrtSession **out_session, std::string &out_err) const
	{
		const OrtApi *api = rt->api;
		OrtSessionOptions *so = nullptr;
		if (OrtStatus *st = api->CreateSessionOptions(&so)) {
			out_err = "CreateSessionOptions failed: " + consume_status(api, st);
			return false;
		}
		struct OptionsGuard {
			const OrtApi *api;
			OrtSessionOptions *so;
			~OptionsGuard()
			{
				if (so)
					api->ReleaseSessionOptions(so);
			}
		} guard{api, so};

		if (OrtStatus *opt_st = api->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL)) {
			out_err = "SetSessionGraphOptimizationLevel failed: " + consume_status(api, opt_st);
			return false;
		}
		if (OrtStatus *mode_st = api->SetSessionExecutionMode(so, ORT_SEQUENTIAL)) {
			out_err = "SetSessionExecutionMode(ORT_SEQUENTIAL) failed: " + consume_status(api, mode_st);
			return false;
		}

		if (try_gpu) {
#ifdef _WIN32
			// DirectML EP requires sequential execution and disabled memory pattern.
			if (OrtStatus *mem_st = api->DisableMemPattern(so)) {
				out_err = "DisableMemPattern failed: " + consume_status(api, mem_st);
				return false;
			}
			const OrtDmlApi *dml_api = nullptr;
			if (OrtStatus *dml_get = api->GetExecutionProviderApi(
				    "DML", rt->api_version, reinterpret_cast<const void **>(&dml_api))) {
				out_err = "GetExecutionProviderApi(\"DML\") failed: " + consume_status(api, dml_get);
				return false;
			}
			if (!dml_api || !dml_api->SessionOptionsAppendExecutionProvider_DML) {
				out_err = "OrtDmlApi::SessionOptionsAppendExecutionProvider_DML is unavailable";
				return false;
			}
			if (OrtStatus *append_st = dml_api->SessionOptionsAppendExecutionProvider_DML(so, device_id)) {
				out_err = "SessionOptionsAppendExecutionProvider_DML failed: " +
					  consume_status(api, append_st);
				return false;
			}
#else
			// Linux CUDA Execution Provider: prefer V2 options API, fall back to V1 struct API.
			bool cuda_appended = false;
			std::string v2_err;
			if (api->CreateCUDAProviderOptions && api->UpdateCUDAProviderOptions &&
			    api->SessionOptionsAppendExecutionProvider_CUDA_V2 && api->ReleaseCUDAProviderOptions) {
				OrtCUDAProviderOptionsV2 *cuda_opts = nullptr;
				if (OrtStatus *cr_st = api->CreateCUDAProviderOptions(&cuda_opts)) {
					v2_err = "CreateCUDAProviderOptions failed: " + consume_status(api, cr_st);
				} else {
					struct CudaOptsGuard {
						const OrtApi *api;
						OrtCUDAProviderOptionsV2 *opts;
						~CudaOptsGuard()
						{
							if (opts)
								api->ReleaseCUDAProviderOptions(opts);
						}
					} cuda_guard{api, cuda_opts};

					const std::string dev_str = std::to_string(device_id);
					const char *keys[] = {"device_id"};
					const char *vals[] = {dev_str.c_str()};
					if (OrtStatus *up_st =
						    api->UpdateCUDAProviderOptions(cuda_opts, keys, vals, 1)) {
						v2_err = "UpdateCUDAProviderOptions failed: " +
							 consume_status(api, up_st);
					} else if (OrtStatus *ap_st =
							   api->SessionOptionsAppendExecutionProvider_CUDA_V2(
								   so, cuda_opts)) {
						v2_err = "SessionOptionsAppendExecutionProvider_CUDA_V2 failed: " +
							 consume_status(api, ap_st);
					} else {
						cuda_appended = true;
					}
				}
			} else {
				v2_err = "CUDA V2 provider API is unavailable";
			}

			if (!cuda_appended) {
				if (api->SessionOptionsAppendExecutionProvider_CUDA) {
					OrtCUDAProviderOptions legacy_opts{};
					legacy_opts.device_id = device_id;
					if (OrtStatus *ap_st = api->SessionOptionsAppendExecutionProvider_CUDA(
						    so, &legacy_opts)) {
						out_err = v2_err +
							  "; SessionOptionsAppendExecutionProvider_CUDA failed: " +
							  consume_status(api, ap_st);
						return false;
					}
					cuda_appended = true;
				} else {
					out_err = v2_err +
						  "; SessionOptionsAppendExecutionProvider_CUDA is unavailable";
					return false;
				}
			}
#endif
		} else if (cpu_threads > 0) {
			if (OrtStatus *th_st = api->SetIntraOpNumThreads(so, cpu_threads))
				consume_status(api, th_st);
		}

		if (OrtStatus *sess_st = api->CreateSessionFromArray(rt->env, model_bytes.data(), model_bytes.size(),
								     so, out_session)) {
			out_err = "CreateSessionFromArray failed: " + consume_status(api, sess_st);
			return false;
		}
		return true;
	}

	~Impl()
	{
		if (rt && rt->api) {
			if (session)
				rt->api->ReleaseSession(session);
			if (cpu_memory_info)
				rt->api->ReleaseMemoryInfo(cpu_memory_info);
		}
	}
};

OnnxScrfdDetector::OnnxScrfdDetector(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

OnnxScrfdDetector::~OnnxScrfdDetector() = default;

std::unique_ptr<OnnxScrfdDetector> OnnxScrfdDetector::create(const std::string &dll_path, const std::string &model_path,
							     std::string &error)
{
	return create(dll_path, model_path, ScrfdDetectorOptions{}, error);
}

std::unique_ptr<OnnxScrfdDetector> OnnxScrfdDetector::create(const std::string &dll_path, const std::string &model_path,
							     const ScrfdDetectorOptions &options, std::string &error)
{
	error.clear();
	const OrtRuntime *rt = load_ort_runtime(dll_path, error);
	if (!rt)
		return nullptr;

	const OrtApi *api = rt->api;

#ifdef _WIN32
	// Load model into memory via wide path so non-ASCII Windows paths work reliably.
	std::ifstream file(std::filesystem::path(to_wide(model_path)), std::ios::binary);
#else
	std::ifstream file(std::filesystem::path(model_path), std::ios::binary);
#endif
	if (!file) {
		error = "cannot read ONNX model " + model_path;
		return nullptr;
	}
	std::vector<uint8_t> model_bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
	if (model_bytes.empty()) {
		error = "ONNX model file is empty: " + model_path;
		return nullptr;
	}
	sanitize_dynamic_scrfd_onnx_outputs(model_bytes);

	auto impl = std::make_unique<Impl>();
	impl->rt = rt;
	impl->model_bytes = std::move(model_bytes);
	impl->device_id = options.device_id;
	impl->cpu_threads = options.cpu_threads;
	impl->input_long_side = clamp_long_side(options.input_long_side);
	impl->score_threshold = options.score_threshold;
	impl->iou_threshold = options.iou_threshold;

#ifdef _WIN32
	constexpr const char *kGpuProviderName = "DirectML";
#else
	constexpr const char *kGpuProviderName = "CUDA";
#endif

	if (options.use_gpu) {
		std::string gpu_err;
		if (impl->create_session(true, &impl->session, gpu_err)) {
			impl->active_provider = kGpuProviderName;
		} else {
			impl->fallback_reason = gpu_err;
			std::string cpu_err;
			if (!impl->create_session(false, &impl->session, cpu_err)) {
				error = std::string(kGpuProviderName) + " init failed (" + gpu_err +
					"); CPU fallback also failed (" + cpu_err + ")";
				return nullptr;
			}
			impl->active_provider = "CPU";
		}
	} else {
		std::string cpu_err;
		if (!impl->create_session(false, &impl->session, cpu_err)) {
			error = cpu_err;
			return nullptr;
		}
		impl->active_provider = "CPU";
	}

	if (OrtStatus *mem_st =
		    api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &impl->cpu_memory_info)) {
		error = "CreateCpuMemoryInfo failed: " + consume_status(api, mem_st);
		return nullptr;
	}

	OrtAllocator *allocator = nullptr;
	if (OrtStatus *alloc_st = api->GetAllocatorWithDefaultOptions(&allocator)) {
		error = "GetAllocatorWithDefaultOptions failed: " + consume_status(api, alloc_st);
		return nullptr;
	}

	size_t input_count = 0;
	if (OrtStatus *ic_st = api->SessionGetInputCount(impl->session, &input_count)) {
		error = "SessionGetInputCount failed: " + consume_status(api, ic_st);
		return nullptr;
	}
	if (input_count < 1) {
		error = "ONNX model has no inputs";
		return nullptr;
	}

	char *in_name = nullptr;
	if (OrtStatus *in_st = api->SessionGetInputName(impl->session, 0, allocator, &in_name)) {
		error = "SessionGetInputName failed: " + consume_status(api, in_st);
		return nullptr;
	}
	impl->input_name = in_name;
	if (OrtStatus *free_st = api->AllocatorFree(allocator, in_name))
		consume_status(api, free_st);

	// Inspect input tensor shape to detect fixed (e.g. 640x640) vs dynamic spatial dimensions.
	OrtTypeInfo *in_type = nullptr;
	if (OrtStatus *ti_st = api->SessionGetInputTypeInfo(impl->session, 0, &in_type)) {
		error = "SessionGetInputTypeInfo failed: " + consume_status(api, ti_st);
		return nullptr;
	}
	const OrtTensorTypeAndShapeInfo *in_tensor_info = nullptr;
	OrtStatus *cast_st = api->CastTypeInfoToTensorInfo(in_type, &in_tensor_info);
	if (cast_st || !in_tensor_info) {
		api->ReleaseTypeInfo(in_type);
		error = "CastTypeInfoToTensorInfo failed: " + consume_status(api, cast_st);
		return nullptr;
	}
	size_t in_ndim = 0;
	OrtStatus *nd_st = api->GetDimensionsCount(in_tensor_info, &in_ndim);
	if (nd_st || in_ndim != 4) {
		api->ReleaseTypeInfo(in_type);
		error = nd_st ? ("GetDimensionsCount failed: " + consume_status(api, nd_st))
			      : ("expected 4D NCHW input tensor, got rank " + std::to_string(in_ndim));
		return nullptr;
	}
	std::array<int64_t, 4> in_dims{};
	if (OrtStatus *gd_st = api->GetDimensions(in_tensor_info, in_dims.data(), in_dims.size())) {
		api->ReleaseTypeInfo(in_type);
		error = "GetDimensions failed: " + consume_status(api, gd_st);
		return nullptr;
	}
	api->ReleaseTypeInfo(in_type);

	if (in_dims[2] > 0 && in_dims[3] > 0) {
		impl->dynamic_spatial = false;
		impl->fixed_h = static_cast<int>(in_dims[2]);
		impl->fixed_w = static_cast<int>(in_dims[3]);
	} else {
		impl->dynamic_spatial = true;
		impl->fixed_h = 0;
		impl->fixed_w = 0;
	}

	size_t output_count = 0;
	if (OrtStatus *oc_st = api->SessionGetOutputCount(impl->session, &output_count)) {
		error = "SessionGetOutputCount failed: " + consume_status(api, oc_st);
		return nullptr;
	}
	if (output_count != 9 && output_count != 6) {
		error = "expected 9 or 6 SCRFD output tensors, got " + std::to_string(output_count);
		return nullptr;
	}

	impl->output_names.reserve(output_count);
	for (size_t i = 0; i < output_count; ++i) {
		char *out_name = nullptr;
		if (OrtStatus *on_st = api->SessionGetOutputName(impl->session, i, allocator, &out_name)) {
			error = "SessionGetOutputName failed: " + consume_status(api, on_st);
			return nullptr;
		}
		impl->output_names.emplace_back(out_name);
		if (OrtStatus *free_st = api->AllocatorFree(allocator, out_name))
			consume_status(api, free_st);
	}
	impl->output_name_ptrs.reserve(output_count);
	for (const std::string &name : impl->output_names)
		impl->output_name_ptrs.push_back(name.c_str());

	return std::unique_ptr<OnnxScrfdDetector>(new OnnxScrfdDetector(std::move(impl)));
}

bool OnnxScrfdDetector::detect(const uint8_t *rgba, int width, int height, std::vector<FaceDetection> &faces,
			       std::string &error)
{
	return detect_strided(rgba, width, height, 0, faces, error);
}

bool OnnxScrfdDetector::detect_strided(const uint8_t *rgba, int width, int height, uint32_t stride,
				       std::vector<FaceDetection> &faces, std::string &error)
{
	faces.clear();
	error.clear();
	if (!rgba || width <= 0 || height <= 0) {
		error = "invalid input RGBA frame";
		return false;
	}

	const OrtApi *api = impl_->rt->api;
	const ScrfdLetterbox lb = compute_scrfd_letterbox(width, height, impl_->input_long_side, impl_->fixed_w,
							  impl_->fixed_h);

	// DirectML caches compiled GPU metacommands for the first tensor shape a session sees.
	// Changing (net_width, net_height) on an existing DML session triggers ~2-3x per-frame
	// recompilation overhead, so rebuild the session once on shape change.
	if (impl_->active_provider == "DirectML" && impl_->compiled_net_w > 0 &&
	    (lb.net_width != impl_->compiled_net_w || lb.net_height != impl_->compiled_net_h)) {
		OrtSession *new_session = nullptr;
		std::string rebuild_err;
		if (impl_->create_session(true, &new_session, rebuild_err)) {
			api->ReleaseSession(impl_->session);
			impl_->session = new_session;
			impl_->compiled_net_w = lb.net_width;
			impl_->compiled_net_h = lb.net_height;
		}
	} else if (impl_->compiled_net_w == 0) {
		impl_->compiled_net_w = lb.net_width;
		impl_->compiled_net_h = lb.net_height;
	}

	preprocess_rgba_to_scrfd_nchw(rgba, stride, lb, impl_->input_buffer);

	const std::array<int64_t, 4> input_shape = {1, 3, lb.net_height, lb.net_width};
	OrtValue *input_tensor = nullptr;
	if (OrtStatus *in_st = api->CreateTensorWithDataAsOrtValue(
		    impl_->cpu_memory_info, impl_->input_buffer.data(), impl_->input_buffer.size() * sizeof(float),
		    input_shape.data(), input_shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_tensor)) {
		error = "CreateTensorWithDataAsOrtValue failed: " + consume_status(api, in_st);
		return false;
	}

	std::vector<OrtValue *> output_tensors(impl_->output_names.size(), nullptr);
	struct TensorGuard {
		const OrtApi *api;
		OrtValue *in;
		std::vector<OrtValue *> &outs;
		~TensorGuard()
		{
			if (in)
				api->ReleaseValue(in);
			for (OrtValue *v : outs) {
				if (v)
					api->ReleaseValue(v);
			}
		}
	} guard{api, input_tensor, output_tensors};

	const char *input_names[1] = {impl_->input_name.c_str()};
	if (OrtStatus *run_st = api->Run(impl_->session, nullptr, input_names, &input_tensor, 1,
					 impl_->output_name_ptrs.data(), impl_->output_name_ptrs.size(),
					 output_tensors.data())) {
		error = "OrtApi::Run failed: " + consume_status(api, run_st);
		return false;
	}

	std::vector<ScrfdTensorView> views;
	views.reserve(output_tensors.size());
	for (OrtValue *val : output_tensors) {
		if (!val) {
			error = "ONNX Runtime returned a null output tensor";
			return false;
		}
		OrtTensorTypeAndShapeInfo *info = nullptr;
		if (OrtStatus *st = api->GetTensorTypeAndShape(val, &info)) {
			error = "GetTensorTypeAndShape failed: " + consume_status(api, st);
			return false;
		}
		size_t ndim = 0;
		OrtStatus *nd_st = api->GetDimensionsCount(info, &ndim);
		if (nd_st) {
			api->ReleaseTensorTypeAndShapeInfo(info);
			error = "GetDimensionsCount failed: " + consume_status(api, nd_st);
			return false;
		}
		std::vector<int64_t> dims(ndim);
		if (OrtStatus *gd_st = api->GetDimensions(info, dims.data(), ndim)) {
			api->ReleaseTensorTypeAndShapeInfo(info);
			error = "GetDimensions failed: " + consume_status(api, gd_st);
			return false;
		}
		api->ReleaseTensorTypeAndShapeInfo(info);

		float *data = nullptr;
		if (OrtStatus *ptr_st = api->GetTensorMutableData(val, reinterpret_cast<void **>(&data))) {
			error = "GetTensorMutableData failed: " + consume_status(api, ptr_st);
			return false;
		}
		views.push_back({data, std::move(dims)});
	}

	return decode_scrfd_outputs(views, lb, impl_->score_threshold, impl_->iou_threshold, faces, error);
}

const std::string &OnnxScrfdDetector::active_provider() const
{
	return impl_->active_provider;
}

const std::string &OnnxScrfdDetector::fallback_reason() const
{
	return impl_->fallback_reason;
}

bool OnnxScrfdDetector::has_dynamic_input_shape() const
{
	return impl_->dynamic_spatial;
}

int OnnxScrfdDetector::fixed_input_width() const
{
	return impl_->fixed_w;
}

int OnnxScrfdDetector::fixed_input_height() const
{
	return impl_->fixed_h;
}

int OnnxScrfdDetector::input_long_side() const
{
	return impl_->input_long_side;
}

void OnnxScrfdDetector::set_input_long_side(int long_side)
{
	impl_->input_long_side = clamp_long_side(long_side);
}

float OnnxScrfdDetector::score_threshold() const
{
	return impl_->score_threshold;
}

void OnnxScrfdDetector::set_score_threshold(float threshold)
{
	impl_->score_threshold = threshold;
}

float OnnxScrfdDetector::iou_threshold() const
{
	return impl_->iou_threshold;
}

void OnnxScrfdDetector::set_iou_threshold(float threshold)
{
	impl_->iou_threshold = threshold;
}

size_t OnnxScrfdDetector::output_count() const
{
	return impl_->output_names.size();
}
