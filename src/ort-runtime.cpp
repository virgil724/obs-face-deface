#include "ort-runtime.hpp"

#ifndef _WIN32
#include <dlfcn.h>
#endif

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <vector>

namespace {

using OrtGetApiBaseFn = const OrtApiBase *(ORT_API_CALL *)();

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

} // namespace

std::string consume_ort_status(const OrtApi *api, OrtStatus *status)
{
	if (!status)
		return {};
	const char *msg = api->GetErrorMessage(status);
	std::string text = msg ? msg : "unknown ONNX Runtime error";
	api->ReleaseStatus(status);
	return text;
}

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
		error = "OrtApi::CreateEnv failed: " + consume_ort_status(api, st);
		return nullptr;
	}

	runtime.api = api;
	runtime.env = env;
	runtime.api_version = negotiated;
	loaded = true;
	return &runtime;
}

bool read_onnx_model_file(const std::string &model_path, std::vector<uint8_t> &out_bytes, std::string &error)
{
	out_bytes.clear();
	if (model_path.empty()) {
		error = "ONNX model path is empty";
		return false;
	}
#ifdef _WIN32
	std::ifstream file(std::filesystem::path(to_wide(model_path)), std::ios::binary);
#else
	std::ifstream file(std::filesystem::path(model_path), std::ios::binary);
#endif
	if (!file) {
		error = "cannot read ONNX model " + model_path;
		return false;
	}
	out_bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
	if (out_bytes.empty()) {
		error = "ONNX model file is empty: " + model_path;
		return false;
	}
	return true;
}

bool create_ort_session(const OrtRuntime *rt, const std::vector<uint8_t> &model_bytes, bool try_gpu, int device_id,
			int cpu_threads, OrtSession **out_session, std::string &out_err)
{
	const OrtApi *api = rt->api;
	OrtSessionOptions *so = nullptr;
	if (OrtStatus *st = api->CreateSessionOptions(&so)) {
		out_err = "CreateSessionOptions failed: " + consume_ort_status(api, st);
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
		out_err = "SetSessionGraphOptimizationLevel failed: " + consume_ort_status(api, opt_st);
		return false;
	}
	if (OrtStatus *mode_st = api->SetSessionExecutionMode(so, ORT_SEQUENTIAL)) {
		out_err = "SetSessionExecutionMode(ORT_SEQUENTIAL) failed: " + consume_ort_status(api, mode_st);
		return false;
	}

	if (try_gpu) {
#ifdef _WIN32
		// DirectML EP requires sequential execution and disabled memory pattern.
		if (OrtStatus *mem_st = api->DisableMemPattern(so)) {
			out_err = "DisableMemPattern failed: " + consume_ort_status(api, mem_st);
			return false;
		}
		const OrtDmlApi *dml_api = nullptr;
		if (OrtStatus *dml_get = api->GetExecutionProviderApi("DML", rt->api_version,
								      reinterpret_cast<const void **>(&dml_api))) {
			out_err = "GetExecutionProviderApi(\"DML\") failed: " + consume_ort_status(api, dml_get);
			return false;
		}
		if (!dml_api || !dml_api->SessionOptionsAppendExecutionProvider_DML) {
			out_err = "OrtDmlApi::SessionOptionsAppendExecutionProvider_DML is unavailable";
			return false;
		}
		if (OrtStatus *append_st = dml_api->SessionOptionsAppendExecutionProvider_DML(so, device_id)) {
			out_err = "SessionOptionsAppendExecutionProvider_DML failed: " +
				  consume_ort_status(api, append_st);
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
				v2_err = "CreateCUDAProviderOptions failed: " + consume_ort_status(api, cr_st);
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
				if (OrtStatus *up_st = api->UpdateCUDAProviderOptions(cuda_opts, keys, vals, 1)) {
					v2_err = "UpdateCUDAProviderOptions failed: " + consume_ort_status(api, up_st);
				} else if (OrtStatus *ap_st =
						   api->SessionOptionsAppendExecutionProvider_CUDA_V2(so, cuda_opts)) {
					v2_err = "SessionOptionsAppendExecutionProvider_CUDA_V2 failed: " +
						 consume_ort_status(api, ap_st);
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
				if (OrtStatus *ap_st = api->SessionOptionsAppendExecutionProvider_CUDA(so, &legacy_opts)) {
					out_err = v2_err + "; SessionOptionsAppendExecutionProvider_CUDA failed: " +
						  consume_ort_status(api, ap_st);
					return false;
				}
				cuda_appended = true;
			} else {
				out_err = v2_err + "; SessionOptionsAppendExecutionProvider_CUDA is unavailable";
				return false;
			}
		}
#endif
	} else if (cpu_threads > 0) {
		if (OrtStatus *th_st = api->SetIntraOpNumThreads(so, cpu_threads))
			consume_ort_status(api, th_st);
	}

	if (OrtStatus *sess_st =
		    api->CreateSessionFromArray(rt->env, model_bytes.data(), model_bytes.size(), so, out_session)) {
		out_err = "CreateSessionFromArray failed: " + consume_ort_status(api, sess_st);
		return false;
	}
	return true;
}

bool create_ort_session_with_fallback(const OrtRuntime *rt, const std::vector<uint8_t> &model_bytes, bool use_gpu,
				      int device_id, int cpu_threads, OrtSession **out_session,
				      std::string &active_provider, std::string &fallback_reason, std::string &error)
{
#ifdef _WIN32
	constexpr const char *kGpuProviderName = "DirectML";
#else
	constexpr const char *kGpuProviderName = "CUDA";
#endif

	fallback_reason.clear();
	if (use_gpu) {
		std::string gpu_err;
		if (create_ort_session(rt, model_bytes, true, device_id, cpu_threads, out_session, gpu_err)) {
			active_provider = kGpuProviderName;
			return true;
		}
		fallback_reason = gpu_err;
		std::string cpu_err;
		if (!create_ort_session(rt, model_bytes, false, device_id, cpu_threads, out_session, cpu_err)) {
			error = std::string(kGpuProviderName) + " init failed (" + gpu_err +
				"); CPU fallback also failed (" + cpu_err + ")";
			return false;
		}
		active_provider = "CPU";
		return true;
	}

	std::string cpu_err;
	if (!create_ort_session(rt, model_bytes, false, device_id, cpu_threads, out_session, cpu_err)) {
		error = cpu_err;
		return false;
	}
	active_provider = "CPU";
	return true;
}
