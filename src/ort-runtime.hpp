/*
 * Shared cross-platform dynamic ONNX Runtime loader (DirectML on Windows,
 * CUDA on Linux, CPU fallback) used by both OnnxScrfdDetector and
 * OnnxTextDetector so onnxruntime.dll / libonnxruntime.so and OrtEnv are
 * loaded once per process with zero duplicate handle or memory overhead.
 */

#pragma once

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
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif
#include <onnxruntime_c_api.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct OrtRuntime {
	const OrtApi *api = nullptr;
	OrtEnv *env = nullptr;
	uint32_t api_version = 0;
};

// Consumes an OrtStatus* and returns its error message string (releases status).
std::string consume_ort_status(const OrtApi *api, OrtStatus *status);

// Loads onnxruntime.dll (Windows) or libonnxruntime.so (Linux) dynamically via
// OrtGetApiBase (zero static ORT link dependency). Kept loaded for process
// lifetime so OrtEnv remains safely alive and shared across all ONNX detectors.
const OrtRuntime *load_ort_runtime(const std::string &dll_path, std::string &error);

// Reads a binary ONNX model file from a UTF-8 path (handles non-ASCII Windows paths).
bool read_onnx_model_file(const std::string &model_path, std::vector<uint8_t> &out_bytes, std::string &error);

// Creates an OrtSession from an in-memory ONNX buffer with either GPU EP
// (DirectML on Windows, CUDA on Linux) or CPU EP.
bool create_ort_session(const OrtRuntime *rt, const std::vector<uint8_t> &model_bytes, bool try_gpu, int device_id,
			int cpu_threads, OrtSession **out_session, std::string &out_err);

// Creates an OrtSession preferring GPU EP when `use_gpu` is true, falling back
// cleanly to CPU EP on failure and populating `active_provider` and `fallback_reason`.
bool create_ort_session_with_fallback(const OrtRuntime *rt, const std::vector<uint8_t> &model_bytes, bool use_gpu,
				      int device_id, int cpu_threads, OrtSession **out_session,
				      std::string &active_provider, std::string &fallback_reason, std::string &error);
