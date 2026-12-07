#include "privacy-segmenter.hpp"
#include "mediapipe-tasks-capi.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>

namespace {

struct SegmenterApi {
	MpImageSegmenterCreateFn create;
	MpImageSegmenterSegmentImageFn segment_image;
	MpImageSegmenterSegmentForVideoFn segment_for_video;
	MpImageSegmenterGetLabelsFn get_labels;
	MpImageSegmenterCloseResultFn close_result;
	MpImageSegmenterCloseFn close;
	MpStringListFreeFn string_list_free;
	MpImageCreateFromUint8DataFn image_create;
	MpImageFreeFn image_free;
	MpImageGetWidthFn image_get_width;
	MpImageGetHeightFn image_get_height;
	MpImageGetWidthStepFn image_get_width_step;
	MpImageGetFormatFn image_get_format;
	MpImageDataUint8Fn image_data_uint8;
	MpImageDataFloat32Fn image_data_float32;
	MpErrorFreeFn error_free;
};

std::wstring to_wide(const std::string &utf8)
{
	if (utf8.empty())
		return {};
	const int length = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
	std::wstring wide(length, L'\0');
	MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), wide.data(), length);
	return wide;
}

template<typename Fn> bool resolve(HMODULE module, const char *name, Fn &out, std::string &error)
{
	out = reinterpret_cast<Fn>(GetProcAddress(module, name));
	if (!out)
		error = std::string("libmediapipe.dll has no export ") + name;
	return out != nullptr;
}

// Reuses an already-loaded libmediapipe.dll handle when present; otherwise loads
// it once and keeps it resident (MediaPipe holds process-wide static state).
const SegmenterApi *load_api(const std::string &dll_path, std::string &error)
{
	static std::mutex mutex;
	static SegmenterApi api;
	static bool loaded = false;

	std::lock_guard lock(mutex);
	if (loaded)
		return &api;

	HMODULE module = GetModuleHandleW(L"libmediapipe.dll");
	if (!module) {
		if (dll_path.empty()) {
			error = "libmediapipe.dll is not loaded and no dll_path was provided";
			return nullptr;
		}
		module = LoadLibraryExW(to_wide(dll_path).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
		if (!module) {
			error = "cannot load " + dll_path + " (Win32 error " + std::to_string(GetLastError()) + ")";
			return nullptr;
		}
	}

	if (!resolve(module, "MpImageSegmenterCreate", api.create, error) ||
	    !resolve(module, "MpImageSegmenterSegmentImage", api.segment_image, error) ||
	    !resolve(module, "MpImageSegmenterSegmentForVideo", api.segment_for_video, error) ||
	    !resolve(module, "MpImageSegmenterGetLabels", api.get_labels, error) ||
	    !resolve(module, "MpImageSegmenterCloseResult", api.close_result, error) ||
	    !resolve(module, "MpImageSegmenterClose", api.close, error) ||
	    !resolve(module, "MpStringListFree", api.string_list_free, error) ||
	    !resolve(module, "MpImageCreateFromUint8Data", api.image_create, error) ||
	    !resolve(module, "MpImageFree", api.image_free, error) ||
	    !resolve(module, "MpImageGetWidth", api.image_get_width, error) ||
	    !resolve(module, "MpImageGetHeight", api.image_get_height, error) ||
	    !resolve(module, "MpImageGetWidthStep", api.image_get_width_step, error) ||
	    !resolve(module, "MpImageGetFormat", api.image_get_format, error) ||
	    !resolve(module, "MpImageDataUint8", api.image_data_uint8, error) ||
	    !resolve(module, "MpImageDataFloat32", api.image_data_float32, error) ||
	    !resolve(module, "MpErrorFree", api.error_free, error))
		return nullptr;

	loaded = true;
	return &api;
}

const SegmenterApi &api()
{
	std::string unused;
	return *load_api({}, unused);
}

std::string take_error(char *message, const char *fallback)
{
	if (!message)
		return fallback;
	std::string text = message;
	api().error_free(message);
	return text;
}

uint8_t prob_to_u8(float prob, float binary_threshold)
{
	const float clamped = std::clamp(prob, 0.0f, 1.0f);
	if (binary_threshold > 0.0f)
		return clamped >= binary_threshold ? 255u : 0u;
	return static_cast<uint8_t>(std::lround(clamped * 255.0f));
}

} // namespace

std::unique_ptr<PrivacySegmenter> PrivacySegmenter::create(const std::string &dll_path, const std::string &model_path,
							   const PrivacySegmenterOptions &options, std::string &error)
{
	if (!load_api(dll_path, error))
		return nullptr;

	std::unique_ptr<PrivacySegmenter> segmenter(new PrivacySegmenter());
	segmenter->options_ = options;

	// Passed as a buffer so non-ASCII Windows paths work reliably.
	std::ifstream file(std::filesystem::path(to_wide(model_path)), std::ios::binary);
	if (!file) {
		error = "cannot read segmentation model " + model_path;
		return nullptr;
	}
	segmenter->model_.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
	if (segmenter->model_.empty()) {
		error = "segmentation model is empty: " + model_path;
		return nullptr;
	}

	MpImageSegmenterOptions c_opts = {};
	c_opts.base_options.model_asset_buffer = segmenter->model_.data();
	c_opts.base_options.model_asset_buffer_count = static_cast<unsigned int>(segmenter->model_.size());
	c_opts.base_options.delegate = MP_DELEGATE_CPU;
	c_opts.base_options.host_system = MP_HOST_SYSTEM_WINDOWS;
	c_opts.running_mode = options.use_video_mode ? MP_RUNNING_MODE_VIDEO : MP_RUNNING_MODE_IMAGE;
	c_opts.display_names_locale = "";
	c_opts.output_confidence_masks = true;
	c_opts.output_category_mask = false;
	c_opts.result_callback = nullptr;

	MpImageSegmenterPtr handle = nullptr;
	char *message = nullptr;
	if (api().create(&c_opts, &handle, &message) != kMpOk) {
		error = take_error(message, "MpImageSegmenterCreate failed");
		return nullptr;
	}
	segmenter->handle_ = handle;

	// Query model category labels (non-fatal if model metadata omits labels).
	MpStringList label_list = {};
	char *label_err = nullptr;
	if (api().get_labels(handle, &label_list, &label_err) == kMpOk) {
		segmenter->labels_.reserve(static_cast<size_t>(std::max(0, label_list.num_strings)));
		for (int i = 0; i < label_list.num_strings; i++) {
			segmenter->labels_.emplace_back(label_list.strings[i] ? label_list.strings[i] : "");
		}
		api().string_list_free(&label_list);
	} else if (label_err) {
		api().error_free(label_err);
	}

	return segmenter;
}

PrivacySegmenter::~PrivacySegmenter()
{
	if (!handle_)
		return;
	char *message = nullptr;
	if (api().close(static_cast<MpImageSegmenterPtr>(handle_), &message) != kMpOk && message)
		api().error_free(message);
}

bool PrivacySegmenter::segment(const uint8_t *rgba, int width, int height, SegmentationMask &out, std::string &error)
{
	if (options_.use_video_mode) {
		error = "PrivacySegmenter created in video mode; call segment_for_video()";
		return false;
	}
	return segment_impl(rgba, width, height, false, 0, out, error);
}

bool PrivacySegmenter::segment_for_video(const uint8_t *rgba, int width, int height, int64_t timestamp_ms,
					 SegmentationMask &out, std::string &error)
{
	if (!options_.use_video_mode) {
		error = "PrivacySegmenter created in image mode; call segment()";
		return false;
	}
	return segment_impl(rgba, width, height, true, timestamp_ms, out, error);
}

bool PrivacySegmenter::segment_impl(const uint8_t *rgba, int width, int height, bool is_video, int64_t timestamp_ms,
				    SegmentationMask &out, std::string &error)
{
	out.width = 0;
	out.height = 0;
	out.data.clear();
	out.foreground_coverage = 0.0f;

	if (!rgba || width <= 0 || height <= 0) {
		error = "invalid input frame dimensions";
		return false;
	}

	MpImagePtr image = nullptr;
	char *message = nullptr;
	if (api().image_create(kMpImageFormatSrgba, width, height, rgba, width * height * 4, &image, &message) !=
	    kMpOk) {
		error = take_error(message, "MpImageCreateFromUint8Data failed");
		return false;
	}

	MpImageSegmenterResult result = {};
	const MpStatus status =
		is_video ? api().segment_for_video(static_cast<MpImageSegmenterPtr>(handle_), image, nullptr,
						   timestamp_ms, &result, &message)
			 : api().segment_image(static_cast<MpImageSegmenterPtr>(handle_), image, nullptr, &result,
					       &message);
	api().image_free(image);
	if (status != kMpOk) {
		error = take_error(message, is_video ? "MpImageSegmenterSegmentForVideo failed"
						     : "MpImageSegmenterSegmentImage failed");
		return false;
	}

	bool ok = true;
	last_channel_count_ = result.confidence_masks_count;
	if (result.confidence_masks_count > 0 && result.confidence_masks != nullptr) {
		// Determine which confidence channels to sum for the requested mode.
		std::vector<uint32_t> selected_channels;
		if (options_.mode == SegmentationMode::SelfieLandscape) {
			// Landscape selfie segmenter outputs either 1 foreground mask [selfie]
			// or 2 masks [background, selfie]; resolve via metadata labels when present.
			if (result.confidence_masks_count == 1) {
				selected_channels.push_back(0);
			} else {
				uint32_t fg_ch = 1;
				for (uint32_t ch = 0; ch < labels_.size() && ch < result.confidence_masks_count; ch++) {
					if (labels_[ch] == "selfie" || labels_[ch] == "person" ||
					    labels_[ch] == "foreground") {
						fg_ch = ch;
						break;
					}
				}
				selected_channels.push_back(fg_ch);
			}
		} else {
			// SelfieMulticlass: sum all channels enabled in multiclass_flags.
			for (uint32_t ch = 0; ch < result.confidence_masks_count && ch < 32; ch++) {
				if ((options_.multiclass_flags & (1u << ch)) != 0)
					selected_channels.push_back(ch);
			}
		}

		MpImagePtr ref_mask = result.confidence_masks[0];
		const int mask_w = api().image_get_width(ref_mask);
		const int mask_h = api().image_get_height(ref_mask);
		const size_t pixel_count = static_cast<size_t>(mask_w) * static_cast<size_t>(mask_h);

		if (mask_w <= 0 || mask_h <= 0) {
			error = "segmenter returned empty confidence mask";
			ok = false;
		} else {
			struct FloatPlane {
				const uint8_t *bytes = nullptr;
				size_t width_step = 0;
			};
			std::vector<FloatPlane> planes;
			planes.reserve(selected_channels.size());
			const size_t min_row_bytes = static_cast<size_t>(mask_w) * sizeof(float);
			bool all_packed = true;
			for (uint32_t ch : selected_channels) {
				MpImagePtr plane_img = result.confidence_masks[ch];
				if (api().image_get_width(plane_img) != mask_w ||
				    api().image_get_height(plane_img) != mask_h ||
				    api().image_get_format(plane_img) != kMpImageFormatVec32F1) {
					error = "unexpected confidence mask format or dimensions";
					ok = false;
					break;
				}
				const float *ptr = nullptr;
				char *data_err = nullptr;
				if (api().image_data_float32(plane_img, &ptr, &data_err) != kMpOk || !ptr) {
					error = take_error(data_err, "MpImageDataFloat32 failed");
					ok = false;
					break;
				}
				const int raw_step = api().image_get_width_step(plane_img);
				const size_t step = (raw_step > 0 && static_cast<size_t>(raw_step) >= min_row_bytes)
							    ? static_cast<size_t>(raw_step)
							    : min_row_bytes;
				if (step != min_row_bytes)
					all_packed = false;
				planes.push_back({reinterpret_cast<const uint8_t *>(ptr), step});
			}

			if (ok) {
				out.width = mask_w;
				out.height = mask_h;
				out.data.resize(pixel_count, 0);
				size_t fg_pixels = 0;

				if (planes.size() == 1 && all_packed) {
					const float *p0 = reinterpret_cast<const float *>(planes[0].bytes);
					for (size_t i = 0; i < pixel_count; i++) {
						const uint8_t v = prob_to_u8(p0[i], options_.binary_threshold);
						out.data[i] = v;
						if (v >= 128)
							fg_pixels++;
					}
				} else if (planes.size() == 1) {
					const FloatPlane &pl = planes[0];
					for (int y = 0; y < mask_h; y++) {
						const float *row = reinterpret_cast<const float *>(
							pl.bytes + static_cast<size_t>(y) * pl.width_step);
						uint8_t *dst = out.data.data() + static_cast<size_t>(y) * mask_w;
						for (int x = 0; x < mask_w; x++) {
							const uint8_t v = prob_to_u8(row[x], options_.binary_threshold);
							dst[x] = v;
							if (v >= 128)
								fg_pixels++;
						}
					}
				} else if (!planes.empty() && all_packed) {
					for (size_t i = 0; i < pixel_count; i++) {
						float sum = 0.0f;
						for (const FloatPlane &pl : planes)
							sum += reinterpret_cast<const float *>(pl.bytes)[i];
						const uint8_t v = prob_to_u8(sum, options_.binary_threshold);
						out.data[i] = v;
						if (v >= 128)
							fg_pixels++;
					}
				} else if (!planes.empty()) {
					for (int y = 0; y < mask_h; y++) {
						uint8_t *dst = out.data.data() + static_cast<size_t>(y) * mask_w;
						for (int x = 0; x < mask_w; x++) {
							float sum = 0.0f;
							for (const FloatPlane &pl : planes) {
								const float *row = reinterpret_cast<const float *>(
									pl.bytes +
									static_cast<size_t>(y) * pl.width_step);
								sum += row[x];
							}
							const uint8_t v = prob_to_u8(sum, options_.binary_threshold);
							dst[x] = v;
							if (v >= 128)
								fg_pixels++;
						}
					}
				}
				out.foreground_coverage =
					pixel_count > 0 ? static_cast<float>(fg_pixels) / static_cast<float>(pixel_count)
							: 0.0f;
			}
		}
	} else if (result.has_category_mask > 0 && result.category_mask != nullptr) {
		const int mask_w = api().image_get_width(result.category_mask);
		const int mask_h = api().image_get_height(result.category_mask);
		const uint8_t *ptr = nullptr;
		char *data_err = nullptr;
		if (mask_w <= 0 || mask_h <= 0 ||
		    api().image_data_uint8(result.category_mask, &ptr, &data_err) != kMpOk || !ptr) {
			error = take_error(data_err, "MpImageDataUint8 failed on category mask");
			ok = false;
		} else {
			const size_t pixel_count = static_cast<size_t>(mask_w) * static_cast<size_t>(mask_h);
			const int raw_step = api().image_get_width_step(result.category_mask);
			const size_t step = (raw_step > 0 && static_cast<size_t>(raw_step) >= static_cast<size_t>(mask_w))
						    ? static_cast<size_t>(raw_step)
						    : static_cast<size_t>(mask_w);
			out.width = mask_w;
			out.height = mask_h;
			out.data.resize(pixel_count, 0);
			size_t fg_pixels = 0;
			for (int y = 0; y < mask_h; y++) {
				const uint8_t *src_row = ptr + static_cast<size_t>(y) * step;
				uint8_t *dst_row = out.data.data() + static_cast<size_t>(y) * mask_w;
				for (int x = 0; x < mask_w; x++) {
					const uint8_t cat = src_row[x];
					bool active = false;
					if (options_.mode == SegmentationMode::SelfieLandscape)
						active = (cat > 0);
					else if (cat < 32)
						active = ((options_.multiclass_flags & (1u << cat)) != 0);
					dst_row[x] = active ? 255u : 0u;
					if (active)
						fg_pixels++;
				}
			}
			out.foreground_coverage =
				pixel_count > 0 ? static_cast<float>(fg_pixels) / static_cast<float>(pixel_count)
						: 0.0f;
		}
	} else {
		error = "MpImageSegmenter returned neither confidence masks nor category mask";
		ok = false;
	}

	api().close_result(&result);
	return ok;
}
