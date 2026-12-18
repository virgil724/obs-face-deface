#include "onnx-text-detector.hpp"
#include "ort-runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <utility>

namespace {

// PaddleOCR PP-OCRv4 mobile DBNet normalization (ImageNet RGB mean/std applied in
// [0, 1] scale; PaddleOCR det models expect BGR channel order with matching stats).
constexpr float kInv255 = 1.0f / 255.0f;
constexpr float kMeanR = 0.485f;
constexpr float kMeanG = 0.456f;
constexpr float kMeanB = 0.406f;
constexpr float kInvStdR = 1.0f / 0.229f;
constexpr float kInvStdG = 1.0f / 0.224f;
constexpr float kInvStdB = 1.0f / 0.225f;

constexpr float kPadB = (0.0f - kMeanB) * kInvStdB;
constexpr float kPadG = (0.0f - kMeanG) * kInvStdG;
constexpr float kPadR = (0.0f - kMeanR) * kInvStdR;

int round_up_32(int v)
{
	if (v <= 32)
		return 32;
	return ((v + 31) / 32) * 32;
}

int clamp_text_long_side(int long_side)
{
	if (long_side <= 0)
		return 640;
	return round_up_32(std::clamp(long_side, 128, 1920));
}

int clamp_mask_max_dim(int max_dim)
{
	if (max_dim <= 0)
		return 256;
	return std::clamp(max_dim, 32, 1024);
}

bool extract_hw_from_prob_shape(const std::vector<int64_t> &dims, int &out_h, int &out_w)
{
	if (dims.size() == 4 && dims[0] == 1 && dims[1] == 1 && dims[2] > 0 && dims[3] > 0) {
		out_h = static_cast<int>(dims[2]);
		out_w = static_cast<int>(dims[3]);
		return true;
	}
	if (dims.size() == 3 && dims[0] == 1 && dims[1] > 0 && dims[2] > 0) {
		out_h = static_cast<int>(dims[1]);
		out_w = static_cast<int>(dims[2]);
		return true;
	}
	if (dims.size() == 2 && dims[0] > 0 && dims[1] > 0) {
		out_h = static_cast<int>(dims[0]);
		out_w = static_cast<int>(dims[1]);
		return true;
	}
	return false;
}

} // namespace

DbNetLetterbox compute_dbnet_letterbox(int src_width, int src_height, int target_long_side, int fixed_w, int fixed_h)
{
	DbNetLetterbox lb{};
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

	const int long_side = clamp_text_long_side(target_long_side);
	const int src_long = std::max(src_width, src_height);
	lb.scale = static_cast<float>(long_side) / static_cast<float>(src_long);
	lb.scaled_width = std::max(1, static_cast<int>(std::lround(src_width * lb.scale)));
	lb.scaled_height = std::max(1, static_cast<int>(std::lround(src_height * lb.scale)));
	lb.net_width = round_up_32(lb.scaled_width);
	lb.net_height = round_up_32(lb.scaled_height);
	return lb;
}

void preprocess_rgba_to_dbnet_nchw(const uint8_t *rgba, uint32_t stride, const DbNetLetterbox &lb,
				   std::vector<float> &out_nchw)
{
	if (!rgba || lb.src_width <= 0 || lb.src_height <= 0 || lb.net_width <= 0 || lb.net_height <= 0)
		return;

	const size_t plane = static_cast<size_t>(lb.net_width) * static_cast<size_t>(lb.net_height);
	out_nchw.resize(plane * 3u);

	float *dst_b = out_nchw.data();
	float *dst_g = dst_b + plane;
	float *dst_r = dst_g + plane;

	std::fill(dst_b, dst_b + plane, kPadB);
	std::fill(dst_g, dst_g + plane, kPadG);
	std::fill(dst_r, dst_r + plane, kPadR);

	const uint32_t row_bytes = stride > 0 ? stride : static_cast<uint32_t>(lb.src_width) * 4u;
	const int sw = lb.src_width;
	const int sh = lb.src_height;
	const int dw = lb.scaled_width;
	const int dh = lb.scaled_height;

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

			const float r = (p00[0] * w00 + p01[0] * w01 + p10[0] * w10 + p11[0] * w11) * kInv255;
			const float g = (p00[1] * w00 + p01[1] * w01 + p10[1] * w10 + p11[1] * w11) * kInv255;
			const float b = (p00[2] * w00 + p01[2] * w01 + p10[2] * w10 + p11[2] * w11) * kInv255;

			const size_t out_idx = dst_row + static_cast<size_t>(dx);
			dst_b[out_idx] = (b - kMeanB) * kInvStdB;
			dst_g[out_idx] = (g - kMeanG) * kInvStdG;
			dst_r[out_idx] = (r - kMeanR) * kInvStdR;
		}
	}
}

void dilate_r8_mask(const uint8_t *src, int width, int height, int radius_x, int radius_y, std::vector<uint8_t> &dst)
{
	if (!src || width <= 0 || height <= 0) {
		dst.clear();
		return;
	}

	const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height);
	dst.resize(total);

	const int rx = std::max(0, radius_x);
	const int ry = std::max(0, radius_y);
	if (rx == 0 && ry == 0) {
		std::memcpy(dst.data(), src, total);
		return;
	}

	// Pass 1: horizontal max filter using sliding non-zero / max window.
	std::vector<uint8_t> horiz(total, 0);
	if (rx == 0) {
		std::memcpy(horiz.data(), src, total);
	} else {
		for (int y = 0; y < height; ++y) {
			const uint8_t *in_row = src + static_cast<size_t>(y) * static_cast<size_t>(width);
			uint8_t *out_row = horiz.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
			for (int x = 0; x < width; ++x) {
				const int lo = std::max(0, x - rx);
				const int hi = std::min(width - 1, x + rx);
				uint8_t best = 0;
				for (int k = lo; k <= hi; ++k) {
					if (in_row[k] > best) {
						best = in_row[k];
						if (best == 255)
							break;
					}
				}
				out_row[x] = best;
			}
		}
	}

	// Pass 2: vertical max filter.
	if (ry == 0) {
		dst = std::move(horiz);
		return;
	}

	for (int y = 0; y < height; ++y) {
		const int lo = std::max(0, y - ry);
		const int hi = std::min(height - 1, y + ry);
		uint8_t *out_row = dst.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
		std::memcpy(out_row, horiz.data() + static_cast<size_t>(lo) * static_cast<size_t>(width),
			    static_cast<size_t>(width));
		for (int k = lo + 1; k <= hi; ++k) {
			const uint8_t *in_row = horiz.data() + static_cast<size_t>(k) * static_cast<size_t>(width);
			for (int x = 0; x < width; ++x) {
				if (in_row[x] > out_row[x])
					out_row[x] = in_row[x];
			}
		}
	}
}

bool decode_dbnet_probability_map(const float *prob_map, int map_w, int map_h, const DbNetLetterbox &lb,
				  float prob_threshold, float mask_padding, int mask_max_dim, TextDetectionResult &out,
				  std::string &error)
{
	out.boxes.clear();
	out.mask.clear();
	if (!prob_map || map_w <= 0 || map_h <= 0 || lb.src_width <= 0 || lb.src_height <= 0 || lb.net_width <= 0 ||
	    lb.net_height <= 0 || lb.scaled_width <= 0 || lb.scaled_height <= 0) {
		error = "invalid DBNet probability map or letterbox geometry";
		return false;
	}

	const float thresh = std::isfinite(prob_threshold) ? std::clamp(prob_threshold, 0.05f, 0.95f) : 0.30f;
	const float pad_ratio = std::isfinite(mask_padding) ? std::clamp(mask_padding, 0.0f, 1.0f) : 0.20f;
	const int max_dim = clamp_mask_max_dim(mask_max_dim);

	// Active content region inside the probability map (excluding letterbox padding).
	const int active_w = std::clamp(
		static_cast<int>(std::lround(static_cast<double>(lb.scaled_width) * map_w / lb.net_width)), 1, map_w);
	const int active_h = std::clamp(
		static_cast<int>(std::lround(static_cast<double>(lb.scaled_height) * map_h / lb.net_height)), 1, map_h);

	// Compute compact R8 mask dimensions preserving source aspect ratio.
	const int src_long = std::max(lb.src_width, lb.src_height);
	const float mask_scale = static_cast<float>(max_dim) / static_cast<float>(src_long);
	const int mask_w = std::clamp(static_cast<int>(std::lround(lb.src_width * mask_scale)), 1, max_dim);
	const int mask_h = std::clamp(static_cast<int>(std::lround(lb.src_height * mask_scale)), 1, max_dim);

	const size_t mask_pixels = static_cast<size_t>(mask_w) * static_cast<size_t>(mask_h);
	std::vector<uint8_t> raw_mask(mask_pixels, 0);
	std::vector<float> cell_max_prob(mask_pixels, 0.0f);

	// Max-pool probability map into compact R8 grid so thin text strokes never vanish.
	bool any_text = false;
	for (int my = 0; my < mask_h; ++my) {
		const int sy0 = (my * active_h) / mask_h;
		const int sy1 = std::max(sy0 + 1, ((my + 1) * active_h) / mask_h);
		const int sy_end = std::min(sy1, active_h);

		for (int mx = 0; mx < mask_w; ++mx) {
			const int sx0 = (mx * active_w) / mask_w;
			const int sx1 = std::max(sx0 + 1, ((mx + 1) * active_w) / mask_w);
			const int sx_end = std::min(sx1, active_w);

			float peak = 0.0f;
			for (int sy = sy0; sy < sy_end; ++sy) {
				const float *row = prob_map + static_cast<size_t>(sy) * static_cast<size_t>(map_w);
				for (int sx = sx0; sx < sx_end; ++sx) {
					const float p = row[sx];
					if (std::isfinite(p) && p > peak)
						peak = p;
				}
			}
			const size_t idx = static_cast<size_t>(my) * static_cast<size_t>(mask_w) +
					   static_cast<size_t>(mx);
			cell_max_prob[idx] = peak;
			if (peak >= thresh) {
				raw_mask[idx] = 255;
				any_text = true;
			}
		}
	}

	out.mask.width = mask_w;
	out.mask.height = mask_h;

	if (!any_text) {
		out.mask.data = std::move(raw_mask);
		return true;
	}

	// Dilate R8 mask to expand DBNet shrunk text kernels + user mask_padding.
	// pad_ratio = 0.0 -> 0 px dilation; pad_ratio = 0.20 on 256px -> ~4 px (~1.6% of frame).
	const int long_mask = std::max(mask_w, mask_h);
	const int rad_x = pad_ratio <= 0.0f ? 0 : std::clamp(static_cast<int>(std::lround(pad_ratio * long_mask * 0.08f)), 1, 32);
	const int rad_y = rad_x;
	dilate_r8_mask(raw_mask.data(), mask_w, mask_h, rad_x, rad_y, out.mask.data);

	// Connected-component labeling (4-connected BFS) on dilated mask to emit normalized boxes.
	std::vector<uint8_t> visited(mask_pixels, 0);
	std::vector<int> queue;
	queue.reserve(256);

	const float inv_w = 1.0f / static_cast<float>(mask_w);
	const float inv_h = 1.0f / static_cast<float>(mask_h);

	for (int y = 0; y < mask_h; ++y) {
		for (int x = 0; x < mask_w; ++x) {
			const size_t start_idx = static_cast<size_t>(y) * static_cast<size_t>(mask_w) +
						 static_cast<size_t>(x);
			if (out.mask.data[start_idx] == 0 || visited[start_idx])
				continue;

			queue.clear();
			queue.push_back(static_cast<int>(start_idx));
			visited[start_idx] = 1;

			int min_x = x;
			int max_x = x;
			int min_y = y;
			int max_y = y;
			float peak_score = 0.0f;

			size_t qhead = 0;
			while (qhead < queue.size()) {
				const int cur = queue[qhead++];
				const int cy = cur / mask_w;
				const int cx = cur - cy * mask_w;

				min_x = std::min(min_x, cx);
				max_x = std::max(max_x, cx);
				min_y = std::min(min_y, cy);
				max_y = std::max(max_y, cy);
				if (cell_max_prob[static_cast<size_t>(cur)] > peak_score)
					peak_score = cell_max_prob[static_cast<size_t>(cur)];

				const int nbrs[4][2] = {{cx - 1, cy}, {cx + 1, cy}, {cx, cy - 1}, {cx, cy + 1}};
				for (const auto &nb : nbrs) {
					const int nx = nb[0];
					const int ny = nb[1];
					if (nx < 0 || nx >= mask_w || ny < 0 || ny >= mask_h)
						continue;
					const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(mask_w) +
							    static_cast<size_t>(nx);
					if (out.mask.data[nidx] != 0 && !visited[nidx]) {
						visited[nidx] = 1;
						queue.push_back(static_cast<int>(nidx));
					}
				}
			}

			TextDetectionBox box{};
			box.x = std::clamp(static_cast<float>(min_x) * inv_w, 0.0f, 1.0f);
			box.y = std::clamp(static_cast<float>(min_y) * inv_h, 0.0f, 1.0f);
			box.width = std::clamp(static_cast<float>(max_x - min_x + 1) * inv_w, 0.0f, 1.0f - box.x);
			box.height = std::clamp(static_cast<float>(max_y - min_y + 1) * inv_h, 0.0f, 1.0f - box.y);
			box.score = std::clamp(peak_score, 0.0f, 1.0f);
			if (box.width > 0.0f && box.height > 0.0f)
				out.boxes.push_back(box);
		}
	}

	return true;
}

struct OnnxTextDetector::Impl {
	const OrtRuntime *rt = nullptr;
	OrtSession *session = nullptr;
	OrtMemoryInfo *cpu_memory_info = nullptr;
	std::vector<uint8_t> model_bytes;
	int device_id = 0;
	int cpu_threads = 4;

	std::string active_provider = "CPU";
	std::string fallback_reason;

	std::string input_name;
	std::string output_name;

	bool dynamic_spatial = true;
	int fixed_w = 0;
	int fixed_h = 0;
	int compiled_net_w = 0;
	int compiled_net_h = 0;
	int input_long_side = 640;
	float prob_threshold = 0.30f;
	float mask_padding = 0.20f;
	int mask_max_dim = 256;

	std::vector<float> input_buffer;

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

OnnxTextDetector::OnnxTextDetector(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

OnnxTextDetector::~OnnxTextDetector() = default;

std::unique_ptr<OnnxTextDetector> OnnxTextDetector::create(const std::string &dll_path, const std::string &model_path,
							   std::string &error)
{
	return create(dll_path, model_path, TextDetectorOptions{}, error);
}

std::unique_ptr<OnnxTextDetector> OnnxTextDetector::create(const std::string &dll_path, const std::string &model_path,
							   const TextDetectorOptions &options, std::string &error)
{
	error.clear();
	const OrtRuntime *rt = load_ort_runtime(dll_path, error);
	if (!rt)
		return nullptr;

	std::vector<uint8_t> model_bytes;
	if (!read_onnx_model_file(model_path, model_bytes, error))
		return nullptr;

	auto impl = std::make_unique<Impl>();
	impl->rt = rt;
	impl->model_bytes = std::move(model_bytes);
	impl->device_id = options.device_id;
	impl->cpu_threads = options.cpu_threads;
	impl->input_long_side = clamp_text_long_side(options.input_long_side);
	impl->prob_threshold = std::isfinite(options.prob_threshold)
				       ? std::clamp(options.prob_threshold, 0.05f, 0.95f)
				       : 0.30f;
	impl->mask_padding =
		std::isfinite(options.mask_padding) ? std::clamp(options.mask_padding, 0.0f, 1.0f) : 0.20f;
	impl->mask_max_dim = clamp_mask_max_dim(options.mask_max_dim);

	if (!create_ort_session_with_fallback(rt, impl->model_bytes, options.use_gpu, options.device_id,
					      options.cpu_threads, &impl->session, impl->active_provider,
					      impl->fallback_reason, error)) {
		return nullptr;
	}

	const OrtApi *api = rt->api;
	if (OrtStatus *mem_st =
		    api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &impl->cpu_memory_info)) {
		error = "CreateCpuMemoryInfo failed: " + consume_ort_status(api, mem_st);
		return nullptr;
	}

	OrtAllocator *allocator = nullptr;
	if (OrtStatus *alloc_st = api->GetAllocatorWithDefaultOptions(&allocator)) {
		error = "GetAllocatorWithDefaultOptions failed: " + consume_ort_status(api, alloc_st);
		return nullptr;
	}

	size_t input_count = 0;
	if (OrtStatus *ic_st = api->SessionGetInputCount(impl->session, &input_count)) {
		error = "SessionGetInputCount failed: " + consume_ort_status(api, ic_st);
		return nullptr;
	}
	if (input_count < 1) {
		error = "DBNet ONNX model has no inputs";
		return nullptr;
	}

	char *in_name = nullptr;
	if (OrtStatus *in_st = api->SessionGetInputName(impl->session, 0, allocator, &in_name)) {
		error = "SessionGetInputName failed: " + consume_ort_status(api, in_st);
		return nullptr;
	}
	impl->input_name = in_name;
	if (OrtStatus *free_st = api->AllocatorFree(allocator, in_name))
		consume_ort_status(api, free_st);

	OrtTypeInfo *in_type = nullptr;
	if (OrtStatus *ti_st = api->SessionGetInputTypeInfo(impl->session, 0, &in_type)) {
		error = "SessionGetInputTypeInfo failed: " + consume_ort_status(api, ti_st);
		return nullptr;
	}
	const OrtTensorTypeAndShapeInfo *in_tensor_info = nullptr;
	OrtStatus *cast_st = api->CastTypeInfoToTensorInfo(in_type, &in_tensor_info);
	if (cast_st || !in_tensor_info) {
		api->ReleaseTypeInfo(in_type);
		error = "CastTypeInfoToTensorInfo failed: " + consume_ort_status(api, cast_st);
		return nullptr;
	}
	size_t in_ndim = 0;
	OrtStatus *nd_st = api->GetDimensionsCount(in_tensor_info, &in_ndim);
	if (nd_st || in_ndim != 4) {
		api->ReleaseTypeInfo(in_type);
		error = nd_st ? ("GetDimensionsCount failed: " + consume_ort_status(api, nd_st))
			      : ("expected 4D NCHW input tensor for DBNet, got rank " + std::to_string(in_ndim));
		return nullptr;
	}
	std::array<int64_t, 4> in_dims{};
	if (OrtStatus *gd_st = api->GetDimensions(in_tensor_info, in_dims.data(), in_dims.size())) {
		api->ReleaseTypeInfo(in_type);
		error = "GetDimensions failed: " + consume_ort_status(api, gd_st);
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
		error = "SessionGetOutputCount failed: " + consume_ort_status(api, oc_st);
		return nullptr;
	}
	if (output_count < 1) {
		error = "DBNet ONNX model has no outputs";
		return nullptr;
	}

	char *out_name = nullptr;
	if (OrtStatus *on_st = api->SessionGetOutputName(impl->session, 0, allocator, &out_name)) {
		error = "SessionGetOutputName failed: " + consume_ort_status(api, on_st);
		return nullptr;
	}
	impl->output_name = out_name;
	if (OrtStatus *free_st = api->AllocatorFree(allocator, out_name))
		consume_ort_status(api, free_st);

	return std::unique_ptr<OnnxTextDetector>(new OnnxTextDetector(std::move(impl)));
}

bool OnnxTextDetector::detect_strided(const uint8_t *rgba, int width, int height, uint32_t stride,
				      TextDetectionResult &out, std::string &error)
{
	out.boxes.clear();
	out.mask.clear();
	error.clear();
	if (!rgba || width <= 0 || height <= 0) {
		error = "invalid input RGBA frame";
		return false;
	}

	const OrtApi *api = impl_->rt->api;
	const DbNetLetterbox lb =
		compute_dbnet_letterbox(width, height, impl_->input_long_side, impl_->fixed_w, impl_->fixed_h);

	// DirectML caches compiled GPU metacommands for the first tensor shape seen;
	// rebuild session once if (net_width, net_height) changes to avoid per-frame recompilation.
	if (impl_->active_provider == "DirectML" && impl_->compiled_net_w > 0 &&
	    (lb.net_width != impl_->compiled_net_w || lb.net_height != impl_->compiled_net_h)) {
		OrtSession *new_session = nullptr;
		std::string rebuild_err;
		if (create_ort_session(impl_->rt, impl_->model_bytes, true, impl_->device_id, impl_->cpu_threads,
				       &new_session, rebuild_err)) {
			api->ReleaseSession(impl_->session);
			impl_->session = new_session;
			impl_->compiled_net_w = lb.net_width;
			impl_->compiled_net_h = lb.net_height;
		}
	} else if (impl_->compiled_net_w == 0) {
		impl_->compiled_net_w = lb.net_width;
		impl_->compiled_net_h = lb.net_height;
	}

	preprocess_rgba_to_dbnet_nchw(rgba, stride, lb, impl_->input_buffer);

	const std::array<int64_t, 4> input_shape = {1, 3, lb.net_height, lb.net_width};
	OrtValue *input_tensor = nullptr;
	if (OrtStatus *in_st = api->CreateTensorWithDataAsOrtValue(
		    impl_->cpu_memory_info, impl_->input_buffer.data(), impl_->input_buffer.size() * sizeof(float),
		    input_shape.data(), input_shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input_tensor)) {
		error = "CreateTensorWithDataAsOrtValue failed: " + consume_ort_status(api, in_st);
		return false;
	}

	OrtValue *output_tensor = nullptr;
	struct TensorGuard {
		const OrtApi *api;
		OrtValue *in;
		OrtValue **out;
		~TensorGuard()
		{
			if (in)
				api->ReleaseValue(in);
			if (out && *out)
				api->ReleaseValue(*out);
		}
	} guard{api, input_tensor, &output_tensor};

	const char *input_names[1] = {impl_->input_name.c_str()};
	const char *output_names[1] = {impl_->output_name.c_str()};
	if (OrtStatus *run_st =
		    api->Run(impl_->session, nullptr, input_names, &input_tensor, 1, output_names, 1, &output_tensor)) {
		error = "OrtApi::Run failed: " + consume_ort_status(api, run_st);
		return false;
	}

	if (!output_tensor) {
		error = "ONNX Runtime returned null DBNet output tensor";
		return false;
	}

	OrtTensorTypeAndShapeInfo *info = nullptr;
	if (OrtStatus *st = api->GetTensorTypeAndShape(output_tensor, &info)) {
		error = "GetTensorTypeAndShape failed: " + consume_ort_status(api, st);
		return false;
	}
	size_t ndim = 0;
	if (OrtStatus *nd_st = api->GetDimensionsCount(info, &ndim)) {
		api->ReleaseTensorTypeAndShapeInfo(info);
		error = "GetDimensionsCount failed: " + consume_ort_status(api, nd_st);
		return false;
	}
	std::vector<int64_t> dims(ndim);
	if (OrtStatus *gd_st = api->GetDimensions(info, dims.data(), ndim)) {
		api->ReleaseTensorTypeAndShapeInfo(info);
		error = "GetDimensions failed: " + consume_ort_status(api, gd_st);
		return false;
	}
	api->ReleaseTensorTypeAndShapeInfo(info);

	int map_h = 0;
	int map_w = 0;
	if (!extract_hw_from_prob_shape(dims, map_h, map_w)) {
		error = "unexpected DBNet output tensor shape (expected [1,1,H,W], [1,H,W], or [H,W])";
		return false;
	}

	float *prob_data = nullptr;
	if (OrtStatus *ptr_st = api->GetTensorMutableData(output_tensor, reinterpret_cast<void **>(&prob_data))) {
		error = "GetTensorMutableData failed: " + consume_ort_status(api, ptr_st);
		return false;
	}

	return decode_dbnet_probability_map(prob_data, map_w, map_h, lb, impl_->prob_threshold, impl_->mask_padding,
					    impl_->mask_max_dim, out, error);
}

const std::string &OnnxTextDetector::active_provider() const
{
	return impl_->active_provider;
}

const std::string &OnnxTextDetector::fallback_reason() const
{
	return impl_->fallback_reason;
}

float OnnxTextDetector::prob_threshold() const
{
	return impl_->prob_threshold;
}

void OnnxTextDetector::set_prob_threshold(float threshold)
{
	if (std::isfinite(threshold))
		impl_->prob_threshold = std::clamp(threshold, 0.05f, 0.95f);
}

float OnnxTextDetector::mask_padding() const
{
	return impl_->mask_padding;
}

void OnnxTextDetector::set_mask_padding(float padding)
{
	if (std::isfinite(padding))
		impl_->mask_padding = std::clamp(padding, 0.0f, 1.0f);
}

bool OnnxTextDetector::has_dynamic_input_shape() const
{
	return impl_->dynamic_spatial;
}

int OnnxTextDetector::fixed_input_width() const
{
	return impl_->fixed_w;
}

int OnnxTextDetector::fixed_input_height() const
{
	return impl_->fixed_h;
}

int OnnxTextDetector::input_long_side() const
{
	return impl_->input_long_side;
}

void OnnxTextDetector::set_input_long_side(int long_side)
{
	impl_->input_long_side = clamp_text_long_side(long_side);
}

int OnnxTextDetector::mask_max_dim() const
{
	return impl_->mask_max_dim;
}

void OnnxTextDetector::set_mask_max_dim(int max_dim)
{
	impl_->mask_max_dim = clamp_mask_max_dim(max_dim);
}
