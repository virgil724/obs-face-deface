#include "hand-pose-guard.hpp"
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

constexpr float kPi = 3.14159265358979323846f;

// Official MediaPipe 21-landmark hand skeleton connections.
constexpr std::pair<int, int> kHandConnections[] = {
	// Palm
	{0, 1}, {0, 5}, {5, 9}, {9, 13}, {13, 17}, {0, 17},
	// Thumb
	{1, 2}, {2, 3}, {3, 4},
	// Index
	{5, 6}, {6, 7}, {7, 8},
	// Middle
	{9, 10}, {10, 11}, {11, 12},
	// Ring
	{13, 14}, {14, 15}, {15, 16},
	// Pinky
	{17, 18}, {18, 19}, {19, 20},
};

// Palm polygon fan triangles (wrist 0 to MCP knuckle chain 1-2-5-9-13-17).
constexpr std::array<int, 3> kPalmTriangles[] = {
	{0, 1, 2},
	{0, 2, 5},
	{0, 5, 9},
	{0, 9, 13},
	{0, 13, 17},
};

// MediaPipe 33-landmark pose indices relevant to head + neck estimation.
constexpr size_t kPoseNose = 0;
constexpr size_t kPoseLeftEye = 2;
constexpr size_t kPoseRightEye = 5;
constexpr size_t kPoseLeftEar = 7;
constexpr size_t kPoseRightEar = 8;
constexpr size_t kPoseMouthLeft = 9;
constexpr size_t kPoseMouthRight = 10;
constexpr size_t kPoseLeftShoulder = 11;
constexpr size_t kPoseRightShoulder = 12;

struct HandPoseApi {
	MpHandLandmarkerCreateFn hand_create;
	MpHandLandmarkerDetectImageFn hand_detect_image;
	MpHandLandmarkerDetectForVideoFn hand_detect_video;
	MpHandLandmarkerCloseResultFn hand_close_result;
	MpHandLandmarkerCloseFn hand_close;

	MpPoseLandmarkerCreateFn pose_create;
	MpPoseLandmarkerDetectImageFn pose_detect_image;
	MpPoseLandmarkerDetectForVideoFn pose_detect_video;
	MpPoseLandmarkerCloseResultFn pose_close_result;
	MpPoseLandmarkerCloseFn pose_close;

	MpImageCreateFromUint8DataFn image_create;
	MpImageFreeFn image_free;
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

const HandPoseApi *load_api(const std::string &dll_path, std::string &error)
{
	static std::mutex mutex;
	static HandPoseApi api;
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

	if (!resolve(module, "MpHandLandmarkerCreate", api.hand_create, error) ||
	    !resolve(module, "MpHandLandmarkerDetectImage", api.hand_detect_image, error) ||
	    !resolve(module, "MpHandLandmarkerDetectForVideo", api.hand_detect_video, error) ||
	    !resolve(module, "MpHandLandmarkerCloseResult", api.hand_close_result, error) ||
	    !resolve(module, "MpHandLandmarkerClose", api.hand_close, error) ||
	    !resolve(module, "MpPoseLandmarkerCreate", api.pose_create, error) ||
	    !resolve(module, "MpPoseLandmarkerDetectImage", api.pose_detect_image, error) ||
	    !resolve(module, "MpPoseLandmarkerDetectForVideo", api.pose_detect_video, error) ||
	    !resolve(module, "MpPoseLandmarkerCloseResult", api.pose_close_result, error) ||
	    !resolve(module, "MpPoseLandmarkerClose", api.pose_close, error) ||
	    !resolve(module, "MpImageCreateFromUint8Data", api.image_create, error) ||
	    !resolve(module, "MpImageFree", api.image_free, error) ||
	    !resolve(module, "MpErrorFree", api.error_free, error))
		return nullptr;

	loaded = true;
	return &api;
}

const HandPoseApi &api()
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

bool read_model_file(const std::string &model_path, std::vector<char> &out, std::string &error)
{
	std::ifstream file(std::filesystem::path(to_wide(model_path)), std::ios::binary);
	if (!file) {
		error = "cannot read model " + model_path;
		return false;
	}
	out.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
	if (out.empty()) {
		error = "model file is empty: " + model_path;
		return false;
	}
	return true;
}

float dist_sq_point_segment(float px, float py, float ax, float ay, float bx, float by)
{
	const float dx = bx - ax;
	const float dy = by - ay;
	const float len_sq = dx * dx + dy * dy;
	float t = 0.0f;
	if (len_sq > 1e-6f)
		t = std::clamp(((px - ax) * dx + (py - ay) * dy) / len_sq, 0.0f, 1.0f);
	const float qx = ax + t * dx;
	const float qy = ay + t * dy;
	const float ex = px - qx;
	const float ey = py - qy;
	return ex * ex + ey * ey;
}

void draw_capsule(uint8_t *mask, int w, int h, float ax, float ay, float bx, float by, float radius)
{
	const int min_x = std::max(0, static_cast<int>(std::floor(std::min(ax, bx) - radius)));
	const int max_x = std::min(w - 1, static_cast<int>(std::ceil(std::max(ax, bx) + radius)));
	const int min_y = std::max(0, static_cast<int>(std::floor(std::min(ay, by) - radius)));
	const int max_y = std::min(h - 1, static_cast<int>(std::ceil(std::max(ay, by) + radius)));
	const float r_sq = radius * radius;

	for (int y = min_y; y <= max_y; y++) {
		uint8_t *row = mask + static_cast<size_t>(y) * static_cast<size_t>(w);
		const float py = static_cast<float>(y) + 0.5f;
		for (int x = min_x; x <= max_x; x++) {
			const float px = static_cast<float>(x) + 0.5f;
			if (dist_sq_point_segment(px, py, ax, ay, bx, by) <= r_sq)
				row[x] = 255;
		}
	}
}

float edge_fn(float ax, float ay, float bx, float by, float cx, float cy)
{
	return (cx - ax) * (by - ay) - (cy - ay) * (bx - ax);
}

void fill_triangle(uint8_t *mask, int w, int h, float x0, float y0, float x1, float y1, float x2, float y2)
{
	const float area = edge_fn(x0, y0, x1, y1, x2, y2);
	if (std::fabs(area) < 1e-4f)
		return;
	if (area < 0.0f) {
		std::swap(x1, x2);
		std::swap(y1, y2);
	}

	const int min_x = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
	const int max_x = std::min(w - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
	const int min_y = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
	const int max_y = std::min(h - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));

	for (int y = min_y; y <= max_y; y++) {
		uint8_t *row = mask + static_cast<size_t>(y) * static_cast<size_t>(w);
		const float py = static_cast<float>(y) + 0.5f;
		for (int x = min_x; x <= max_x; x++) {
			const float px = static_cast<float>(x) + 0.5f;
			const float w0 = edge_fn(x1, y1, x2, y2, px, py);
			const float w1 = edge_fn(x2, y2, x0, y0, px, py);
			const float w2 = edge_fn(x0, y0, x1, y1, px, py);
			if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f)
				row[x] = 255;
		}
	}
}

bool landmark_usable(const PoseLandmarkPoint &lm, float min_vis)
{
	if (!std::isfinite(lm.x) || !std::isfinite(lm.y))
		return false;
	if (lm.has_visibility && lm.visibility < min_vis)
		return false;
	if (lm.has_presence && lm.presence < min_vis)
		return false;
	return true;
}

} // namespace

// ---- Hand Keep-Mask Rasterizer & Detector ----

void rasterize_hand_keep_mask(const std::vector<HandDetection> &hands, int mask_width, int mask_height,
			      float dilation_ratio, float min_dilation_px, WorkspaceRoiMode roi_mode,
			      const NormalizedBox &workspace_roi, std::vector<uint8_t> &out_mask)
{
	if (mask_width <= 0 || mask_height <= 0) {
		out_mask.clear();
		return;
	}

	const size_t total = static_cast<size_t>(mask_width) * static_cast<size_t>(mask_height);
	out_mask.assign(total, 0);

	const float fw = static_cast<float>(mask_width);
	const float fh = static_cast<float>(mask_height);
	const float clamped_ratio = std::max(0.0f, dilation_ratio);
	const float clamped_min_px = std::max(1.0f, min_dilation_px);

	for (const HandDetection &hand : hands) {
		std::array<float, HandDetection::kNumLandmarks> px{};
		std::array<float, HandDetection::kNumLandmarks> py{};
		for (size_t i = 0; i < HandDetection::kNumLandmarks; i++) {
			px[i] = hand.landmarks[i].x * fw;
			py[i] = hand.landmarks[i].y * fh;
		}

		// Estimate hand scale in mask pixels from wrist (0) -> middle MCP (9) and index (5) -> pinky (17).
		const float palm_len = std::hypot(px[9] - px[0], py[9] - py[0]);
		const float palm_wid = std::hypot(px[17] - px[5], py[17] - py[5]);
		const float hand_span = std::max(palm_len, palm_wid);
		const float finger_radius = std::max(clamped_min_px, hand_span * clamped_ratio);
		const float palm_radius = finger_radius * 1.25f;

		// Fill palm interior triangles so the whole palm is solid keep-mask.
		for (const auto &tri : kPalmTriangles) {
			fill_triangle(out_mask.data(), mask_width, mask_height, px[tri[0]], py[tri[0]], px[tri[1]],
				      py[tri[1]], px[tri[2]], py[tri[2]]);
		}

		// Draw dilated capsules along all 21 bone segments.
		for (size_t c = 0; c < std::size(kHandConnections); c++) {
			const auto [a, b] = kHandConnections[c];
			const float r = (c < 6) ? palm_radius : finger_radius;
			draw_capsule(out_mask.data(), mask_width, mask_height, px[a], py[a], px[b], py[b], r);
		}
	}

	if (roi_mode != WorkspaceRoiMode::None && workspace_roi.width > 0.0f && workspace_roi.height > 0.0f) {
		const float rx0 = std::clamp(workspace_roi.x, 0.0f, 1.0f) * fw;
		const float ry0 = std::clamp(workspace_roi.y, 0.0f, 1.0f) * fh;
		const float rx1 = std::clamp(workspace_roi.x + workspace_roi.width, 0.0f, 1.0f) * fw;
		const float ry1 = std::clamp(workspace_roi.y + workspace_roi.height, 0.0f, 1.0f) * fh;

		const int x0 = std::clamp(static_cast<int>(std::floor(rx0)), 0, mask_width);
		const int y0 = std::clamp(static_cast<int>(std::floor(ry0)), 0, mask_height);
		const int x1 = std::clamp(static_cast<int>(std::ceil(rx1)), 0, mask_width);
		const int y1 = std::clamp(static_cast<int>(std::ceil(ry1)), 0, mask_height);

		if (roi_mode == WorkspaceRoiMode::Union) {
			for (int y = y0; y < y1; y++) {
				uint8_t *row = out_mask.data() + static_cast<size_t>(y) * static_cast<size_t>(mask_width);
				for (int x = x0; x < x1; x++)
					row[x] = 255;
			}
		} else if (roi_mode == WorkspaceRoiMode::Intersect) {
			for (int y = 0; y < mask_height; y++) {
				uint8_t *row = out_mask.data() + static_cast<size_t>(y) * static_cast<size_t>(mask_width);
				if (y < y0 || y >= y1) {
					std::memset(row, 0, static_cast<size_t>(mask_width));
				} else {
					for (int x = 0; x < x0; x++)
						row[x] = 0;
					for (int x = x1; x < mask_width; x++)
						row[x] = 0;
				}
			}
		}
	}
}

std::unique_ptr<HandKeepMaskDetector> HandKeepMaskDetector::create(const std::string &dll_path,
								   const std::string &model_path,
								   const HandKeepMaskOptions &options,
								   std::string &error)
{
	if (!load_api(dll_path, error))
		return nullptr;

	std::unique_ptr<HandKeepMaskDetector> detector(new HandKeepMaskDetector());
	detector->options_ = options;
	if (!read_model_file(model_path, detector->model_, error))
		return nullptr;

	MpHandLandmarkerOptions c_opts = {};
	c_opts.base_options.model_asset_buffer = detector->model_.data();
	c_opts.base_options.model_asset_buffer_count = static_cast<unsigned int>(detector->model_.size());
	c_opts.base_options.delegate = MP_DELEGATE_CPU;
	c_opts.base_options.host_system = MP_HOST_SYSTEM_WINDOWS;
	c_opts.running_mode = options.use_video_mode ? MP_RUNNING_MODE_VIDEO : MP_RUNNING_MODE_IMAGE;
	c_opts.num_hands = std::max(1, options.max_hands);
	c_opts.min_hand_detection_confidence = options.min_detection_confidence;
	c_opts.min_hand_presence_confidence = options.min_presence_confidence;
	c_opts.min_tracking_confidence = options.min_tracking_confidence;
	c_opts.result_callback = nullptr;

	MpHandLandmarkerPtr handle = nullptr;
	char *message = nullptr;
	if (api().hand_create(&c_opts, &handle, &message) != kMpOk) {
		error = take_error(message, "MpHandLandmarkerCreate failed");
		return nullptr;
	}
	detector->handle_ = handle;
	return detector;
}

HandKeepMaskDetector::~HandKeepMaskDetector()
{
	if (!handle_)
		return;
	char *message = nullptr;
	if (api().hand_close(static_cast<MpHandLandmarkerPtr>(handle_), &message) != kMpOk && message)
		api().error_free(message);
}

void HandKeepMaskDetector::set_mask_size(int width, int height)
{
	options_.mask_width = std::max(1, width);
	options_.mask_height = std::max(1, height);
}

void HandKeepMaskDetector::set_dilation(float dilation_ratio, float min_dilation_px)
{
	options_.dilation_ratio = std::max(0.0f, dilation_ratio);
	options_.min_dilation_px = std::max(1.0f, min_dilation_px);
}

void HandKeepMaskDetector::set_workspace_roi(WorkspaceRoiMode mode, const NormalizedBox &roi)
{
	options_.roi_mode = mode;
	options_.workspace_roi = roi;
}

bool HandKeepMaskDetector::detect(const uint8_t *rgba, int width, int height, HandKeepMaskResult &out,
				  std::string &error)
{
	if (options_.use_video_mode) {
		error = "HandKeepMaskDetector created in video mode; call detect_for_video()";
		return false;
	}
	return detect_impl(rgba, width, height, false, 0, out, error);
}

bool HandKeepMaskDetector::detect_for_video(const uint8_t *rgba, int width, int height, int64_t timestamp_ms,
					    HandKeepMaskResult &out, std::string &error)
{
	if (!options_.use_video_mode) {
		error = "HandKeepMaskDetector created in image mode; call detect()";
		return false;
	}
	return detect_impl(rgba, width, height, true, timestamp_ms, out, error);
}

bool HandKeepMaskDetector::detect_impl(const uint8_t *rgba, int width, int height, bool is_video, int64_t timestamp_ms,
				       HandKeepMaskResult &out, std::string &error)
{
	out.hands.clear();
	out.mask_width = options_.mask_width;
	out.mask_height = options_.mask_height;
	out.keep_mask.clear();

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

	MpHandLandmarkerResult result = {};
	const MpStatus status =
		is_video ? api().hand_detect_video(static_cast<MpHandLandmarkerPtr>(handle_), image, nullptr,
						   timestamp_ms, &result, &message)
			 : api().hand_detect_image(static_cast<MpHandLandmarkerPtr>(handle_), image, nullptr, &result,
						   &message);
	api().image_free(image);
	if (status != kMpOk) {
		error = take_error(message, is_video ? "MpHandLandmarkerDetectForVideo failed"
						     : "MpHandLandmarkerDetectImage failed");
		return false;
	}

	out.hands.reserve(result.hand_landmarks_count);
	for (uint32_t i = 0; i < result.hand_landmarks_count; i++) {
		const MpNormalizedLandmarks &lms = result.hand_landmarks[i];
		if (!lms.landmarks || lms.landmarks_count < HandDetection::kNumLandmarks)
			continue;

		HandDetection det{};
		float min_x = 1.0f;
		float min_y = 1.0f;
		float max_x = 0.0f;
		float max_y = 0.0f;
		for (size_t j = 0; j < HandDetection::kNumLandmarks; j++) {
			const MpNormalizedLandmark &src = lms.landmarks[j];
			det.landmarks[j] = {src.x, src.y, src.z};
			min_x = std::min(min_x, src.x);
			min_y = std::min(min_y, src.y);
			max_x = std::max(max_x, src.x);
			max_y = std::max(max_y, src.y);
		}

		// Pad normalized bbox slightly to reflect finger width beyond skeletal centerlines.
		const float span = std::max(max_x - min_x, max_y - min_y);
		const float pad = std::max(0.015f, span * 0.12f);
		const float bx0 = std::clamp(min_x - pad, 0.0f, 1.0f);
		const float by0 = std::clamp(min_y - pad, 0.0f, 1.0f);
		const float bx1 = std::clamp(max_x + pad, 0.0f, 1.0f);
		const float by1 = std::clamp(max_y + pad, 0.0f, 1.0f);
		det.bbox = {bx0, by0, std::max(0.0f, bx1 - bx0), std::max(0.0f, by1 - by0)};

		if (i < result.handedness_count && result.handedness && result.handedness[i].categories_count > 0 &&
		    result.handedness[i].categories) {
			const MpCategory &cat = result.handedness[i].categories[0];
			det.score = cat.score;
			if (cat.category_name)
				det.handedness = cat.category_name;
		}
		out.hands.push_back(std::move(det));
	}

	api().hand_close_result(&result);

	rasterize_hand_keep_mask(out.hands, options_.mask_width, options_.mask_height, options_.dilation_ratio,
				 options_.min_dilation_px, options_.roi_mode, options_.workspace_roi, out.keep_mask);
	return true;
}

// ---- Pose Head+Neck Conditional Fallback ----

bool compute_head_region_from_pose_landmarks(const PoseLandmarkPoint *landmarks, size_t count,
					     float min_landmark_visibility, float head_padding,
					     PoseHeadRegion &out_region)
{
	out_region = {};
	if (!landmarks || count <= kPoseRightShoulder)
		return false;

	float min_x = 1e9f;
	float min_y = 1e9f;
	float max_x = -1e9f;
	float max_y = -1e9f;
	float sum_x = 0.0f;
	float sum_y = 0.0f;
	float conf_sum = 0.0f;
	int head_count = 0;

	for (size_t i = 0; i <= kPoseMouthRight; i++) {
		if (!landmark_usable(landmarks[i], min_landmark_visibility))
			continue;
		min_x = std::min(min_x, landmarks[i].x);
		min_y = std::min(min_y, landmarks[i].y);
		max_x = std::max(max_x, landmarks[i].x);
		max_y = std::max(max_y, landmarks[i].y);
		sum_x += landmarks[i].x;
		sum_y += landmarks[i].y;
		conf_sum += landmarks[i].has_visibility ? landmarks[i].visibility : 1.0f;
		head_count++;
	}

	const bool left_sh_ok = landmark_usable(landmarks[kPoseLeftShoulder], min_landmark_visibility);
	const bool right_sh_ok = landmark_usable(landmarks[kPoseRightShoulder], min_landmark_visibility);
	const bool both_shoulders = left_sh_ok && right_sh_ok;

	if (head_count == 0 && !both_shoulders)
		return false;

	float shoulder_mid_x = 0.0f;
	float shoulder_mid_y = 0.0f;
	float shoulder_width = 0.0f;
	if (both_shoulders) {
		shoulder_mid_x = 0.5f * (landmarks[kPoseLeftShoulder].x + landmarks[kPoseRightShoulder].x);
		shoulder_mid_y = 0.5f * (landmarks[kPoseLeftShoulder].y + landmarks[kPoseRightShoulder].y);
		shoulder_width = std::hypot(landmarks[kPoseLeftShoulder].x - landmarks[kPoseRightShoulder].x,
					    landmarks[kPoseLeftShoulder].y - landmarks[kPoseRightShoulder].y);
	}

	const float pad = std::max(1.0f, head_padding);

	if (head_count == 0) {
		// Back-turned or severely occluded head: infer a generous head+neck zone above shoulders.
		const float est_w = std::max(0.08f, shoulder_width * 0.55f * pad);
		const float est_h = std::max(0.10f, shoulder_width * 0.72f * pad);
		const float cx = std::clamp(shoulder_mid_x, 0.0f, 1.0f);
		const float cy = std::clamp(shoulder_mid_y - est_h * 0.48f, 0.0f, 1.0f);

		out_region.cx = cx;
		out_region.cy = cy;
		out_region.width = std::min(1.0f, est_w);
		out_region.height = std::min(1.0f, est_h);
		out_region.radius = 0.5f * std::max(out_region.width, out_region.height);
		out_region.confidence =
			0.5f * ((landmarks[kPoseLeftShoulder].has_visibility ? landmarks[kPoseLeftShoulder].visibility : 0.7f) +
				(landmarks[kPoseRightShoulder].has_visibility ? landmarks[kPoseRightShoulder].visibility
									      : 0.7f));
		out_region.has_head_landmarks = false;
		out_region.has_shoulders = true;
		return true;
	}

	// Estimate robust anatomical head scale from ears, eyes, and shoulder width.
	float head_scale = std::max(max_x - min_x, max_y - min_y);
	if (landmark_usable(landmarks[kPoseLeftEar], min_landmark_visibility) &&
	    landmark_usable(landmarks[kPoseRightEar], min_landmark_visibility)) {
		const float ear_dist = std::hypot(landmarks[kPoseLeftEar].x - landmarks[kPoseRightEar].x,
						  landmarks[kPoseLeftEar].y - landmarks[kPoseRightEar].y);
		head_scale = std::max(head_scale, ear_dist * 1.15f);
	}
	if (landmark_usable(landmarks[kPoseLeftEye], min_landmark_visibility) &&
	    landmark_usable(landmarks[kPoseRightEye], min_landmark_visibility)) {
		const float eye_dist = std::hypot(landmarks[kPoseLeftEye].x - landmarks[kPoseRightEye].x,
						  landmarks[kPoseLeftEye].y - landmarks[kPoseRightEye].y);
		head_scale = std::max(head_scale, eye_dist * 2.2f);
	}
	if (both_shoulders) {
		head_scale = std::max(head_scale, shoulder_width * 0.44f);
	}
	head_scale = std::max(head_scale, 0.05f);

	const float mean_x = sum_x / static_cast<float>(head_count);
	const float mean_y = sum_y / static_cast<float>(head_count);

	// Expand generously upward for forehead/hair and downward toward shoulder line for chin/neck.
	float x0 = std::min(min_x, mean_x - 0.5f * head_scale) - 0.35f * head_scale * pad;
	float x1 = std::max(max_x, mean_x + 0.5f * head_scale) + 0.35f * head_scale * pad;
	float y0 = std::min(min_y, mean_y - 0.5f * head_scale) - 0.65f * head_scale * pad;
	float y1 = std::max(max_y, mean_y + 0.5f * head_scale) + 0.45f * head_scale * pad;

	if (both_shoulders) {
		// Extend bottom down to cover the neck when head is above shoulders.
		if (shoulder_mid_y > mean_y) {
			const float neck_bottom = mean_y + (shoulder_mid_y - mean_y) * 0.85f;
			y1 = std::max(y1, neck_bottom);
		}
		// Ensure nose-to-shoulder distance also guards scale on side profiles.
		if (landmark_usable(landmarks[kPoseNose], min_landmark_visibility)) {
			const float nose_to_sh =
				std::hypot(landmarks[kPoseNose].x - shoulder_mid_x, landmarks[kPoseNose].y - shoulder_mid_y);
			const float min_span = nose_to_sh * 0.85f * pad;
			if ((x1 - x0) < min_span) {
				const float cx = 0.5f * (x0 + x1);
				x0 = cx - 0.5f * min_span;
				x1 = cx + 0.5f * min_span;
			}
		}
	}

	x0 = std::clamp(x0, 0.0f, 1.0f);
	y0 = std::clamp(y0, 0.0f, 1.0f);
	x1 = std::clamp(x1, 0.0f, 1.0f);
	y1 = std::clamp(y1, 0.0f, 1.0f);

	out_region.cx = 0.5f * (x0 + x1);
	out_region.cy = 0.5f * (y0 + y1);
	out_region.width = std::max(0.0f, x1 - x0);
	out_region.height = std::max(0.0f, y1 - y0);
	out_region.radius = 0.5f * std::max(out_region.width, out_region.height);
	out_region.confidence = conf_sum / static_cast<float>(head_count);
	out_region.has_head_landmarks = true;
	out_region.has_shoulders = both_shoulders;
	return out_region.width > 0.0f && out_region.height > 0.0f;
}

std::unique_ptr<PoseHeadFallback> PoseHeadFallback::create(const std::string &dll_path, const std::string &model_path,
							   const PoseHeadFallbackOptions &options, std::string &error)
{
	if (!load_api(dll_path, error))
		return nullptr;

	std::unique_ptr<PoseHeadFallback> fallback(new PoseHeadFallback());
	fallback->options_ = options;
	if (!read_model_file(model_path, fallback->model_, error))
		return nullptr;

	MpPoseLandmarkerOptions c_opts = {};
	c_opts.base_options.model_asset_buffer = fallback->model_.data();
	c_opts.base_options.model_asset_buffer_count = static_cast<unsigned int>(fallback->model_.size());
	c_opts.base_options.delegate = MP_DELEGATE_CPU;
	c_opts.base_options.host_system = MP_HOST_SYSTEM_WINDOWS;
	c_opts.running_mode = options.use_video_mode ? MP_RUNNING_MODE_VIDEO : MP_RUNNING_MODE_IMAGE;
	c_opts.num_poses = std::max(1, options.max_poses);
	c_opts.min_pose_detection_confidence = options.min_detection_confidence;
	c_opts.min_pose_presence_confidence = options.min_presence_confidence;
	c_opts.min_tracking_confidence = options.min_tracking_confidence;
	c_opts.output_segmentation_masks = false;
	c_opts.result_callback = nullptr;

	MpPoseLandmarkerPtr handle = nullptr;
	char *message = nullptr;
	if (api().pose_create(&c_opts, &handle, &message) != kMpOk) {
		error = take_error(message, "MpPoseLandmarkerCreate failed");
		return nullptr;
	}
	fallback->handle_ = handle;
	return fallback;
}

PoseHeadFallback::~PoseHeadFallback()
{
	if (!handle_)
		return;
	char *message = nullptr;
	if (api().pose_close(static_cast<MpPoseLandmarkerPtr>(handle_), &message) != kMpOk && message)
		api().error_free(message);
}

bool PoseHeadFallback::detect_heads(const uint8_t *rgba, int width, int height, std::vector<PoseHeadRegion> &regions,
				    std::string &error)
{
	if (options_.use_video_mode) {
		error = "PoseHeadFallback created in video mode; call detect_heads_for_video()";
		return false;
	}
	return detect_impl(rgba, width, height, false, 0, regions, error);
}

bool PoseHeadFallback::detect_heads_for_video(const uint8_t *rgba, int width, int height, int64_t timestamp_ms,
					      std::vector<PoseHeadRegion> &regions, std::string &error)
{
	if (!options_.use_video_mode) {
		error = "PoseHeadFallback created in image mode; call detect_heads()";
		return false;
	}
	return detect_impl(rgba, width, height, true, timestamp_ms, regions, error);
}

bool PoseHeadFallback::detect_impl(const uint8_t *rgba, int width, int height, bool is_video, int64_t timestamp_ms,
				   std::vector<PoseHeadRegion> &regions, std::string &error)
{
	regions.clear();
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

	MpPoseLandmarkerResult result = {};
	const MpStatus status =
		is_video ? api().pose_detect_video(static_cast<MpPoseLandmarkerPtr>(handle_), image, nullptr,
						   timestamp_ms, &result, &message)
			 : api().pose_detect_image(static_cast<MpPoseLandmarkerPtr>(handle_), image, nullptr, &result,
						   &message);
	api().image_free(image);
	if (status != kMpOk) {
		error = take_error(message, is_video ? "MpPoseLandmarkerDetectForVideo failed"
						     : "MpPoseLandmarkerDetectImage failed");
		return false;
	}

	std::vector<PoseLandmarkPoint> pts;
	for (uint32_t i = 0; i < result.pose_landmarks_count; i++) {
		const MpNormalizedLandmarks &lms = result.pose_landmarks[i];
		if (!lms.landmarks || lms.landmarks_count == 0)
			continue;

		pts.resize(lms.landmarks_count);
		for (uint32_t j = 0; j < lms.landmarks_count; j++) {
			const MpNormalizedLandmark &src = lms.landmarks[j];
			pts[j] = {
				src.x,
				src.y,
				src.z,
				src.visibility,
				src.presence,
				src.has_visibility,
				src.has_presence,
			};
		}

		PoseHeadRegion region{};
		if (compute_head_region_from_pose_landmarks(pts.data(), pts.size(), options_.min_landmark_visibility,
							    options_.head_padding, region)) {
			regions.push_back(region);
		}
	}

	api().pose_close_result(&result);
	return true;
}

// ---- Overhead 180-Degree Frame Rotation ----

void rotate_rgba_180(const uint8_t *src, int width, int height, uint32_t src_stride, uint8_t *dst)
{
	if (!src || !dst || width <= 0 || height <= 0)
		return;
	const uint32_t stride = src_stride == 0 ? static_cast<uint32_t>(width) * 4u : src_stride;

	for (int y = 0; y < height; y++) {
		const uint32_t *src_row =
			reinterpret_cast<const uint32_t *>(src + static_cast<size_t>(height - 1 - y) * stride);
		uint32_t *dst_row =
			reinterpret_cast<uint32_t *>(dst + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u);
		for (int x = 0; x < width; x++)
			dst_row[x] = src_row[width - 1 - x];
	}
}

std::vector<uint8_t> rotate_rgba_180(const uint8_t *src, int width, int height, uint32_t src_stride)
{
	if (!src || width <= 0 || height <= 0)
		return {};
	std::vector<uint8_t> dst(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u);
	rotate_rgba_180(src, width, height, src_stride, dst.data());
	return dst;
}

void map_box_from_rotated_180(float &cx, float &cy, float &angle_rad)
{
	cx = 1.0f - cx;
	cy = 1.0f - cy;
	angle_rad += kPi;
	while (angle_rad > kPi)
		angle_rad -= 2.0f * kPi;
	while (angle_rad < -kPi)
		angle_rad += 2.0f * kPi;
}
