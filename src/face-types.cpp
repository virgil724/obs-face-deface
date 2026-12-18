#include "face-types.hpp"

#include <algorithm>
#include <cmath>

namespace {

// BlazeFace keypoint order: right eye, left eye, nose, mouth, right ear, left ear.
constexpr uint32_t kRightEye = 0;
constexpr uint32_t kLeftEye = 1;
constexpr uint32_t kNoseTip = 2;
constexpr uint32_t kRightEar = 4;
constexpr uint32_t kLeftEar = 5;

} // namespace

float compute_profile_risk(const std::array<FaceKeypoint, kBlazeFaceKeypointCount> &keypoints, uint32_t keypoint_count,
			   float frame_width, float frame_height)
{
	if (keypoint_count <= kNoseTip)
		return 0.0f;

	const float sx = frame_width > 0.0f ? frame_width : 1.0f;
	const float sy = frame_height > 0.0f ? frame_height : 1.0f;

	const auto scaled = [&](uint32_t index) -> FaceKeypoint {
		return {keypoints[index].x * sx, keypoints[index].y * sy};
	};

	const FaceKeypoint r_eye = scaled(kRightEye);
	const FaceKeypoint l_eye = scaled(kLeftEye);
	const FaceKeypoint nose = scaled(kNoseTip);

	const float eye_dx = l_eye.x - r_eye.x;
	const float eye_dy = l_eye.y - r_eye.y;
	const float eye_span = std::hypot(eye_dx, eye_dy);

	if (eye_span < 1e-4f) {
		// Eyes nearly coincident: if ears still span a head, the face is in steep profile.
		if (keypoint_count > kLeftEar) {
			const FaceKeypoint r_ear = scaled(kRightEar);
			const FaceKeypoint l_ear = scaled(kLeftEar);
			if (std::hypot(l_ear.x - r_ear.x, l_ear.y - r_ear.y) > 1e-4f)
				return 1.0f;
		}
		return 0.0f;
	}

	const float ux = eye_dx / eye_span;
	const float uy = eye_dy / eye_span;
	const auto project = [&](const FaceKeypoint &p) { return p.x * ux + p.y * uy; };

	const float eye_mid = 0.5f * (project(r_eye) + project(l_eye));
	const float eye_half = 0.5f * eye_span;
	const float nose_proj = project(nose);
	const float eye_ratio = std::abs(nose_proj - eye_mid) / eye_half;
	const float eye_risk = std::clamp((eye_ratio - 0.15f) / 0.85f, 0.0f, 1.0f);

	float ear_risk = 0.0f;
	if (keypoint_count > kLeftEar) {
		const float r_ear_proj = project(scaled(kRightEar));
		const float l_ear_proj = project(scaled(kLeftEar));
		const float ear_half = 0.5f * std::abs(l_ear_proj - r_ear_proj);
		if (ear_half > 1e-4f) {
			const float ear_mid = 0.5f * (r_ear_proj + l_ear_proj);
			const float ear_ratio = std::abs(nose_proj - ear_mid) / ear_half;
			ear_risk = std::clamp((ear_ratio - 0.15f) / 0.65f, 0.0f, 1.0f);
		}
	}

	return std::clamp(std::max(eye_risk, ear_risk), 0.0f, 1.0f);
}

void union_r8_masks(TextMaskBuffer &dst, const TextMaskBuffer &src)
{
	if (!src.valid())
		return;
	if (!dst.valid()) {
		dst.width = src.width;
		dst.height = src.height;
		const size_t n = static_cast<size_t>(src.width) * static_cast<size_t>(src.height);
		dst.data.assign(src.data.begin(), src.data.begin() + static_cast<ptrdiff_t>(n));
		return;
	}

	const size_t dst_n = static_cast<size_t>(dst.width) * static_cast<size_t>(dst.height);
	if (dst.width == src.width && dst.height == src.height) {
		for (size_t i = 0; i < dst_n; ++i) {
			if (src.data[i] > dst.data[i])
				dst.data[i] = src.data[i];
		}
		return;
	}

	// Resample `src` onto `dst` with a max over the full src span each dst pixel
	// covers, so thin text rows/columns are never skipped when src is larger.
	auto span = [](int i, int src_len, int dst_len, int &lo, int &hi) {
		lo = std::clamp(static_cast<int>((static_cast<int64_t>(i) * src_len) / dst_len), 0, src_len - 1);
		hi = static_cast<int>((static_cast<int64_t>(i + 1) * src_len + dst_len - 1) / dst_len);
		hi = std::clamp(hi, lo + 1, src_len);
	};
	for (int y = 0; y < dst.height; ++y) {
		int sy0 = 0, sy1 = 0;
		span(y, src.height, dst.height, sy0, sy1);
		uint8_t *dst_row = dst.data.data() + static_cast<size_t>(y) * static_cast<size_t>(dst.width);
		for (int x = 0; x < dst.width; ++x) {
			int sx0 = 0, sx1 = 0;
			span(x, src.width, dst.width, sx0, sx1);
			uint8_t v = dst_row[x];
			for (int sy = sy0; sy < sy1; ++sy) {
				const uint8_t *src_row =
					src.data.data() + static_cast<size_t>(sy) * static_cast<size_t>(src.width);
				for (int sx = sx0; sx < sx1; ++sx)
					v = std::max(v, src_row[sx]);
			}
			dst_row[x] = v;
		}
	}
}
