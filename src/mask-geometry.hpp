/*
 * Mask geometry and strength formulas, from Moblin's FaceEffect.swift and
 * PixellateEffect.swift (https://github.com/eerimoq/moblin, MIT License).
 *
 * Sizes are all in output pixels.
 */

#pragma once

#include "face-tracker.hpp"

#include <algorithm>
#include <cmath>

// Fully masked inside inner_radius, fading to clear at outer_radius.
struct FaceCircle {
	float cx;
	float cy;
	float inner_radius;
	float outer_radius;
};

struct IconPlacement {
	float cx;
	float cy;
	float height;
	float angle;
};

// Moblin fades over 1.5x the inner radius for blur and pixellate, and 1.2x where
// the mask reveals an unrelated image.
constexpr float kFeatherSoft = 1.5f;
constexpr float kFeatherTight = 1.2f;
// Turned / side-profile faces widen the protective radius by up to +35%.
constexpr float kProfileRadiusBoost = 0.35f;
// Adaptive non-reversible privacy floors relative to the largest active face.
constexpr float kMinBlurSigmaFaceRatio = 0.10f;
constexpr float kMinMosaicBlockFaceRatio = 0.14f;

inline float face_size_pixels(const TrackedFace &face, uint32_t width, uint32_t height)
{
	return std::max(face.width * width, face.height * height);
}

inline float max_face_size_pixels(const std::vector<TrackedFace> &faces, uint32_t width, uint32_t height)
{
	float max_px = 0.0f;
	for (const TrackedFace &face : faces)
		max_px = std::max(max_px, face_size_pixels(face, width, height));
	return max_px;
}

inline float profile_scale_factor(const TrackedFace &face)
{
	return 1.0f + kProfileRadiusBoost * std::clamp(face.profile_risk, 0.0f, 1.0f);
}

inline FaceCircle face_circle(const TrackedFace &face, uint32_t width, uint32_t height, float feather, float scale)
{
	const float inner = face_size_pixels(face, width, height) / 1.7f * scale * profile_scale_factor(face);
	return {face.cx * width, face.cy * height, inner, inner * feather};
}

// Moblin centers the icon a quarter face height above the box and sizes it 1.5x.
// The offset follows the face's roll so tilted heads keep the icon on the head.
inline IconPlacement icon_placement(const TrackedFace &face, uint32_t width, uint32_t height, float scale)
{
	const float size = face_size_pixels(face, width, height);
	const float offset = 0.25f * size;
	return {face.cx * width + std::sin(face.angle) * offset, face.cy * height - std::cos(face.angle) * offset,
		1.5f * size * scale * profile_scale_factor(face), face.angle};
}

inline float blur_sigma_pixels(uint32_t width, float strength)
{
	return static_cast<float>(width) / 50.0f * strength;
}

inline float adaptive_blur_sigma_pixels(uint32_t width, float strength, float max_face_px, bool adaptive_floor)
{
	const float base = blur_sigma_pixels(width, strength);
	if (!adaptive_floor || max_face_px <= 0.0f)
		return base;
	return std::max(base, max_face_px * kMinBlurSigmaFaceRatio);
}

// Snapped so a whole number of blocks fits the longest side.
inline float pixellate_block_pixels(uint32_t width, uint32_t height, float strength)
{
	const float maximum = static_cast<float>(std::max(width, height));
	const float size = 20.0f * (maximum / 1920.0f) * (1.0f + 5.0f * strength);
	return maximum / std::max(std::floor(maximum / size), 1.0f);
}

inline float adaptive_pixellate_block_pixels(uint32_t width, uint32_t height, float strength, float max_face_px,
					     bool adaptive_floor)
{
	const float base = pixellate_block_pixels(width, height, strength);
	if (!adaptive_floor || max_face_px <= 0.0f)
		return base;
	const float floor_block = max_face_px * kMinMosaicBlockFaceRatio;
	const float target = std::max(base, floor_block);
	const float maximum = static_cast<float>(std::max(width, height));
	return maximum / std::max(std::floor(maximum / target), 1.0f);
}
