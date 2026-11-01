// Runs the real model on raw RGBA frames.
//   detector_smoke <libmediapipe.dll> <model.tflite> <frame.rgba> <width> <height> [min_faces]
// Prints detections and timing. Exits non-zero if fewer than min_faces are found.

#include "face-detector.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>

int main(int argc, char **argv)
{
	if (argc < 6) {
		std::fprintf(stderr, "usage: %s <dll> <model> <frame.rgba> <width> <height> [min_faces]\n", argv[0]);
		return 2;
	}
	const int width = std::atoi(argv[4]);
	const int height = std::atoi(argv[5]);
	const size_t min_faces = argc > 6 ? std::atoi(argv[6]) : 0;

	std::ifstream file(argv[3], std::ios::binary);
	const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
	if (bytes.size() != static_cast<size_t>(width) * height * 4) {
		std::fprintf(stderr, "frame is %zu bytes, expected %d\n", bytes.size(), width * height * 4);
		return 2;
	}

	std::string error;
	const auto create_start = std::chrono::steady_clock::now();
	auto detector = MediaPipeFaceDetector::create(argv[1], argv[2], error);
	if (!detector) {
		std::fprintf(stderr, "create failed: %s\n", error.c_str());
		return 1;
	}
	const auto create_ms =
		std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - create_start).count();

	std::vector<FaceDetection> faces;
	double best_ms = 1e9;
	double total_ms = 0;
	constexpr int kRuns = 50;
	for (int i = 0; i < kRuns; i++) {
		const auto start = std::chrono::steady_clock::now();
		if (!detector->detect(reinterpret_cast<const uint8_t *>(bytes.data()), width, height, faces, error)) {
			std::fprintf(stderr, "detect failed: %s\n", error.c_str());
			return 1;
		}
		const double ms =
			std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		best_ms = std::min(best_ms, ms);
		total_ms += ms;
	}

	std::printf("create %.1f ms, detect avg %.2f ms, best %.2f ms, %zu face(s)\n", create_ms, total_ms / kRuns,
		    best_ms, faces.size());
	for (const FaceDetection &face : faces)
		std::printf("  center (%.3f, %.3f) size (%.3f x %.3f) score %.3f angle %.3f\n", face.cx, face.cy,
			    face.width, face.height, face.score, face.angle);
	return faces.size() >= min_faces ? 0 : 1;
}
