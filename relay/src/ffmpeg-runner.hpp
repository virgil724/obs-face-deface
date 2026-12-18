/*
 * Cross-platform FFmpeg orchestrator for deface-relay (Windows CreateProcessW /
 * Linux fork+execvp), plus Raw Pipe Mode (--raw-stdio) for custom pipelines.
 *
 * Supports:
 *   - ffprobe auto-detection of source width / height / fps / audio stream
 *   - Hardware-accelerated FFmpeg decoder -> raw RGBA stdout pipe
 *   - Hardware-accelerated FFmpeg encoder (NVENC / AMF / libx264) with
 *     A/V-synced audio pass-through (-itsoffset <delay_sec> -map 0:v:0 -map 1:a? -c:a copy)
 *   - Clean process teardown on EOF / SIGINT / SIGTERM with zero zombies
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace relay {

struct StreamProbeResult {
	uint32_t width = 0;
	uint32_t height = 0;
	double fps = 0.0;
	bool has_audio = false;
};

struct FfmpegConfig {
	std::string input_url;
	std::string output_url;
	std::string ffmpeg_bin = "ffmpeg";
	std::string ffprobe_bin = "ffprobe";

	// 0 = auto-probe via ffprobe (fallback: 1920x1080 @ 30 fps).
	uint32_t width = 0;
	uint32_t height = 0;
	double fps = 0.0;

	// "auto", "cuda", "d3d11va", "vaapi", "none"
	std::string hwaccel = "auto";
	// "auto", "h264_nvenc", "hevc_nvenc", "h264_amf", "libx264"
	std::string encoder = "auto";
	std::string bitrate = "6000k";

	// A/V-synced audio pass-through (-itsoffset = (lookahead_delay_ms + audio_offset_ms) / 1000).
	bool copy_audio = true;
	double lookahead_delay_ms = 150.0;
	double audio_offset_ms = 0.0;

	std::string rtsp_transport = "tcp";

	// Target platform hint for "auto" hwaccel/encoder defaults (overridable in unit tests).
#ifdef __linux__
	bool is_linux_target = true;
#else
	bool is_linux_target = false;
#endif
};

// Pure helpers (unit-testable without spawning FFmpeg).
bool is_rtsp_url(std::string_view url);
std::string detect_output_format(std::string_view output_url);
std::string resolve_hwaccel(std::string_view requested, bool is_linux);
std::string resolve_encoder(std::string_view requested, bool is_linux);
std::string format_fps_arg(double fps);
std::string format_seconds_arg(double seconds);

std::vector<std::string> build_ffprobe_args(const FfmpegConfig &cfg);
std::vector<std::string> build_decoder_args(const FfmpegConfig &cfg);
std::vector<std::string> build_encoder_args(const FfmpegConfig &cfg);

bool parse_ffprobe_output(std::string_view output, StreamProbeResult &out);

// Probes input stream metadata using ffprobe.
bool probe_stream(const FfmpegConfig &cfg, StreamProbeResult &out, std::string &error);

struct ProbeRetryOptions {
	uint32_t max_attempts = 4;
	uint32_t initial_backoff_ms = 250;
	uint32_t max_backoff_ms = 2000;
};

using ProbeFn = std::function<bool(const FfmpegConfig &cfg, StreamProbeResult &out, std::string &error)>;
using SleepFn = std::function<bool(uint32_t sleep_ms)>;

// Probes input stream metadata with bounded exponential backoff retries.
// If `sleep_fn` returns false, probing stops early (cancelled).
bool probe_stream_with_retry(const FfmpegConfig &cfg, StreamProbeResult &out, std::string &error,
			     const ProbeRetryOptions &retry_opts, ProbeFn probe_fn, SleepFn sleep_fn = nullptr,
			     uint32_t *attempts_used = nullptr);

bool probe_stream_with_retry(const FfmpegConfig &cfg, StreamProbeResult &out, std::string &error,
			     const ProbeRetryOptions &retry_opts = {}, SleepFn sleep_fn = nullptr,
			     uint32_t *attempts_used = nullptr);

// Managed FFmpeg decoder + encoder subprocess pair.
class FfmpegRunner {
public:
	FfmpegRunner();
	~FfmpegRunner();

	FfmpegRunner(const FfmpegRunner &) = delete;
	FfmpegRunner &operator=(const FfmpegRunner &) = delete;

	// Starts decoder & encoder child processes.
	// Note: width, height, and fps in `cfg` must be resolved (> 0) before calling start().
	bool start(const FfmpegConfig &cfg, std::string &error);

	// Reads one complete raw RGBA frame (byte_count == width * height * 4) from decoder pipe.
	// Returns false on EOF or pipe error.
	bool read_frame(uint8_t *dst, size_t byte_count);

	// Writes one complete raw RGBA frame to encoder pipe.
	// Returns false on broken pipe or write error.
	bool write_frame(const uint8_t *src, size_t byte_count);

	// Cleanly shuts down encoder & decoder child processes (no zombies).
	void stop();

	bool is_running() const;

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

// Raw stdin/stdout RGBA pipe helper (--raw-stdio mode).
class RawStdioRunner {
public:
	// Configures stdin/stdout to binary mode (needed on Windows).
	static bool init_binary_stdio(std::string &error);

	static bool read_frame(uint8_t *dst, size_t byte_count);
	static bool write_frame(const uint8_t *src, size_t byte_count);
};

} // namespace relay
