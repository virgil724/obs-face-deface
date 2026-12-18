/*
 * deface-relay — Standalone MediaMTX / FFmpeg IRL Privacy Relay Engine.
 *
 * Reads video from MediaMTX (RTSP/SRT/RTMP), local files, or raw RGBA stdin,
 * runs asynchronous SCRFD face detection + LookaheadRing + FaceTracker +
 * MotionTripwire + FrameMasker, and publishes A/V-synced anonymized video back
 * to MediaMTX or stdout with a mobile-friendly HTTP Panic & live config UI.
 */

#include "ffmpeg-runner.hpp"
#include "frame-masker.hpp"
#include "http-control.hpp"
#include "relay-pipeline.hpp"
#include "relay-state.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop_requested{false};

void signal_handler(int)
{
	g_stop_requested.store(true, std::memory_order_release);
}

struct CliOptions {
	std::string input_url;
	std::string output_url;
	bool raw_stdio = false;

	std::string model_path;
	std::string text_model_path;
	std::string ort_lib_path;

	uint32_t width = 0;
	uint32_t height = 0;
	double fps = 0.0;

	int detect_res = 960;
	int text_detect_res = 640;
	float confidence = 0.35f;
	relay::MaskStyle mask_type = relay::MaskStyle::Blur;
	float strength = 1.0f;
	float mask_scale = 1.0f;
	uint32_t hold_ms = 500;
	uint32_t coast_ms = 1500;
	float coast_damping = 0.25f;
	uint32_t delay_ms = 150;
	bool lookahead_union = true;
	bool motion_tripwire = false;
	bool blur_text = false;
	float text_threshold = 0.30f;
	float text_mask_padding = 0.25f;
	uint32_t text_stride = 2;

	bool use_gpu = true;
	int device_id = 0;

	std::string hwaccel = "auto";
	std::string encoder = "auto";
	std::string bitrate = "6000k";
	double audio_offset_ms = 0.0;
	bool copy_audio = true;

	std::string http_bind = "127.0.0.1";
	uint16_t http_port = 8090;
	std::string http_token;
	bool enable_http = true;

	std::string state_file;
	bool initial_panic = false;
	bool panic_explicit = false;

	bool one_shot = false;
	uint32_t reconnect_min_ms = 500;
	uint32_t reconnect_max_ms = 10000;
	uint32_t probe_retries = 4;

	bool show_help = false;
};

void print_help()
{
	std::fprintf(
		stderr,
		"deface-relay — Standalone MediaMTX / FFmpeg Privacy Relay\n\n"
		"Usage:\n"
		"  deface-relay --input <url/file> --output <url/file> --model <scrfd.onnx> [options]\n"
		"  deface-relay --raw-stdio --width <W> --height <H> --fps <F> --model <scrfd.onnx> [options]\n\n"
		"I/O Options:\n"
		"  -i, --input <url/file>       Input RTSP/SRT/RTMP URL or media file\n"
		"  -o, --output <url/file>      Output RTSP/SRT/RTMP URL or media file\n"
		"      --raw-stdio              Read raw RGBA from stdin, write masked RGBA to stdout\n"
		"      --width <px>             Output width (auto-probed via ffprobe if omitted)\n"
		"      --height <px>            Output height (auto-probed via ffprobe if omitted)\n"
		"      --fps <rate>             Frame rate (auto-probed via ffprobe if omitted)\n\n"
		"Detector & Privacy Options:\n"
		"      --model <path>           Path to InsightFace SCRFD ONNX model\n"
		"      --ort-lib <path>         Path to onnxruntime.dll / libonnxruntime.so\n"
		"      --detect-res <px>        SCRFD long-side input resolution (default: 960)\n"
		"      --confidence <0..1>      Detection confidence threshold (default: 0.35)\n"
		"      --mask-type <style>      blur | pixelate | solid | solid_core (default: blur)\n"
		"      --strength <float>       Blur / mosaic strength multiplier (default: 1.0)\n"
		"      --mask-scale <float>     Face mask radius scale (default: 1.0)\n"
		"      --hold-ms <ms>           Track hold duration after dropout (default: 500)\n"
		"      --coast-ms <ms>          Velocity coast duration for lost faces (default: 1500)\n"
		"      --coast-damping <0..1>   Exponential velocity brake [0..1] (default: 0.25)\n"
		"      --delay-ms <0..500>      Lookahead ring buffer delay in ms (default: 150)\n"
		"      --no-lookahead-union     Disable future-frame lookahead union\n"
		"      --motion-tripwire        Enable full-frame blackout on sudden whip-pan/cut\n"
		"      --text-model <path>      Optional DBNet ONNX text model (ch_PP-OCRv4_det_infer.onnx)\n"
		"      --blur-text              Enable opt-in DBNet text blur (default: off)\n"
		"      --text-threshold <0..1>  DBNet probability cutoff (default: 0.30)\n"
		"      --text-mask-padding <f>  Text mask dilation padding [0..1] (default: 0.25)\n"
		"      --text-stride <1..8>     Run DBNet every Nth frame (default: 2)\n"
		"      --text-detect-res <px>   DBNet long-side input resolution (default: 640)\n"
		"      --gpu / --cpu            Use CUDA/DirectML GPU (default) or force CPU EP\n"
		"      --device-id <int>        GPU device index (default: 0)\n\n"
		"FFmpeg & Audio Sync Options:\n"
		"      --hwaccel <mode>         auto | cuda | d3d11va | none (default: auto)\n"
		"      --encoder <codec>        auto | h264_nvenc | hevc_nvenc | h264_amf | libx264\n"
		"      --bitrate <rate>         Target video bitrate (default: 6000k)\n"
		"      --audio-offset-ms <ms>   Additional audio sync trim in ms (default: 0)\n"
		"      --no-audio               Disable A/V-synced audio pass-through\n\n"
		"HTTP Control UI Options:\n"
		"      --http-bind <ip>         Bind IPv4 address (default: 127.0.0.1; 0.0.0.0 for Tailscale)\n"
		"      --http-port <port>       Control HTTP port (default: 8090)\n"
		"      --http-token <secret>    Require Bearer or ?token=<secret> auth\n"
		"      --no-http                Disable HTTP control server\n\n"
		"Resilience & State Persistence Options:\n"
		"      --state-file <path>      Atomically persist & reload panic + live config JSON\n"
		"      --panic[=true|false]     Start with Panic Blackout enabled (overrides state file)\n"
		"      --no-panic               Start with Panic Blackout disabled (overrides state file)\n"
		"      --one-shot               Exit on end of stream / FFmpeg error (disable reconnect loop)\n"
		"      --reconnect-min-ms <ms>  Initial reconnect backoff in ms (default: 500)\n"
		"      --reconnect-max-ms <ms>  Max reconnect backoff in ms (default: 10000)\n"
		"      --probe-retries <N>      ffprobe attempts per connect cycle (default: 4)\n"
		"  -h, --help                   Show this help text\n");
}

bool parse_bool_flag(std::string_view v, bool &out)
{
	if (v == "1" || v == "true" || v == "yes" || v == "on") {
		out = true;
		return true;
	}
	if (v == "0" || v == "false" || v == "no" || v == "off") {
		out = false;
		return true;
	}
	return false;
}

bool parse_args(int argc, char **argv, CliOptions &opt, std::string &error)
{
	for (int i = 1; i < argc; ++i) {
		std::string_view raw(argv[i]);
		std::string_view key = raw;
		std::string_view inline_val;
		bool has_inline = false;

		if (raw.size() > 2 && raw[0] == '-' && raw[1] == '-') {
			const size_t eq = raw.find('=');
			if (eq != std::string_view::npos) {
				key = raw.substr(0, eq);
				inline_val = raw.substr(eq + 1);
				has_inline = true;
			}
		}

		auto require_value = [&](std::string &out) -> bool {
			if (has_inline) {
				out = std::string(inline_val);
				return true;
			}
			if (i + 1 >= argc) {
				error = "Missing value for option " + std::string(key);
				return false;
			}
			out = argv[++i];
			return true;
		};

		if (key == "-h" || key == "--help") {
			opt.show_help = true;
			return true;
		} else if (key == "-i" || key == "--input") {
			if (!require_value(opt.input_url))
				return false;
		} else if (key == "-o" || key == "--output") {
			if (!require_value(opt.output_url))
				return false;
		} else if (key == "--raw-stdio") {
			opt.raw_stdio = true;
		} else if (key == "--model") {
			if (!require_value(opt.model_path))
				return false;
		} else if (key == "--text-model") {
			if (!require_value(opt.text_model_path))
				return false;
		} else if (key == "--blur-text") {
			if (has_inline) {
				if (!parse_bool_flag(inline_val, opt.blur_text)) {
					error = "Invalid --blur-text value: " + std::string(inline_val);
					return false;
				}
			} else {
				opt.blur_text = true;
			}
		} else if (key == "--no-blur-text") {
			opt.blur_text = false;
		} else if (key == "--text-threshold") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.text_threshold = std::strtof(v.c_str(), nullptr);
		} else if (key == "--text-mask-padding") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.text_mask_padding = std::strtof(v.c_str(), nullptr);
		} else if (key == "--text-stride") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.text_stride = static_cast<uint32_t>(std::max(1L, std::strtol(v.c_str(), nullptr, 10)));
		} else if (key == "--text-detect-res") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.text_detect_res = static_cast<int>(std::strtol(v.c_str(), nullptr, 10));
		} else if (key == "--ort-lib") {
			if (!require_value(opt.ort_lib_path))
				return false;
		} else if (key == "--width") {
			std::string v;
			if (!require_value(v))
				return false;
			const long n = std::strtol(v.c_str(), nullptr, 10);
			if (n <= 0 || n > 16384) {
				error = "Invalid --width: " + v;
				return false;
			}
			opt.width = static_cast<uint32_t>(n);
		} else if (key == "--height") {
			std::string v;
			if (!require_value(v))
				return false;
			const long n = std::strtol(v.c_str(), nullptr, 10);
			if (n <= 0 || n > 16384) {
				error = "Invalid --height: " + v;
				return false;
			}
			opt.height = static_cast<uint32_t>(n);
		} else if (key == "--fps") {
			std::string v;
			if (!require_value(v))
				return false;
			const double d = std::strtod(v.c_str(), nullptr);
			if (!std::isfinite(d) || d <= 0.0 || d > 240.0) {
				error = "Invalid --fps: " + v;
				return false;
			}
			opt.fps = d;
		} else if (key == "--detect-res") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.detect_res = static_cast<int>(std::strtol(v.c_str(), nullptr, 10));
		} else if (key == "--confidence") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.confidence = std::strtof(v.c_str(), nullptr);
		} else if (key == "--mask-type") {
			std::string v;
			if (!require_value(v))
				return false;
			if (!relay::parse_mask_style(v, opt.mask_type)) {
				error = "Invalid --mask-type: " + v + " (expected blur|pixelate|solid|solid_core)";
				return false;
			}
		} else if (key == "--strength") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.strength = std::strtof(v.c_str(), nullptr);
		} else if (key == "--mask-scale") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.mask_scale = std::strtof(v.c_str(), nullptr);
		} else if (key == "--hold-ms") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.hold_ms = static_cast<uint32_t>(std::max(0L, std::strtol(v.c_str(), nullptr, 10)));
		} else if (key == "--coast-ms") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.coast_ms = static_cast<uint32_t>(std::max(0L, std::strtol(v.c_str(), nullptr, 10)));
		} else if (key == "--coast-damping") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.coast_damping = std::strtof(v.c_str(), nullptr);
		} else if (key == "--delay-ms") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.delay_ms = static_cast<uint32_t>(std::max(0L, std::strtol(v.c_str(), nullptr, 10)));
		} else if (key == "--no-lookahead-union") {
			opt.lookahead_union = false;
		} else if (key == "--motion-tripwire") {
			if (has_inline) {
				if (!parse_bool_flag(inline_val, opt.motion_tripwire)) {
					error = "Invalid --motion-tripwire value: " + std::string(inline_val);
					return false;
				}
			} else {
				opt.motion_tripwire = true;
			}
		} else if (key == "--no-motion-tripwire") {
			opt.motion_tripwire = false;
		} else if (key == "--gpu") {
			opt.use_gpu = true;
		} else if (key == "--cpu") {
			opt.use_gpu = false;
		} else if (key == "--device-id") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.device_id = static_cast<int>(std::strtol(v.c_str(), nullptr, 10));
		} else if (key == "--hwaccel") {
			if (!require_value(opt.hwaccel))
				return false;
		} else if (key == "--encoder") {
			if (!require_value(opt.encoder))
				return false;
		} else if (key == "--bitrate") {
			if (!require_value(opt.bitrate))
				return false;
		} else if (key == "--audio-offset-ms") {
			std::string v;
			if (!require_value(v))
				return false;
			opt.audio_offset_ms = std::strtod(v.c_str(), nullptr);
		} else if (key == "--no-audio") {
			opt.copy_audio = false;
		} else if (key == "--http-bind") {
			if (!require_value(opt.http_bind))
				return false;
		} else if (key == "--http-port") {
			std::string v;
			if (!require_value(v))
				return false;
			const long p = std::strtol(v.c_str(), nullptr, 10);
			if (p < 0 || p > 65535) {
				error = "Invalid --http-port: " + v;
				return false;
			}
			opt.http_port = static_cast<uint16_t>(p);
		} else if (key == "--http-token") {
			if (!require_value(opt.http_token))
				return false;
		} else if (key == "--no-http") {
			opt.enable_http = false;
		} else if (key == "--state-file") {
			if (!require_value(opt.state_file))
				return false;
		} else if (key == "--panic") {
			opt.panic_explicit = true;
			if (has_inline) {
				if (!parse_bool_flag(inline_val, opt.initial_panic)) {
					error = "Invalid --panic value: " + std::string(inline_val);
					return false;
				}
			} else {
				opt.initial_panic = true;
			}
		} else if (key == "--no-panic") {
			opt.panic_explicit = true;
			opt.initial_panic = false;
		} else if (key == "--one-shot" || key == "--no-reconnect") {
			opt.one_shot = true;
		} else if (key == "--reconnect-min-ms") {
			std::string v;
			if (!require_value(v))
				return false;
			const long ms = std::strtol(v.c_str(), nullptr, 10);
			if (ms < 50 || ms > 60000) {
				error = "Invalid --reconnect-min-ms (expected 50..60000): " + v;
				return false;
			}
			opt.reconnect_min_ms = static_cast<uint32_t>(ms);
		} else if (key == "--reconnect-max-ms") {
			std::string v;
			if (!require_value(v))
				return false;
			const long ms = std::strtol(v.c_str(), nullptr, 10);
			if (ms < 50 || ms > 300000) {
				error = "Invalid --reconnect-max-ms (expected 50..300000): " + v;
				return false;
			}
			opt.reconnect_max_ms = static_cast<uint32_t>(ms);
		} else if (key == "--probe-retries") {
			std::string v;
			if (!require_value(v))
				return false;
			const long n = std::strtol(v.c_str(), nullptr, 10);
			if (n < 1 || n > 20) {
				error = "Invalid --probe-retries (expected 1..20): " + v;
				return false;
			}
			opt.probe_retries = static_cast<uint32_t>(n);
		} else {
			error = "Unknown option: " + std::string(raw);
			return false;
		}
	}

	if (opt.reconnect_max_ms < opt.reconnect_min_ms)
		opt.reconnect_max_ms = opt.reconnect_min_ms;

	if (!opt.raw_stdio) {
		if (opt.input_url.empty() || opt.output_url.empty()) {
			error = "Specify --input and --output (or use --raw-stdio). Run with --help for usage.";
			return false;
		}
	} else {
		if (opt.width == 0 || opt.height == 0) {
			error = "--raw-stdio requires explicit --width and --height.";
			return false;
		}
		if (opt.fps <= 0.0)
			opt.fps = 30.0;
	}

	return true;
}

} // namespace

int main(int argc, char **argv)
{
	CliOptions opt;
	std::string err;
	if (!parse_args(argc, argv, opt, err)) {
		std::fprintf(stderr, "[deface-relay] Error: %s\n", err.c_str());
		return 2;
	}
	if (opt.show_help) {
		print_help();
		return 0;
	}

	std::signal(SIGINT, signal_handler);
	std::signal(SIGTERM, signal_handler);
#ifndef _WIN32
	// Ignore SIGPIPE so a broken FFmpeg encoder pipe returns false from write_frame()
	// and triggers the in-process reconnect loop instead of terminating deface-relay.
	std::signal(SIGPIPE, SIG_IGN);
#endif

	// Resolve initial panic + LiveConfig: CLI defaults -> state file -> explicit CLI --panic override.
	relay::PersistedState initial_state{};
	initial_state.panic = false;
	initial_state.config.confidence = opt.confidence;
	initial_state.config.mask_type = opt.mask_type;
	initial_state.config.strength = opt.strength;
	initial_state.config.mask_scale = opt.mask_scale;
	initial_state.config.hold_ms = opt.hold_ms;
	initial_state.config.coast_ms = opt.coast_ms;
	initial_state.config.coast_damping = opt.coast_damping;
	initial_state.config.motion_tripwire = opt.motion_tripwire;
	initial_state.config.crowd_mode = true;
	initial_state.config.blur_text = opt.blur_text;
	initial_state.config.text_threshold = opt.text_threshold;
	initial_state.config.text_mask_padding = opt.text_mask_padding;
	initial_state.config.text_stride = opt.text_stride;

	if (!opt.state_file.empty()) {
		std::string load_err;
		const relay::StateLoadResult lr = relay::load_state_file(opt.state_file, initial_state, load_err);
		if (lr == relay::StateLoadResult::Loaded) {
			std::fprintf(stderr,
				     "[deface-relay] Restored state from %s (panic=%s, mask=%s, conf=%.2f, coast=%ums)\n",
				     opt.state_file.c_str(), initial_state.panic ? "ON" : "OFF",
				     relay::mask_style_name(initial_state.config.mask_type),
				     initial_state.config.confidence, initial_state.config.coast_ms);
		} else if (lr == relay::StateLoadResult::NotFound) {
			std::fprintf(stderr, "[deface-relay] State file %s not found; starting with CLI defaults\n",
				     opt.state_file.c_str());
		} else {
			std::fprintf(
				stderr,
				"[deface-relay] Warning: failed to load state file %s (%s); falling back to CLI defaults\n",
				opt.state_file.c_str(), load_err.c_str());
		}
	}

	if (opt.panic_explicit) {
		initial_state.panic = opt.initial_panic;
	}

	// Build and start privacy pipeline BEFORE probing/connecting FFmpeg so the detector
	// stays warm and the HTTP Panic UI is immediately reachable even while waiting for ingest.
	relay::PipelineConfig pcfg{};
	pcfg.ort_lib_path = opt.ort_lib_path;
	pcfg.model_path = opt.model_path;
	pcfg.text_model_path = opt.text_model_path;
	pcfg.use_gpu = opt.use_gpu;
	pcfg.device_id = opt.device_id;
	pcfg.detect_long_side = opt.detect_res;
	pcfg.text_detect_long_side = opt.text_detect_res;
	pcfg.nominal_fps = static_cast<float>(opt.fps > 0.0 ? opt.fps : 30.0);
	pcfg.target_delay_ms = opt.delay_ms;
	pcfg.lookahead_union = opt.lookahead_union;
	pcfg.allow_subframerate_bracketing = true;
	pcfg.initial_live = initial_state.config;
	pcfg.initial_panic = initial_state.panic;
	pcfg.state_file_path = opt.state_file;

	relay::RelayPipeline pipeline(pcfg);
	if (!opt.state_file.empty() && opt.panic_explicit) {
		std::string save_err;
		if (!pipeline.persist_state(&save_err)) {
			std::fprintf(stderr, "[deface-relay] Warning: failed to persist initial panic override: %s\n",
				     save_err.c_str());
		}
	}

	const bool det_ok = pipeline.start();
	const relay::TelemetrySnapshot init_snap = pipeline.snapshot_telemetry();
	if (det_ok) {
		std::fprintf(stderr, "[deface-relay] Detector ready: provider=%s detect_res=%d%s%s\n",
			     init_snap.active_provider.c_str(), opt.detect_res,
			     init_snap.fallback_reason.empty() ? "" : " fallback=",
			     init_snap.fallback_reason.c_str());
	} else {
		std::fprintf(stderr,
			     "[deface-relay] WARNING: Detector init failed (%s) — running in strict FAIL-CLOSED mode!\n",
			     init_snap.last_error.c_str());
	}

	// Start HTTP control server if enabled.
	std::unique_ptr<relay::HttpControlServer> http_server;
	if (opt.enable_http) {
		relay::HttpControlConfig hcfg{};
		hcfg.bind_address = opt.http_bind;
		hcfg.port = opt.http_port;
		hcfg.auth_token = opt.http_token;
		http_server = std::make_unique<relay::HttpControlServer>(pipeline, hcfg);
		std::string http_err;
		if (http_server->start(http_err)) {
			std::fprintf(stderr, "[deface-relay] HTTP control UI listening on http://%s:%u/%s\n",
				     opt.http_bind.c_str(), http_server->bound_port(),
				     opt.http_token.empty() ? "" : " (token auth enabled)");
		} else {
			std::fprintf(stderr, "[deface-relay] Warning: HTTP control server failed to start: %s\n",
				     http_err.c_str());
			http_server.reset();
		}
	}

	uint64_t total_frames = 0;
	int exit_code = 0;

	if (opt.raw_stdio) {
		const uint32_t width = opt.width;
		const uint32_t height = opt.height;
		const double fps = opt.fps;
		const size_t frame_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
		std::vector<uint8_t> in_frame(frame_bytes);
		std::vector<uint8_t> out_frame(frame_bytes);
		const uint64_t frame_step_ns = static_cast<uint64_t>(std::llround(1e9 / std::max(fps, 1.0)));

		if (!relay::RawStdioRunner::init_binary_stdio(err)) {
			std::fprintf(stderr, "[deface-relay] Error: %s\n", err.c_str());
			if (http_server)
				http_server->stop();
			pipeline.stop();
			return 1;
		}
		std::fprintf(stderr, "[deface-relay] Running raw RGBA stdio pipe (%ux%u @ %.2f fps, delay=%u ms)\n",
			     width, height, fps, opt.delay_ms);

		while (!g_stop_requested.load(std::memory_order_acquire)) {
			if (!relay::RawStdioRunner::read_frame(in_frame.data(), frame_bytes))
				break;
			const uint64_t capture_ns = total_frames * frame_step_ns;
			pipeline.process_frame(in_frame.data(), out_frame.data(), width, height, capture_ns);
			if (!relay::RawStdioRunner::write_frame(out_frame.data(), frame_bytes))
				break;
			++total_frames;
		}
	} else {
		relay::FfmpegConfig base_ff_cfg{};
		base_ff_cfg.input_url = opt.input_url;
		base_ff_cfg.output_url = opt.output_url;
		base_ff_cfg.width = opt.width;
		base_ff_cfg.height = opt.height;
		base_ff_cfg.fps = opt.fps;
		base_ff_cfg.hwaccel = opt.hwaccel;
		base_ff_cfg.encoder = opt.encoder;
		base_ff_cfg.bitrate = opt.bitrate;
		base_ff_cfg.copy_audio = opt.copy_audio;
		base_ff_cfg.audio_offset_ms = opt.audio_offset_ms;

		auto interruptible_sleep = [](uint32_t total_ms) -> bool {
			constexpr uint32_t kSliceMs = 50;
			uint32_t remaining = total_ms;
			while (remaining > 0) {
				if (g_stop_requested.load(std::memory_order_acquire))
					return false;
				const uint32_t step = std::min(remaining, kSliceMs);
				std::this_thread::sleep_for(std::chrono::milliseconds(step));
				remaining -= step;
			}
			return !g_stop_requested.load(std::memory_order_acquire);
		};

		std::vector<uint8_t> in_frame;
		std::vector<uint8_t> out_frame;
		uint64_t reconnect_attempts = 0;
		uint32_t backoff_ms = opt.reconnect_min_ms;
		bool ever_connected = false;
		uint64_t session_id = 0;
		std::string last_disconnect_err;

		while (!g_stop_requested.load(std::memory_order_acquire)) {
			const relay::StreamState wait_state =
				ever_connected ? relay::StreamState::Reconnecting : relay::StreamState::Waiting;
			if (!opt.one_shot)
				pipeline.set_stream_state(wait_state, reconnect_attempts, 0, last_disconnect_err);

			relay::FfmpegConfig session_cfg = base_ff_cfg;
			const bool need_probe =
				(session_cfg.width == 0 || session_cfg.height == 0 || session_cfg.fps <= 0.0);

			if (need_probe) {
				relay::StreamProbeResult probed{};
				std::string probe_err;
				relay::ProbeRetryOptions probe_opts{};
				probe_opts.max_attempts = opt.probe_retries;
				probe_opts.initial_backoff_ms = 250;
				probe_opts.max_backoff_ms = 2000;
				uint32_t attempts_used = 0;

				const bool probed_ok = relay::probe_stream_with_retry(
					session_cfg, probed, probe_err, probe_opts, interruptible_sleep,
					&attempts_used);
				if (g_stop_requested.load(std::memory_order_acquire))
					break;

				if (probed_ok) {
					if (session_cfg.width == 0)
						session_cfg.width = probed.width;
					if (session_cfg.height == 0)
						session_cfg.height = probed.height;
					if (session_cfg.fps <= 0.0 && probed.fps > 0.0)
						session_cfg.fps = probed.fps;
					if (session_cfg.fps <= 0.0)
						session_cfg.fps = 30.0;
					std::fprintf(
						stderr,
						"[deface-relay] Probed source (attempt %u): %ux%u @ %.2f fps (audio=%s)\n",
						attempts_used, probed.width, probed.height, probed.fps,
						probed.has_audio ? "yes" : "no");
				} else if (opt.one_shot) {
					std::fprintf(
						stderr,
						"[deface-relay] Warning: ffprobe failed after %u attempt(s) (%s); using fallback 1920x1080@30\n",
						attempts_used, probe_err.c_str());
					if (session_cfg.width == 0)
						session_cfg.width = 1920;
					if (session_cfg.height == 0)
						session_cfg.height = 1080;
					if (session_cfg.fps <= 0.0)
						session_cfg.fps = 30.0;
				} else {
					++reconnect_attempts;
					last_disconnect_err = "ffprobe: " + probe_err;
					std::fprintf(
						stderr,
						"[deface-relay] Stream not ready (%s); retrying in %u ms (attempt %llu)\n",
						probe_err.c_str(), backoff_ms,
						static_cast<unsigned long long>(reconnect_attempts));
					pipeline.set_stream_state(wait_state, reconnect_attempts, backoff_ms,
								  last_disconnect_err);
					if (!interruptible_sleep(backoff_ms))
						break;
					backoff_ms = static_cast<uint32_t>(std::min<uint64_t>(
						static_cast<uint64_t>(backoff_ms) * 2ull, opt.reconnect_max_ms));
					continue;
				}
			}

			if (session_id > 0)
				pipeline.reset_stream_state(static_cast<float>(session_cfg.fps));
			else
				pipeline.set_nominal_fps(static_cast<float>(session_cfg.fps));
			++session_id;

			// Compute exact quantized lookahead delay (ms) for A/V audio sync (-itsoffset).
			const uint32_t delay_frames =
				opt.delay_ms == 0
					? 0u
					: std::clamp(
						  static_cast<uint32_t>(std::lround(
							  static_cast<double>(std::min(
								  opt.delay_ms,
								  relay::RelayPipeline::kMaxRelayDelayMs)) *
							  session_cfg.fps / 1000.0)),
						  1u, relay::RelayPipeline::kMaxRelayDelayFrames);
			session_cfg.lookahead_delay_ms = (static_cast<double>(delay_frames) * 1000.0) / session_cfg.fps;

			relay::FfmpegRunner runner;
			std::string run_err;
			if (!runner.start(session_cfg, run_err)) {
				if (opt.one_shot) {
					std::fprintf(stderr, "[deface-relay] Error starting FFmpeg: %s\n",
						     run_err.c_str());
					exit_code = 1;
					break;
				}
				++reconnect_attempts;
				last_disconnect_err = "ffmpeg start: " + run_err;
				std::fprintf(
					stderr,
					"[deface-relay] FFmpeg start failed (%s); retrying in %u ms (attempt %llu)\n",
					run_err.c_str(), backoff_ms,
					static_cast<unsigned long long>(reconnect_attempts));
				pipeline.set_stream_state(wait_state, reconnect_attempts, backoff_ms,
							  last_disconnect_err);
				if (!interruptible_sleep(backoff_ms))
					break;
				backoff_ms = static_cast<uint32_t>(std::min<uint64_t>(
					static_cast<uint64_t>(backoff_ms) * 2ull, opt.reconnect_max_ms));
				continue;
			}

			const size_t frame_bytes =
				static_cast<size_t>(session_cfg.width) * static_cast<size_t>(session_cfg.height) * 4u;
			in_frame.resize(frame_bytes);
			out_frame.resize(frame_bytes);
			const uint64_t frame_step_ns =
				static_cast<uint64_t>(std::llround(1e9 / std::max(session_cfg.fps, 1.0)));
			uint64_t session_frames = 0;

			pipeline.set_stream_state(relay::StreamState::Streaming, 0, 0, "");
			std::fprintf(
				stderr,
				"[deface-relay] Relaying %s -> %s (%ux%u @ %.2f fps, delay=%.1f ms [%u frames], audio=%s, panic=%s)\n",
				session_cfg.input_url.c_str(), session_cfg.output_url.c_str(), session_cfg.width,
				session_cfg.height, session_cfg.fps, session_cfg.lookahead_delay_ms, delay_frames,
				session_cfg.copy_audio ? "synced-copy" : "disabled",
				pipeline.is_panic() ? "ON" : "OFF");

			std::string disconnect_reason;
			while (!g_stop_requested.load(std::memory_order_acquire)) {
				if (!runner.read_frame(in_frame.data(), frame_bytes)) {
					disconnect_reason = "ingest stream disconnected (EOF/read error)";
					break;
				}
				if (session_frames == 0) {
					ever_connected = true;
					reconnect_attempts = 0;
					backoff_ms = opt.reconnect_min_ms;
				}
				const uint64_t capture_ns = session_frames * frame_step_ns;
				pipeline.process_frame(in_frame.data(), out_frame.data(), session_cfg.width,
						       session_cfg.height, capture_ns);
				if (!runner.write_frame(out_frame.data(), frame_bytes)) {
					disconnect_reason = "egress encoder pipe closed (write error)";
					break;
				}
				++session_frames;
				++total_frames;
			}

			runner.stop();

			if (g_stop_requested.load(std::memory_order_acquire) || opt.one_shot)
				break;

			pipeline.reset_stream_state();
			++reconnect_attempts;
			last_disconnect_err = disconnect_reason.empty() ? "stream disconnected" : disconnect_reason;
			std::fprintf(
				stderr,
				"[deface-relay] Session #%llu ended after %llu frames (%s); reconnecting in %u ms (attempt %llu)\n",
				static_cast<unsigned long long>(session_id),
				static_cast<unsigned long long>(session_frames), last_disconnect_err.c_str(),
				backoff_ms, static_cast<unsigned long long>(reconnect_attempts));
			pipeline.set_stream_state(relay::StreamState::Reconnecting, reconnect_attempts, backoff_ms,
						  last_disconnect_err);
			if (!interruptible_sleep(backoff_ms))
				break;
			backoff_ms = static_cast<uint32_t>(
				std::min<uint64_t>(static_cast<uint64_t>(backoff_ms) * 2ull, opt.reconnect_max_ms));
		}
	}

	std::fprintf(stderr, "[deface-relay] Shutting down cleanly after %llu frames.\n",
		     static_cast<unsigned long long>(total_frames));
	if (http_server)
		http_server->stop();
	pipeline.stop();
	return exit_code;
}
