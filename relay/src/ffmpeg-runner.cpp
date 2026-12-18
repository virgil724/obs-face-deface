#include "ffmpeg-runner.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace relay {
namespace {

std::string to_lower_copy(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (char c : s)
		out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
	return out;
}

bool starts_with_icase(std::string_view text, std::string_view prefix)
{
	if (text.size() < prefix.size())
		return false;
	for (size_t i = 0; i < prefix.size(); ++i) {
		const int a = std::tolower(static_cast<unsigned char>(text[i]));
		const int b = std::tolower(static_cast<unsigned char>(prefix[i]));
		if (a != b)
			return false;
	}
	return true;
}

double parse_rational_fps(std::string_view text)
{
	// Strip surrounding quotes if present.
	while (!text.empty() && (text.front() == '"' || text.front() == '\'' || std::isspace(static_cast<unsigned char>(text.front()))))
		text.remove_prefix(1);
	while (!text.empty() && (text.back() == '"' || text.back() == '\'' || std::isspace(static_cast<unsigned char>(text.back()))))
		text.remove_suffix(1);
	if (text.empty())
		return 0.0;

	const size_t slash = text.find('/');
	if (slash == std::string_view::npos) {
		const std::string s(text);
		char *end = nullptr;
		const double v = std::strtod(s.c_str(), &end);
		return (end != s.c_str() && std::isfinite(v) && v > 0.0) ? v : 0.0;
	}

	const std::string num_s(text.substr(0, slash));
	const std::string den_s(text.substr(slash + 1));
	char *end1 = nullptr;
	char *end2 = nullptr;
	const double num = std::strtod(num_s.c_str(), &end1);
	const double den = std::strtod(den_s.c_str(), &end2);
	if (end1 == num_s.c_str() || end2 == den_s.c_str() || den <= 0.0 || !std::isfinite(num) || !std::isfinite(den))
		return 0.0;
	const double fps = num / den;
	return (std::isfinite(fps) && fps > 0.0 && fps <= 240.0) ? fps : 0.0;
}

#ifdef _WIN32

std::wstring utf8_to_wide(const std::string &utf8)
{
	if (utf8.empty())
		return {};
	const int len = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
	if (len <= 0)
		return {};
	std::wstring out(static_cast<size_t>(len), L'\0');
	MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), len);
	return out;
}

std::wstring quote_win32_arg(const std::wstring &arg)
{
	if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos)
		return arg;

	std::wstring out;
	out.push_back(L'"');
	size_t backslashes = 0;
	for (wchar_t ch : arg) {
		if (ch == L'\\') {
			++backslashes;
		} else if (ch == L'"') {
			out.append(backslashes * 2 + 1, L'\\');
			out.push_back(L'"');
			backslashes = 0;
		} else {
			if (backslashes > 0) {
				out.append(backslashes, L'\\');
				backslashes = 0;
			}
			out.push_back(ch);
		}
	}
	if (backslashes > 0)
		out.append(backslashes * 2, L'\\');
	out.push_back(L'"');
	return out;
}

std::wstring build_win32_cmdline(const std::string &exe, const std::vector<std::string> &args)
{
	std::wstring cmd = quote_win32_arg(utf8_to_wide(exe));
	for (const std::string &a : args) {
		cmd.push_back(L' ');
		cmd.append(quote_win32_arg(utf8_to_wide(a)));
	}
	return cmd;
}

struct ChildProcess {
	HANDLE process = nullptr;
	HANDLE thread = nullptr;
	HANDLE stdin_write = nullptr;
	HANDLE stdout_read = nullptr;

	bool spawn(const std::string &exe, const std::vector<std::string> &args, bool pipe_stdin, bool pipe_stdout,
		   std::string &error)
	{
		stop();

		SECURITY_ATTRIBUTES sa{};
		sa.nLength = sizeof(sa);
		sa.bInheritHandle = TRUE;

		HANDLE child_stdin_read = nullptr;
		HANDLE child_stdout_write = nullptr;

		if (pipe_stdin) {
			if (!CreatePipe(&child_stdin_read, &stdin_write, &sa, 4 * 1024 * 1024)) {
				error = "CreatePipe(stdin) failed";
				return false;
			}
			SetHandleInformation(stdin_write, HANDLE_FLAG_INHERIT, 0);
		}
		if (pipe_stdout) {
			if (!CreatePipe(&stdout_read, &child_stdout_write, &sa, 4 * 1024 * 1024)) {
				if (child_stdin_read)
					CloseHandle(child_stdin_read);
				stop();
				error = "CreatePipe(stdout) failed";
				return false;
			}
			SetHandleInformation(stdout_read, HANDLE_FLAG_INHERIT, 0);
		}

		STARTUPINFOW si{};
		si.cb = sizeof(si);
		si.dwFlags = STARTF_USESTDHANDLES;
		si.hStdInput = pipe_stdin ? child_stdin_read : GetStdHandle(STD_INPUT_HANDLE);
		si.hStdOutput = pipe_stdout ? child_stdout_write : GetStdHandle(STD_OUTPUT_HANDLE);
		si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

		PROCESS_INFORMATION pi{};
		std::wstring cmdline = build_win32_cmdline(exe, args);
		std::vector<wchar_t> cmd_buf(cmdline.begin(), cmdline.end());
		cmd_buf.push_back(L'\0');

		const BOOL ok = CreateProcessW(nullptr, cmd_buf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
					       nullptr, nullptr, &si, &pi);

		if (child_stdin_read)
			CloseHandle(child_stdin_read);
		if (child_stdout_write)
			CloseHandle(child_stdout_write);

		if (!ok) {
			const DWORD err = GetLastError();
			stop();
			error = "CreateProcessW failed for '" + exe + "' (Win32 error " + std::to_string(err) + ")";
			return false;
		}

		process = pi.hProcess;
		thread = pi.hThread;
		return true;
	}

	bool read_exact(uint8_t *dst, size_t bytes)
	{
		if (!stdout_read)
			return false;
		size_t total = 0;
		while (total < bytes) {
			const DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes - total, 1024u * 1024u));
			DWORD got = 0;
			if (!ReadFile(stdout_read, dst + total, chunk, &got, nullptr) || got == 0)
				return false;
			total += got;
		}
		return true;
	}

	bool write_exact(const uint8_t *src, size_t bytes)
	{
		if (!stdin_write)
			return false;
		size_t total = 0;
		while (total < bytes) {
			const DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes - total, 1024u * 1024u));
			DWORD written = 0;
			if (!WriteFile(stdin_write, src + total, chunk, &written, nullptr) || written == 0)
				return false;
			total += written;
		}
		return true;
	}

	std::string read_all_stdout()
	{
		std::string out;
		if (!stdout_read)
			return out;
		char buf[4096];
		DWORD got = 0;
		while (ReadFile(stdout_read, buf, sizeof(buf), &got, nullptr) && got > 0)
			out.append(buf, got);
		return out;
	}

	int wait_and_close(uint32_t timeout_ms = 2000)
	{
		if (stdin_write) {
			CloseHandle(stdin_write);
			stdin_write = nullptr;
		}
		if (stdout_read) {
			CloseHandle(stdout_read);
			stdout_read = nullptr;
		}
		int exit_code = -1;
		if (process) {
			const DWORD wait_rc = WaitForSingleObject(process, timeout_ms);
			if (wait_rc == WAIT_TIMEOUT) {
				TerminateProcess(process, 1);
				WaitForSingleObject(process, 2000);
			}
			DWORD code = 0;
			if (GetExitCodeProcess(process, &code))
				exit_code = static_cast<int>(code);
			CloseHandle(process);
			process = nullptr;
		}
		if (thread) {
			CloseHandle(thread);
			thread = nullptr;
		}
		return exit_code;
	}

	void stop() { (void)wait_and_close(2000); }

	bool running() const
	{
		if (!process)
			return false;
		return WaitForSingleObject(process, 0) == WAIT_TIMEOUT;
	}

	~ChildProcess() { stop(); }
};

#else // POSIX / Linux

struct ChildProcess {
	pid_t pid = -1;
	int stdin_write = -1;
	int stdout_read = -1;

	bool spawn(const std::string &exe, const std::vector<std::string> &args, bool pipe_stdin, bool pipe_stdout,
		   std::string &error)
	{
		stop();
		// Prevent broken encoder pipe from terminating relay via SIGPIPE.
		static const bool sigpipe_ignored = ([]() {
			::signal(SIGPIPE, SIG_IGN);
			return true;
		})();
		(void)sigpipe_ignored;

		int in_pipe[2] = {-1, -1};
		int out_pipe[2] = {-1, -1};

		if (pipe_stdin && ::pipe(in_pipe) != 0) {
			error = "pipe(stdin) failed";
			return false;
		}
		if (pipe_stdout && ::pipe(out_pipe) != 0) {
			if (in_pipe[0] >= 0) {
				::close(in_pipe[0]);
				::close(in_pipe[1]);
			}
			error = "pipe(stdout) failed";
			return false;
		}

		std::vector<std::string> argv_storage;
		argv_storage.reserve(args.size() + 1);
		argv_storage.push_back(exe);
		for (const std::string &a : args)
			argv_storage.push_back(a);

		std::vector<char *> argv;
		argv.reserve(argv_storage.size() + 1);
		for (std::string &s : argv_storage)
			argv.push_back(s.data());
		argv.push_back(nullptr);

		const pid_t child = ::fork();
		if (child < 0) {
			if (in_pipe[0] >= 0) {
				::close(in_pipe[0]);
				::close(in_pipe[1]);
			}
			if (out_pipe[0] >= 0) {
				::close(out_pipe[0]);
				::close(out_pipe[1]);
			}
			error = "fork() failed";
			return false;
		}

		if (child == 0) {
			// Child process.
			if (pipe_stdin) {
				::dup2(in_pipe[0], STDIN_FILENO);
				::close(in_pipe[0]);
				::close(in_pipe[1]);
			}
			if (pipe_stdout) {
				::dup2(out_pipe[1], STDOUT_FILENO);
				::close(out_pipe[0]);
				::close(out_pipe[1]);
			}
			::execvp(exe.c_str(), argv.data());
			::_exit(127);
		}

		// Parent process.
		pid = child;
		if (pipe_stdin) {
			::close(in_pipe[0]);
			stdin_write = in_pipe[1];
		}
		if (pipe_stdout) {
			::close(out_pipe[1]);
			stdout_read = out_pipe[0];
		}
		return true;
	}

	bool read_exact(uint8_t *dst, size_t bytes)
	{
		if (stdout_read < 0)
			return false;
		size_t total = 0;
		while (total < bytes) {
			const ssize_t got = ::read(stdout_read, dst + total, bytes - total);
			if (got < 0) {
				if (errno == EINTR)
					continue;
				return false;
			}
			if (got == 0)
				return false;
			total += static_cast<size_t>(got);
		}
		return true;
	}

	bool write_exact(const uint8_t *src, size_t bytes)
	{
		if (stdin_write < 0)
			return false;
		size_t total = 0;
		while (total < bytes) {
			const ssize_t written = ::write(stdin_write, src + total, bytes - total);
			if (written < 0) {
				if (errno == EINTR)
					continue;
				return false;
			}
			if (written == 0)
				return false;
			total += static_cast<size_t>(written);
		}
		return true;
	}

	std::string read_all_stdout()
	{
		std::string out;
		if (stdout_read < 0)
			return out;
		char buf[4096];
		for (;;) {
			const ssize_t got = ::read(stdout_read, buf, sizeof(buf));
			if (got < 0) {
				if (errno == EINTR)
					continue;
				break;
			}
			if (got == 0)
				break;
			out.append(buf, static_cast<size_t>(got));
		}
		return out;
	}

	int wait_and_close(uint32_t timeout_ms = 2000)
	{
		if (stdin_write >= 0) {
			::close(stdin_write);
			stdin_write = -1;
		}
		if (stdout_read >= 0) {
			::close(stdout_read);
			stdout_read = -1;
		}

		int exit_code = -1;
		if (pid > 0) {
			int status = 0;
			const auto deadline =
				std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
			bool reaped = false;
			while (std::chrono::steady_clock::now() < deadline) {
				const pid_t rc = ::waitpid(pid, &status, WNOHANG);
				if (rc == pid || rc < 0) {
					reaped = true;
					break;
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(20));
			}
			if (!reaped) {
				::kill(pid, SIGTERM);
				const auto term_deadline =
					std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
				while (std::chrono::steady_clock::now() < term_deadline) {
					const pid_t rc = ::waitpid(pid, &status, WNOHANG);
					if (rc == pid || rc < 0) {
						reaped = true;
						break;
					}
					std::this_thread::sleep_for(std::chrono::milliseconds(20));
				}
			}
			if (!reaped) {
				::kill(pid, SIGKILL);
				::waitpid(pid, &status, 0);
			}
			if (WIFEXITED(status))
				exit_code = WEXITSTATUS(status);
			pid = -1;
		}
		return exit_code;
	}

	void stop() { (void)wait_and_close(2000); }

	bool running() const
	{
		if (pid <= 0)
			return false;
		int status = 0;
		return ::waitpid(pid, &status, WNOHANG) == 0;
	}

	~ChildProcess() { stop(); }
};

#endif

} // namespace

bool is_rtsp_url(std::string_view url)
{
	return starts_with_icase(url, "rtsp://") || starts_with_icase(url, "rtsps://");
}

std::string detect_output_format(std::string_view output_url)
{
	if (is_rtsp_url(output_url))
		return "rtsp";
	if (starts_with_icase(output_url, "srt://"))
		return "mpegts";
	if (starts_with_icase(output_url, "rtmp://") || starts_with_icase(output_url, "rtmps://"))
		return "flv";
	if (starts_with_icase(output_url, "udp://"))
		return "mpegts";
	return {};
}

std::string resolve_hwaccel(std::string_view requested, bool is_linux)
{
	const std::string lower = to_lower_copy(requested);
	if (lower.empty() || lower == "auto")
		return is_linux ? "cuda" : "";
	if (lower == "none" || lower == "off" || lower == "cpu")
		return "";
	return lower;
}

std::string resolve_encoder(std::string_view requested, bool is_linux)
{
	const std::string lower = to_lower_copy(requested);
	if (lower.empty() || lower == "auto")
		return is_linux ? "h264_nvenc" : "libx264";
	return lower;
}

std::string format_fps_arg(double fps)
{
	if (!std::isfinite(fps) || fps <= 0.0)
		fps = 30.0;
	char buf[32];
	if (std::fabs(fps - std::round(fps)) < 0.005)
		std::snprintf(buf, sizeof(buf), "%.0f", std::round(fps));
	else
		std::snprintf(buf, sizeof(buf), "%.3f", fps);
	return std::string(buf);
}

std::string format_seconds_arg(double seconds)
{
	if (!std::isfinite(seconds))
		seconds = 0.0;
	char buf[32];
	std::snprintf(buf, sizeof(buf), "%.3f", seconds);
	return std::string(buf);
}

std::vector<std::string> build_ffprobe_args(const FfmpegConfig &cfg)
{
	std::vector<std::string> args = {
		"-v", "error", "-print_format", "flat",
		"-show_entries", "stream=codec_type,width,height,r_frame_rate,avg_frame_rate",
	};
	if (is_rtsp_url(cfg.input_url) && !cfg.rtsp_transport.empty()) {
		args.push_back("-rtsp_transport");
		args.push_back(cfg.rtsp_transport);
	}
	args.push_back(cfg.input_url);
	return args;
}

std::vector<std::string> build_decoder_args(const FfmpegConfig &cfg)
{
	const uint32_t w = cfg.width > 0 ? cfg.width : 1920;
	const uint32_t h = cfg.height > 0 ? cfg.height : 1080;
	const double fps = (std::isfinite(cfg.fps) && cfg.fps > 0.0) ? cfg.fps : 30.0;

	std::vector<std::string> args = {"-hide_banner", "-loglevel", "warning"};

	if (is_rtsp_url(cfg.input_url) && !cfg.rtsp_transport.empty()) {
		args.push_back("-rtsp_transport");
		args.push_back(cfg.rtsp_transport);
	}

	const std::string hw = resolve_hwaccel(cfg.hwaccel, cfg.is_linux_target);
	if (!hw.empty()) {
		args.push_back("-hwaccel");
		args.push_back(hw);
	}

	args.push_back("-i");
	args.push_back(cfg.input_url);
	args.push_back("-an");
	args.push_back("-sn");
	args.push_back("-dn");
	args.push_back("-vf");
	args.push_back("scale=" + std::to_string(w) + ":" + std::to_string(h) + ":flags=fast_bilinear");
	args.push_back("-r");
	args.push_back(format_fps_arg(fps));
	args.push_back("-pix_fmt");
	args.push_back("rgba");
	args.push_back("-f");
	args.push_back("rawvideo");
	args.push_back("pipe:1");

	return args;
}

std::vector<std::string> build_encoder_args(const FfmpegConfig &cfg)
{
	const uint32_t w = cfg.width > 0 ? cfg.width : 1920;
	const uint32_t h = cfg.height > 0 ? cfg.height : 1080;
	const double fps = (std::isfinite(cfg.fps) && cfg.fps > 0.0) ? cfg.fps : 30.0;
	const int gop = std::max(1, static_cast<int>(std::lround(fps * 2.0)));
	const std::string enc = resolve_encoder(cfg.encoder, cfg.is_linux_target);
	const std::string bitrate = cfg.bitrate.empty() ? "6000k" : cfg.bitrate;

	std::vector<std::string> args = {
		"-hide_banner", "-loglevel", "warning", "-y",
		// Input 0: raw masked RGBA frames from deface-relay pipe.
		"-f", "rawvideo", "-pix_fmt", "rgba",
		"-s", std::to_string(w) + "x" + std::to_string(h),
		"-r", format_fps_arg(fps),
		"-i", "pipe:0",
	};

	if (cfg.copy_audio && !cfg.input_url.empty()) {
		// Input 1: original source audio shifted by exact lookahead delay + trim.
		if (is_rtsp_url(cfg.input_url) && !cfg.rtsp_transport.empty()) {
			args.push_back("-rtsp_transport");
			args.push_back(cfg.rtsp_transport);
		}
		const double total_delay_sec = (cfg.lookahead_delay_ms + cfg.audio_offset_ms) / 1000.0;
		if (std::fabs(total_delay_sec) >= 0.0005) {
			args.push_back("-itsoffset");
			args.push_back(format_seconds_arg(total_delay_sec));
		}
		args.push_back("-i");
		args.push_back(cfg.input_url);

		args.push_back("-map");
		args.push_back("0:v:0");
		args.push_back("-map");
		args.push_back("1:a?");
		args.push_back("-c:a");
		args.push_back("copy");
	} else {
		args.push_back("-map");
		args.push_back("0:v:0");
		args.push_back("-an");
	}

	// Video encoder settings.
	args.push_back("-c:v");
	args.push_back(enc);
	if (enc == "h264_nvenc" || enc == "hevc_nvenc") {
		args.push_back("-preset");
		args.push_back("p4");
		args.push_back("-tune");
		args.push_back("ull");
		args.push_back("-zerolatency");
		args.push_back("1");
	} else if (enc == "h264_amf" || enc == "hevc_amf") {
		args.push_back("-usage");
		args.push_back("ultralowlatency");
		args.push_back("-quality");
		args.push_back("speed");
	} else {
		args.push_back("-preset");
		args.push_back("ultrafast");
		args.push_back("-tune");
		args.push_back("zerolatency");
	}

	args.push_back("-pix_fmt");
	args.push_back("yuv420p");
	args.push_back("-b:v");
	args.push_back(bitrate);
	args.push_back("-g");
	args.push_back(std::to_string(gop));

	const std::string fmt = detect_output_format(cfg.output_url);
	if (fmt == "rtsp") {
		args.push_back("-f");
		args.push_back("rtsp");
		args.push_back("-rtsp_transport");
		args.push_back(cfg.rtsp_transport.empty() ? "tcp" : cfg.rtsp_transport);
	} else if (!fmt.empty()) {
		args.push_back("-f");
		args.push_back(fmt);
	}

	args.push_back(cfg.output_url);
	return args;
}

bool parse_ffprobe_output(std::string_view output, StreamProbeResult &out)
{
	out = StreamProbeResult{};
	std::istringstream iss{std::string(output)};
	std::string line;
	int video_stream_idx = -1;
	double avg_fps = 0.0;
	double r_fps = 0.0;

	// Track per-stream attributes using flat format: streams.stream.<N>.<key>=<value>
	struct StreamInfo {
		std::string codec_type;
		uint32_t width = 0;
		uint32_t height = 0;
		double r_fps = 0.0;
		double avg_fps = 0.0;
	};
	std::vector<StreamInfo> streams;

	while (std::getline(iss, line)) {
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		const size_t eq = line.find('=');
		if (eq == std::string::npos)
			continue;

		const std::string_view key(line.data(), eq);
		std::string_view val(line.data() + eq + 1, line.size() - eq - 1);
		if (val.size() >= 2 && val.front() == '"' && val.back() == '"') {
			val.remove_prefix(1);
			val.remove_suffix(1);
		}

		constexpr std::string_view kPrefix = "streams.stream.";
		if (key.substr(0, kPrefix.size()) != kPrefix)
			continue;
		const std::string_view rest = key.substr(kPrefix.size());
		const size_t dot = rest.find('.');
		if (dot == std::string_view::npos)
			continue;

		const int idx = std::atoi(std::string(rest.substr(0, dot)).c_str());
		if (idx < 0 || idx > 64)
			continue;
		if (static_cast<size_t>(idx) >= streams.size())
			streams.resize(static_cast<size_t>(idx) + 1);

		const std::string_view field = rest.substr(dot + 1);
		StreamInfo &st = streams[static_cast<size_t>(idx)];
		if (field == "codec_type") {
			st.codec_type = to_lower_copy(val);
		} else if (field == "width") {
			const long v = std::strtol(std::string(val).c_str(), nullptr, 10);
			if (v > 0)
				st.width = static_cast<uint32_t>(v);
		} else if (field == "height") {
			const long v = std::strtol(std::string(val).c_str(), nullptr, 10);
			if (v > 0)
				st.height = static_cast<uint32_t>(v);
		} else if (field == "r_frame_rate") {
			st.r_fps = parse_rational_fps(val);
		} else if (field == "avg_frame_rate") {
			st.avg_fps = parse_rational_fps(val);
		}
	}

	for (size_t i = 0; i < streams.size(); ++i) {
		const StreamInfo &st = streams[i];
		if (st.codec_type == "audio")
			out.has_audio = true;
		if (st.codec_type == "video" && video_stream_idx < 0) {
			video_stream_idx = static_cast<int>(i);
			out.width = st.width;
			out.height = st.height;
			r_fps = st.r_fps;
			avg_fps = st.avg_fps;
		}
	}

	out.fps = (avg_fps > 0.0 && avg_fps <= 240.0) ? avg_fps : r_fps;
	return video_stream_idx >= 0 && out.width > 0 && out.height > 0;
}

bool probe_stream(const FfmpegConfig &cfg, StreamProbeResult &out, std::string &error)
{
	if (cfg.input_url.empty()) {
		error = "Input URL is empty";
		return false;
	}
	ChildProcess proc;
	const std::vector<std::string> args = build_ffprobe_args(cfg);
	if (!proc.spawn(cfg.ffprobe_bin, args, false, true, error))
		return false;

	const std::string output = proc.read_all_stdout();
	const int exit_code = proc.wait_and_close(5000);
	if (exit_code != 0) {
		error = "ffprobe exited with code " + std::to_string(exit_code);
		return false;
	}
	if (!parse_ffprobe_output(output, out)) {
		error = "ffprobe did not return a valid video stream";
		return false;
	}
	return true;
}

bool probe_stream_with_retry(const FfmpegConfig &cfg, StreamProbeResult &out, std::string &error,
			     const ProbeRetryOptions &retry_opts, ProbeFn probe_fn, SleepFn sleep_fn,
			     uint32_t *attempts_used)
{
	if (!probe_fn)
		probe_fn = probe_stream;

	const uint32_t max_attempts = std::max<uint32_t>(1u, retry_opts.max_attempts);
	const uint32_t max_backoff = retry_opts.max_backoff_ms;
	uint32_t backoff_ms = max_backoff > 0 ? std::min(retry_opts.initial_backoff_ms, max_backoff)
					      : retry_opts.initial_backoff_ms;

	for (uint32_t attempt = 1; attempt <= max_attempts; ++attempt) {
		out = StreamProbeResult{};
		std::string attempt_err;
		if (probe_fn(cfg, out, attempt_err) && out.width > 0 && out.height > 0) {
			if (attempts_used)
				*attempts_used = attempt;
			error.clear();
			return true;
		}
		error = attempt_err.empty() ? "ffprobe returned invalid stream geometry" : attempt_err;
		if (attempts_used)
			*attempts_used = attempt;

		if (attempt < max_attempts) {
			if (sleep_fn) {
				if (!sleep_fn(backoff_ms)) {
					error = "ffprobe cancelled";
					return false;
				}
			} else if (backoff_ms > 0) {
				std::this_thread::sleep_for(std::chrono::milliseconds(backoff_ms));
			}
			if (max_backoff > 0) {
				const uint64_t next_ms = static_cast<uint64_t>(backoff_ms) * 2ull;
				backoff_ms = static_cast<uint32_t>(std::min<uint64_t>(next_ms, max_backoff));
			} else {
				backoff_ms = 0;
			}
		}
	}
	return false;
}

bool probe_stream_with_retry(const FfmpegConfig &cfg, StreamProbeResult &out, std::string &error,
			     const ProbeRetryOptions &retry_opts, SleepFn sleep_fn, uint32_t *attempts_used)
{
	return probe_stream_with_retry(cfg, out, error, retry_opts, ProbeFn(probe_stream), std::move(sleep_fn),
				       attempts_used);
}

struct FfmpegRunner::Impl {
	ChildProcess decoder;
	ChildProcess encoder;
	bool running = false;
};

FfmpegRunner::FfmpegRunner() : impl_(std::make_unique<Impl>()) {}

FfmpegRunner::~FfmpegRunner()
{
	stop();
}

bool FfmpegRunner::start(const FfmpegConfig &cfg, std::string &error)
{
	stop();
	if (cfg.input_url.empty() || cfg.output_url.empty()) {
		error = "Both input_url and output_url are required";
		return false;
	}
	if (cfg.width == 0 || cfg.height == 0 || cfg.fps <= 0.0) {
		error = "width, height, and fps must be resolved (> 0) before starting FfmpegRunner";
		return false;
	}

	const std::vector<std::string> dec_args = build_decoder_args(cfg);
	if (!impl_->decoder.spawn(cfg.ffmpeg_bin, dec_args, false, true, error)) {
		stop();
		return false;
	}

	const std::vector<std::string> enc_args = build_encoder_args(cfg);
	if (!impl_->encoder.spawn(cfg.ffmpeg_bin, enc_args, true, false, error)) {
		stop();
		return false;
	}

	impl_->running = true;
	return true;
}

bool FfmpegRunner::read_frame(uint8_t *dst, size_t byte_count)
{
	if (!impl_ || !impl_->running || !dst || byte_count == 0)
		return false;
	return impl_->decoder.read_exact(dst, byte_count);
}

bool FfmpegRunner::write_frame(const uint8_t *src, size_t byte_count)
{
	if (!impl_ || !impl_->running || !src || byte_count == 0)
		return false;
	return impl_->encoder.write_exact(src, byte_count);
}

void FfmpegRunner::stop()
{
	if (!impl_)
		return;
	// Close encoder first so it flushes any buffered frames on EOF, then tear down decoder.
	impl_->encoder.stop();
	impl_->decoder.stop();
	impl_->running = false;
}

bool FfmpegRunner::is_running() const
{
	return impl_ && impl_->running && impl_->decoder.running() && impl_->encoder.running();
}

bool RawStdioRunner::init_binary_stdio(std::string &error)
{
#ifdef _WIN32
	if (_setmode(_fileno(stdin), _O_BINARY) == -1) {
		error = "Failed to set stdin to binary mode";
		return false;
	}
	if (_setmode(_fileno(stdout), _O_BINARY) == -1) {
		error = "Failed to set stdout to binary mode";
		return false;
	}
#else
	(void)error;
#endif
	return true;
}

bool RawStdioRunner::read_frame(uint8_t *dst, size_t byte_count)
{
	if (!dst || byte_count == 0)
		return false;
	size_t total = 0;
	while (total < byte_count) {
		const size_t got = std::fread(dst + total, 1, byte_count - total, stdin);
		if (got == 0)
			return false;
		total += got;
	}
	return true;
}

bool RawStdioRunner::write_frame(const uint8_t *src, size_t byte_count)
{
	if (!src || byte_count == 0)
		return false;
	size_t total = 0;
	while (total < byte_count) {
		const size_t written = std::fwrite(src + total, 1, byte_count - total, stdout);
		if (written == 0)
			return false;
		total += written;
	}
	return std::fflush(stdout) == 0;
}

} // namespace relay
