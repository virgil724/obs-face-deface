/*
 * Minimal zero-dependency HTTP/1.1 control & telemetry server for deface-relay.
 *
 * Uses WinSock2 on Windows and POSIX sockets on Linux, running on a dedicated
 * background thread. Designed to be opened from a phone over Tailscale for
 * instant Panic Blackout and live privacy parameter tuning.
 *
 * Endpoints:
 *   GET  /            - Dark-mode, mobile-responsive zh-TW + EN control dashboard
 *   GET  /api/status  - JSON telemetry & current live config
 *   POST /api/panic   - Toggle or set panic (?enabled=1/0 or {"enabled":true/false})
 *   POST /api/config  - Hot-update live config (JSON body or query params)
 */

#pragma once

#include "relay-pipeline.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

namespace relay {

struct HttpControlConfig {
	std::string bind_address = "127.0.0.1";
	uint16_t port = 8090; // 0 = bind ephemeral OS-assigned port (useful for tests).
	std::string auth_token;
};

class HttpControlServer {
public:
	HttpControlServer(RelayPipeline &pipeline, const HttpControlConfig &config);
	~HttpControlServer();

	HttpControlServer(const HttpControlServer &) = delete;
	HttpControlServer &operator=(const HttpControlServer &) = delete;

	bool start(std::string &error);
	void stop();

	bool is_running() const { return running_.load(std::memory_order_acquire); }
	uint16_t bound_port() const { return bound_port_.load(std::memory_order_acquire); }
	const std::string &bind_address() const { return config_.bind_address; }

private:
	struct SocketState;

	void server_loop();
	void handle_client(intptr_t client_fd);

	RelayPipeline &pipeline_;
	HttpControlConfig config_{};
	std::unique_ptr<SocketState> sock_;
	std::thread thread_;
	std::atomic<bool> running_{false};
	std::atomic<bool> stopping_{false};
	std::atomic<uint16_t> bound_port_{0};
};

} // namespace relay
