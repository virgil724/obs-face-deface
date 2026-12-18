#include "http-control.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string_view>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidSocket = INVALID_SOCKET;
inline void close_native_socket(NativeSocket s)
{
	if (s != INVALID_SOCKET)
		closesocket(s);
}
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using NativeSocket = int;
constexpr NativeSocket kInvalidSocket = -1;
inline void close_native_socket(NativeSocket s)
{
	if (s >= 0)
		::close(s);
}
#endif

namespace relay {
namespace {

#ifdef _WIN32
struct WsaGuard {
	bool ok = false;
	WsaGuard()
	{
		WSADATA data{};
		ok = (WSAStartup(MAKEWORD(2, 2), &data) == 0);
	}
	~WsaGuard()
	{
		if (ok)
			WSACleanup();
	}
};

bool ensure_wsa()
{
	static WsaGuard guard;
	return guard.ok;
}
#else
bool ensure_wsa()
{
	return true;
}
#endif

std::string to_lower(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (char c : s)
		out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
	return out;
}

std::string trim(std::string_view s)
{
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
		s.remove_prefix(1);
	while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
		s.remove_suffix(1);
	return std::string(s);
}

int hex_val(char c)
{
	if (c >= '0' && c <= '9')
		return c - '0';
	if (c >= 'a' && c <= 'f')
		return 10 + (c - 'a');
	if (c >= 'A' && c <= 'F')
		return 10 + (c - 'A');
	return -1;
}

std::string url_decode(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (size_t i = 0; i < s.size(); ++i) {
		if (s[i] == '+') {
			out.push_back(' ');
		} else if (s[i] == '%' && i + 2 < s.size()) {
			const int hi = hex_val(s[i + 1]);
			const int lo = hex_val(s[i + 2]);
			if (hi >= 0 && lo >= 0) {
				out.push_back(static_cast<char>((hi << 4) | lo));
				i += 2;
				continue;
			}
			out.push_back(s[i]);
		} else {
			out.push_back(s[i]);
		}
	}
	return out;
}

bool constant_time_equal(std::string_view a, std::string_view b)
{
	if (a.size() != b.size())
		return false;
	unsigned char diff = 0;
	for (size_t i = 0; i < a.size(); ++i)
		diff |= static_cast<unsigned char>(a[i] ^ b[i]);
	return diff == 0;
}

std::string json_escape(std::string_view s)
{
	std::string out;
	out.reserve(s.size() + 8);
	for (unsigned char c : s) {
		switch (c) {
		case '"':
			out += "\\\"";
			break;
		case '\\':
			out += "\\\\";
			break;
		case '\n':
			out += "\\n";
			break;
		case '\r':
			out += "\\r";
			break;
		case '\t':
			out += "\\t";
			break;
		default:
			if (c < 0x20) {
				char buf[8];
				std::snprintf(buf, sizeof(buf), "\\u%04x", c);
				out += buf;
			} else {
				out.push_back(static_cast<char>(c));
			}
			break;
		}
	}
	return out;
}

std::string fmt_float(double v, int prec = 2)
{
	if (!std::isfinite(v))
		v = 0.0;
	char buf[48];
	std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
	return std::string(buf);
}

bool parse_bool_text(std::string_view text, bool &out)
{
	const std::string lower = to_lower(trim(text));
	if (lower == "1" || lower == "true" || lower == "yes" || lower == "on") {
		out = true;
		return true;
	}
	if (lower == "0" || lower == "false" || lower == "no" || lower == "off") {
		out = false;
		return true;
	}
	return false;
}

bool parse_float_text(std::string_view text, float &out)
{
	const std::string s = trim(text);
	if (s.empty())
		return false;
	char *end = nullptr;
	const float v = std::strtof(s.c_str(), &end);
	if (end == s.c_str() || !std::isfinite(v))
		return false;
	out = v;
	return true;
}

bool parse_uint_text(std::string_view text, uint32_t &out)
{
	const std::string s = trim(text);
	if (s.empty())
		return false;
	char *end = nullptr;
	const long long v = std::strtoll(s.c_str(), &end, 10);
	if (end == s.c_str() || v < 0)
		return false;
	out = static_cast<uint32_t>(std::min<long long>(v, 1000000LL));
	return true;
}

std::map<std::string, std::string> parse_query_string(std::string_view query)
{
	std::map<std::string, std::string> out;
	size_t pos = 0;
	while (pos < query.size()) {
		const size_t amp = query.find('&', pos);
		const std::string_view pair =
			(amp == std::string_view::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
		if (!pair.empty()) {
			const size_t eq = pair.find('=');
			if (eq == std::string_view::npos) {
				out[to_lower(url_decode(pair))] = "";
			} else {
				const std::string k = to_lower(url_decode(pair.substr(0, eq)));
				const std::string v = url_decode(pair.substr(eq + 1));
				out[k] = v;
			}
		}
		if (amp == std::string_view::npos)
			break;
		pos = amp + 1;
	}
	return out;
}

// Lightweight flat JSON object parser (handles string, number, boolean values).
std::map<std::string, std::string> parse_flat_json_object(std::string_view body)
{
	std::map<std::string, std::string> out;
	size_t i = 0;
	const size_t n = body.size();
	auto skip_ws = [&]() {
		while (i < n && std::isspace(static_cast<unsigned char>(body[i])))
			++i;
	};
	auto read_quoted = [&](std::string &res) -> bool {
		if (i >= n || body[i] != '"')
			return false;
		++i;
		res.clear();
		while (i < n) {
			const char c = body[i++];
			if (c == '"')
				return true;
			if (c == '\\' && i < n) {
				const char esc = body[i++];
				switch (esc) {
				case '"':
				case '\\':
				case '/':
					res.push_back(esc);
					break;
				case 'n':
					res.push_back('\n');
					break;
				case 'r':
					res.push_back('\r');
					break;
				case 't':
					res.push_back('\t');
					break;
				default:
					res.push_back(esc);
					break;
				}
			} else {
				res.push_back(c);
			}
		}
		return false;
	};

	skip_ws();
	if (i >= n || body[i] != '{')
		return out;
	++i;

	while (i < n) {
		skip_ws();
		if (i < n && body[i] == '}')
			break;
		std::string key;
		if (!read_quoted(key))
			break;
		skip_ws();
		if (i >= n || body[i] != ':')
			break;
		++i;
		skip_ws();
		if (i >= n)
			break;

		std::string val;
		if (body[i] == '"') {
			if (!read_quoted(val))
				break;
		} else {
			const size_t start = i;
			while (i < n && body[i] != ',' && body[i] != '}' &&
			       !std::isspace(static_cast<unsigned char>(body[i]))) {
				++i;
			}
			val = std::string(body.substr(start, i - start));
		}
		out[to_lower(key)] = val;

		skip_ws();
		if (i < n && body[i] == ',') {
			++i;
			continue;
		}
		if (i < n && body[i] == '}')
			break;
	}
	return out;
}

std::string build_config_json(const LiveConfig &cfg)
{
	std::ostringstream os;
	os << "{"
	   << "\"confidence\":" << fmt_float(cfg.confidence, 2) << ","
	   << "\"mask_type\":\"" << mask_style_name(cfg.mask_type) << "\","
	   << "\"strength\":" << fmt_float(cfg.strength, 2) << ","
	   << "\"mask_scale\":" << fmt_float(cfg.mask_scale, 2) << ","
	   << "\"hold_ms\":" << cfg.hold_ms << ","
	   << "\"coast_ms\":" << cfg.coast_ms << ","
	   << "\"coast_damping\":" << fmt_float(cfg.coast_damping, 2) << ","
	   << "\"motion_tripwire\":" << (cfg.motion_tripwire ? "true" : "false") << ","
	   << "\"crowd_mode\":" << (cfg.crowd_mode ? "true" : "false") << ","
	   << "\"blur_text\":" << (cfg.blur_text ? "true" : "false") << ","
	   << "\"text_threshold\":" << fmt_float(cfg.text_threshold, 2) << ","
	   << "\"text_mask_padding\":" << fmt_float(cfg.text_mask_padding, 2) << ","
	   << "\"text_stride\":" << cfg.text_stride << "}";
	return os.str();
}

std::string build_status_json(const TelemetrySnapshot &t)
{
	std::ostringstream os;
	os << "{"
	   << "\"status\":\"" << json_escape(t.status_label) << "\","
	   << "\"status_flags\":" << t.status_flags << ","
	   << "\"panic\":" << (t.panic ? "true" : "false") << ","
	   << "\"fail_closed\":" << (t.fail_closed ? "true" : "false") << ","
	   << "\"motion_trip\":" << (t.motion_trip ? "true" : "false") << ","
	   << "\"model_err\":" << (t.model_err ? "true" : "false") << ","
	   << "\"text_model_err\":" << (t.text_model_err ? "true" : "false") << ","
	   << "\"stream_state\":\"" << json_escape(t.stream_state_label) << "\","
	   << "\"reconnecting\":" << (t.reconnecting ? "true" : "false") << ","
	   << "\"reconnect_attempts\":" << t.reconnect_attempts << ","
	   << "\"next_retry_ms\":" << t.next_retry_ms << ","
	   << "\"stream_error\":\"" << json_escape(t.stream_error) << "\","
	   << "\"fps\":" << fmt_float(t.fps, 1) << ","
	   << "\"provider\":\"" << json_escape(t.active_provider) << "\","
	   << "\"fallback_reason\":\"" << json_escape(t.fallback_reason) << "\","
	   << "\"last_error\":\"" << json_escape(t.last_error) << "\","
	   << "\"inference_ms\":" << fmt_float(t.inference_ms, 2) << ","
	   << "\"face_count\":" << t.face_count << ","
	   << "\"text_box_count\":" << t.text_box_count << ","
	   << "\"delay_ms\":" << fmt_float(t.effective_delay_ms, 1) << ","
	   << "\"delay_frames\":" << t.effective_delay_frames << ","
	   << "\"frames_processed\":" << t.frames_processed << ","
	   << "\"detections_completed\":" << t.detections_completed << ","
	   << "\"missed_deadlines\":" << t.missed_deadlines << ","
	   << "\"config\":" << build_config_json(t.config) << "}";
	return os.str();
}

const char *dashboard_html()
{
	return R"HTML(<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>deface-relay 隱私防護控制台</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--border:#2d333b;--text:#e6edf3;--muted:#8b949e;--safe:#238636;--warn:#d29922;--danger:#da3633;--accent:#2f81f7;}
*{box-sizing:border-box;margin:0;padding:0;-webkit-tap-highlight-color:transparent;}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans TC",sans-serif;background:var(--bg);color:var(--text);padding:14px;max-width:560px;margin:0 auto;}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:14px;gap:10px;}
h1{font-size:1.15rem;font-weight:700;letter-spacing:.02em;}
.sub{font-size:.78rem;color:var(--muted);}
.badge{padding:6px 12px;border-radius:999px;font-weight:700;font-size:.82rem;text-transform:uppercase;background:#30363d;white-space:nowrap;}
.badge.SAFE{background:var(--safe);color:#fff;}
.badge.PANIC{background:var(--danger);color:#fff;animation:pulse 1s infinite;}
.badge.RECONNECTING,.badge.WAITING{background:var(--accent);color:#fff;animation:pulse 1.4s infinite;}
.badge.FAIL_CLOSED,.badge.MOTION_TRIP,.badge.MODEL_ERR{background:var(--warn);color:#111;}
@keyframes pulse{0%,100%{opacity:1;}50%{opacity:.65;}}
.stream-banner{margin-bottom:12px;padding:10px 12px;border-radius:10px;background:#13233a;border:1px solid var(--accent);font-size:.84rem;display:none;line-height:1.4;}
.stream-banner strong{color:#79c0ff;}
.panic-btn{width:100%;padding:22px 16px;margin-bottom:14px;border:2px solid #f85149;border-radius:14px;background:#3d1214;color:#fff;font-size:1.25rem;font-weight:800;cursor:pointer;display:flex;flex-direction:column;align-items:center;gap:4px;transition:transform .08s,background .15s;}
.panic-btn:active{transform:scale(.98);}
.panic-btn.active{background:var(--danger);border-color:#ff7b72;box-shadow:0 0 24px rgba(218,54,51,.55);}
.panic-sub{font-size:.82rem;font-weight:500;opacity:.9;}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:14px;}
.stat{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:10px;text-align:center;}
.stat .k{font-size:.72rem;color:var(--muted);margin-bottom:3px;}
.stat .v{font-size:1.05rem;font-weight:700;font-variant-numeric:tabular-nums;}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px;margin-bottom:12px;}
.card h2{font-size:.92rem;color:var(--muted);margin-bottom:12px;font-weight:600;}
.ctrl{margin-bottom:12px;}
.ctrl:last-child{margin-bottom:0;}
.ctrl-head{display:flex;justify-content:space-between;font-size:.88rem;margin-bottom:5px;}
.ctrl-val{color:var(--accent);font-weight:700;font-variant-numeric:tabular-nums;}
input[type=range]{width:100%;height:28px;accent-color:var(--accent);}
select{width:100%;padding:10px;border-radius:8px;background:#0d1117;color:var(--text);border:1px solid var(--border);font-size:.95rem;}
.toggle-row{display:flex;align-items:center;justify-content:space-between;padding-top:4px;}
.toggle-row input{width:24px;height:24px;accent-color:var(--accent);}
.err{margin-top:8px;padding:10px;border-radius:8px;background:#3d1214;border:1px solid var(--danger);font-size:.82rem;display:none;word-break:break-word;}
</style>
</head>
<body>
<header>
  <div><h1>deface-relay</h1><div class="sub">IRL 隱私中繼防火牆 / Privacy Relay</div></div>
  <div id="badge" class="badge">CONNECTING</div>
</header>

<div id="streamBanner" class="stream-banner"></div>

<button id="panicBtn" class="panic-btn" type="button">
  <span id="panicTitle">緊急全黑 PANIC BLACKOUT</span>
  <span id="panicSub" class="panic-sub">點擊立即全畫面遮蔽 / Tap for instant blackout</span>
</button>

<div class="grid">
  <div class="stat"><div class="k">FPS</div><div id="vFps" class="v">--</div></div>
  <div class="stat"><div class="k">運算 Provider</div><div id="vProv" class="v">--</div></div>
  <div class="stat"><div class="k">推論 Infer</div><div id="vInf" class="v">--</div></div>
  <div class="stat"><div class="k">人臉 Faces</div><div id="vFaces" class="v">--</div></div>
  <div class="stat"><div class="k">延遲 Delay</div><div id="vDelay" class="v">--</div></div>
  <div class="stat"><div class="k">畫格 Frames</div><div id="vFrames" class="v">--</div></div>
</div>

<div class="card">
  <h2>即時防護參數 / Live Controls</h2>
  <div class="ctrl">
    <div class="ctrl-head"><span>遮罩樣式 / Mask Type</span></div>
    <select id="cMask">
      <option value="blur">模糊 Blur</option>
      <option value="pixelate">馬賽克 Pixelate</option>
      <option value="solid">純色 Solid</option>
      <option value="solid_core">實心羽化 Solid Core</option>
    </select>
  </div>
  <div class="ctrl">
    <div class="ctrl-head"><span>信心門檻 / Confidence</span><span id="lConf" class="ctrl-val">0.35</span></div>
    <input id="cConf" type="range" min="0.10" max="0.90" step="0.05" value="0.35">
  </div>
  <div class="ctrl">
    <div class="ctrl-head"><span>遮罩大小 / Mask Scale</span><span id="lScale" class="ctrl-val">1.00</span></div>
    <input id="cScale" type="range" min="0.50" max="2.00" step="0.05" value="1.00">
  </div>
  <div class="ctrl">
    <div class="ctrl-head"><span>失蹤滑行 / Coast (ms)</span><span id="lCoast" class="ctrl-val">1500</span></div>
    <input id="cCoast" type="range" min="0" max="5000" step="100" value="1500">
  </div>
  <div class="ctrl">
    <div class="ctrl-head"><span>滑行煞車阻尼 / Coast Damping</span><span id="lDamp" class="ctrl-val">0.25</span></div>
    <input id="cDamp" type="range" min="0.00" max="1.00" step="0.05" value="0.25">
  </div>
  <div class="ctrl toggle-row">
    <label for="cMotion">劇烈晃動自動全黑 / Motion Tripwire</label>
    <input id="cMotion" type="checkbox">
  </div>
</div>

<div class="card">
  <h2>文字／螢幕遮蔽 / Text Blur (ONNX DBNet)</h2>
  <div class="ctrl toggle-row">
    <label for="cBlurText">遮蔽偵測文字 / Blur Detected Text</label>
    <input id="cBlurText" type="checkbox">
  </div>
  <div class="ctrl">
    <div class="ctrl-head"><span>文字門檻 / Text Threshold</span><span id="lTextThr" class="ctrl-val">0.30</span></div>
    <input id="cTextThr" type="range" min="0.10" max="0.90" step="0.05" value="0.30">
  </div>
  <div class="ctrl">
    <div class="ctrl-head"><span>文字遮罩擴張 / Text Padding</span><span id="lTextPad" class="ctrl-val">0.25</span></div>
    <input id="cTextPad" type="range" min="0.00" max="1.00" step="0.05" value="0.25">
  </div>
  <div class="ctrl">
    <div class="ctrl-head"><span>文字推論間隔 / Text Stride</span><span id="lTextStride" class="ctrl-val">2</span></div>
    <input id="cTextStride" type="range" min="1" max="8" step="1" value="2">
  </div>
</div>

<div id="errBox" class="err"></div>

<script>
const params = new URLSearchParams(window.location.search);
const token = params.get('token') || '';
const headers = token ? {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'} : {'Content-Type': 'application/json'};
let panicState = false;
let editing = false;

async function api(path, method='GET', body=null){
  const opt = {method, headers};
  if(body !== null) opt.body = JSON.stringify(body);
  const res = await fetch(path, opt);
  if(!res.ok) throw new Error('HTTP ' + res.status);
  return res.json();
}

function updatePanicUI(on){
  panicState = !!on;
  const btn = document.getElementById('panicBtn');
  btn.classList.toggle('active', panicState);
  document.getElementById('panicTitle').textContent = panicState ? '已啟動緊急全黑 — PANIC ON' : '緊急全黑 PANIC BLACKOUT';
  document.getElementById('panicSub').textContent = panicState ? '再次點擊恢復畫面 / Tap again to resume' : '點擊立即全畫面遮蔽 / Tap for instant blackout';
}

document.getElementById('panicBtn').addEventListener('click', async ()=>{
  try{
    const d = await api('/api/panic', 'POST', {enabled: !panicState});
    updatePanicUI(d.panic);
    poll();
  }catch(e){ showErr(e.message); }
});

function bindControl(id, fn){
  const el = document.getElementById(id);
  el.addEventListener('pointerdown', ()=>{ editing = true; });
  el.addEventListener('pointerup', ()=>{ editing = false; });
  el.addEventListener('change', async ()=>{
    editing = false;
    try{ await fn(el); }catch(e){ showErr(e.message); }
  });
  el.addEventListener('input', ()=>{
    if(id==='cConf') document.getElementById('lConf').textContent = Number(el.value).toFixed(2);
    if(id==='cScale') document.getElementById('lScale').textContent = Number(el.value).toFixed(2);
    if(id==='cCoast') document.getElementById('lCoast').textContent = el.value;
    if(id==='cDamp') document.getElementById('lDamp').textContent = Number(el.value).toFixed(2);
    if(id==='cTextThr') document.getElementById('lTextThr').textContent = Number(el.value).toFixed(2);
    if(id==='cTextPad') document.getElementById('lTextPad').textContent = Number(el.value).toFixed(2);
    if(id==='cTextStride') document.getElementById('lTextStride').textContent = el.value;
  });
}

bindControl('cMask', el => api('/api/config', 'POST', {mask_type: el.value}));
bindControl('cConf', el => api('/api/config', 'POST', {confidence: parseFloat(el.value)}));
bindControl('cScale', el => api('/api/config', 'POST', {mask_scale: parseFloat(el.value)}));
bindControl('cCoast', el => api('/api/config', 'POST', {coast_ms: parseInt(el.value, 10)}));
bindControl('cDamp', el => api('/api/config', 'POST', {coast_damping: parseFloat(el.value)}));
bindControl('cMotion', el => api('/api/config', 'POST', {motion_tripwire: el.checked}));
bindControl('cBlurText', el => api('/api/config', 'POST', {blur_text: el.checked}));
bindControl('cTextThr', el => api('/api/config', 'POST', {text_threshold: parseFloat(el.value)}));
bindControl('cTextPad', el => api('/api/config', 'POST', {text_mask_padding: parseFloat(el.value)}));
bindControl('cTextStride', el => api('/api/config', 'POST', {text_stride: parseInt(el.value, 10)}));

function showErr(msg){
  const box = document.getElementById('errBox');
  if(!msg){ box.style.display='none'; return; }
  box.textContent = msg;
  box.style.display = 'block';
}

function updateStreamBanner(s){
  const el = document.getElementById('streamBanner');
  if(!s || !s.reconnecting){ el.style.display='none'; return; }
  const isWaiting = s.stream_state === 'waiting';
  const title = isWaiting ? '等待訊號輸入 / Waiting for ingest' : '串流斷線重連中 / Reconnecting stream';
  const attempt = s.reconnect_attempts ? (' (#' + s.reconnect_attempts + (s.next_retry_ms ? ', ' + (s.next_retry_ms/1000).toFixed(1) + 's' : '') + ')') : '';
  const detail = s.stream_error ? (' — ' + s.stream_error) : '';
  el.textContent = '';
  const strong = document.createElement('strong');
  strong.textContent = title + attempt;
  el.appendChild(strong);
  el.appendChild(document.createTextNode(' · 控制面板與緊急全黑仍保持有效 / Controls & Panic remain active' + detail));
  el.style.display = 'block';
}

async function poll(){
  try{
    const s = await api('/api/status');
    const b = document.getElementById('badge');
    b.textContent = s.status;
    b.className = 'badge ' + s.status;
    updatePanicUI(s.panic);
    updateStreamBanner(s);
    document.getElementById('vFps').textContent = Number(s.fps).toFixed(1);
    document.getElementById('vProv').textContent = s.provider || 'None';
    document.getElementById('vInf').textContent = Number(s.inference_ms).toFixed(1) + 'ms';
    document.getElementById('vFaces').textContent = s.face_count;
    document.getElementById('vDelay').textContent = Math.round(s.delay_ms) + 'ms';
    document.getElementById('vFrames').textContent = s.frames_processed;
    if(!editing && s.config){
      document.getElementById('cMask').value = s.config.mask_type;
      document.getElementById('cConf').value = s.config.confidence;
      document.getElementById('lConf').textContent = Number(s.config.confidence).toFixed(2);
      document.getElementById('cScale').value = s.config.mask_scale;
      document.getElementById('lScale').textContent = Number(s.config.mask_scale).toFixed(2);
      document.getElementById('cCoast').value = s.config.coast_ms;
      document.getElementById('lCoast').textContent = s.config.coast_ms;
      document.getElementById('cDamp').value = s.config.coast_damping;
      document.getElementById('lDamp').textContent = Number(s.config.coast_damping).toFixed(2);
      document.getElementById('cMotion').checked = !!s.config.motion_tripwire;
      document.getElementById('cBlurText').checked = !!s.config.blur_text;
      document.getElementById('cTextThr').value = s.config.text_threshold;
      document.getElementById('lTextThr').textContent = Number(s.config.text_threshold).toFixed(2);
      document.getElementById('cTextPad').value = s.config.text_mask_padding;
      document.getElementById('lTextPad').textContent = Number(s.config.text_mask_padding).toFixed(2);
      document.getElementById('cTextStride').value = s.config.text_stride;
      document.getElementById('lTextStride').textContent = s.config.text_stride;
    }
    showErr(s.last_error || '');
  }catch(e){
    const b = document.getElementById('badge');
    b.textContent = 'OFFLINE';
    b.className = 'badge FAIL_CLOSED';
    document.getElementById('streamBanner').style.display = 'none';
    showErr('連線失敗: ' + e.message);
  }
}

poll();
setInterval(poll, 1000);
</script>
</body>
</html>
)HTML";
}

bool send_all(NativeSocket s, const std::string &data)
{
#ifdef MSG_NOSIGNAL
	constexpr int kSendFlags = MSG_NOSIGNAL;
#else
	constexpr int kSendFlags = 0;
#endif
	size_t sent = 0;
	while (sent < data.size()) {
		const int chunk = static_cast<int>(std::min<size_t>(data.size() - sent, 65536u));
		const auto rc = ::send(s, data.data() + sent, chunk, kSendFlags);
		if (rc <= 0)
			return false;
		sent += static_cast<size_t>(rc);
	}
	return true;
}

void send_http_response(NativeSocket s, int status_code, const char *status_text, const char *content_type,
			const std::string &body)
{
	std::ostringstream os;
	os << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
	   << "Content-Type: " << content_type << "\r\n"
	   << "Content-Length: " << body.size() << "\r\n"
	   << "Cache-Control: no-store\r\n"
	   << "Access-Control-Allow-Origin: *\r\n"
	   << "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
	   << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
	   << "Connection: close\r\n\r\n"
	   << body;
	(void)send_all(s, os.str());
}

void set_socket_timeouts(NativeSocket s, int timeout_ms)
{
#ifdef _WIN32
	DWORD tv = static_cast<DWORD>(timeout_ms);
	setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
	setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
#else
	timeval tv{};
	tv.tv_sec = timeout_ms / 1000;
	tv.tv_usec = (timeout_ms % 1000) * 1000;
	setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

} // namespace

struct HttpControlServer::SocketState {
	NativeSocket listen_fd = kInvalidSocket;
};

HttpControlServer::HttpControlServer(RelayPipeline &pipeline, const HttpControlConfig &config)
	: pipeline_(pipeline), config_(config), sock_(std::make_unique<SocketState>())
{
}

HttpControlServer::~HttpControlServer()
{
	stop();
}

bool HttpControlServer::start(std::string &error)
{
	stop();
	if (!ensure_wsa()) {
		error = "Failed to initialize WinSock2";
		return false;
	}

	NativeSocket fd = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
	if (fd == kInvalidSocket) {
		error = "socket() failed";
		return false;
	}

	int reuse = 1;
	setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&reuse), sizeof(reuse));

	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(config_.port);
	const std::string bind_ip = config_.bind_address.empty() ? "127.0.0.1" : config_.bind_address;
	if (bind_ip == "0.0.0.0") {
		addr.sin_addr.s_addr = htonl(INADDR_ANY);
	} else if (::inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
		close_native_socket(fd);
		error = "Invalid HTTP bind IPv4 address: " + bind_ip;
		return false;
	}

	if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		close_native_socket(fd);
		error = "bind() failed on " + bind_ip + ":" + std::to_string(config_.port);
		return false;
	}

	sockaddr_in bound{};
	socklen_t bound_len = sizeof(bound);
	if (::getsockname(fd, reinterpret_cast<sockaddr *>(&bound), &bound_len) == 0)
		bound_port_.store(ntohs(bound.sin_port), std::memory_order_release);
	else
		bound_port_.store(config_.port, std::memory_order_release);

	if (::listen(fd, 16) != 0) {
		close_native_socket(fd);
		error = "listen() failed";
		return false;
	}

	sock_->listen_fd = fd;
	stopping_.store(false, std::memory_order_release);
	running_.store(true, std::memory_order_release);
	thread_ = std::thread(&HttpControlServer::server_loop, this);
	return true;
}

void HttpControlServer::stop()
{
	stopping_.store(true, std::memory_order_release);
	if (thread_.joinable())
		thread_.join();
	if (sock_ && sock_->listen_fd != kInvalidSocket) {
		close_native_socket(sock_->listen_fd);
		sock_->listen_fd = kInvalidSocket;
	}
	running_.store(false, std::memory_order_release);
	bound_port_.store(0, std::memory_order_release);
}

void HttpControlServer::server_loop()
{
	while (!stopping_.load(std::memory_order_acquire)) {
		const NativeSocket listen_fd = sock_->listen_fd;
		if (listen_fd == kInvalidSocket)
			break;

		fd_set read_set;
		FD_ZERO(&read_set);
		FD_SET(listen_fd, &read_set);

		timeval tv{};
		tv.tv_sec = 0;
		tv.tv_usec = 50000; // 50 ms poll for prompt clean shutdown.

#ifdef _WIN32
		const int ready = ::select(0, &read_set, nullptr, nullptr, &tv);
#else
		const int ready = ::select(listen_fd + 1, &read_set, nullptr, nullptr, &tv);
#endif
		if (ready <= 0)
			continue;
		if (!FD_ISSET(listen_fd, &read_set))
			continue;

		sockaddr_in peer{};
		socklen_t peer_len = sizeof(peer);
		NativeSocket client = ::accept(listen_fd, reinterpret_cast<sockaddr *>(&peer), &peer_len);
		if (client == kInvalidSocket)
			continue;

		handle_client(static_cast<intptr_t>(client));
		close_native_socket(client);
	}
}

void HttpControlServer::handle_client(intptr_t raw_fd)
{
	const NativeSocket client = static_cast<NativeSocket>(raw_fd);
	set_socket_timeouts(client, 3000);

	constexpr size_t kMaxRequestBytes = 65536;
	std::string raw;
	raw.reserve(2048);

	char buf[2048];
	size_t header_end = std::string::npos;
	size_t content_length = 0;

	while (raw.size() < kMaxRequestBytes) {
		const auto got = ::recv(client, buf, sizeof(buf), 0);
		if (got <= 0)
			break;
		raw.append(buf, static_cast<size_t>(got));

		if (header_end == std::string::npos) {
			header_end = raw.find("\r\n\r\n");
			if (header_end != std::string::npos) {
				// Parse Content-Length if present.
				const std::string_view hdr_block(raw.data(), header_end);
				size_t pos = 0;
				while (pos < hdr_block.size()) {
					const size_t eol = hdr_block.find("\r\n", pos);
					const std::string_view line =
						(eol == std::string_view::npos) ? hdr_block.substr(pos)
										: hdr_block.substr(pos, eol - pos);
					const size_t colon = line.find(':');
					if (colon != std::string_view::npos) {
						if (to_lower(trim(line.substr(0, colon))) == "content-length") {
							const long long cl =
								std::strtoll(trim(line.substr(colon + 1)).c_str(), nullptr, 10);
							if (cl > 0)
								content_length = static_cast<size_t>(
									std::min<long long>(cl, kMaxRequestBytes));
						}
					}
					if (eol == std::string_view::npos)
						break;
					pos = eol + 2;
				}
			}
		}

		if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_length)
			break;
	}

	if (header_end == std::string::npos) {
		send_http_response(client, 400, "Bad Request", "application/json", "{\"error\":\"bad_request\"}");
		return;
	}

	// Parse request line: METHOD TARGET HTTP/1.x
	const size_t line_end = raw.find("\r\n");
	if (line_end == std::string::npos) {
		send_http_response(client, 400, "Bad Request", "application/json", "{\"error\":\"bad_request\"}");
		return;
	}
	std::istringstream req_line(raw.substr(0, line_end));
	std::string method;
	std::string target;
	req_line >> method >> target;
	if (method.empty() || target.empty()) {
		send_http_response(client, 400, "Bad Request", "application/json", "{\"error\":\"bad_request\"}");
		return;
	}

	// Parse headers (lowercased keys).
	std::map<std::string, std::string> headers;
	size_t pos = line_end + 2;
	while (pos < header_end) {
		const size_t eol = raw.find("\r\n", pos);
		const std::string_view line(raw.data() + pos,
					    (eol == std::string::npos ? header_end : eol) - pos);
		const size_t colon = line.find(':');
		if (colon != std::string_view::npos) {
			headers[to_lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
		}
		if (eol == std::string::npos || eol >= header_end)
			break;
		pos = eol + 2;
	}

	// Split path & query string.
	std::string path = target;
	std::string query_str;
	const size_t qpos = target.find('?');
	if (qpos != std::string::npos) {
		path = target.substr(0, qpos);
		query_str = target.substr(qpos + 1);
	}
	const std::map<std::string, std::string> query = parse_query_string(query_str);
	const std::string body = (header_end + 4 <= raw.size())
					 ? raw.substr(header_end + 4, std::min(content_length, raw.size() - header_end - 4))
					 : std::string{};

	if (method == "OPTIONS") {
		send_http_response(client, 204, "No Content", "text/plain", "");
		return;
	}

	// Strict token check when --http-token is configured.
	if (!config_.auth_token.empty()) {
		bool authorized = false;
		const auto auth_it = headers.find("authorization");
		if (auth_it != headers.end()) {
			const std::string &val = auth_it->second;
			constexpr std::string_view kBearer = "bearer ";
			if (val.size() >= kBearer.size() && to_lower(val.substr(0, kBearer.size())) == kBearer) {
				const std::string provided = trim(val.substr(kBearer.size()));
				if (constant_time_equal(provided, config_.auth_token))
					authorized = true;
			}
		}
		if (!authorized) {
			const auto tok_it = query.find("token");
			if (tok_it != query.end() && constant_time_equal(tok_it->second, config_.auth_token))
				authorized = true;
		}
		if (!authorized) {
			send_http_response(client, 401, "Unauthorized", "application/json",
					   "{\"error\":\"unauthorized\"}");
			return;
		}
	}

	// Route dispatch.
	if (method == "GET" && (path == "/" || path == "/index.html")) {
		send_http_response(client, 200, "OK", "text/html; charset=utf-8", dashboard_html());
		return;
	}

	if (method == "GET" && path == "/api/status") {
		const TelemetrySnapshot snap = pipeline_.snapshot_telemetry();
		send_http_response(client, 200, "OK", "application/json", build_status_json(snap));
		return;
	}

	if (method == "POST" && path == "/api/panic") {
		bool next_panic = !pipeline_.is_panic();
		bool explicit_value = false;

		const auto q_en = query.find("enabled");
		if (q_en != query.end() && parse_bool_text(q_en->second, next_panic))
			explicit_value = true;

		if (!explicit_value && !body.empty()) {
			const auto j = parse_flat_json_object(body);
			const auto j_en = j.find("enabled");
			if (j_en != j.end())
				(void)parse_bool_text(j_en->second, next_panic);
		}

		pipeline_.set_panic(next_panic);
		const std::string resp = std::string("{\"ok\":true,\"panic\":") + (next_panic ? "true}" : "false}");
		send_http_response(client, 200, "OK", "application/json", resp);
		return;
	}

	if (method == "POST" && path == "/api/config") {
		LiveConfig cfg = pipeline_.live_config();

		// Merge query parameters and JSON body (JSON body takes precedence if both present).
		std::map<std::string, std::string> fields = query;
		if (!body.empty()) {
			const auto j = parse_flat_json_object(body);
			for (const auto &kv : j)
				fields[kv.first] = kv.second;
		}

		for (const auto &kv : fields) {
			const std::string &k = kv.first;
			const std::string &v = kv.second;
			if (k == "confidence") {
				float f = 0.0f;
				if (parse_float_text(v, f))
					cfg.confidence = f;
			} else if (k == "mask_type" || k == "mask-type") {
				MaskStyle style = cfg.mask_type;
				if (parse_mask_style(v, style))
					cfg.mask_type = style;
			} else if (k == "strength") {
				float f = 0.0f;
				if (parse_float_text(v, f))
					cfg.strength = f;
			} else if (k == "mask_scale" || k == "mask-scale") {
				float f = 0.0f;
				if (parse_float_text(v, f))
					cfg.mask_scale = f;
			} else if (k == "hold_ms" || k == "hold-ms") {
				uint32_t u = 0;
				if (parse_uint_text(v, u))
					cfg.hold_ms = u;
			} else if (k == "coast_ms" || k == "coast-ms") {
				uint32_t u = 0;
				if (parse_uint_text(v, u))
					cfg.coast_ms = u;
			} else if (k == "coast_damping" || k == "coast-damping") {
				float f = 0.0f;
				if (parse_float_text(v, f))
					cfg.coast_damping = f;
			} else if (k == "motion_tripwire" || k == "motion-tripwire") {
				bool b = false;
				if (parse_bool_text(v, b))
					cfg.motion_tripwire = b;
			} else if (k == "crowd_mode" || k == "crowd-mode") {
				bool b = false;
				if (parse_bool_text(v, b))
					cfg.crowd_mode = b;
			} else if (k == "blur_text" || k == "blur-text") {
				bool b = false;
				if (parse_bool_text(v, b))
					cfg.blur_text = b;
			} else if (k == "text_threshold" || k == "text-threshold") {
				float f = 0.0f;
				if (parse_float_text(v, f))
					cfg.text_threshold = f;
			} else if (k == "text_mask_padding" || k == "text-mask-padding") {
				float f = 0.0f;
				if (parse_float_text(v, f))
					cfg.text_mask_padding = f;
			} else if (k == "text_stride" || k == "text-stride") {
				uint32_t u = 0;
				if (parse_uint_text(v, u))
					cfg.text_stride = u;
			}
		}

		pipeline_.update_live_config(cfg);
		const LiveConfig updated = pipeline_.live_config();
		const std::string resp = "{\"ok\":true,\"config\":" + build_config_json(updated) + "}";
		send_http_response(client, 200, "OK", "application/json", resp);
		return;
	}

	send_http_response(client, 404, "Not Found", "application/json", "{\"error\":\"not_found\"}");
}

} // namespace relay
