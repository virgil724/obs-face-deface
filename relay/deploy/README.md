# Proxmox RTX 2070 Linux LXC + MediaMTX + OBS 隱私防火牆部署指南

本目錄提供 `deface-relay` 在 **Proxmox VE + NVIDIA RTX 2070 Linux LXC**（Debian 12/13 或 Ubuntu 22.04/24.04）上的一鍵建置與部署套件。

## 架構總覽（零外洩隱私防火牆）

```text
手機 (Moblin / IRL Pro)
   │ SRT publish: srt://<LXC-IP>:8890?streamid=publish:irl-raw&pkt_size=1316
   ▼
[Proxmox LXC - RTX 2070]
   MediaMTX (/irl-raw)
      │ runOnReady 自動啟動
      ▼
   deface-relay (CUDA SCRFD-10G @ 1280px + 150ms 影音同步 Lookahead
                 + 1500ms 向量滑行 + NVDEC 解碼 / h264_nvenc 編碼)
      │ localhost RTSP (127.0.0.1:8554)
      ▼
   MediaMTX (/irl-clean)
   │ SRT read: srt://<LXC-IP>:8890?streamid=read:irl-clean
   ▼
家中電腦 OBS（只訂閱 /irl-clean，原始未遮罩畫面永遠不進 OBS！）

手機瀏覽器 (經 Tailscale) ──► http://<LXC-Tailscale-IP>:8090/?token=<SECRET>
                              ├─ 一鍵「緊急全黑 PANIC BLACKOUT」
                              └─ 即時調整信心值 / 滑行秒數 / 遮罩樣式
```

---

## 1. Proxmox LXC GPU Passthrough 檢查清單

### 1.1 Proxmox 宿主機（Host）準備
1. 確認宿主機已安裝 NVIDIA 驅動且 `nvidia-smi` 正常（支援 CUDA 12.x，建議驅動 `>= 550` / `560+`）。
2. 確認宿主機已載入 UVM 模組（CUDA 推論必備，否則 ORT CUDA EP 會失敗）：
   ```bash
   modprobe nvidia-uvm
   ls -l /dev/nvidia* /dev/nvidia-caps/*
   ```
3. 編輯 `/etc/pve/lxc/<CTID>.conf`，放行所有 NVIDIA 裝置節點（依宿主機 `ls -l` 顯示的 major/minor 編號調整；cgroup2 範例）：
   ```ini
   lxc.cgroup2.devices.allow: c 195:* rwm
   lxc.cgroup2.devices.allow: c 509:* rwm
   lxc.cgroup2.devices.allow: c 234:* rwm
   lxc.mount.entry: /dev/nvidia0 dev/nvidia0 none bind,optional,create=file
   lxc.mount.entry: /dev/nvidiactl dev/nvidiactl none bind,optional,create=file
   lxc.mount.entry: /dev/nvidia-uvm dev/nvidia-uvm none bind,optional,create=file
   lxc.mount.entry: /dev/nvidia-uvm-tools dev/nvidia-uvm-tools none bind,optional,create=file
   lxc.mount.entry: /dev/nvidia-modeset dev/nvidia-modeset none bind,optional,create=file
   lxc.mount.entry: /dev/nvidia-caps/nvidia-cap1 dev/nvidia-caps/nvidia-cap1 none bind,optional,create=file
   lxc.mount.entry: /dev/nvidia-caps/nvidia-cap2 dev/nvidia-caps/nvidia-cap2 none bind,optional,create=file
   ```
   > 提示：`509`（`nvidia-uvm`）與 `234`（`nvidia-caps`）的 major 編號可能隨系統變動，請務必用 `ls -l /dev/nvidia* /dev/nvidia-caps/*` 核對實際編號。

### 1.2 LXC 容器內驅動與 CUDA 12 / cuDNN 9 檢查
1. 在 LXC 內安裝**與宿主機完全同版本**的 NVIDIA 使用者空間驅動（加上 `--no-kernel-module`）：
   ```bash
   ./NVIDIA-Linux-x86_64-<同宿主機版本>.run --no-kernel-module --silent
   ```
2. 驗證 GPU、NVENC 與驅動版本：
   ```bash
   nvidia-smi
   ```
   應能看到 `GeForce RTX 2070` 與完整顯存資訊。
3. 安裝 **CUDA 12.x Runtime + cuDNN 9.x**（ONNX Runtime `1.21.1` Linux GPU 的 `libonnxruntime_providers_cuda.so` 需要 `libcudart.so.12`、`libcublas.so.12`、`libcublasLt.so.12`、`libcufft.so.11`、`libcurand.so.10`、`libnvrtc.so.12`、`libcudnn.so.9`）：
   - 前往 NVIDIA CUDA apt repo 安裝 `cuda-keyring`，接著安裝：
     ```bash
     sudo apt-get update
     sudo apt-get install -y cuda-libraries-12-6 cuda-nvrtc-12-6 libcudnn9-cuda-12
     sudo ldconfig
     ```
   - 驗證 `ldconfig -p | grep -E 'libcudart\.so\.12|libcudnn\.so\.9'` 有輸出即可。
   - **懶人替代方案**：直接用本目錄的 [Dockerfile](Dockerfile)（基於 `nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04`，已內建 CUDA 12 + cuDNN 9 + FFmpeg），免手動裝 cuDNN！

---

## 2. 一鍵下載依賴、編譯與打包

在 LXC 內安裝基本工具後執行一鍵腳本：

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake curl unzip tar ffmpeg git

git clone https://github.com/virgil724/obs-face-deface.git
cd obs-face-deface
./relay/deploy/setup-linux-lxc.sh
```

`setup-linux-lxc.sh` 會自動完成：
1. 檢查 `nvidia-smi`、CUDA 12/cuDNN 9 函式庫與 `ffmpeg`/`ffprobe`/`cmake`/`g++`。
2. 下載並 **SHA-256 驗證** 官方 ONNX Runtime `1.21.1` Linux x64 GPU（解壓至 `external/onnxruntime-linux-gpu/`）。
3. 下載並 **SHA-256 驗證** InsightFace v0.7 `scrfd_2.5g.onnx` 與 `scrfd_10g.onnx`，以及選用式 PaddleOCR PP-OCRv4 DBNet 文字偵測模型 `ch_PP-OCRv4_det_infer.onnx`（解壓／下載至 `data/models/`）。
4. 以 `Release` 模式編譯 `deface-relay` 並執行 `ctest` 單元測試。
5. 將執行檔、所有 `libonnxruntime*.so*`、模型與授權檔集中打包至 `build-relay/dist/`。

安裝至 `/opt/deface-relay`：

```bash
sudo mkdir -p /opt/deface-relay
sudo cp -a build-relay/dist/. /opt/deface-relay/
```

### （可選）Docker 部署方式
若不想在 LXC 直接管理 CUDA/cuDNN 套件，可用容器建置（宿主機需安裝 NVIDIA Container Toolkit）：

```bash
docker build -f relay/deploy/Dockerfile -t deface-relay:0.6.0 .
docker run --rm --gpus all --network host deface-relay:0.6.0 \
  --input rtsp://127.0.0.1:8554/irl-raw \
  --output rtsp://127.0.0.1:8554/irl-clean \
  --model /app/models/scrfd_10g.onnx \
  --ort-lib /app/lib/libonnxruntime.so \
  --detect-res 1280 --delay-ms 150 --coast-ms 1500 --coast-damping 0.25 \
  --gpu --hwaccel cuda --encoder h264_nvenc --bitrate 6000k \
  --http-bind 0.0.0.0 --http-port 8090 --http-token "$(openssl rand -hex 24)"
```

---

## 3. MediaMTX `runOnReady` 與 OBS 來源設定

### 3.1 設定 MediaMTX
1. 複製範例設定檔並換掉隨機 Token：
   ```bash
   cp relay/deploy/mediamtx.yml.example /etc/mediamtx/mediamtx.yml
   openssl rand -hex 24   # 將輸出貼入 mediamtx.yml 的 REPLACE_WITH_LONG_RANDOM_TOKEN
   ```
2. 啟動 MediaMTX：
   ```bash
   mediamtx /etc/mediamtx/mediamtx.yml
   ```
   手機開始推流到 `/irl-raw` 時，MediaMTX 會自動透過 `runOnReady` 啟動 `deface-relay` 並回推乾淨畫面到 `/irl-clean`；串流中斷則自動關閉以節省 GPU 資源，異常退出由 `runOnReadyRestart: yes` 自動拉起。
   - 若你需要 24/7 常駐轉發（例如固定監視器 RTSP 來源），可改用 [deface-relay.service](deface-relay.service) 交由 `systemd` 管理。

### 3.2 手機推流（Moblin / IRL Pro）
- **SRT（推薦，抗行動網路抖動）**：
  ```text
  srt://<LXC-IP或域名>:8890?streamid=publish:irl-raw&pkt_size=1316
  ```
- **RTMP（備用）**：
  ```text
  rtmp://<LXC-IP或域名>:1935/irl-raw
  ```

### 3.3 家中電腦 OBS 來源設定
1. 在 OBS 新增「**媒體來源（Media Source）**」。
2. **取消勾選**「本地檔案（Local File）」。
3. 「輸入（Input）」填入乾淨路徑（**切勿填 `/irl-raw`**）：
   ```text
   srt://<LXC-IP>:8890?streamid=read:irl-clean
   ```
4. 勾選「無活動時重新啟動播放」，緩衝設為 `0~2 MB`（追求低延遲可設極小緩衝）。

---

## 4. Tailscale 手機遠端控制（Panic 全黑 / 參數微調）

1. 在 Proxmox LXC 與手機上都登入同一個 Tailscale 帳號，取得 LXC 的 Tailscale IP（例如 `100.64.10.20`）。
2. 安全建議：在 `mediamtx.yml` 將 `--http-bind 0.0.0.0` 改為 `--http-bind 100.64.10.20`，並務必設定長隨機 `--http-token`，這樣控制面板**只在 Tailscale 內網可存取**。
3. 在手機瀏覽器開啟並「加入主畫面」：
   ```text
   http://100.64.10.20:8090/?token=<你的TOKEN>
   ```
4. 可即時操作：
   - **緊急全黑（PANIC BLACKOUT）**：一鍵立刻將整張輸出畫面全黑，現場突發狀況零延遲止血。
   - **滑行秒數（`coast_ms` / `coast_damping`）**：路人被柱子遮擋或快速揮手時延長向量滑行（預設 `1500 ms` / 衰減 `0.25`）。
   - **信心值（`confidence`）**：夜景或遠景路人較多時調低至 `0.30`，誤遮看板時調高至 `0.40~0.45`。
   - **選用式文字／招牌／螢幕遮蔽（ONNX DBNet，預設關閉）**：
     啟動 `deface-relay` 時加上 `--text-model /opt/deface-relay/models/ch_PP-OCRv4_det_infer.onnx`（預設仍為關閉、零額外運算負擔）；需要遮蔽車牌、螢幕或招牌文字時，可於手機控制面板勾選「遮蔽偵測文字」，或帶 `--blur-text` 啟動並透過 `--text-threshold`、`--text-mask-padding`、`--text-stride` 或 HTTP API 即時微調：
     ```bash
     # 即時開啟文字遮蔽並調整門檻／擴張邊距／推論間隔
     curl -X POST -H "Authorization: Bearer <TOKEN>" \
       -H "Content-Type: application/json" \
       -d '{"blur_text":true,"text_threshold":0.30,"text_mask_padding":0.25,"text_stride":2}' \
       http://100.64.10.20:8090/api/config
     ```
   - **API 快捷整合（iOS 捷徑 / Android HTTP Shortcuts）**：
     ```bash
     # 立即開啟緊急全黑
     curl -X POST -H "Authorization: Bearer <TOKEN>" \
       -H "Content-Type: application/json" \
       -d '{"enabled":true}' \
       http://100.64.10.20:8090/api/panic

     # 查詢即時狀態（確認 "provider" 為 CUDA）
     curl -H "Authorization: Bearer <TOKEN>" http://100.64.10.20:8090/api/status
     ```

---

## 5. RTX 2070 預期負載與 NVDEC / NVENC 參數建議

NVIDIA **RTX 2070（Turing 架構，8 GB VRAM，獨立 NVDEC + 第 6 代 NVENC）** 的 AI 推論與影片編解碼走不同硬體引擎，互不搶資源：

| 串流規格 | 模型 & 解析度 | 預期 SCRFD CUDA 耗時 | RTX 2070 GPU 負載 | 建議 `--delay-ms` | 建議位元率 |
| --- | --- | --- | --- | --- | --- |
| **1080p 30 fps**（戶外主力推薦） | `scrfd_10g.onnx` @ `1280` | ~5–8 ms / 幀 | CUDA ~25–35%，NVENC ~15% | `150` ms | `6000k` |
| **1080p 60 fps**（高流暢度） | `scrfd_10g.onnx` @ `1280` | ~5–8 ms / 幀 | CUDA ~45–60%，NVENC ~30% | `150` ms | `8000k` |
| **1080p 60 fps**（極低負載／多路） | `scrfd_10g.onnx` @ `960` 或 `scrfd_2.5g.onnx` @ `1280` | ~2.5–4.5 ms / 幀 | CUDA ~15–25%，NVENC ~30% | `120` ms | `8000k` |

### 參數調校重點
- **解碼與編碼**：保持 `--hwaccel cuda --encoder h264_nvenc`；`deface-relay` 會自動套用 Turing NVENC 低延遲參數（`-preset p4 -tune ull -zerolatency 1`），若網路上行受限想省頻寬可改 `--encoder hevc_nvenc`。
- **影音同步（A/V Sync）**：`--delay-ms 150` 會同步延遲音訊軌（bit-exact `-c:a copy` 無損透傳）；若在 OBS 聽到嘴型仍有 ±20–40 ms 微差，直接調整 `--audio-offset-ms`（正值延後音訊、負值提前音訊）。
- **防漏遮組合**：戶外人潮建議固定 `--detect-res 1280 --confidence 0.35 --delay-ms 150 --hold-ms 250 --coast-ms 1500 --coast-damping 0.25`；若現場甩鏡極劇烈，可額外加上 `--motion-tripwire` 啟用甩鏡瞬黑保護。

### 常見排錯
- **`/api/status` 顯示 `CPU` 而非 `CUDA`**：檢查 `LD_LIBRARY_PATH` 是否含 `/opt/deface-relay/lib` 與 `/usr/local/cuda/lib64`，並用 `ldd /opt/deface-relay/lib/libonnxruntime_providers_cuda.so | grep "not found"` 確認 `libcudnn.so.9` 與 CUDA 12 函式庫皆可解析。
- **`h264_nvenc` 啟動失敗**：檢查 `ffmpeg -encoders | grep nvenc`，以及 LXC 是否已安裝與宿主機同版本的 NVIDIA 使用者空間驅動（`libnvidia-encode.so.1`）；若使用 Docker，確認已帶 `--gpus all`（本專案 Dockerfile 已預設 `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`）。
