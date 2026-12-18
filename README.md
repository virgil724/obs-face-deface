# OBS 人臉遮罩濾鏡（MediaPipe）

即時遮蔽畫面中人臉的 OBS 效果濾鏡。偵測使用 MediaPipe BlazeFace，遮罩的幾何、羽化與強度公式移植自 [Moblin](https://github.com/eerimoq/moblin) 的 `FaceEffect`。

僅支援 Windows x64，已在 OBS 31.1 上測試。

## 功能

| 遮罩類型 | 說明 |
| --- | --- |
| 模糊 | 高斯模糊，邊緣羽化 |
| 馬賽克 | 區塊取平均，影片上不易閃爍 |
| 純色 | 自選顏色 |
| 臉上貼圖 | 自選圖片或內建圖示，隨頭部傾斜旋轉 |
| 替換為圖片 | 遮罩範圍顯示另一張圖 |
| 臉上放來源 | 把另一個 OBS 來源（例如 VTube Studio）疊在臉上，跟著位置、大小與頭部傾斜移動 |

其他選項：反轉（只留人臉、遮蔽其他區域）、遮罩大小、遠距／近距模型、最低信心值、偵測間隔、失去人臉後保留遮罩的時間。

**偵測無法使用時遮蔽整個畫面**預設開啟：模型載入失敗，或超過 1 秒沒有新的偵測結果時，整個畫面都會被遮蔽，不會露出人臉。因此來源剛顯示時可能短暫看到全畫面遮罩。

**找不到人臉時遮蔽整個畫面**預設關閉：偵測正常但超過「失去人臉後保留遮罩」的時間仍找不到人臉時（例如側臉、低頭、用手擋住），整個畫面都會被遮蔽。貼圖與來源模式改用模糊。畫面中沒有人時也會一直遮蔽。

### 用 VTube Studio 模型蓋住頭

1. 在 OBS 加入 VTube Studio 的畫面（Spout2 來源，或開啟透明背景後用遊戲擷取）。這個來源不必放在要輸出的場景裡，可以放在另一個場景。
2. 在 VTube Studio 裡關掉模型隨臉部位置移動，讓模型固定在畫面中央；位置與大小由這個濾鏡負責。
3. 在 VTube Studio 來源上加「裁切/填充」濾鏡，只留下模型的頭部附近，讓它對準你的臉。
4. 在攝影機來源加上本濾鏡，遮罩類型選「臉上放來源」，再選擇 VTube Studio 來源。
5. 用「遮罩大小」與「水平／垂直偏移」微調。若 VTube Studio 已經讓模型跟著歪頭，關掉「隨頭部傾斜旋轉」，避免轉兩次。

模型只蓋在偵測到的臉上，沒偵測到臉時不會畫出來。偵測失效時仍會依「偵測無法使用時遮蔽整個畫面」遮蔽整個畫面；若要在側臉、低頭等偵測不到的時候也不露臉，請開啟「找不到人臉時遮蔽整個畫面」。

## 安裝預先建置的版本

### 推薦：Windows 一鍵安裝程式（EXE）

1. 關閉 OBS Studio。
2. 從 [Releases](https://github.com/virgil724/obs-face-deface/releases) 下載 `obs-face-deface-<版本>-windows-x64-installer.exe`。
3. 執行安裝精靈（支援繁體中文與英文介面），預設安裝至 OBS Studio 28+ 外掛目錄 `%ProgramData%\obs-studio\plugins\obs-face-deface`。若 OBS 仍在執行，安裝精靈會提示您先關閉 OBS。
4. 開啟 OBS，在來源上按右鍵 → 濾鏡 → 效果濾鏡 → 新增「人臉遮罩 (MediaPipe)」。

**移除外掛**：關閉 OBS 後，前往 Windows「設定 → 應用程式 → 已安裝的應用程式」，找到 **OBS Face Mask (obs-face-deface)** 並點選解除安裝，即可完整移除外掛 DLL、模型與資料檔案。

### 替代方式：免安裝版（Portable ZIP）

安裝程式只會裝到上述目錄；若使用攜帶版 OBS 或偏好手動部署，可從 [Releases](https://github.com/virgil724/obs-face-deface/releases) 下載 `obs-face-deface-<版本>-windows-x64.zip`，關閉 OBS 後解壓縮至 OBS 目錄（例如 `C:\Program Files\obs-studio` 或攜帶版資料夾），讓 `obs-plugins` 與 `data` 資料夾與原有的合併。

若發行版本未使用數位簽章，Windows SmartScreen 可能會顯示警告，點選「其他資訊 → 仍要執行」即可。

## 建置

需要 CMake 3.21 以上、Visual Studio 2026（C++ 工作負載），以及已建置 libobs 的 OBS 原始碼（預設在 `external/obs-studio`，可用 `OBS_STUDIO_DIR` 指定）或預先建置的 OBS 開發套件（透過 `CMAKE_PREFIX_PATH` 或 `OBS_LIBRARY` / `OBS_INCLUDE_DIR` 指定）。

```powershell
pwsh scripts/setup-deps.ps1
cmake --preset windows-x64
cmake --build --preset windows-x64
```

`setup-deps.ps1` 會下載 `libmediapipe.dll` 與模型並驗證 SHA-256。MediaPipe 沒有獨立發行 Windows C 函式庫，DLL 取自官方 PyPI wheel，不需要 Python 或 Bazel。

## 安裝

先關閉 OBS，再執行以下指令（裝在 Program Files 時會跳出 UAC 視窗要求權限）：

```powershell
pwsh scripts/install-plugin.ps1
```

重新開啟 OBS 後，在來源上按右鍵 → 濾鏡 → 效果濾鏡 → 新增「人臉遮罩 (MediaPipe)」。

移除：`pwsh scripts/uninstall-plugin.ps1`。

## 運作方式

```
輸入 ─┬─ 縮小至 640 px → 非同步回讀 → 工作執行緒上的 MediaPipe → 追蹤器
      ├─ 隱私影像（模糊／馬賽克／純色／替換圖）                     │
      └─ 合成 ←── 徑向遮罩（每張臉一個圓，邊緣羽化）←───────────────┘
```

繪圖執行緒不會等待 CPU 或模型。偵測結果一定比畫面晚幾格，所以追蹤器會預測目前位置，並依移動速度放大遮罩；偵測短暫失敗時也會保留遮罩。

## 與 Moblin 的差異

- 偵測器換成 BlazeFace（Moblin 用 Apple Vision），偵測在非同步執行緒進行。Moblin 的偵測結果對應當前畫面，這裡則靠上述預測補償延遲。
- 沒有移植文字模糊（MediaPipe 沒有對應的偵測器）與嘴巴貼圖。
- 新增純色模式與全畫面遮蔽保護；馬賽克改為區塊取平均。

## 限制

- 這是降低曝光的工具，不保證完全遮蔽。側臉、低頭、遮擋或很小的臉可能偵測不到，直播前請以實際畫面確認。
- 畫面突然切換時（剪接、切鏡頭），新位置的臉在偵測跟上之前會短暫露出。若有疑慮，請在鏡頭切換或錄影輸出前加上延遲，或使用 OBS 的串流延遲。
- 模糊與馬賽克在理論上比純色更容易被還原；身分敏感的內容建議使用純色或替換圖片。
- 目前僅處理 SDR 色彩，HDR 來源會被轉換為 sRGB。
- 偵測在 CPU 上執行。

## 獨立 MediaMTX 隱私中繼站（`deface-relay` — Linux RTX 2070 LXC / Windows）

除了 OBS 外掛之外，v0.6.0 起新增跨平台獨立 CLI 隱私中繼引擎 `deface-relay`，可部署於 Proxmox Linux LXC（NVIDIA RTX 2070 CUDA + NVDEC/NVENC）或 Windows，透過 MediaMTX 接收戶外手機 SRT/RTMP 串流（`/irl-raw`），以 SCRFD + 向量滑行追蹤 + 預覽延遲環即時打碼並維持 bit-exact 音訊同步，再輸出乾淨串流（`/irl-clean`）給家中 OBS 拉取，並提供手機瀏覽器遠端控制與一鍵緊急全黑（Panic Blackout）。

- 完整 Proxmox RTX 2070 LXC / Docker / MediaMTX / Tailscale 部署教學見 [`relay/deploy/README.md`](relay/deploy/README.md)。
- 建置時於 Windows 加上 `-DBUILD_RELAY=ON` 可同時編譯 `obs-face-deface.dll` 與 `deface-relay.exe`；於 Linux 則以 `-DBUILD_PLUGIN=OFF -DBUILD_RELAY=ON` 建置。

## 測試

```powershell
ctest --preset windows-x64
python tests/e2e_obs.py --work <工作目錄> --face <人臉圖片> --face-box <cx,cy,w,h>
```

`e2e_obs.py` 會把已安裝的 OBS 複製到工作目錄，以 portable 模式執行，透過 obs-websocket 建立場景並檢查輸出像素，不會動到既有的 OBS 與設定檔。首次執行可能需要手動關閉 OBS 的自動設定精靈。

## 授權

MIT，見 `LICENSE`。第三方元件見 `THIRD_PARTY_NOTICES.md`。
