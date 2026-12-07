# ONNX Runtime DirectML (GPU) + SCRFD Outdoor IRL Face Detection Engine — Integration Contract (v0.5.0)

This document defines the standalone ONNX Runtime DirectML + InsightFace SCRFD multi-face detection engine added to `face-core` on branch `feat/ort-scrfd`, along with live GPU benchmarks and real London street crowd recall measurements.

---

## 1. Deliverables & File Inventory

| File | Purpose |
|---|---|
| `scripts/setup-ort-directml.ps1` | Pure-PowerShell, SHA-256-verified downloader for `Microsoft.ML.OnnxRuntime.DirectML` `1.21.1` (Win-x64 `onnxruntime.dll`, C headers, licenses), `Microsoft.AI.DirectML` `1.15.4` (`DirectML.dll`, `DirectML.h`, licenses), and official InsightFace v0.7 SCRFD models (`scrfd_2.5g.onnx`, `scrfd_10g.onnx`). |
| `src/onnx-scrfd-detector.hpp/.cpp` | OBS-free, zero-`.lib` dynamic ONNX Runtime DirectML + SCRFD detector added to `face-core`. Dynamically loads `onnxruntime.dll` via `LoadLibraryExW` + `OrtGetApiBase`, appends DirectML EP with graceful CPU fallback, performs aspect-ratio-preserving letterboxing, and decodes 9-output (or 6-output) SCRFD-BNKPS tensors into `FaceDetection`. |
| `tests/scrfd_smoke.cpp` | Unit tests (`scrfd_unit`) for letterbox geometry, RGBA→NCHW preprocessing, order-independent 9-output SCRFD decode + NMS, and missing-DLL error handling; plus live GPU/CPU benchmark (`scrfd_live_smoke`) and optional real PNG accuracy comparator using Windows WIC. |
| `CMakeLists.txt` | Adds `src/onnx-scrfd-detector.cpp` to `face-core` (headers only via `SYSTEM PRIVATE`, zero `.lib` link dependency) and registers `scrfd_unit` + `scrfd_live_smoke` in CTest. |
| `.gitignore` | Ignores fetched `external/onnxruntime-dml/` binaries and headers (`data/models/` was already ignored). |

---

## 2. Pinned Dependencies & SHA-256 Manifest (`scripts/setup-ort-directml.ps1`)

Every archive **and** extracted binary is SHA-256 verified (re-runs skip re-downloading when hashes match):

| Artifact | Source / Version | Size | SHA-256 |
|---|---|---:|---|
| `external/onnxruntime-dml/onnxruntime.dll` | `Microsoft.ML.OnnxRuntime.DirectML` `1.21.1` (NuGet) | 16,031,792 B | `7AC9EAE3C94DB86E6B1EEC2576C47B0480EC07A75ED1BA5E8A27BF2C9DFF52A7` |
| `external/onnxruntime-dml/DirectML.dll` | `Microsoft.AI.DirectML` `1.15.4` (NuGet) | 18,527,776 B | `9C9E6D822561C6C41B90E6994B3E8857CF1D66DBFB1E0C4C799C7C89B4E92DA1` |
| `data/models/scrfd_2.5g.onnx` | InsightFace v0.7 `buffalo_m.zip` (`buffalo_m/det_2.5g.onnx`) | 3,292,009 B | `041F73F47371333D1D17A6FEE6C8AB4E6AECABEFE398FF32CCA4E2D5EAEE0AF9` |
| `data/models/scrfd_10g.onnx` | InsightFace v0.7 `buffalo_l.zip` (`det_10g.onnx`) | 16,923,827 B | `5838F7FE053675B1C7A08B633DF49E7AF5495CEE0493C7DCF6697200B85B5B91` |

### Why `DirectML.dll` Is Bundled Next to `onnxruntime.dll`
`Microsoft.ML.OnnxRuntime.DirectML` `1.21.1` declares a native dependency on `Microsoft.AI.DirectML` `1.15.4`. While Windows 11 24H2+ ships a recent `System32\DirectML.dll`, Windows 10 installations frequently carry older inbox versions that lack newer DML operators. Placing `DirectML.dll` alongside `onnxruntime.dll` and loading `onnxruntime.dll` via `LoadLibraryExW(..., LOAD_WITH_ALTERED_SEARCH_PATH)` (with an absolute normalized path) ensures Windows resolves the bundled `DirectML.dll` first across all supported Windows 10/11 machines.

---

## 3. Live GPU Benchmark & Real London Street Crowd Accuracy

Measured live on **AMD Radeon RX 9070 XT** (Windows 11 x64, Release build, 3 warm-up + 20 timed runs on 1920×1080 RGBA frames; timings are end-to-end including bilinear RGBA→NCHW preprocessing, GPU/CPU inference, 9-output decode, and IoU NMS):

### 3.1 Per-Frame Latency (1920×1080 RGBA → Aspect-Preserving Letterbox)

| Model | Provider | `input_long_side` | Network Tensor | Avg (ms) | Best (ms) | Max (ms) | Effective Rate |
|---|---|---:|---|---:|---:|---:|---:|
| `scrfd_2.5g.onnx` | **DirectML (GPU)** | 640 | `640×384` | **2.46** | **2.36** | 2.71 | ~406 FPS |
| `scrfd_2.5g.onnx` | **DirectML (GPU)** | 960 | `960×544` | **4.33** | **4.03** | 5.06 | ~231 FPS |
| `scrfd_2.5g.onnx` | **DirectML (GPU)** | 1280 | `1280×736` | **6.90** | **6.68** | 7.36 | ~145 FPS |
| `scrfd_2.5g.onnx` | CPU (4 threads) | 640 | `640×384` | 9.26 | 7.40 | 13.14 | ~108 FPS |
| `scrfd_10g.onnx` | **DirectML (GPU)** | 640 | `640×384` | **3.15** | **2.97** | 3.77 | ~317 FPS |
| `scrfd_10g.onnx` | **DirectML (GPU)** | 960 | `960×544` | **5.27** | **5.10** | 5.66 | ~190 FPS |
| `scrfd_10g.onnx` | **DirectML (GPU)** | 1280 | `1280×736` | **8.71** | **8.31** | 9.32 | ~115 FPS |
| `scrfd_10g.onnx` | CPU (4 threads) | 640 | `640×384` | 24.82 | 21.68 | 28.99 | ~40 FPS |

DirectML delivers a **3.8× speedup** on `scrfd_2.5g` and a **7.9× speedup** on `scrfd_10g` over 4-thread CPU at `640×384`, while comfortably sustaining 115–230+ FPS even at `960×544` and `1280×736`.

### 3.2 Real London Street Crowd Recall (5 Frames, 1280×720)

Detected face counts reported as **`conf >= 0.40 / conf >= 0.50`** (`iou_thresh = 0.40` for SCRFD; default suppression for BlazeFace Full Range):

| Frame | BlazeFace Full Range | SCRFD-2.5G @ 640 | SCRFD-2.5G @ 960 | SCRFD-2.5G @ 1280 | SCRFD-10G @ 640 | SCRFD-10G @ 960 | SCRFD-10G @ 1280 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `yt041_0_raw.png` | 1 / 1 | 4 / 4 | 6 / 6 | 6 / 6 | 7 / 5 | 6 / 6 | 6 / 6 |
| `yt041_1_raw.png` | 3 / 1 | 4 / 3 | 4 / 4 | 6 / 4 | 4 / 4 | 7 / 5 | 7 / 5 |
| `yt041_2_raw.png` | 0 / 0 | 6 / 5 | 8 / 8 | 9 / 8 | 6 / 6 | 9 / 7 | 8 / 8 |
| `yt041_3_raw.png` | 0 / 0 | 2 / 1 | 5 / 3 | 7 / 5 | 2 / 0 | 4 / 2 | 10 / 7 |
| `conf50_60s.png` | 1 / 1 | 7 / 5 | 8 / 8 | 8 / 8 | 7 / 6 | 8 / 8 | 8 / 8 |
| **TOTAL (5 frames)** | **5 / 3** | **23 / 18** | **31 / 29** | **36 / 31** | **26 / 21** | **34 / 28** | **39 / 34** |

- Compared to BlazeFace Full Range (**5 faces @ 0.40 / 3 faces @ 0.50**, missing **100%** of faces in `yt041_2_raw.png` and `yt041_3_raw.png`), **SCRFD-2.5G @ 960** detects **6.2×–9.7× more faces** at **4.33 ms**, and **SCRFD-10G @ 1280** detects **7.8×–11.3× more faces** (including ~14×18 px distant pedestrians at `0.758` confidence) at **8.71 ms**.

---

## 4. Technical Notes & Edge Cases Handled

1. **Zero `.lib` Link Dependency & Safe Optional Presence**
   - `obs-face-deface.dll` never links against `onnxruntime.lib`. If `onnxruntime.dll` is absent from the plugin folder, `OnnxScrfdDetector::create()` returns `nullptr` with a clean error string without preventing OBS from loading `obs-face-deface.dll`.
   - `OrtGetApiBase()->GetApi(...)` negotiates down from compiled `ORT_API_VERSION` (`21`) to `17` so newer/older compatible DLLs work cleanly.
   - DirectML sessions explicitly configure `SetSessionExecutionMode(ORT_SEQUENTIAL)` and `DisableMemPattern()` as required by ORT-DML. If DirectML initialization fails (headless host, unsupported GPU, missing DX12), `create()` falls back cleanly to CPU EP and reports `active_provider() == "CPU"` plus `fallback_reason()`.

2. **In-Memory `det_10g.onnx` Output Shape Sanitizer**
   - Official InsightFace `buffalo_l/det_10g.onnx` declares dynamic input `[1, 3, '?', '?']` and uses dynamic `[-1, C]` `Reshape` ops internally, but leaves stale static `640×640` row counts (`[12800, C]`, `[3200, C]`, `[800, C]`) in `graph.output`.
   - DirectML rejects non-`640×640` inputs with `E_INVALIDARG` on `Reshape_223` when those static output annotations are present.
   - `OnnxScrfdDetector::create()` detects dynamic spatial input + static SCRFD output row annotations and clears `dim[0]` in-memory (matching `det_2.5g.onnx`'s `[?, C]` schema) before `CreateSessionFromArray` — never modifying the SHA-256-verified `.onnx` file on disk.

3. **Automatic DirectML Shape-Specialized Session Rebuild**
   - DirectML caches compiled GPU metacommands for the first `(net_width, net_height)` a session executes; feeding a different shape to an existing DML session causes ~2–3× per-frame recompilation overhead (`~13.6 ms` vs `4.3–5.3 ms` at `960×544`).
   - `OnnxScrfdDetector::detect_strided()` tracks `(compiled_net_w, compiled_net_h)` and transparently rebuilds the DML session once whenever the effective network shape changes (e.g., when calling `set_input_long_side()` or switching from 16:9 to 9:16).

4. **BlazeFace-Compatible `FaceDetection` Output Contract**
   - Bounding boxes `(cx, cy, width, height)` are un-letterboxed back into normalized `[0, 1]` source image coordinates.
   - InsightFace 5-point landmarks map to `FaceDetection::keypoints`:
     - `[0]` = subject right eye (viewer's left), `[1]` = subject left eye (viewer's right), `[2]` = nose tip, `[3]` = mouth center `(mouth_right + mouth_left) / 2`, `[4]` = right mouth corner, `[5]` = left mouth corner (`has_keypoints = true`).
   - `angle` is computed in pixel space from eyes (`atan2((l_eye.y - r_eye.y) * H, (l_eye.x - r_eye.x) * W)`), identical to `MediaPipeFaceDetector`.
   - `profile_risk` calls `compute_profile_risk(face.keypoints, 4, frame_w, frame_h)` (passing `keypoint_count = 4` so slots `[4..5]` mouth corners are not treated as BlazeFace ears).

---

## 5. Exact C++ Integration Contract for `v05-integrator`

### 5.1 Usage in `DetectionWorker`
```cpp
#include "onnx-scrfd-detector.hpp"

ScrfdDetectorOptions opts{};
opts.use_gpu = true;           // DirectML GPU with automatic CPU EP fallback
opts.device_id = 0;            // Default DXGI adapter (or user-selected GPU index)
opts.input_long_side = 960;    // 640 (Fast), 960 (Balanced IRL, recommended), 1280 (Max Crowd Recall)
opts.score_threshold = 0.20f;  // Permissive floor; apply user confidence slider post-detect
opts.iou_threshold = 0.40f;

std::string error;
// Pass "<plugin_dir>/onnxruntime.dll" (or "" to auto-locate beside obs-face-deface.dll).
auto detector = OnnxScrfdDetector::create(ort_dll_path, scrfd_model_path, opts, error);
if (!detector) {
    // Log `error` and either fail-closed or fall back to MediaPipeFaceDetector.
}

// Log active execution provider for UI / OBS log diagnostics:
//   detector->active_provider()  -> "DirectML" or "CPU"
//   detector->fallback_reason()  -> empty unless DML fell back to CPU

std::vector<FaceDetection> faces;
if (detector->detect(rgba, width, height, faces, error)) {
    // Filter by user `min_confidence` (e.g. 0.40-0.50) and feed directly into FaceTracker.
}
```

### 5.2 Recommended v0.5.0 Presets & Threading Rules
- **Recommended Outdoor IRL Default**: `scrfd_2.5g.onnx` @ `960` (`4.33 ms`, 31 faces) or `scrfd_10g.onnx` @ `960` (`5.27 ms`, 34 faces), paired with `FaceTracker::set_crowd_mode(true)` from `feat/irl-tracker`.
- **High-Recall Distant Crowd Preset**: `scrfd_10g.onnx` @ `1280` (`8.71 ms`, 39 faces — still >110 FPS on DirectML GPU).
- **Low-GPU / CPU-Only Fallback Preset**: `scrfd_2.5g.onnx` @ `640` (`2.46 ms` GPU / `9.26 ms` CPU) or MediaPipe BlazeFace.
- **Threading**: Own and call `OnnxScrfdDetector` exclusively on the `DetectionWorker` thread (instances are not thread-safe for concurrent `detect()` calls). Runtime tuning via `set_input_long_side()`, `set_score_threshold()`, and `set_iou_threshold()` should be applied on the worker thread before `detect()`.

### 5.3 Packaging & Staging Checklist for v0.5.0 Release
When wiring SCRFD into `obs-face-deface.dll`, update `CMakeLists.txt`'s `POST_BUILD` staging step and `scripts/install-plugin.ps1`:
1. Copy `external/onnxruntime-dml/onnxruntime.dll` and `external/onnxruntime-dml/DirectML.dll` into `stage/obs-plugins/64bit/` alongside `obs-face-deface.dll` and `libmediapipe.dll`.
2. Copy `external/onnxruntime-dml/LICENSE`, `ThirdPartyNotices.txt`, `DirectML-LICENSE.txt`, and `DirectML-ThirdPartyNotices.txt` into `stage/data/obs-plugins/obs-face-deface/licenses/` and add ONNX Runtime + DirectML + InsightFace SCRFD notices to `THIRD_PARTY_NOTICES.md`.
3. Note InsightFace's non-commercial license terms on `buffalo_m`/`buffalo_l` model weights if distributing pre-bundled weights, or fetch them on demand via `scripts/setup-ort-directml.ps1`.
