# P2 MediaPipe Multi-Task Privacy Engine — Integration Contract (v0.4.0)

This document defines the standalone P2 MediaPipe Tasks wrappers added to `face-core` and how `v04-integrator` wires them into `src/face-deface-filter.cpp`, `src/face-detector.*`, and `scripts/setup-deps.ps1`.

---

## 1. Deliverables & File Inventory

| File | Purpose |
|---|---|
| `src/mediapipe-tasks-capi.h` | Exact Win64 ABI declarations for `MpImageSegmenter*`, `MpHandLandmarker*`, `MpPoseLandmarker*`, `MpImageProcessingOptions`, and `MpImage*` pixel accessors. Verified byte-for-byte against `mediapipe-1.2.0-py3-none-win_amd64.whl` ctypes definitions and enforced via compile-time `static_assert(sizeof/offsetof)`. |
| `src/privacy-segmenter.hpp/.cpp` | OBS-free `PrivacySegmenter` supporting `SegmentationMode::SelfieMulticlass` (`hair`/`face-skin`/`body-skin`/`clothes`/`others`) and `SegmentationMode::SelfieLandscape` (person silhouette). Outputs tightly packed `uint8_t` alpha masks (`0..255`). |
| `src/hand-pose-guard.hpp/.cpp` | OBS-free `HandKeepMaskDetector` (21-landmark hand tracking + dilated palm/finger keep-mask rasterizer + static workspace ROI), `PoseHeadFallback` (conditional head+neck fallback from pose landmarks `0..12`), and `rotate_rgba_180()` / `map_box_from_rotated_180()` overhead intrusion helpers. |
| `scripts/setup-p2-models.ps1` | Standalone SHA-256-verified downloader for all 4 official Google MediaPipe P2 models (ready to merge into `scripts/setup-deps.ps1`). |
| `tests/tasks_smoke.cpp` | Unit tests for pure-CPU geometry/rasterizer/rotation helpers + live end-to-end smoke test & latency benchmark against real `external/mediapipe/libmediapipe.dll` and all 4 models. |

---

## 2. Pinned Models & `setup-deps.ps1` Merge

All 4 models are pinned to immutable `/1/` Google Cloud Storage URLs in `scripts/setup-p2-models.ps1`:

| File (`data/models/`) | Size | SHA-256 |
|---|---|---|
| `selfie_multiclass_256x256.tflite` | 16,371,837 B | `C6748B1253A99067EF71F7E26CA71096CD449BAEFA8F101900EA23016507E0E0` |
| `selfie_segmenter_landscape.tflite` | 250,177 B | `490E9EA734313E0DE10FA0CD9E3C6133E36EA4DB2B7A49BDE9EF019F72796B8E` |
| `hand_landmarker.task` | 7,819,105 B | `FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1` |
| `pose_landmarker_lite.task` | 5,777,746 B | `59929E1D1EE95287735DDD833B19CF4AC46D29BC7AFDDBBF6753C459690D574A` |

**Merge into `scripts/setup-deps.ps1`:** append the 4 entries from `$P2Models` in `scripts/setup-p2-models.ps1` into `$Models` (with full URLs) and remove the temporary `scripts/setup-p2-models.ps1` once merged, or keep calling it from `setup-deps.ps1`.

---

## 3. Measured CPU Latency (`tasks_smoke.exe`)

Measured against bundled `external/mediapipe/libmediapipe.dll` v1.2.0 (XNNPACK CPU delegate, 3 warm-up + 20 timed runs on 640×360 SRGBA synthetic frames):

| Task / Helper | Model / Input | Create (ms) | Avg (ms) | Best (ms) | Max (ms) | Notes |
|---|---|---:|---:|---:|---:|---|
| `rotate_rgba_180()` | 640×360 SRGBA | — | **0.048** | 0.048 | 0.055 | Negligible CPU cost |
| `PrivacySegmenter` (`SelfieLandscape`) | `selfie_segmenter_landscape.tflite` (640×360 → 640×360, 1 ch `selfie`) | 3.4 | **2.30** | 2.23 | 2.60 | Easily sustains 60 FPS on CPU |
| `HandKeepMaskDetector` | `hand_landmarker.task` (640×360 → 160×90 keep-mask) | 41.2 | **4.27** | 4.18 | 4.35 | Palm detector only on 0 hands; ~7–10 ms when 1–2 hands are present |
| `PoseHeadFallback` | `pose_landmarker_lite.task` (640×360) | 76.5 | **4.64** | 4.51 | 4.90 | Pose detector only on 0 poses; ~9–12 ms when pose landmarks run |
| `PrivacySegmenter` (`SelfieMulticlass`) | `selfie_multiclass_256x256.tflite` (640×360 → 640×360, 6 ch) | 86.2 | **39.37** | 37.19 | 43.13 | 6 labels: `background`, `hair`, `body-skin`, `face-skin`, `clothes`, `others` |
| `PrivacySegmenter` (`SelfieMulticlass`) | `selfie_multiclass_256x256.tflite` (256×144 → 256×144, 6 ch) | 86.2 | **35.78** | 35.34 | 36.82 | Smaller staging saves ~3.5 ms + 6× less GPU upload bandwidth |

---

## 4. Single-Primary-Model + Conditional-Fallback CPU Budgeting Rules

To protect OBS encoding and game/desktop CPU headroom, **never run multiple heavy MediaPipe tasks unconditionally on every frame**. Enforce this strict budgeting policy in the worker thread:

1. **Single Primary Model per Active Privacy Mode**
   Select exactly **one** primary model based on the user's chosen protection mode:
   - **Standard Face Mode** (default): Primary = `MediaPipeFaceDetector` (`blaze_face_short_range` / `blaze_face_full_range`, ~2–4 ms).
   - **Person Silhouette Mode** (60 FPS full-body hide): Primary = `PrivacySegmenter(SelfieLandscape)` (**~2.3 ms**).
   - **Head + Hair + Neck Segmentation Mode**: Primary = `PrivacySegmenter(SelfieMulticlass)` (**~36–39 ms**).
     - Run asynchronously on the worker thread at its natural cadence (~20–25 Hz) while OBS renders at 60 FPS using the latest `GS_R8` mask texture (or paired with P1 `LookaheadRing` delay ≥ 50 ms so the mask aligns temporally without lag!).
     - Downscale the staged CPU copy to **256×144** (16:9) before submitting to `SelfieMulticlass` to avoid unnecessary 640×360 upsampling inside MediaPipe and reduce `gs_texture_set_image` upload cost by ~6×.
     - For low-end CPUs or 60 FPS zero-lag needs, automatically recommend or offer `SelfieLandscape` (~2.3 ms) instead.
   - **Whitelist Keep-Hands-Only Mode** (handcam / cooking / art / piano / unboxing): Primary = `HandKeepMaskDetector` (~4.3–10 ms), outputting a `160×90` `GS_R8` keep-mask (`255` = visible hands + optional static workspace ROI, `0` = obscure everything else).

2. **Conditional Fallback Only (`PoseHeadFallback`)**
   - Keep `PoseHeadFallback` **idle (0.0 ms CPU)** whenever `MediaPipeFaceDetector` detects a confident face (`score >= fallback_threshold`, e.g., `0.45`).
   - Invoke `PoseHeadFallback::detect_heads()` **only when**:
     - Primary BlazeFace returns 0 faces while a track was recently active (e.g., sudden side-profile turn, looking down, hand/mic occluding face, back of head), **OR**
     - Primary BlazeFace confidence falls below `fallback_threshold` / `profile_risk` is high.
   - Convert returned `PoseHeadRegion` items (`cx, cy, width, height, radius, confidence`) directly into synthetic `FaceDetection` entries (or union circles into the mask pass) so the tracker holds coverage across extreme head turns until BlazeFace re-locks.
   - Lazy-create `PoseHeadFallback` only when the user enables "Pose Head/Neck Fallback" (saves ~76 ms startup & model RAM when disabled).

3. **Overhead 180° Face Intrusion Guard (Handcam)**
   - In Whitelist Keep-Hands-Only or Handcam Guard mode, run `rotate_rgba_180()` (**0.05 ms**) on the staged 640×360 frame and pass the rotated buffer to `MediaPipeFaceDetector::detect()`.
   - To keep CPU cost minimal, either:
     - Run inverted BlazeFace every 2nd worker tick (15–30 Hz), **or**
     - Trigger immediately whenever `SelfieLandscape` / top-edge motion indicates a head entering the top third of the frame.
   - On **any** face detection in the 180° rotated frame:
     - **Strict Handcam Guard**: immediately trip full-frame privacy curtain / panic latch (recommended for overhead cooking/craft/piano streams where a face should never appear).
     - **Box Masking Mode**: call `map_box_from_rotated_180(face.cx, face.cy, face.angle)` to map the detection back into original frame coordinates and feed it to `FaceTracker`.

---

## 5. Exact C++ Integration Contract

### 5.1 Shared `libmediapipe.dll` Resolution
Both `PrivacySegmenter` and `HandKeepMaskDetector` / `PoseHeadFallback` check `GetModuleHandleW(L"libmediapipe.dll")` first and only call `LoadLibraryExW(dll_path, ...)` if the DLL is not yet loaded.
- You may pass the same `dll_path` as `MediaPipeFaceDetector::create(...)` OR pass `""` once `MediaPipeFaceDetector` has loaded the DLL.
- `libmediapipe.dll` is intentionally never unloaded (`FreeLibrary` is never called) because MediaPipe holds process-wide static state.
- All task instances cleanly call `Mp*CloseResult` per frame and `Mp*Close` in their destructors.

### 5.2 `PrivacySegmenter` Usage
```cpp
PrivacySegmenterOptions opts{};
opts.mode = SegmentationMode::SelfieMulticlass; // or SegmentationMode::SelfieLandscape
opts.multiclass_flags = MulticlassMaskFlags::kHeadHairFace; // or kHeadAndSkin / kFullPerson
opts.use_video_mode = false; // default IMAGE mode (stateless across scene/resolution resets)
opts.binary_threshold = 0.0f; // 0.0 = smooth [0..255] soft alpha; >0 = hard binary cutoff

std::string error;
auto seg = PrivacySegmenter::create(dll_path, model_path, opts, error);

// Runtime class toggling without model reload:
seg->set_multiclass_flags(include_body ? MulticlassMaskFlags::kFullPerson
                                       : MulticlassMaskFlags::kHeadHairFace);

SegmentationMask mask{};
if (seg->segment(rgba, width, height, mask, error)) {
    // Upload mask.data (mask.width x mask.height, single-channel uint8) to a
    // GS_R8 dynamic texture on the OBS graphics thread:
    //   gs_texture_set_image(mask_tex, mask.data.data(), mask.width, false);
}
```
- `SegmentationMask::data` semantics: `0` = background (keep visible), `255` = segmented foreground (obscure).
- In `face-mask.effect`, sample the `GS_R8` texture with linear filtering and take `max(box_mask, seg_mask)` (or use `seg_mask` directly).

### 5.3 `HandKeepMaskDetector` Usage (Whitelist Keep-Hands-Only)
```cpp
HandKeepMaskOptions opts{};
opts.max_hands = 2;
opts.mask_width = 160;
opts.mask_height = 90;
opts.dilation_ratio = 0.22f;
opts.min_dilation_px = 3.0f;
opts.roi_mode = WorkspaceRoiMode::Union; // None, Union (hands OR desk ROI), or Intersect (hands inside ROI)
opts.workspace_roi = {0.20f, 0.45f, 0.60f, 0.50f};

auto hand = HandKeepMaskDetector::create(dll_path, model_path, opts, error);
HandKeepMaskResult res{};
if (hand->detect(rgba, width, height, res, error)) {
    // Upload res.keep_mask (res.mask_width x res.mask_height, uint8) to a GS_R8 texture.
    // Keep-mask semantics: 255 = KEEP SHARP/VISIBLE, 0 = OBSCURE.
    // Shader computes: float obscure_alpha = 1.0 - keep_mask_tex.Sample(linear_clamp, uv).r;
}
```
- **Fail-closed synergy**: When `res.hands.empty()` and `roi_mode == WorkspaceRoiMode::None`, `res.keep_mask` is all `0`s → shader obscures 100% of the frame automatically!
- For temporal smoothing across fast hand motion, callers can also hold the previous frame's `std::vector<HandDetection>` and pass the union of current + previous hands to `rasterize_hand_keep_mask(...)`.

### 5.4 `PoseHeadFallback` Usage
```cpp
PoseHeadFallbackOptions opts{};
opts.max_poses = 2;
opts.head_padding = 1.45f; // generous forehead/hair + chin/neck expansion

auto pose = PoseHeadFallback::create(dll_path, model_path, opts, error);
std::vector<PoseHeadRegion> regions;
if (pose->detect_heads(rgba, width, height, regions, error)) {
    for (const PoseHeadRegion &r : regions) {
        FaceDetection synthetic{};
        synthetic.cx = r.cx;
        synthetic.cy = r.cy;
        synthetic.width = r.width;
        synthetic.height = r.height;
        synthetic.score = r.confidence;
        synthetic.angle = 0.0f;
        // Feed into FaceTracker or direct mask draw list
    }
}
```
- Handles **back-turned / occluded heads**: even if landmarks `0..10` (nose/eyes/ears/mouth) all drop below `min_landmark_visibility`, `compute_head_region_from_pose_landmarks` still infers a generous head+neck protection zone above the shoulder midpoint (`11`, `12`).

### 5.5 Threading & Lifecycle Rules
- All `PrivacySegmenter`, `HandKeepMaskDetector`, and `PoseHeadFallback` instances are **not thread-safe for concurrent inference calls** on the same instance; own and invoke them exclusively on the background `DetectionWorker` thread (just like `MediaPipeFaceDetector`).
- Snapshot UI settings (`multiclass_flags`, `workspace_roi`, `dilation_ratio`, active mode) under the worker mutex before calling `set_*()` and inference on the worker thread.
- Destroy/recreate task instances only on the worker thread when switching modes or shutting down.
