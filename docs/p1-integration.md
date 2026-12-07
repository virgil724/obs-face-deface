# P1 Core Privacy Modules — Integration Guide (v0.3.0)

This guide explains how `v03-integrator` wires the standalone P1 modules into `obs-face-deface` (`src/face-deface-filter.cpp`, `src/plugin-main.cpp`, `data/effects/face-mask.effect`, and `data/locale/*.ini`) cleanly and without rework.

---

## Inventory of P1 Deliverables

| Module | Files | Target | OBS-Free? |
|---|---|---|---|
| Motion Tripwire | `src/motion-tripwire.hpp`, `src/motion-tripwire.cpp` | `face-core` | Yes |
| Static Exclusion Zones | `src/static-zones.hpp`, `src/static-zones.cpp` | `face-core` | Yes |
| Lookahead Ring Buffer | `src/lookahead-ring.hpp`, `src/lookahead-ring.cpp` | `face-core` | Yes |
| Safety Monitor Hub + HUD Source | `src/safety-monitor.hpp`, `src/safety-monitor.cpp` | `obs-face-deface` | Hub: Yes; Source: `libobs` only |
| Privacy Style Shaders | `data/effects/privacy-styles.effect.snippet` | Merged into `face-mask.effect` | HLSL |
| Unit Tests | `tests/test_privacy_core.cpp` | `test_privacy_core` (`ctest`) | Yes |

---

## 1. Registering the Safety Monitor OBS Source (`src/plugin-main.cpp`)

`src/safety-monitor.cpp` is already compiled into the `obs-face-deface` module target. Register it in `obs_module_load`:

```cpp
#include "safety-monitor.hpp"

bool obs_module_load(void)
{
	obs_register_source(&face_deface_filter_info);
	obs_register_source(&safety_monitor_source_info);
	blog(LOG_INFO, "[face-deface] loaded version %s", PLUGIN_VERSION);
	return true;
}
```

Users can then add **"Face Deface Safety Monitor"** (`id: obs_face_deface_monitor`), right-click -> **Windowed Projector (Source)**, and place it on a second monitor. The source holds zero references to any camera source or texture and can never output unmasked video even if added to a live scene.

---

## 2. Wiring `MotionTripwire` (`src/face-deface-filter.cpp`)

1. Add member to `Filter`:
   ```cpp
   MotionTripwire tripwire;
   MotionTripwireResult last_tripwire{};
   ```
2. Update config in `filter_update`:
   ```cpp
   MotionTripwireConfig tw_cfg;
   tw_cfg.enabled = obs_data_get_bool(settings, "motion_tripwire_enabled");
   tw_cfg.threshold = MotionTripwireConfig::threshold_from_sensitivity(
       static_cast<float>(obs_data_get_int(settings, "motion_tripwire_sensitivity")) / 100.0f);
   tw_cfg.stable_frames_required =
       static_cast<uint32_t>(obs_data_get_int(settings, "motion_tripwire_recovery_frames"));
   f->tripwire.configure(tw_cfg);
   ```
3. Feed every staged readback frame inside `submit_ready_stages` (immediately while `gs_stagesurface_map` is mapped, right before `f->worker->submit(...)`):
   ```cpp
   f->last_tripwire = f->tripwire.update(
       data, static_cast<int>(f->stage_width), static_cast<int>(f->stage_height), stride, 4);
   ```
4. Include `f->tripwire.is_latched()` in `cover_all`:
   ```cpp
   const bool motion_tripped = f->tripwire.is_latched();
   const bool cover_all = panic_active || motion_tripped ||
       (f->fail_closed && detection_stale) ||
       (f->cover_no_face && faces.empty());
   ```
5. On input resolution change, call `f->tripwire.force_latch()` so any abrupt resize stays covered until stable.

---

## 3. Wiring `LookaheadRing` & `LookaheadSlotPool` (`src/face-deface-filter.cpp`)

### 3.1 Worker `frame_id` Tagging
Extend `DetectionBatch` (in `src/face-detector.hpp`) and `StageSlot` with `uint64_t frame_id = 0;` so `DetectionWorker::submit(..., frame_id)` returns the exact `frame_id` in `DetectionBatch`.

### 3.2 Filter Members & Lifecycle
```cpp
std::unique_ptr<LookaheadSlotPool<gs_texrender_t *,
    gs_texrender_t *(*)(), void (*)(gs_texrender_t *)>> lookahead_pool;
```
Initialize in `filter_create`:
```cpp
f->lookahead_pool = std::make_unique<...>(
    []() -> gs_texrender_t * { return gs_texrender_create(GS_RGBA, GS_ZS_NONE); },
    [](gs_texrender_t *r) { gs_texrender_destroy(r); });
```
Destroy in `filter_destroy` **inside `obs_enter_graphics()`**:
```cpp
f->lookahead_pool->release_all();
```

### 3.3 Per-Frame Render Flow (`filter_render`)
1. Query OBS video FPS via `obs_video_info ovi; obs_get_video_info(&ovi);` -> `fps = float(ovi.fps_num) / float(ovi.fps_den)`.
2. Call `f->lookahead_pool->configure(cfg)` where:
   - `cfg.target_delay_ms` is the user slider (`0..150` ms)
   - `cfg.frame_width = width; cfg.frame_height = height; cfg.bytes_per_pixel = 4;`
   - `cfg.max_vram_bytes = 128ull * 1024ull * 1024ull;`
3. Push incoming `input` texture:
   ```cpp
   const LookaheadPushResult pushed = f->lookahead_pool->ring().push_frame(now_ns);
   if (!pushed.bypass) {
       gs_texrender_t *slot_rt = f->lookahead_pool->slot(pushed.gpu_slot);
       // Copy `input` into `slot_rt` using OBS_EFFECT_DEFAULT.
       downscale(slot_rt, input, width, height);
   }
   // Tag staged readback with `pushed.frame_id`.
   stage_detection_frame(f, input, width, height, now_ns, pushed.frame_id);
   ```
4. Drain completed worker batches into the ring (in addition to `FaceTracker`):
   ```cpp
   while (f->worker->take_result(batch)) {
       f->tracker.update(batch);
       if (!pushed.bypass)
           f->lookahead_pool->ring().submit_detection(batch.frame_id, batch.faces);
   }
   ```
5. Release delayed frame (when `!pushed.bypass`):
   ```cpp
   const LookaheadReleaseDecision dec = f->lookahead_pool->ring().pop_release();
   if (!dec.ready) {
       // Pipeline warming up: cover full frame (fail-closed) using current `input`.
       cover_all = true;
   } else {
       render_input = gs_texrender_get_texture(f->lookahead_pool->slot(dec.gpu_slot));
       if (dec.fail_closed)
           cover_all = true;
       // Convert `dec.faces` into `TrackedFace` (union with tracker if desired).
   }
   ```
6. Display `f->lookahead_pool->ring().effective_delay_ms()` in properties/UI (and publish to `SafetyMonitorHub`) so users can set OBS **Advanced Audio Properties -> Sync Offset** to the exact millisecond delay!

---

## 4. Wiring `StaticZonesConfig` & `PSStaticZonesUnion`

1. Add `StaticZonesConfig static_zones;`, `gs_image_file_t static_mask_image{};`, `std::string static_mask_path;`, and `gs_texrender_t *mask_union_render = nullptr;` to `Filter`.
2. In `filter_update`, populate `zones[0..3]` via `f->static_zones.set_zone(i, {enabled, x, y, w, h})` and load `static_mask_image` via `load_image(...)`.
3. In `filter_render`:
   - Include `f->static_zones.has_any_active()` in `use_mask` so static exclusion zones remain masked even when zero faces are detected!
   - Option A (GPU shader union via `StaticZonesUnion` technique — supports both 4 rects AND PNG alpha/luma mask in one pass):
     - Render dynamic face circles into `f->mask_render` as before.
     - If `f->static_zones.has_any_active()`, run one fullscreen pass into `f->mask_union_render` with `StaticZonesUnion`:
       ```cpp
       const PackedStaticZoneUniforms u = f->static_zones.pack_uniforms();
       // Bind param_mask = dynamic_mask
       // Bind param_zone_rect_0..3 from u.rects[0..3]
       // Bind param_static_mask_tex = f->static_mask_image.texture (or dummy 1x1 if null)
       // Set param_has_static_mask_tex = (f->static_zones.has_active_mask_image() && f->static_mask_image.texture) ? 1.0f : 0.0f
       // Set param_static_mask_use_alpha, param_static_mask_threshold, param_static_mask_invert
       ```
   - Option B (Direct quad paint for rect-only zones inside `render_mask`):
     - Inside `render_mask`, call `f->static_zones.for_each_render_rect(mask_w, mask_h, [&](const PixelRect &r) { ... })` drawing solid white `(1,1,1,1)` quads with `OBS_EFFECT_SOLID` and `GS_BLEND_ONE, GS_BLEND_INVSRCALPHA` (exact `max(dst, 1.0)`).

---

## 5. Merging `data/effects/privacy-styles.effect.snippet`

1. Merge uniforms, helper functions, pixel shaders, and techniques from `data/effects/privacy-styles.effect.snippet` into `data/effects/face-mask.effect`.
2. Cache the new `gs_eparam_t*` handles in `filter_create`.
3. **Solid-Core Feathered**:
   - Extend `MaskType` with `SolidCoreFeathered`.
   - In `draw_output`, invoke technique `"SolidCoreFeathered"` with `solid_core_color` (converted via `vec4_from_rgba_srgb` when framebuffer sRGB is enabled) and `core_threshold` (recommended default `0.45f`).
4. **Adaptive Blur & Mosaic Floor** (C++ side formulas matching `PSPixellateAdaptive`):
   - Compute largest active face extent in pixels:
     ```cpp
     float max_face_px = 0.0f;
     for (const TrackedFace &face : faces)
         max_face_px = std::max(max_face_px, face_size_pixels(face, width, height));
     ```
   - **Adaptive Blur Sigma Floor** (pass into `render_blur`):
     ```cpp
     constexpr float kMinBlurSigmaFaceRatio = 0.10f; // >= 10% of face size
     const float base_sigma = blur_sigma_pixels(width, strength);
     const float effective_sigma = std::max(base_sigma, max_face_px * kMinBlurSigmaFaceRatio);
     ```
   - **Adaptive Mosaic Block Floor** (either compute on CPU or pass `max_face_px` + `min_block_face_ratio = 0.14f` directly to `PixellateAdaptive`):
     ```cpp
     constexpr float kMinMosaicBlockFaceRatio = 0.14f; // <= ~7 blocks across face
     const float base_block = pixellate_block_pixels(width, height, strength);
     const float floor_block = max_face_px * kMinMosaicBlockFaceRatio;
     const float target = std::max(base_block, floor_block);
     const float longest = static_cast<float>(std::max(width, height));
     const float effective_block = longest / std::max(std::floor(longest / target), 1.0f);
     ```
5. **Clean-Plate Inpainting**:
   - Add a `gs_texrender_t *clean_plate_render` plus a property button `"Capture Clean Plate"` that copies the current `input` frame once into `clean_plate_render` (only when `faces.empty()` or explicitly confirmed by the user!).
   - Composite via technique `"CleanPlateComposite"` with `clean_plate`, `core_threshold = 0.45f`, and `clean_plate_opacity = 1.0f`. If no clean plate has been captured yet, fail-safe fall back to `SolidCoreFeathered` or `Blur`.

---

## 6. Publishing Telemetry to `SafetyMonitorHub`

At the end of `filter_render`, populate and publish a `FilterSafetySnapshot`:

```cpp
FilterSafetySnapshot snap;
obs_source_t *parent = obs_filter_get_parent(f->source);
snap.instance_name = parent ? obs_source_get_name(parent) : obs_source_get_name(f->source);

uint32_t flags = kSafetyFlagNone;
if (!cover_all && !detection_stale)
    flags |= kSafetyFlagLocked;
if (panic_active)
    flags |= kSafetyFlagPanic;
if (f->tripwire.is_latched())
    flags |= kSafetyFlagMotionTrip;
if (f->fail_closed && (detection_stale || ring_fail_closed))
    flags |= kSafetyFlagFailClosed;
if (!f->fail_closed && detection_stale)
    flags |= kSafetyFlagUnmasked;
if (low_conf_active)
    flags |= kSafetyFlagLowConfidence;
if (edge_warning_active)
    flags |= kSafetyFlagEdgeWarning;
if (f->lookahead_pool && f->lookahead_pool->ring().vram_clamped())
    flags |= kSafetyFlagVramClamped;
if (f->static_zones.has_any_active())
    flags |= kSafetyFlagStaticZones;

snap.flags = flags;
snap.state = compute_safety_state(flags);
snap.face_count = static_cast<uint32_t>(faces.size());
snap.effective_delay_ms = f->lookahead_pool ? f->lookahead_pool->ring().effective_delay_ms() : 0.0f;
snap.ring_fill_ratio = f->lookahead_pool ? f->lookahead_pool->ring().fill_ratio() : 0.0f;
snap.inference_ms = last_inference_ms;
snap.motion_diff = f->tripwire.last_diff();
snap.frame_width = width;
snap.frame_height = height;
snap.mask_active = use_mask || !faces.empty();
snap.updated_ns = now_ns;

SafetyMonitorHub::instance().publish(snap);
```

And in `filter_destroy`, remove the instance so closed filters disappear cleanly from the monitor:
```cpp
SafetyMonitorHub::instance().remove(f->last_published_name);
```

---

## 7. Suggested Locale Keys (`data/locale/en-US.ini` & `zh-TW.ini`)

Add during v0.3.0 integration (intentionally untouched in `feat/p1-modules` to avoid merge conflicts with `v02-hardening`):
- `SafetyMonitor`, `MotionTripwire`, `MotionTripwire.Sensitivity`, `MotionTripwire.RecoveryFrames`
- `LookaheadDelay`, `LookaheadUnion`, `EffectiveDelayInfo`
- `StaticZones`, `StaticZone1..4`, `StaticMaskImage`
- `MaskType.SolidCoreFeathered`, `MaskType.CleanPlate`, `CaptureCleanPlate`, `AdaptivePrivacyFloor`
