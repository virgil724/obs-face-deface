OBS face-blur filter plus a standalone Linux relay (deface-relay). This is a privacy tool: when a model or detector fails, the product must stay fail-closed (it must black out the frame rather than show raw video). Never weaken that.

The runner is Linux, so you can build and test only the portable core and the relay. The Windows OBS plugin (`BUILD_PLUGIN=ON`) is built by the repo's Windows CI, not here. Keep Windows-only code compiling by inspection: watch `#ifdef _WIN32` branches and CMake `if(WIN32)` blocks.

ONNX Runtime headers are already in `external/onnxruntime-linux-gpu/` (gitignored, never commit them).

```
cmake -S . -B build-linux -DBUILD_PLUGIN=OFF -DBUILD_RELAY=ON -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-linux -j"$(nproc)"
ctest --test-dir build-linux --output-on-failure
```

`build*/` and `external/` are gitignored. Never `git add` them, and never use `git add -A` or `git add .`.

The merge gate is this repo's GitHub CI on the pushed head: `Linux x64 Build & Test (relay + core)`, plus the Windows build once it lands on main. It must pass.

## Allowed `.github/` edit (the only one)

After merging main, check whether the tree has both of these:
- the `text_detector` ctest target (added by the DBNet text detector PR), and
- `.github/workflows/build-windows.yml` (added by the Windows installer PR).

If both exist and the Windows ctest filter in `build-windows.yml` (currently `^(tracker|privacy_core|tasks_unit|scrfd_unit)$`) does not include `text_detector`, add it to the filter, e.g. `^(tracker|privacy_core|tasks_unit|scrfd_unit|text_detector)$`, and commit that change separately. Do not change anything else under `.github/`.
