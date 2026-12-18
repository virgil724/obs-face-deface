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
