#!/usr/bin/env bash
# Proxmox RTX 2070 Linux LXC (Debian 12/13, Ubuntu 22.04/24.04) dependency
# bootstrap, build, test, and staging script for deface-relay.
#
# Usage:
#   ./relay/deploy/setup-linux-lxc.sh              # fetch deps, build, test, stage dist/
#   ./relay/deploy/setup-linux-lxc.sh --deps-only  # fetch & verify ORT + SCRFD models only
#
# Environment toggles:
#   SKIP_TESTS=1   Skip ctest after building (default: 0)
#   BUILD_DIR=...  Override CMake build directory (default: <repo>/build-relay)

set -euo pipefail

DEPS_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --deps-only)
      DEPS_ONLY=1
      ;;
    -h|--help)
      sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-relay}"
DIST_DIR="$BUILD_DIR/dist"
ORT_DIR="$REPO_ROOT/external/onnxruntime-linux-gpu"
MODEL_DIR="$REPO_ROOT/data/models"

# Official ONNX Runtime v1.21.1 Linux x64 GPU release (CUDA 12.x + cuDNN 9.x)
ORT_VERSION="1.21.1"
ORT_ARCHIVE="onnxruntime-linux-x64-gpu-${ORT_VERSION}.tgz"
ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_ARCHIVE}"
ORT_SHA256="4c815a232b49423f79cba24dca023a161c170748cf6ade809b641f002cd7f1a3"

# Official InsightFace v0.7 SCRFD face detection models (pinned by SHA-256,
# matching scripts/setup-deps.ps1)
SCRFD_25G_NAME="scrfd_2.5g.onnx"
SCRFD_25G_BUNDLE="buffalo_m.zip"
SCRFD_25G_URL="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_m.zip"
SCRFD_25G_BUNDLE_SHA256="d98264bd8f2dc75cbc2ddce2a14e636e02bb857b3051c234b737bf3b614edca9"
SCRFD_25G_ZIP_ENTRY="buffalo_m/det_2.5g.onnx"
SCRFD_25G_MODEL_SHA256="041f73f47371333d1d17a6fee6c8ab4e6aecabefe398ff32cca4e2d5eaee0af9"

SCRFD_10G_NAME="scrfd_10g.onnx"
SCRFD_10G_BUNDLE="buffalo_l.zip"
SCRFD_10G_URL="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
SCRFD_10G_BUNDLE_SHA256="80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
SCRFD_10G_ZIP_ENTRY="det_10g.onnx"
SCRFD_10G_MODEL_SHA256="5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"

# Optional PaddleOCR PP-OCRv4 mobile DBNet text detector (pinned by SHA-256,
# matching scripts/setup-deps.ps1)
DBNET_TEXT_NAME="ch_PP-OCRv4_det_infer.onnx"
DBNET_TEXT_URL="https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx"
DBNET_TEXT_SHA256="d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

log()  { printf '[setup-lxc] %s\n' "$*"; }
warn() { printf '[setup-lxc] WARN: %s\n' "$*" >&2; }
die()  { printf '[setup-lxc] ERROR: %s\n' "$*" >&2; exit 1; }

sha256_of() {
  sha256sum "$1" | awk '{print tolower($1)}'
}

verify_sha256() {
  local file="$1"
  local expected
  expected="$(printf '%s' "$2" | tr '[:upper:]' '[:lower:]')"
  [[ -f "$file" ]] || return 1
  local actual
  actual="$(sha256_of "$file")"
  [[ "$actual" == "$expected" ]]
}

download_verified() {
  local url="$1"
  local dest="$2"
  local expected_sha="$3"

  if verify_sha256 "$dest" "$expected_sha"; then
    log "OK      $(basename "$dest") (cached, SHA-256 verified)"
    return 0
  fi

  log "Fetch   $url"
  curl -fL --retry 3 --retry-delay 2 --progress-bar -o "${dest}.part" "$url"

  local actual
  actual="$(sha256_of "${dest}.part")"
  local expected_lc
  expected_lc="$(printf '%s' "$expected_sha" | tr '[:upper:]' '[:lower:]')"
  if [[ "$actual" != "$expected_lc" ]]; then
    rm -f "${dest}.part"
    die "SHA-256 mismatch for ${url}: got ${actual}, expected ${expected_lc}"
  fi

  mv -f "${dest}.part" "$dest"
  log "OK      $(basename "$dest") (SHA-256 verified)"
}

check_environment() {
  log "Checking GPU and toolchain environment..."

  # 1. NVIDIA GPU / driver check (non-fatal so CPU-only build/CI still works)
  if command -v nvidia-smi >/dev/null 2>&1; then
    if gpu_info="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null)"; then
      log "GPU     $gpu_info"
    else
      warn "nvidia-smi is installed but failed to query GPU (check Proxmox LXC /dev/nvidia* passthrough). Continuing anyway."
    fi
  else
    warn "nvidia-smi not found — continuing without GPU check (deface-relay will fall back to CPU unless CUDA/driver is present at runtime)."
  fi

  # Non-fatal CUDA 12 / cuDNN 9 runtime hint for ORT 1.21.1 CUDA EP
  if command -v ldconfig >/dev/null 2>&1; then
    local ld_cache
    ld_cache="$(ldconfig -p 2>/dev/null || true)"
    local missing_cuda_libs=()
    for lib in libcudart.so.12 libcublas.so.12 libcublasLt.so.12 libcufft.so.11 libcurand.so.10 libnvrtc.so.12 libcudnn.so.9; do
      if ! grep -q "$lib" <<<"$ld_cache"; then
        missing_cuda_libs+=("$lib")
      fi
    done
    if (( ${#missing_cuda_libs[@]} > 0 )); then
      warn "CUDA 12 / cuDNN 9 runtime libs not found in ldconfig cache: ${missing_cuda_libs[*]}"
      warn "Build will still succeed (ORT is dlopen'd at runtime), but CUDA EP requires CUDA 12.x + cuDNN 9.x libs on LD_LIBRARY_PATH. See relay/deploy/README.md."
    else
      log "CUDA    CUDA 12.x + cuDNN 9.x runtime libraries detected in ldconfig"
    fi
  fi

  # 2. Required host commands
  local required_cmds=(curl unzip tar sha256sum)
  if (( DEPS_ONLY == 0 )); then
    required_cmds+=(cmake g++ ffmpeg ffprobe)
  fi

  local missing_cmds=()
  for cmd in "${required_cmds[@]}"; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      missing_cmds+=("$cmd")
    fi
  done

  if (( ${#missing_cmds[@]} > 0 )); then
    die "Missing required tools: ${missing_cmds[*]}
Install on Debian/Ubuntu with:
  sudo apt-get update && sudo apt-get install -y build-essential cmake curl unzip tar ffmpeg"
  fi

  if (( DEPS_ONLY == 0 )); then
    local cmake_ver
    cmake_ver="$(cmake --version | head -n1 | awk '{print $3}')"
    log "Tools   cmake ${cmake_ver}, $(g++ --version | head -n1), $(ffmpeg -version | head -n1 | awk '{print $1, $2, $3}')"
  fi
}

install_ort_linux_gpu() {
  local stamp="$ORT_DIR/VERSION"
  if [[ -f "$stamp" ]] && [[ "$(cat "$stamp")" == "$ORT_VERSION" ]] \
     && [[ -f "$ORT_DIR/include/onnxruntime_c_api.h" ]] \
     && [[ -f "$ORT_DIR/lib/libonnxruntime.so.${ORT_VERSION}" ]] \
     && [[ -f "$ORT_DIR/lib/libonnxruntime_providers_cuda.so" ]]; then
    log "OK      ONNX Runtime Linux GPU ${ORT_VERSION} already present in external/onnxruntime-linux-gpu/"
    return 0
  fi

  local archive_path="$TMP_DIR/$ORT_ARCHIVE"
  download_verified "$ORT_URL" "$archive_path" "$ORT_SHA256"

  rm -rf "$ORT_DIR"
  mkdir -p "$ORT_DIR"
  tar -xzf "$archive_path" --strip-components=1 -C "$ORT_DIR"

  [[ -f "$ORT_DIR/include/onnxruntime_c_api.h" ]] || die "onnxruntime_c_api.h missing after extraction"
  [[ -f "$ORT_DIR/lib/libonnxruntime.so.${ORT_VERSION}" ]] || die "libonnxruntime.so.${ORT_VERSION} missing after extraction"
  [[ -f "$ORT_DIR/lib/libonnxruntime_providers_cuda.so" ]] || die "libonnxruntime_providers_cuda.so missing after extraction"

  printf '%s\n' "$ORT_VERSION" > "$stamp"
  log "Done    external/onnxruntime-linux-gpu/ (ONNX Runtime ${ORT_VERSION} Linux x64 GPU)"
}

install_scrfd_model() {
  local name="$1"
  local bundle_name="$2"
  local url="$3"
  local bundle_sha="$4"
  local zip_entry="$5"
  local model_sha="$6"

  mkdir -p "$MODEL_DIR"
  local dest="$MODEL_DIR/$name"

  if verify_sha256 "$dest" "$model_sha"; then
    log "OK      data/models/${name} (SHA-256 verified)"
    return 0
  fi

  local bundle_path="$TMP_DIR/$bundle_name"
  download_verified "$url" "$bundle_path" "$bundle_sha"

  local extracted_tmp="$TMP_DIR/${name}.part"
  unzip -p "$bundle_path" "$zip_entry" > "$extracted_tmp" \
    || die "Failed to extract ${zip_entry} from ${bundle_name}"

  if ! verify_sha256 "$extracted_tmp" "$model_sha"; then
    local actual
    actual="$(sha256_of "$extracted_tmp")"
    rm -f "$extracted_tmp"
    die "Extracted ${name} failed SHA-256 verification: got ${actual}, expected ${model_sha}"
  fi

  mv -f "$extracted_tmp" "$dest"
  log "Done    data/models/${name}"
}

build_and_stage() {
  local jobs
  jobs="$(nproc 2>/dev/null || echo 4)"

  log "Configuring deface-relay in ${BUILD_DIR}..."
  cmake -S "$REPO_ROOT" -B "$BUILD_DIR" \
    -DBUILD_PLUGIN=OFF \
    -DBUILD_RELAY=ON \
    -DCMAKE_BUILD_TYPE=Release

  log "Building deface-relay with -j${jobs}..."
  cmake --build "$BUILD_DIR" -j"$jobs"

  if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
    log "Running unit tests..."
    ctest --test-dir "$BUILD_DIR" --output-on-failure
  else
    warn "SKIP_TESTS=1 set — skipping ctest"
  fi

  # Locate compiled deface-relay executable
  local relay_bin=""
  for candidate in \
    "$BUILD_DIR/relay/deface-relay" \
    "$BUILD_DIR/deface-relay" \
    "$BUILD_DIR/bin/deface-relay"; do
    if [[ -x "$candidate" ]]; then
      relay_bin="$candidate"
      break
    fi
  done
  [[ -n "$relay_bin" ]] || die "Built deface-relay binary not found under ${BUILD_DIR}"

  log "Staging release bundle into ${DIST_DIR}..."
  rm -rf "$DIST_DIR"
  mkdir -p "$DIST_DIR/lib" "$DIST_DIR/models" "$DIST_DIR/licenses"

  install -m 0755 "$relay_bin" "$DIST_DIR/deface-relay"
  cp -a "$ORT_DIR"/lib/libonnxruntime*.so* "$DIST_DIR/lib/"
  install -m 0644 "$MODEL_DIR/$SCRFD_25G_NAME" "$DIST_DIR/models/$SCRFD_25G_NAME"
  install -m 0644 "$MODEL_DIR/$SCRFD_10G_NAME" "$DIST_DIR/models/$SCRFD_10G_NAME"
  install -m 0644 "$MODEL_DIR/$DBNET_TEXT_NAME" "$DIST_DIR/models/$DBNET_TEXT_NAME"

  [[ -f "$REPO_ROOT/LICENSE" ]] && install -m 0644 "$REPO_ROOT/LICENSE" "$DIST_DIR/licenses/LICENSE"
  [[ -f "$REPO_ROOT/THIRD_PARTY_NOTICES.md" ]] && install -m 0644 "$REPO_ROOT/THIRD_PARTY_NOTICES.md" "$DIST_DIR/licenses/THIRD_PARTY_NOTICES.md"
  [[ -f "$ORT_DIR/LICENSE" ]] && install -m 0644 "$ORT_DIR/LICENSE" "$DIST_DIR/licenses/onnxruntime-LICENSE"
  [[ -f "$ORT_DIR/ThirdPartyNotices.txt" ]] && install -m 0644 "$ORT_DIR/ThirdPartyNotices.txt" "$DIST_DIR/licenses/onnxruntime-ThirdPartyNotices.txt"

  log "Staged bundle ready:"
  ls -lh "$DIST_DIR/deface-relay" "$DIST_DIR/models/" "$DIST_DIR/lib/"
  cat <<EOF

Next steps:
  1) Install to /opt/deface-relay (recommended for MediaMTX & systemd):
       sudo mkdir -p /opt/deface-relay
       sudo cp -a "${DIST_DIR}/." /opt/deface-relay/
  2) Quick self-test:
       LD_LIBRARY_PATH="/opt/deface-relay/lib:/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}" \\
         /opt/deface-relay/deface-relay --help
  3) Configure MediaMTX using relay/deploy/mediamtx.yml.example (see relay/deploy/README.md).
EOF
}

main() {
  check_environment
  install_ort_linux_gpu
  install_scrfd_model \
    "$SCRFD_25G_NAME" "$SCRFD_25G_BUNDLE" "$SCRFD_25G_URL" \
    "$SCRFD_25G_BUNDLE_SHA256" "$SCRFD_25G_ZIP_ENTRY" "$SCRFD_25G_MODEL_SHA256"
  install_scrfd_model \
    "$SCRFD_10G_NAME" "$SCRFD_10G_BUNDLE" "$SCRFD_10G_URL" \
    "$SCRFD_10G_BUNDLE_SHA256" "$SCRFD_10G_ZIP_ENTRY" "$SCRFD_10G_MODEL_SHA256"
  mkdir -p "$MODEL_DIR"
  download_verified "$DBNET_TEXT_URL" "$MODEL_DIR/$DBNET_TEXT_NAME" "$DBNET_TEXT_SHA256"

  if (( DEPS_ONLY == 1 )); then
    log "Dependencies fetched and SHA-256 verified (--deps-only)."
    exit 0
  fi

  build_and_stage
}

main "$@"
