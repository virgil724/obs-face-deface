# Multi-stage CUDA 12.x + cuDNN 9.x Dockerfile for deface-relay (RTX 2070 / Turing+)
#
# ONNX Runtime 1.21.1 Linux GPU (libonnxruntime_providers_cuda.so) links against:
#   libcudart.so.12, libcublas.so.12, libcublasLt.so.12, libcufft.so.11,
#   libcurand.so.10, libnvrtc.so.12, and libcudnn.so.9.
# Using nvidia/cuda:*-cudnn-runtime-* (NOT plain -runtime- without cudnn!) ensures
# libcudnn.so.9 and all CUDA 12 math/NVRTC libraries are pre-installed so CUDA EP
# initializes cleanly on RTX 2070 without falling back to CPU.
#
# Build from repository root:
#   docker build -f relay/deploy/Dockerfile -t deface-relay:0.6.0 .
#
# Older NVIDIA host driver override (e.g., driver 550.x on Proxmox 8):
#   docker build -f relay/deploy/Dockerfile \
#     --build-arg BUILDER_IMAGE=ubuntu:22.04 \
#     --build-arg RUNTIME_IMAGE=nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 \
#     -t deface-relay:0.6.0 .
#
# Run alongside MediaMTX (--network host lets deface-relay talk to 127.0.0.1:8554):
#   docker run --rm --gpus all --network host deface-relay:0.6.0 \
#     --input rtsp://127.0.0.1:8554/irl-raw \
#     --output rtsp://127.0.0.1:8554/irl-clean \
#     --model /app/models/scrfd_10g.onnx \
#     --ort-lib /app/lib/libonnxruntime.so \
#     --detect-res 1280 --delay-ms 150 --coast-ms 1500 --coast-damping 0.25 \
#     --gpu --hwaccel cuda --encoder h264_nvenc --bitrate 6000k \
#     --http-bind 0.0.0.0 --http-port 8090 --http-token "CHANGE_ME"

ARG BUILDER_IMAGE=ubuntu:24.04
ARG RUNTIME_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04
# MediaMTX binary bundled at /usr/local/bin/mediamtx so the image can also run
# `mediamtx` with runOnReady -> /app/deface-relay (see mediamtx.yml.example).
ARG MEDIAMTX_IMAGE=bluenviron/mediamtx:1.21.3

FROM ${MEDIAMTX_IMAGE} AS mediamtx

# ---------------------------------------------------------------------------
# Stage 1: Build deface-relay + download/SHA-256-verify ORT 1.21.1 & SCRFD
# (No CUDA toolkit needed at compile time — ORT is loaded dynamically via dlopen)
# ---------------------------------------------------------------------------
FROM ${BUILDER_IMAGE} AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    ffmpeg \
    tar \
    unzip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src

ARG SKIP_TESTS=0
RUN chmod +x /src/relay/deploy/setup-linux-lxc.sh \
    && SKIP_TESTS=${SKIP_TESTS} /src/relay/deploy/setup-linux-lxc.sh

# ---------------------------------------------------------------------------
# Stage 2: Minimal CUDA 12.x + cuDNN 9.x + FFmpeg runtime image
# ---------------------------------------------------------------------------
FROM ${RUNTIME_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /src/build-relay/dist/ /app/
COPY --from=mediamtx /mediamtx /usr/local/bin/mediamtx

# Expose both compute (CUDA/cuDNN ORT) and video (NVDEC/NVENC in FFmpeg) to container
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    LD_LIBRARY_PATH=/app/lib:/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu

# Phone Panic Blackout & live tuning HTTP control panel
EXPOSE 8090

ENTRYPOINT ["/app/deface-relay"]
CMD ["--help"]
