cmake_minimum_required(VERSION 3.21)

set(RELAY_STANDALONE OFF)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(RELAY_STANDALONE ON)
  project(deface-relay VERSION 0.6.0 LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)

  if(MSVC)
    add_compile_options(/utf-8 /W4 /permissive-)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
  else()
    add_compile_options(-Wall -Wextra)
  endif()
endif()

find_package(Threads REQUIRED)

# Resolve portable core library target:
#   1) Prefer `face-core-portable` (provided by root CMakeLists on Linux & Windows after Wave 2 merge)
#   2) Fallback to `face-core` (Windows root CMakeLists)
#   3) Standalone fallback when configuring relay/ directly without root CMakeLists
if(TARGET face-core-portable)
  set(RELAY_CORE_TARGET face-core-portable)
elseif(TARGET face-core)
  set(RELAY_CORE_TARGET face-core)
else()
  set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
  set(RELAY_CORE_SOURCES
    "${REPO_ROOT}/src/face-tracker.cpp"
    "${REPO_ROOT}/src/lookahead-ring.cpp"
    "${REPO_ROOT}/src/motion-tripwire.cpp"
    "${REPO_ROOT}/src/static-zones.cpp"
    "${REPO_ROOT}/src/ort-runtime.cpp"
    "${REPO_ROOT}/src/onnx-scrfd-detector.cpp"
    "${REPO_ROOT}/src/onnx-text-detector.cpp"
  )
  if(EXISTS "${REPO_ROOT}/src/face-types.cpp")
    list(APPEND RELAY_CORE_SOURCES "${REPO_ROOT}/src/face-types.cpp")
  elseif(WIN32)
    list(APPEND RELAY_CORE_SOURCES
      "${REPO_ROOT}/src/face-detector.cpp"
      "${REPO_ROOT}/src/privacy-segmenter.cpp"
      "${REPO_ROOT}/src/hand-pose-guard.cpp"
    )
  endif()

  add_library(relay-face-core STATIC ${RELAY_CORE_SOURCES})
  target_include_directories(relay-face-core PUBLIC "${REPO_ROOT}/src")

  set(ORT_INCLUDE_DIR "" CACHE PATH "Path to ONNX Runtime headers (onnxruntime_c_api.h)")
  if(NOT ORT_INCLUDE_DIR)
    if(EXISTS "${REPO_ROOT}/external/onnxruntime-linux-gpu/include/onnxruntime_c_api.h")
      set(ORT_INCLUDE_DIR "${REPO_ROOT}/external/onnxruntime-linux-gpu/include")
    elseif(EXISTS "${REPO_ROOT}/external/onnxruntime-dml/include/onnxruntime_c_api.h")
      set(ORT_INCLUDE_DIR "${REPO_ROOT}/external/onnxruntime-dml/include")
    endif()
  endif()
  if(ORT_INCLUDE_DIR AND EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_c_api.h")
    target_include_directories(relay-face-core SYSTEM PRIVATE "${ORT_INCLUDE_DIR}")
  else()
    message(FATAL_ERROR "ONNX Runtime headers not found. Set -DORT_INCLUDE_DIR=<path> or bootstrap external/onnxruntime-*.")
  endif()

  if(UNIX)
    target_link_libraries(relay-face-core PUBLIC ${CMAKE_DL_LIBS})
  endif()
  set(RELAY_CORE_TARGET relay-face-core)
endif()

add_library(relay-lib STATIC
  src/frame-masker.cpp
  src/relay-pipeline.cpp
  src/relay-state.cpp
  src/ffmpeg-runner.cpp
  src/http-control.cpp
)
target_include_directories(relay-lib PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(relay-lib PUBLIC ${RELAY_CORE_TARGET} Threads::Threads)
if(WIN32)
  target_link_libraries(relay-lib PUBLIC ws2_32)
endif()

add_executable(deface-relay src/main.cpp)
target_link_libraries(deface-relay PRIVATE relay-lib)

if(RELAY_STANDALONE)
  include(CTest)
endif()

if(BUILD_TESTING OR RELAY_STANDALONE)
  add_executable(test_relay tests/test_relay.cpp)
  target_link_libraries(test_relay PRIVATE relay-lib)
  add_test(NAME test_relay COMMAND test_relay)
endif()
