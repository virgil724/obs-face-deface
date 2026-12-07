cmake_minimum_required(VERSION 3.21)

project(obs-face-deface VERSION 0.5.2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Only 64-bit Windows is supported")
endif()

add_compile_options(/utf-8 /W4 /permissive-)
add_compile_definitions(_CRT_SECURE_NO_WARNINGS)

# OBS-free detection and tracking, shared by the plugin and the tests.
add_library(face-core STATIC
  src/face-detector.cpp
  src/face-tracker.cpp
  src/motion-tripwire.cpp
  src/static-zones.cpp
  src/lookahead-ring.cpp
  src/privacy-segmenter.cpp
  src/hand-pose-guard.cpp
  src/onnx-scrfd-detector.cpp
)
target_include_directories(face-core PUBLIC src)

set(ORT_DML_DIR "${CMAKE_SOURCE_DIR}/external/onnxruntime-dml")
set(ORT_DML_INCLUDE_DIR "${ORT_DML_DIR}/include")
if(NOT EXISTS "${ORT_DML_INCLUDE_DIR}/onnxruntime_c_api.h" OR NOT EXISTS "${ORT_DML_INCLUDE_DIR}/dml_provider_factory.h")
  message(FATAL_ERROR "Run scripts/setup-deps.ps1 first: ONNX Runtime DirectML headers missing in ${ORT_DML_INCLUDE_DIR}")
endif()
target_include_directories(face-core SYSTEM PRIVATE "${ORT_DML_INCLUDE_DIR}")
set(ORT_DML_DLL "${ORT_DML_DIR}/onnxruntime.dll")
set(DIRECTML_DLL "${ORT_DML_DIR}/DirectML.dll")

set(MEDIAPIPE_DLL "${CMAKE_SOURCE_DIR}/external/mediapipe/libmediapipe.dll")
if(NOT EXISTS "${MEDIAPIPE_DLL}")
  message(FATAL_ERROR "Run scripts/setup-deps.ps1 first: ${MEDIAPIPE_DLL} is missing")
endif()

# ---- Tests ----
include(CTest)
if(BUILD_TESTING)
  add_executable(test_tracker tests/test_tracker.cpp)
  target_link_libraries(test_tracker PRIVATE face-core)
  add_test(NAME tracker COMMAND test_tracker)

  add_executable(test_privacy_core tests/test_privacy_core.cpp)
  target_link_libraries(test_privacy_core PRIVATE face-core)
  add_test(NAME privacy_core COMMAND test_privacy_core)

  add_executable(detector_smoke tests/detector_smoke.cpp)
  target_link_libraries(detector_smoke PRIVATE face-core)

  add_executable(tasks_smoke tests/tasks_smoke.cpp)
  target_link_libraries(tasks_smoke PRIVATE face-core)
  add_test(NAME tasks_unit COMMAND tasks_smoke --unit-only)
  if(EXISTS "${CMAKE_SOURCE_DIR}/data/models/selfie_multiclass_256x256.tflite"
     AND EXISTS "${CMAKE_SOURCE_DIR}/data/models/selfie_segmenter_landscape.tflite"
     AND EXISTS "${CMAKE_SOURCE_DIR}/data/models/hand_landmarker.task"
     AND EXISTS "${CMAKE_SOURCE_DIR}/data/models/pose_landmarker_lite.task")
    add_test(NAME tasks_live_smoke COMMAND tasks_smoke "${MEDIAPIPE_DLL}" "${CMAKE_SOURCE_DIR}/data/models")
  endif()

  add_executable(scrfd_smoke tests/scrfd_smoke.cpp)
  target_link_libraries(scrfd_smoke PRIVATE face-core windowscodecs ole32)
  add_test(NAME scrfd_unit COMMAND scrfd_smoke --unit-only)
  if(EXISTS "${ORT_DML_DLL}"
     AND EXISTS "${CMAKE_SOURCE_DIR}/data/models/scrfd_2.5g.onnx"
     AND EXISTS "${CMAKE_SOURCE_DIR}/data/models/scrfd_10g.onnx")
    add_test(NAME scrfd_live_smoke COMMAND scrfd_smoke "${ORT_DML_DLL}" "${CMAKE_SOURCE_DIR}/data/models")
  endif()
endif()

# ---- Plugin ----
option(BUILD_PLUGIN "Build the OBS plugin" ON)
if(NOT BUILD_PLUGIN)
  return()
endif()

set(OBS_STUDIO_DIR "${CMAKE_SOURCE_DIR}/external/obs-studio" CACHE PATH "OBS Studio source tree, built for libobs")
set(OBS_LIBRARY "${OBS_STUDIO_DIR}/build/libobs/Release/obs.lib" CACHE FILEPATH "obs.lib")
if(NOT EXISTS "${OBS_LIBRARY}")
  message(FATAL_ERROR "obs.lib not found at ${OBS_LIBRARY}. Set OBS_LIBRARY or OBS_STUDIO_DIR.")
endif()

add_library(${PROJECT_NAME} MODULE
  src/plugin-main.cpp
  src/face-deface-filter.cpp
  src/safety-monitor.cpp
  src/mask-geometry.hpp
)
target_include_directories(${PROJECT_NAME} PRIVATE
  "${OBS_STUDIO_DIR}/libobs"
  "${OBS_STUDIO_DIR}/build/config"
)
target_link_libraries(${PROJECT_NAME} PRIVATE face-core "${OBS_LIBRARY}")
target_compile_definitions(${PROJECT_NAME} PRIVATE PLUGIN_VERSION="${PROJECT_VERSION}")

# Same layout as an OBS install, ready to copy.
set(STAGE_DIR "${CMAKE_BINARY_DIR}/stage")
set(STAGE_BIN "${STAGE_DIR}/obs-plugins/64bit")
set(STAGE_DATA "${STAGE_DIR}/data/obs-plugins/${PROJECT_NAME}")
set(EXTRA_STAGE_COMMANDS)
if(EXISTS "${ORT_DML_DLL}")
  list(APPEND EXTRA_STAGE_COMMANDS
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_DML_DLL}" "${STAGE_BIN}")
endif()
if(EXISTS "${DIRECTML_DLL}")
  list(APPEND EXTRA_STAGE_COMMANDS
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DIRECTML_DLL}" "${STAGE_BIN}")
endif()
if(EXISTS "${ORT_DML_DIR}/LICENSE")
  list(APPEND EXTRA_STAGE_COMMANDS
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_DML_DIR}/LICENSE" "${STAGE_DATA}/licenses/onnxruntime-LICENSE")
endif()
if(EXISTS "${ORT_DML_DIR}/ThirdPartyNotices.txt")
  list(APPEND EXTRA_STAGE_COMMANDS
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_DML_DIR}/ThirdPartyNotices.txt" "${STAGE_DATA}/licenses/onnxruntime-ThirdPartyNotices.txt")
endif()
if(EXISTS "${ORT_DML_DIR}/DirectML-LICENSE.txt")
  list(APPEND EXTRA_STAGE_COMMANDS
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_DML_DIR}/DirectML-LICENSE.txt" "${STAGE_DATA}/licenses/DirectML-LICENSE.txt")
endif()
if(EXISTS "${ORT_DML_DIR}/DirectML-ThirdPartyNotices.txt")
  list(APPEND EXTRA_STAGE_COMMANDS
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_DML_DIR}/DirectML-ThirdPartyNotices.txt" "${STAGE_DATA}/licenses/DirectML-ThirdPartyNotices.txt")
endif()
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${STAGE_BIN}" "${STAGE_DATA}"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:${PROJECT_NAME}>" "${MEDIAPIPE_DLL}" "${STAGE_BIN}"
  COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/data" "${STAGE_DATA}"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${STAGE_DATA}/licenses"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_SOURCE_DIR}/LICENSE" "${CMAKE_SOURCE_DIR}/THIRD_PARTY_NOTICES.md" "${STAGE_DATA}/licenses"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/external/mediapipe/LICENSE" "${STAGE_DATA}/licenses/mediapipe-LICENSE"
  COMMAND ${CMAKE_COMMAND} -E copy "${CMAKE_SOURCE_DIR}/external/mediapipe/NOTICE" "${STAGE_DATA}/licenses/mediapipe-NOTICE"
  ${EXTRA_STAGE_COMMANDS}
  VERBATIM
)
