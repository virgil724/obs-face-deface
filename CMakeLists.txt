cmake_minimum_required(VERSION 3.21)

project(obs-face-deface VERSION 0.6.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(WIN32)
  set(_default_build_plugin ON)
else()
  set(_default_build_plugin OFF)
endif()

option(BUILD_PLUGIN "Build the OBS plugin (Windows 64-bit)" ${_default_build_plugin})
option(BUILD_RELAY "Build standalone MediaMTX deface-relay" OFF)

if(WIN32 AND NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Only 64-bit Windows is supported")
endif()

if(BUILD_PLUGIN AND NOT WIN32)
  message(FATAL_ERROR "OBS plugin build is only supported on 64-bit Windows (pass -DBUILD_PLUGIN=OFF on Linux)")
endif()

if(MSVC)
  add_compile_options(/utf-8 /W4 /permissive-)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(-Wall -Wextra)
endif()

# ---- Locate ONNX Runtime C API headers ----
set(ORT_INCLUDE_DIR "" CACHE PATH "Directory containing onnxruntime_c_api.h")
if(WIN32)
  set(ORT_DML_DIR "${CMAKE_SOURCE_DIR}/external/onnxruntime-dml")
  set(ORT_DML_INCLUDE_DIR "${ORT_DML_DIR}/include")
  if(NOT EXISTS "${ORT_DML_INCLUDE_DIR}/onnxruntime_c_api.h" OR NOT EXISTS "${ORT_DML_INCLUDE_DIR}/dml_provider_factory.h")
    message(FATAL_ERROR "Run scripts/setup-deps.ps1 first: ONNX Runtime DirectML headers missing in ${ORT_DML_INCLUDE_DIR}")
  endif()
  set(_ort_include_dir "${ORT_DML_INCLUDE_DIR}")
  set(ORT_DML_DLL "${ORT_DML_DIR}/onnxruntime.dll")
  set(DIRECTML_DLL "${ORT_DML_DIR}/DirectML.dll")
else()
  set(_ort_include_dir "")
  if(ORT_INCLUDE_DIR AND EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_c_api.h")
    set(_ort_include_dir "${ORT_INCLUDE_DIR}")
  else()
    file(GLOB _ort_linux_nested_includes "${CMAKE_SOURCE_DIR}/external/onnxruntime-linux-gpu/*/include")
    set(_ort_candidates
      "${CMAKE_SOURCE_DIR}/external/onnxruntime-linux-gpu/include"
      ${_ort_linux_nested_includes}
      "${CMAKE_SOURCE_DIR}/external/onnxruntime-linux/include"
      "${CMAKE_SOURCE_DIR}/external/onnxruntime-dml/include"
    )
    foreach(_cand IN LISTS _ort_candidates)
      if(EXISTS "${_cand}/onnxruntime_c_api.h")
        set(_ort_include_dir "${_cand}")
        break()
      endif()
    endforeach()
    if(NOT _ort_include_dir)
      find_path(_ort_sys_include
        NAMES onnxruntime_c_api.h
        PATH_SUFFIXES onnxruntime onnxruntime/core/session
      )
      if(_ort_sys_include)
        set(_ort_include_dir "${_ort_sys_include}")
      endif()
    endif()
  endif()
  if(NOT _ort_include_dir)
    message(FATAL_ERROR "ONNX Runtime header onnxruntime_c_api.h not found. Run relay/deploy/setup-linux-lxc.sh or pass -DORT_INCLUDE_DIR=<path>.")
  endif()
endif()

# ---- Portable core (Windows + Linux, OBS-free, MediaPipe-free) ----
add_library(face-core-portable STATIC
  src/face-types.cpp
  src/face-tracker.cpp
  src/lookahead-ring.cpp
  src/motion-tripwire.cpp
  src/static-zones.cpp
  src/ort-runtime.cpp
  src/onnx-scrfd-detector.cpp
  src/onnx-text-detector.cpp
)
target_include_directories(face-core-portable PUBLIC src)
target_include_directories(face-core-portable SYSTEM PRIVATE "${_ort_include_dir}")
if(UNIX)
  find_package(Threads REQUIRED)
  target_link_libraries(face-core-portable PUBLIC Threads::Threads PRIVATE ${CMAKE_DL_LIBS})
endif()

# ---- Full Windows face-core (portable core + MediaPipe Tasks/BlazeFace) ----
if(WIN32)
  set(MEDIAPIPE_DLL "${CMAKE_SOURCE_DIR}/external/mediapipe/libmediapipe.dll")
  if(NOT EXISTS "${MEDIAPIPE_DLL}")
    message(FATAL_ERROR "Run scripts/setup-deps.ps1 first: ${MEDIAPIPE_DLL} is missing")
  endif()

  add_library(face-core STATIC
    src/face-detector.cpp
    src/privacy-segmenter.cpp
    src/hand-pose-guard.cpp
  )
  target_link_libraries(face-core PUBLIC face-core-portable)
endif()

# ---- Tests ----
include(CTest)
if(BUILD_TESTING)
  add_executable(test_tracker tests/test_tracker.cpp)
  target_link_libraries(test_tracker PRIVATE face-core-portable)
  add_test(NAME tracker COMMAND test_tracker)

  add_executable(test_privacy_core tests/test_privacy_core.cpp)
  target_link_libraries(test_privacy_core PRIVATE face-core-portable)
  add_test(NAME privacy_core COMMAND test_privacy_core)

  add_executable(test_text_detector tests/test_text_detector.cpp)
  target_link_libraries(test_text_detector PRIVATE face-core-portable)
  add_test(NAME text_detector COMMAND test_text_detector)

  if(WIN32)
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
endif()

# ---- Standalone MediaMTX Relay ----
if(BUILD_RELAY)
  if(EXISTS "${CMAKE_SOURCE_DIR}/relay/CMakeLists.txt")
    add_subdirectory(relay)
  else()
    message(WARNING "BUILD_RELAY=ON requested, but ${CMAKE_SOURCE_DIR}/relay/CMakeLists.txt does not exist")
  endif()
endif()

# ---- OBS Plugin (Windows) ----
if(NOT BUILD_PLUGIN)
  return()
endif()

set(OBS_STUDIO_DIR "${CMAKE_SOURCE_DIR}/external/obs-studio" CACHE PATH "OBS Studio source tree, built for libobs")
set(OBS_LIBRARY "" CACHE FILEPATH "Path to obs.lib (optional; auto-discovered from OBS_STUDIO_DIR or libobs package)")
set(OBS_INCLUDE_DIR "" CACHE PATH "Directory containing OBS headers such as obs-module.h (optional)")

set(_obs_link_target "")
set(_obs_include_dirs "")

if(OBS_LIBRARY AND EXISTS "${OBS_LIBRARY}")
  set(_obs_link_target "${OBS_LIBRARY}")
  if(OBS_INCLUDE_DIR AND EXISTS "${OBS_INCLUDE_DIR}")
    list(APPEND _obs_include_dirs "${OBS_INCLUDE_DIR}")
  elseif(EXISTS "${OBS_STUDIO_DIR}/libobs")
    list(APPEND _obs_include_dirs "${OBS_STUDIO_DIR}/libobs" "${OBS_STUDIO_DIR}/build/config")
  else()
    message(FATAL_ERROR "OBS_LIBRARY is set to ${OBS_LIBRARY}, but OBS headers were not found. Set OBS_INCLUDE_DIR or OBS_STUDIO_DIR.")
  endif()
elseif(EXISTS "${OBS_STUDIO_DIR}/build/libobs/Release/obs.lib")
  set(_obs_link_target "${OBS_STUDIO_DIR}/build/libobs/Release/obs.lib")
  list(APPEND _obs_include_dirs
    "${OBS_STUDIO_DIR}/libobs"
    "${OBS_STUDIO_DIR}/build/config"
  )
else()
  find_package(libobs CONFIG QUIET PATH_SUFFIXES cmake/libobs lib/cmake/libobs cmake)
  if(TARGET OBS::libobs)
    set(_obs_link_target OBS::libobs)
  else()
    find_path(_obs_found_include
      NAMES obs-module.h
      PATH_SUFFIXES include include/obs libobs
    )
    find_library(_obs_found_lib
      NAMES obs
      PATH_SUFFIXES lib lib/64bit bin/64bit libobs/Release build/libobs/Release
    )
    if(_obs_found_include AND _obs_found_lib)
      set(_obs_link_target "${_obs_found_lib}")
      list(APPEND _obs_include_dirs "${_obs_found_include}")
    endif()
  endif()
endif()

if(NOT _obs_link_target)
  message(FATAL_ERROR
    "obs.lib / libobs not found. Provide a prebuilt OBS development package via CMAKE_PREFIX_PATH, "
    "set OBS_LIBRARY and OBS_INCLUDE_DIR, or build libobs under OBS_STUDIO_DIR (${OBS_STUDIO_DIR}/build/libobs/Release/obs.lib)."
  )
endif()

add_library(${PROJECT_NAME} MODULE
  src/plugin-main.cpp
  src/face-deface-filter.cpp
  src/safety-monitor.cpp
  src/mask-geometry.hpp
)
if(_obs_include_dirs)
  target_include_directories(${PROJECT_NAME} PRIVATE ${_obs_include_dirs})
endif()
target_link_libraries(${PROJECT_NAME} PRIVATE face-core ${_obs_link_target})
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

# Configure Inno Setup script template for Windows EXE installer packaging.
if(EXISTS "${CMAKE_SOURCE_DIR}/installer/obs-face-deface.iss.in")
  file(TO_NATIVE_PATH "${CMAKE_SOURCE_DIR}" ISS_SOURCE_DIR)
  file(TO_NATIVE_PATH "${CMAKE_BINARY_DIR}/installer" ISS_OUTPUT_DIR)
  file(TO_NATIVE_PATH "${STAGE_BIN}" ISS_STAGE_BIN)
  file(TO_NATIVE_PATH "${STAGE_DATA}" ISS_STAGE_DATA)
  configure_file(
    "${CMAKE_SOURCE_DIR}/installer/obs-face-deface.iss.in"
    "${CMAKE_BINARY_DIR}/obs-face-deface.iss"
    @ONLY
  )
endif()
