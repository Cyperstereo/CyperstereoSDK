cmake_minimum_required(VERSION 3.10)
project(cyperstereo_frame_tests LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
enable_testing()

# Pure C++: no camera, macOS frameworks, or OpenCV required.
add_executable(macos_frame_integrity_test macos_frame_integrity_test.cc)
add_test(NAME macos_frame_integrity COMMAND macos_frame_integrity_test)

add_executable(pps_sensor_time_test pps_sensor_time_test.cc)
add_test(NAME pps_sensor_time COMMAND pps_sensor_time_test)

add_executable(camera_layout_test camera_layout_test.cc)
add_test(NAME camera_layout COMMAND camera_layout_test)

add_executable(stream_watchdog_test stream_watchdog_test.cc)
add_test(NAME stream_watchdog COMMAND stream_watchdog_test)

# Optional private capture fixtures are never committed to the repository.
set(CYPERSTEREO_CAPTURE_FIXTURES "" CACHE PATH "Directory containing probe-* raw captures")
if(CYPERSTEREO_CAPTURE_FIXTURES)
  add_test(NAME macos_captured_frame_regression
    COMMAND macos_frame_integrity_test "${CYPERSTEREO_CAPTURE_FIXTURES}")
endif()

# Optional macOS backend verifier. Its default/CTest mode only tests parsing;
# camera recovery checks require an explicit --live or --live-stop-race run.
option(CYPERSTEREO_TEST_AVFOUNDATION "Build the macOS AVFoundation backend verifier" OFF)
if(CYPERSTEREO_TEST_AVFOUNDATION)
  if(NOT APPLE)
    message(FATAL_ERROR "CYPERSTEREO_TEST_AVFOUNDATION requires macOS")
  endif()
  include("${CMAKE_CURRENT_LIST_DIR}/../cmake/CyperstereoUvcBackend.cmake")
  find_package(Threads REQUIRED)
  add_executable(macos_backend_test macos_backend_test.mm)
  # Match the backend's build pattern: Clang selects Objective-C++ from .mm.
  set_source_files_properties(macos_backend_test.mm
    PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-fobjc-arc")
  target_compile_definitions(macos_backend_test PRIVATE CYPERSTEREO_UVC_AVFOUNDATION=1)
  _cyperstereo_link_libusb(macos_backend_test)
  target_link_libraries(macos_backend_test PRIVATE Threads::Threads
    "-framework AVFoundation" "-framework CoreMedia" "-framework CoreVideo"
    "-framework IOKit" "-framework CoreFoundation" "-framework Foundation")
  add_test(NAME macos_backend_offline COMMAND macos_backend_test)
  set_tests_properties(macos_backend_offline PROPERTIES TIMEOUT 10)
endif()
