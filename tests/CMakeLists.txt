cmake_minimum_required(VERSION 3.10)
project(cyperstereo_frame_tests LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
enable_testing()

# Pure C++: no camera, macOS frameworks, or OpenCV required.
add_executable(macos_frame_integrity_test macos_frame_integrity_test.cc)
add_test(NAME macos_frame_integrity COMMAND macos_frame_integrity_test)

add_executable(sc136_integrity_test sc136_integrity_test.cc)
add_test(NAME sc136_integrity COMMAND sc136_integrity_test)

add_executable(pps_sensor_time_test pps_sensor_time_test.cc)
add_test(NAME pps_sensor_time COMMAND pps_sensor_time_test)

add_executable(camera_layout_test camera_layout_test.cc)
add_test(NAME camera_layout COMMAND camera_layout_test)

add_executable(stream_watchdog_test stream_watchdog_test.cc)
add_test(NAME stream_watchdog COMMAND stream_watchdog_test)

option(CYPERSTEREO_TEST_AR0234_LUMA "Test the AR0234 software ISP without USB" OFF)
if(CYPERSTEREO_TEST_AR0234_LUMA)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)
  find_package(Threads REQUIRED)
  foreach(target ar0234_luma_test ar0234_stock_test)
    add_executable(${target} ar0234_luma_test.cc)
    target_include_directories(${target} PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(${target} PRIVATE ${OpenCV_LIBS} Threads::Threads)
  endforeach()
  target_compile_definitions(ar0234_luma_test PRIVATE CYPERSTEREO_AR0234_HIGH_PRECISION_ISP=1)
  add_test(NAME ar0234_default_off COMMAND ar0234_stock_test)
  set_tests_properties(ar0234_default_off PROPERTIES ENVIRONMENT "CYPERSTEREO_AR0234_LUMA=1")
  add_test(NAME ar0234_luma COMMAND ar0234_luma_test)
  add_test(NAME ar0234_grid COMMAND ar0234_luma_test --grid)
  add_test(NAME ar0234_luma_disabled COMMAND ar0234_luma_test disabled)
  add_test(NAME ar0234_legacy COMMAND ar0234_luma_test disabled)
  set_tests_properties(ar0234_legacy PROPERTIES ENVIRONMENT "CYPERSTEREO_FAST_TONE=legacy")
  set_tests_properties(ar0234_luma ar0234_grid PROPERTIES ENVIRONMENT "CYPERSTEREO_AR0234_LUMA=1")
  set_tests_properties(ar0234_luma_disabled PROPERTIES ENVIRONMENT "CYPERSTEREO_AR0234_LUMA=0")
endif()

# Exercise the normal frame decoder with an in-memory XU endpoint.
# Keep the default suite usable on hosts without OpenCV.
option(CYPERSTEREO_TEST_ASYNC_IMU "Test IMU frame association after trigger pauses" OFF)
option(CYPERSTEREO_TEST_SC133 "Decode synthetic SC133HGS UVC frames without USB" OFF)
if(CYPERSTEREO_TEST_SC133)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)
  find_package(Threads REQUIRED)
  add_executable(sc133_frame_test sc133_frame_test.cc)
  target_include_directories(sc133_frame_test PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(sc133_frame_test PRIVATE ${OpenCV_LIBS} Threads::Threads)
  add_test(NAME sc133_frame COMMAND sc133_frame_test)
  set_tests_properties(sc133_frame PROPERTIES ENVIRONMENT "CYPERSTEREO_CAMERAS=0")
endif()
if(CYPERSTEREO_TEST_ASYNC_IMU)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)
  find_package(Threads REQUIRED)
  add_executable(async_imu_resume_test async_imu_resume_test.cc)
  target_include_directories(async_imu_resume_test PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(async_imu_resume_test PRIVATE ${OpenCV_LIBS} Threads::Threads)
  add_test(NAME async_imu_resume COMMAND async_imu_resume_test)
  set_tests_properties(async_imu_resume PROPERTIES TIMEOUT 90
    ENVIRONMENT "CYPERSTEREO_ASYNC_IMU=1;CYPERSTEREO_ASYNC_IMU_VERIFY=400")
endif()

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
