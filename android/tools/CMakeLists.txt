# Desktop build of the Android session core for testing with a real camera:
#   cmake -S android/tools -B build-probe [-DCYPERSTEREO_UVC_BACKEND=libusb]
#   cmake --build build-probe --config Release
cmake_minimum_required(VERSION 3.10)
project(cyper_session_probe CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

get_filename_component(_sdk "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(_cpp "${CMAKE_CURRENT_SOURCE_DIR}/../cyperstereo-sdk/src/main/cpp")

if(WIN32)
  set(OpenCV_DIR "C:/opencv3.4.16/opencv/build" CACHE PATH "OpenCV")
endif()
find_package(OpenCV REQUIRED)
if(MSVC)
  add_compile_options(/utf-8)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread")
endif()

include("${_sdk}/cmake/CyperstereoUvcBackend.cmake")
include("${_sdk}/cmake/CyperstereoIsp.cmake")
add_library(Cyperlib STATIC "${_sdk}/src/usb/uvc/uvc.h")
cyperstereo_add_uvc_backend(Cyperlib "${_sdk}")
cyperstereo_add_isp(Cyperlib "${_sdk}")

add_executable(session_probe session_probe.cc "${_cpp}/cyper_session.cc")
target_include_directories(session_probe PRIVATE "${_cpp}" "${_sdk}/src/usb/uvc")
target_link_libraries(session_probe Cyperlib ${OpenCV_LIBRARIES})
