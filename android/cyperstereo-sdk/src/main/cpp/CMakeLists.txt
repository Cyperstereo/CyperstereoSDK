# libcyperstereo.so for the Android AAR (arm64-v8a).
#   OpenCV_DIR         <OpenCV-android-sdk>/sdk/native/jni (OpenCV 4.x)
#   LIBUSB_SOURCE_DIR  libusb >= 1.0.23 source tree (libusb_wrap_sys_device)
cmake_minimum_required(VERSION 3.18)
project(cyperstereo_android CXX C)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(_sdk "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)
set(LIBUSB_SOURCE_DIR "" CACHE PATH "libusb source tree")
if(NOT EXISTS "${LIBUSB_SOURCE_DIR}/libusb/libusb.h")
  message(FATAL_ERROR "LIBUSB_SOURCE_DIR='${LIBUSB_SOURCE_DIR}' is not a libusb source tree "
                      "(see android/README.md)")
endif()

find_package(OpenCV REQUIRED core imgproc imgcodecs)
set(OpenCV_LIBRARIES ${OpenCV_LIBS})

set(_usb "${LIBUSB_SOURCE_DIR}/libusb")
add_library(usb-1.0 STATIC
    ${_usb}/core.c ${_usb}/descriptor.c ${_usb}/hotplug.c ${_usb}/io.c
    ${_usb}/strerror.c ${_usb}/sync.c
    ${_usb}/os/linux_usbfs.c ${_usb}/os/linux_netlink.c
    ${_usb}/os/events_posix.c ${_usb}/os/threads_posix.c)
target_include_directories(usb-1.0 PRIVATE "${LIBUSB_SOURCE_DIR}/android" "${_usb}/os"
                           PUBLIC "${_usb}")
target_compile_options(usb-1.0 PRIVATE -fvisibility=hidden -Wno-unused-parameter)
target_link_libraries(usb-1.0 PRIVATE log)

include("${_sdk}/cmake/CyperstereoUvcBackend.cmake")
include("${_sdk}/cmake/CyperstereoIsp.cmake")
# After the include: its set(CACHE) would drop these normal variables.
set(CYPERSTEREO_UVC_BACKEND libusb)
set(LIBUSB_INCLUDE_DIR "${_usb}")
set(LIBUSB_LIBRARY usb-1.0)

add_library(Cyperlib STATIC "${_sdk}/src/usb/uvc/uvc.h")
cyperstereo_add_uvc_backend(Cyperlib "${_sdk}")
cyperstereo_add_isp(Cyperlib "${_sdk}")
target_compile_options(Cyperlib PRIVATE -O3 -fno-fast-math -ffp-contract=off)

add_library(cyperstereo SHARED jni_bridge.cc cyper_session.cc)
target_include_directories(cyperstereo PRIVATE "${_sdk}/src/usb/uvc")
target_compile_options(cyperstereo PRIVATE -O3 -fno-fast-math -ffp-contract=off)
target_link_libraries(cyperstereo Cyperlib ${OpenCV_LIBS} android log)
target_link_options(cyperstereo PRIVATE -Wl,--gc-sections)
