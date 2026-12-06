# Select the cyperstereo::uvc backend for a static library.
#
#   CYPERSTEREO_UVC_BACKEND=auto          Windows->wmf, Linux->v4l2,
#                                         Darwin->avfoundation, Android->libusb
#   CYPERSTEREO_UVC_BACKEND=libusb        user-space UVC (Android; Linux/macOS
#                                         comparison and diagnostic builds)
#
# libusb is located through pkg-config (libusb-1.0) or, for cross builds such
# as the Android NDK, LIBUSB_INCLUDE_DIR and LIBUSB_LIBRARY.
set(CYPERSTEREO_UVC_BACKEND "auto" CACHE STRING
    "UVC backend: auto|wmf|v4l2|avfoundation|libusb")
set_property(CACHE CYPERSTEREO_UVC_BACKEND PROPERTY STRINGS
    auto wmf v4l2 avfoundation libusb)
set(LIBUSB_INCLUDE_DIR "" CACHE PATH "Directory containing libusb.h")
set(LIBUSB_LIBRARY "" CACHE FILEPATH "libusb-1.0 library")

function(_cyperstereo_resolve_uvc_backend out_var)
  string(TOLOWER "${CYPERSTEREO_UVC_BACKEND}" _backend)
  if(_backend STREQUAL "auto")
    if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
      set(_backend wmf)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Android")
      set(_backend libusb)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
      set(_backend avfoundation)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      set(_backend v4l2)
    else()
      message(FATAL_ERROR "Unsupported OS '${CMAKE_SYSTEM_NAME}'")
    endif()
  endif()
  if(NOT _backend MATCHES "^(wmf|v4l2|avfoundation|libusb)$")
    message(FATAL_ERROR "Unknown CYPERSTEREO_UVC_BACKEND='${CYPERSTEREO_UVC_BACKEND}'")
  endif()
  if(_backend STREQUAL "wmf" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Windows")
    message(FATAL_ERROR "The wmf backend requires Windows")
  endif()
  if(_backend STREQUAL "v4l2" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "The v4l2 backend requires desktop/embedded Linux")
  endif()
  if(_backend STREQUAL "avfoundation" AND NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    message(FATAL_ERROR "The avfoundation backend requires macOS")
  endif()
  set(${out_var} ${_backend} PARENT_SCOPE)
endfunction()

function(_cyperstereo_link_libusb target)
  if(LIBUSB_INCLUDE_DIR AND LIBUSB_LIBRARY)
    target_include_directories(${target} PUBLIC "${LIBUSB_INCLUDE_DIR}")
    target_link_libraries(${target} PUBLIC "${LIBUSB_LIBRARY}")
    return()
  endif()
  find_package(PkgConfig QUIET)
  if(PKG_CONFIG_FOUND)
    pkg_check_modules(CYPER_LIBUSB QUIET libusb-1.0)
  endif()
  if(NOT CYPER_LIBUSB_FOUND)
    message(FATAL_ERROR
        "libusb-1.0 not found: install it (apt install libusb-1.0-0-dev, "
        "brew install libusb) or set LIBUSB_INCLUDE_DIR and LIBUSB_LIBRARY")
  endif()
  target_include_directories(${target} PUBLIC ${CYPER_LIBUSB_INCLUDE_DIRS})
  target_link_libraries(${target} PUBLIC ${CYPER_LIBUSB_LDFLAGS})
endfunction()

# Adds the backend sources to `target` and records the choice in
# CYPERSTEREO_UVC_BACKEND_SELECTED (parent scope).
function(cyperstereo_add_uvc_backend target sdk_root)
  get_filename_component(_uvc "${sdk_root}/src/usb/uvc" ABSOLUTE)
  _cyperstereo_resolve_uvc_backend(_backend)
  target_sources(${target} PRIVATE "${_uvc}/uvc.h" "${_uvc}/types.h")
  if(_backend STREQUAL "wmf")
    target_sources(${target} PRIVATE "${_uvc}/win/uvc-wmf.cc")
  elseif(_backend STREQUAL "v4l2")
    target_sources(${target} PRIVATE "${_uvc}/linux/uvc-v4l2.cc")
  elseif(_backend STREQUAL "libusb")
    target_sources(${target} PRIVATE "${_uvc}/libusb/uvc-libusb.cc")
    target_compile_definitions(${target} PUBLIC CYPERSTEREO_UVC_LIBUSB=1)
    _cyperstereo_link_libusb(${target})
  elseif(_backend STREQUAL "avfoundation")
    # Clang selects Objective-C++ from the .mm extension.
    target_sources(${target} PRIVATE "${_uvc}/macos/uvc-avfoundation.mm")
    set_source_files_properties("${_uvc}/macos/uvc-avfoundation.mm"
        PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-fobjc-arc")
    target_compile_definitions(${target} PUBLIC CYPERSTEREO_UVC_AVFOUNDATION=1)
    _cyperstereo_link_libusb(${target})
    target_link_libraries(${target} PUBLIC
        "-framework AVFoundation" "-framework CoreMedia"
        "-framework CoreVideo" "-framework IOKit" "-framework CoreFoundation"
        "-framework Foundation")
  endif()
  if(CMAKE_SYSTEM_NAME STREQUAL "Android")
    target_link_libraries(${target} PUBLIC log)
  endif()
  message(STATUS "UVC backend:      ${_backend}")
  set(CYPERSTEREO_UVC_BACKEND_SELECTED ${_backend} PARENT_SCOPE)
endfunction()
