# Use the identical SDK ISP implementation in samples, ROS1 and ROS2.
option(CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
       "Enable high-precision Bayer NR and luma processing for AR0234 FastBalanced" OFF)

function(cyperstereo_add_isp target sdk_root)
  get_filename_component(_sdk "${sdk_root}" ABSOLUTE)
  set(_isp "${_sdk}/src/ISP")
  if(NOT EXISTS "${_isp}/srcs/include/common/pipeline.h")
    message(FATAL_ERROR "Fast-ISP sources not found under '${_isp}'")
  endif()
  file(GLOB _modules "${_isp}/srcs/sources/modules/*.cpp")
  target_sources(${target} PRIVATE
    ${_modules}
    ${_isp}/srcs/sources/common/common.cpp
    ${_isp}/srcs/sources/common/frame.cpp
    ${_isp}/srcs/sources/common/modules.cpp
    ${_isp}/srcs/sources/common/pipeline.cpp
    ${_isp}/thirdparty/easylog/easylogging++.cc
    ${_sdk}/src/usb/uvc/fast_isp.cc)
  target_include_directories(${target}
    PRIVATE ${_isp}/srcs/include ${_isp}/thirdparty/easylog
    PUBLIC ${OpenCV_INCLUDE_DIRS})
  # Rockchip ISP backend (RK3576 ISP39, RK3588 ISP30); empty unless
  # CYPERSTEREO_RK3576 or CYPERSTEREO_RK3588 is defined.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(${target} PRIVATE ${_sdk}/src/usb/uvc/rk_hw_isp.cc)
    target_include_directories(${target} PRIVATE ${_sdk}/src/usb/uvc/rkisp)
  endif()
  target_compile_definitions(${target} PRIVATE
    ELPP_THREAD_SAFE ELPP_NO_DEFAULT_LOG_FILE)
  # The ISP entry points are inline in cyperstereo_api.h. All callers
  # linking Cyperlib must see the same definitions as the library.
  if(CYPERSTEREO_AR0234_HIGH_PRECISION_ISP)
    target_compile_definitions(${target} PUBLIC CYPERSTEREO_AR0234_HIGH_PRECISION_ISP=1)
  endif()
  if(MSVC)
    target_compile_definitions(${target} PUBLIC _CRT_SECURE_NO_WARNINGS)
  endif()
  target_link_libraries(${target} PUBLIC ${OpenCV_LIBRARIES})
endfunction()
