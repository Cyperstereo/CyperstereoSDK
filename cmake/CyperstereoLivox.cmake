# Optional Livox-SDK2 (Mid-360). cyperstereo_use_livox(<target> <sdk_root>)
# links src/lidar/livox_recorder.cc when the SDK is found and defines
# CYPERSTEREO_WITH_LIVOX for that target. Without the SDK the call is a no-op
# and the recorder header compiles as empty stubs.
#
# sdk_root is the CyperstereoSDK directory (the parent of samples/).
# LIVOX_SDK2_DIR may point at a built Livox-SDK2 tree. An installed SDK
# (headers in /usr/local/include, liblivox_lidar_sdk_static in /usr/local/lib)
# is used when the tree is not present.

function(cyperstereo_use_livox target sdk_root)
  if(NOT CYPERSTEREO_WITH_LIVOX OR CYPERSTEREO_LIVOX_MISSING)
    return()
  endif()
  if(NOT TARGET cyper_livox)
    find_path(LIVOX_SDK2_INCLUDE_DIR livox_lidar_api.h
      HINTS "${LIVOX_SDK2_DIR}/include" /usr/local/include /usr/include)
    find_library(LIVOX_SDK2_LIBRARY NAMES livox_lidar_sdk_static
      HINTS "${LIVOX_SDK2_DIR}/build/sdk_core/Release"
            "${LIVOX_SDK2_DIR}/build/sdk_core"
            /usr/local/lib /usr/lib)
    if(NOT LIVOX_SDK2_INCLUDE_DIR OR NOT LIVOX_SDK2_LIBRARY)
      message(STATUS "Livox lidar:      disabled (Livox-SDK2 not found; set LIVOX_SDK2_DIR)")
      set(CYPERSTEREO_LIVOX_MISSING TRUE PARENT_SCOPE)
      return()
    endif()
    add_library(cyper_livox STATIC "${sdk_root}/src/lidar/livox_recorder.cc")
    target_include_directories(cyper_livox PRIVATE "${LIVOX_SDK2_INCLUDE_DIR}")
    target_compile_definitions(cyper_livox PUBLIC CYPERSTEREO_WITH_LIVOX=1)
    target_link_libraries(cyper_livox PUBLIC "${LIVOX_SDK2_LIBRARY}")
    if(WIN32)
      target_link_libraries(cyper_livox PUBLIC ws2_32 iphlpapi)
    else()
      find_package(Threads REQUIRED)
      target_link_libraries(cyper_livox PUBLIC Threads::Threads)
    endif()
    message(STATUS "Livox lidar:      ${LIVOX_SDK2_LIBRARY}")
  endif()
  if(TARGET cyper_livox)
    target_link_libraries(${target} cyper_livox)
  endif()
endfunction()
