cmake_minimum_required(VERSION 3.21)
project(Cyperstereo LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  enable_testing()
  add_executable(ios_capture_test ../tests/ios_capture_test.cc)
  add_test(NAME ios_capture_save COMMAND ios_capture_test)
  return()
endif()
enable_language(OBJCXX)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CYPER_BUNDLE_ID "com.cyperstereo.ios.capture" CACHE STRING "Set a unique signing identifier")
add_executable(Cyperstereo MACOSX_BUNDLE main.mm CYSource.mm CYSource.h Frame.hpp Recorder.hpp)
target_compile_options(Cyperstereo PRIVATE -fobjc-arc)
target_link_libraries(Cyperstereo PRIVATE "-framework UIKit" "-framework AVFoundation"
  "-framework Foundation" "-framework CoreMedia" "-framework CoreVideo" "-framework CoreGraphics")
set_target_properties(Cyperstereo PROPERTIES
  MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist"
  XCODE_GENERATE_SCHEME TRUE
  XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "${CYPER_BUNDLE_ID}"
  XCODE_ATTRIBUTE_TARGETED_DEVICE_FAMILY "2"
  XCODE_ATTRIBUTE_IPHONEOS_DEPLOYMENT_TARGET "17.0"
  XCODE_ATTRIBUTE_SUPPORTS_MACCATALYST NO
  XCODE_ATTRIBUTE_CODE_SIGN_STYLE "Automatic"
  XCODE_ATTRIBUTE_CLANG_ENABLE_OBJC_ARC YES)
