// Copyright 2018 Slightech Co., Ltd. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#ifndef CYPERSTEREO_UVC_H_
#define CYPERSTEREO_UVC_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "types.h"



#define Cyperstereo_VID 0x04B4
#define Cyperstereo_PID 0x00F9

CYPERSTEREO_BEGIN_NAMESPACE

namespace uvc {

typedef enum pu_query {
  PU_QUERY_SET,  // Set the value of a control
  PU_QUERY_GET,  // Get the value of a control
  PU_QUERY_LAST
} pu_query;

struct  guid {
  uint32_t data1;
  uint16_t data2, data3;
  uint8_t data4[8];
};

// Extension Unit
struct  xu {
  uint8_t unit;
  int node;
  guid id;
};

typedef enum xu_query {
  XU_QUERY_SET,  // Set current value of the control
  XU_QUERY_GET,  // Get current value of the control
  XU_QUERY_MIN,  // Get min value of the control
  XU_QUERY_MAX,  // Get max value of the control
  XU_QUERY_DEF,  // Get default value of the control
  XU_QUERY_LAST
} xu_query;

struct context;  // Opaque type representing access to the underlying UVC
                 // implementation
struct device;   // Opaque type representing access to a specific UVC device

// Enumerate devices
 std::shared_ptr<context> create_context();
 std::vector<std::shared_ptr<device>> query_devices(
    std::shared_ptr<context> context);

#if defined(CYPERSTEREO_UVC_LIBUSB)
// Wrap an already opened usbfs file descriptor (Android:
// UsbDeviceConnection.getFileDescriptor()). The caller keeps ownership of the
// descriptor and must close it only after the device has been destroyed.
// Returns nullptr when the descriptor is not a UVC camera.
 std::shared_ptr<device> open_device_from_fd(
    std::shared_ptr<context> context, intptr_t sys_fd);
#endif

// Static device properties
 std::string get_name(const device &device);
 int get_vendor_id(const device &device);
 int get_product_id(const device &device);

 std::string get_video_name(const device &device);

 // USB device serial number (empty string if unavailable).
 std::string get_serial_number(const device &device);

 // True if the device advertises the given frame size under any pixel format.
 // Used to pick MT9V034 vs SmartSens when no USB serial is burned.
 bool has_frame_size(const device &device, int width, int height);

// Access PU (Processing Unit) controls
inline bool is_pu_control(Option option) {
  return option >= Option::GAIN && option <= Option::CONTRAST;
}
 bool pu_control_range(
    const device &device, Option option, int32_t *min, int32_t *max,
    int32_t *def);
 bool pu_control_query(
    const device &device, Option option, pu_query query, int32_t *value);

// Access XU (Extension Unit) controls
 bool xu_control_range(
    const device &device, const xu &xu, uint8_t selector, uint8_t id,
    int32_t *min, int32_t *max, int32_t *def);
 bool xu_control_query(  // XU_QUERY_SET, XU_QUERY_GET
    const device &device, const xu &xu, uint8_t selector, xu_query query,
    uint16_t size, uint8_t *data);

// Control streaming
typedef std::function<void(const void *frame,
    std::function<void()> continuation)> video_channel_callback;

 void set_device_mode(
    device &device, int width, int height, int fourcc, int fps,  // NOLINT
    video_channel_callback callback);
 void start_streaming(device &device, int num_transfer_bufs);  // NOLINT
 void stop_streaming(device &device);                          // NOLINT

}  // namespace uvc

CYPERSTEREO_END_NAMESPACE

#endif  // CYPERSTEREO_UVC_H_
