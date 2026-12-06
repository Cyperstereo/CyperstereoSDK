#ifndef CYPERSTEREO_DEVICE_SELECT_H_
#define CYPERSTEREO_DEVICE_SELECT_H_

#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "uvc.h"

CYPERSTEREO_BEGIN_NAMESPACE

// Non-interactive counterpart of FindCyperstereoDevices() for GUIs, helper
// processes and mobile apps, which cannot prompt on stdin. An empty serial
// selects the only attached camera and fails when several are attached.
inline bool FindCyperstereoDeviceBySerial(
    const std::string &serial, std::shared_ptr<uvc::device> &out,
    std::string *error = nullptr) {
  auto fail = [error](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  auto context = uvc::create_context();
  std::vector<std::shared_ptr<uvc::device>> cameras;
  for (auto &&device : uvc::query_devices(context)) {
    if (uvc::get_vendor_id(*device) == Cyperstereo_VID)
      cameras.push_back(device);
  }
  if (cameras.empty()) return fail("no Cyperstereo camera attached");
  if (serial.empty()) {
    if (cameras.size() > 1)
      return fail(std::to_string(cameras.size()) +
                  " Cyperstereo cameras attached; select one by serial");
    out = cameras.front();
    return true;
  }
  for (auto &&device : cameras) {
    if (uvc::get_serial_number(*device) == serial) {
      out = device;
      return true;
    }
  }
  return fail("no Cyperstereo camera with serial " + serial);
}

CYPERSTEREO_END_NAMESPACE

#endif  // CYPERSTEREO_DEVICE_SELECT_H_
