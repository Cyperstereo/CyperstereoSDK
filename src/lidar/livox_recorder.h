// Optional Livox (MID360) receiver for the samples and the ROS 1 / ROS 2 nodes.
//
// Built only when CMake finds Livox-SDK2 (defines CYPERSTEREO_WITH_LIVOX);
// otherwise every call is a no-op, so the samples compile unchanged.
//
// Like GNSS, lidar output appears only when a lidar is actually present: the
// SDK is started when a local IPv4 address is on the lidar subnet, and the
// ./lidar directory is created on the first point/IMU packet.
//
// Time base: with the camera board's PPS + GPRMC wired to the lidar, the lidar
// reports GPS time (time_type 2) = 2020-01-01 00:00:00 + camera seconds, so
// lidar timestamps are written as  lidar_ns * 1e-9 - 1577836800  and compare
// directly with image/IMU timestamps.  Without sync (time_type 0) raw lidar
// time is written and a warning is printed.
//
// Environment:
//   CYPERSTEREO_LIVOX=0                 disable
//   CYPERSTEREO_LIVOX_HOST_IP=a.b.c.d   host address facing the lidar
//                                       (default: first local 192.168.1.x)
//   CYPERSTEREO_LIVOX_CONFIG=path.json  use a Livox-SDK2 config file as is
//   CYPERSTEREO_LIVOX_EPOCH=seconds     GPS-time epoch subtracted (1577836800)
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace cyperstereo {

// One saved or published point. timestamp is camera seconds when the lidar is
// GPS/PPS synced (time_type 2), otherwise raw lidar seconds.
struct LivoxPointView {
  float x, y, z, intensity;
  uint8_t tag;
  double timestamp;
};

struct LivoxImuView {
  double timestamp;
  float gyro_x, gyro_y, gyro_z;
  float acc_x, acc_y, acc_z;  // m/s^2, scaled by Options::gravity
};

class LivoxRecorder {
 public:
  struct Options {
    bool save = false;           // write ./lidar/{points/*.pcd,imu.csv,frames.csv}
    std::string out_dir = ".";
    double gravity = 9.80665;    // lidar IMU acc is in g; written as m/s^2
    double status_period_s = 2;  // console status line period (0 = off)
  };

#ifdef CYPERSTEREO_WITH_LIVOX
  LivoxRecorder();
  ~LivoxRecorder();
  // Install before Start. Both run on the Livox receive thread.
  void SetPointCallback(std::function<void(const std::vector<LivoxPointView> &)> cb);
  void SetImuCallback(std::function<void(const LivoxImuView &)> cb);
  // Returns true when the Livox SDK was started (a lidar may still be absent).
  bool Start(const Options &options);
  void Stop();
  // Latest camera image timestamp, used for the live lidar-camera offset.
  void NoteCameraTime(double camera_ts);

 private:
  struct Impl;
  Impl *impl_;
#else
  void SetPointCallback(std::function<void(const std::vector<LivoxPointView> &)>) {}
  void SetImuCallback(std::function<void(const LivoxImuView &)>) {}
  bool Start(const Options &) { return false; }
  void Stop() {}
  void NoteCameraTime(double) {}
#endif
};

}  // namespace cyperstereo
