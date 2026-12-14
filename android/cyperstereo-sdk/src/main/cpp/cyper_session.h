// Capture and recording session shared by the Android JNI bridge and the
// desktop probe. Depends only on the cyperstereo::uvc interface, so the same
// code runs on the libusb backend (Android) and the native desktop backends.
//
// Recordings use the cyper_stream layout:
//   <dir>/camN/<image_timestamp * 10000>.<png|jpg>   ISP output per plane
//   <dir>/pps_sensor_time.csv   image + IMU clock mapping (also for snapshots)
//   <dir>/imu/imu.csv     t,gx,gy,gz,ax,ay,az   (s, rad/s, m/s^2)
//   <dir>/gnss/gnss.csv   t,utc,lat,lon,alt,fix,sats,geoid,velocity,heading,hdop,vdop,pdop
#ifndef CYPERSTEREO_ANDROID_CYPER_SESSION_H_
#define CYPERSTEREO_ANDROID_CYPER_SESSION_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "uvc.h"

namespace cyperstereo {
namespace client {

struct SessionInfo {
  std::string serial, profile, name;
  int frame_width = 0, frame_height = 0, fps = 0;
  int cam_width = 0;
  int images = 0;  // planes shown by preview and saved by snapshots / recordings
};

struct ImuSample {
  double t, ax, ay, az, gx, gy, gz, temperature;  // s, m/s^2, rad/s, Celsius
};

struct GnssFix {
  bool valid = false;
  double timestamp = 0, latitude = 0, longitude = 0, altitude = 0;
  double velocity = 0, heading = 0, hdop = 0;
  int fix_type = 0, satellites = 0;
  std::string utc_time;
};

struct SessionStatus {
  uint64_t frames = 0;
  double host_fps = 0;    // since the previous Status() call
  int camera_fps = 0;     // rate stamped in the metadata row, 0 = unknown
  int imu_rate_hz = 0;
  int image_drops = 0, imu_drops = 0;
  uint64_t meta_bad = 0;
  double image_timestamp = 0;
  uint32_t hardware_version = 0, software_version = 0;
  double exposure_s[4]{}, gain[4]{}, temperature_c[4]{};
};

struct RecordingStats {
  bool active = false;
  std::string dir, error;     // error: why the last recording stopped early
  uint64_t sets = 0;          // frame sets queued for writing
  uint64_t written = 0;       // frame sets on disk
  uint64_t dropped = 0;       // ISP busy or write queue full
  uint64_t failed = 0;        // write errors
  uint64_t pending = 0;       // queued, not yet written
  uint64_t imu_rows = 0;
};

struct PreviewFrame {
  int width = 0, height = 0;
  uint64_t sequence = 0;
  std::vector<uint8_t> rgba;  // width * height * 4, tightly packed
};

class Session {
 public:
  // Picks the camera profile from the device serial / advertised sizes.
  explicit Session(std::shared_ptr<uvc::device> device);
  ~Session();
  Session(const Session &) = delete;
  Session &operator=(const Session &) = delete;

  // `images` is final after the first frame (six-image units report their
  // lane layout in the metadata).
  SessionInfo info() const;
  void Start();
  // Also ends a recording and waits until its queued images are written.
  void Stop();
  // Empty while healthy; otherwise the error that stopped the worker.
  std::string error() const;

  // Preview runs the ISP only at this rate and scales the grid to max_width.
  void SetPreview(double fps, int max_width);
  // -1 = grid of all planes, 0..images-1 = a single plane.
  void SetZoom(int slot);
  // Copies the newest preview newer than `after`; false on timeout or stop.
  bool WaitPreview(PreviewFrame *out, uint64_t after, int timeout_ms);

  void DrainImu(std::vector<ImuSample> *out);
  GnssFix LatestGnss();
  SessionStatus Status();

  // Saves the ISP output of the next frame under `dir` (recording layout,
  // images only).
  void RequestSnapshot(const std::string &dir, const std::string &format = "png");
  // True once a requested snapshot was queued or failed; *result is the
  // file stamp on success or the error text.
  bool TakeSnapshotResult(bool *ok, std::string *result);

  // rate_hz > 0: one frame set per 1/rate_hz seconds of image time.
  // rate_hz = 0: the samples/save_image_imu choice (every 2nd frame on
  // SmartSens-family boards, every 3rd otherwise). format: "png" or "jpg".
  bool StartRecording(const std::string &dir, double rate_hz, const std::string &format,
                      std::string *error);
  void StopRecording();
  RecordingStats Recording();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace client
}  // namespace cyperstereo

#endif  // CYPERSTEREO_ANDROID_CYPER_SESSION_H_
