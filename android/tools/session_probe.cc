// Desktop check of android/cyperstereo-sdk/src/main/cpp/cyper_session.cc on
// the native backend (or libusb with -DCYPERSTEREO_UVC_BACKEND=libusb).
//
//   session_probe [--serial SN] [--seconds N] [--record-seconds R] [--rate HZ]
//                 [--format png|jpg] [--out DIR]
//
// Streams for N seconds (default 10), prints status once a second, writes the
// last preview to DIR/preview.png, one snapshot under DIR/snapshot and an
// R-second recording (default 5, started at t=2 s) under DIR/record. Exit code
// 0 only if frames, IMU, preview, snapshot and a complete recording arrived.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "cyper_session.h"
#include "device_select.h"

using namespace cyperstereo;

static size_t CountLines(const std::string &path) {
  std::ifstream in(path);
  size_t n = 0;
  for (std::string line; std::getline(in, line);) ++n;
  return n;
}

int main(int argc, char **argv) {
  std::string serial, out = ".", format = "jpg";
  int seconds = 10, record_seconds = 5;
  double rate = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--serial" && i + 1 < argc) serial = argv[++i];
    else if (arg == "--seconds" && i + 1 < argc) seconds = std::atoi(argv[++i]);
    else if (arg == "--record-seconds" && i + 1 < argc) record_seconds = std::atoi(argv[++i]);
    else if (arg == "--rate" && i + 1 < argc) rate = std::atof(argv[++i]);
    else if (arg == "--format" && i + 1 < argc) format = argv[++i];
    else if (arg == "--out" && i + 1 < argc) out = argv[++i];
    else {
      std::fprintf(stderr, "usage: session_probe [--serial SN] [--seconds N] [--record-seconds R] "
                           "[--rate HZ] [--format png|jpg] [--out DIR]\n");
      return 2;
    }
  }
  seconds = std::max(seconds, record_seconds + 3);
  std::shared_ptr<uvc::device> device;
  std::string error;
  if (!FindCyperstereoDeviceBySerial(serial, device, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 2;
  }
  client::Session session(device);
  client::SessionInfo info = session.info();
  std::printf("serial %s profile %s %dx%d@%d planes %d\n", info.serial.c_str(),
              info.profile.c_str(), info.frame_width, info.frame_height, info.fps, info.images);

  session.SetPreview(10, 1280);
  session.Start();
  const auto t0 = std::chrono::steady_clock::now();
  const std::string record_dir = out + "/record";
  client::PreviewFrame preview;
  uint64_t imu_total = 0;
  bool snapshot_ok = false, recorded = false;
  std::vector<client::ImuSample> imu;
  for (int tick = 1; tick <= seconds; ++tick) {
    while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(tick)) {
      session.WaitPreview(&preview, preview.sequence, 100);
      if (!session.error().empty()) break;
    }
    session.DrainImu(&imu);
    imu_total += imu.size();
    const client::SessionStatus s = session.Status();
    const client::RecordingStats r = session.Recording();
    std::printf("t=%2ds frames %llu host %.1f fps camera %d fps imu %zu (%d Hz) drops %d/%d "
                "meta-bad %llu preview #%llu | rec %s sets %llu written %llu dropped %llu "
                "pending %llu imu %llu\n",
                tick, static_cast<unsigned long long>(s.frames), s.host_fps, s.camera_fps,
                imu.size(), s.imu_rate_hz, s.image_drops, s.imu_drops,
                static_cast<unsigned long long>(s.meta_bad),
                static_cast<unsigned long long>(preview.sequence), r.active ? "on" : "off",
                static_cast<unsigned long long>(r.sets), static_cast<unsigned long long>(r.written),
                static_cast<unsigned long long>(r.dropped), static_cast<unsigned long long>(r.pending),
                static_cast<unsigned long long>(r.imu_rows));
    if (!session.error().empty()) break;
    if (tick == 1) session.RequestSnapshot(out + "/snapshot", "png");
    if (tick == 2) {
      if (session.StartRecording(record_dir, rate, format, &error)) recorded = true;
      else std::printf("StartRecording failed: %s\n", error.c_str());
    }
    if (tick == 2 + record_seconds) session.StopRecording();
    bool ok;
    std::string result;
    if (session.TakeSnapshotResult(&ok, &result)) {
      snapshot_ok = ok;
      std::printf("snapshot %s: %s\n", ok ? "queued" : "failed", result.c_str());
    }
  }
  const client::GnssFix gnss = session.LatestGnss();
  std::printf("GNSS %s\n", gnss.valid ? gnss.utc_time.c_str() : "no fix");
  session.Stop();  // flushes the write queue
  if (!session.error().empty()) std::fprintf(stderr, "session error: %s\n", session.error().c_str());

  if (preview.width > 0) {
    cv::Mat rgba(preview.height, preview.width, CV_8UC4, preview.rgba.data()), bgr;
    cv::cvtColor(rgba, bgr, cv::COLOR_RGBA2BGR);
    cv::imwrite(out + "/preview.png", bgr);
  }
  const client::RecordingStats r = session.Recording();
  const size_t imu_lines = CountLines(record_dir + "/imu/imu.csv");
  std::printf("recording: sets %llu written %llu dropped %llu failed %llu; imu.csv %zu rows "
              "(counted %llu)%s%s\n",
              static_cast<unsigned long long>(r.sets), static_cast<unsigned long long>(r.written),
              static_cast<unsigned long long>(r.dropped), static_cast<unsigned long long>(r.failed),
              imu_lines, static_cast<unsigned long long>(r.imu_rows),
              r.error.empty() ? "" : "; error: ", r.error.c_str());

  const client::SessionStatus s = session.Status();
  // Snapshot writes during the recording are counted in `written` too.
  const bool record_ok = recorded && r.sets > 0 && r.written >= r.sets && r.failed == 0 &&
                         imu_lines > 0 && imu_lines == r.imu_rows && r.error.empty();
  const size_t pps_lines = CountLines(record_dir + "/pps_sensor_time.csv");
  const bool pps_ok = pps_lines == 1 + r.sets + imu_lines &&
                      CountLines(out + "/snapshot/pps_sensor_time.csv") >= 2;
  std::printf("pps_sensor_time.csv %zu rows including header\n", pps_lines);
  const bool pass = pps_ok && s.frames > 0 && imu_total > 0 && preview.width > 0 && snapshot_ok &&
                    record_ok && session.error().empty();
  std::printf("%s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
