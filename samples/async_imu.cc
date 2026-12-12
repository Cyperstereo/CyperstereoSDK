// Reads the asynchronous IMU stream (FX3 XU selector 10) without opening the
// video stream and prints a one-second summary; optionally writes every
// sample to a CSV file.  The FX3 sends samples only while some application
// streams video, from the stream's first frame on.
//   async_imu [seconds] [samples.csv]
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "../src/usb/uvc/cyperstereo_api.h"

namespace {
volatile std::sig_atomic_t g_stop = 0;
void OnSignal(int) { g_stop = 1; }
}  // namespace

int main(int argc, char **argv) {
  const int seconds = argc > 1 ? std::atoi(argv[1]) : 0;  // 0 = until Ctrl+C
  FILE *csv = nullptr;
  if (argc > 2) {
    csv = std::fopen(argv[2], "w");
    if (!csv) {
      std::cerr << "cannot write " << argv[2] << std::endl;
      return 1;
    }
    // pps_sec_lo / pps_sub: pps_sensor_time sec[7:0] and 0.1 us ticks
    // (PPS_GPRMC_IN bitstreams), empty otherwise.
    std::fprintf(csv, "sequence,timestamp,host_time,acc_x,acc_y,acc_z,"
                      "gyro_x,gyro_y,gyro_z,temperature,pps_sec_lo,pps_sub\n");
  }
  std::signal(SIGINT, OnSignal);

  std::shared_ptr<cyperstereo::uvc::device> device;
  if (!cyperstereo::FindCyperstereoDevices(device)) return 1;

  cyperstereo::AsyncImuReader reader(*device);
  std::string error;
  if (!reader.Open(&error)) {
    std::cerr << "[imu] " << error << std::endl;
    return 1;
  }

  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  std::mutex mutex;
  long count = 0;
  double last_ts = 0.0, max_step = 0.0;
  cyperstereo::AsyncImuSample last;
  reader.Start([&](const cyperstereo::AsyncImuSample &s) {
    std::lock_guard<std::mutex> lock(mutex);
    if (count > 0 && s.timestamp - last_ts > max_step)
      max_step = s.timestamp - last_ts;
    last_ts = s.timestamp;
    last = s;
    ++count;
    if (csv) {
      const double host =
          std::chrono::duration<double>(Clock::now() - t0).count();
      std::fprintf(csv, "%u,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f,",
                   s.sequence, s.timestamp, host, s.acc[0], s.acc[1],
                   s.acc[2], s.gyro[0], s.gyro[1], s.gyro[2], s.temperature);
      if (s.has_pps)
        std::fprintf(csv, "%u,%u\n", static_cast<unsigned>(s.pps_sec_lo),
                     static_cast<unsigned>(s.pps_sub));
      else
        std::fprintf(csv, ",\n");
    }
  });

  long reported = 0;
  for (int t = 1; !g_stop && reader.Running() && (seconds == 0 || t <= seconds);
       ++t) {
    std::this_thread::sleep_until(t0 + std::chrono::seconds(t));
    const auto st = reader.Status();
    std::lock_guard<std::mutex> lock(mutex);
    std::cout << std::fixed << std::setprecision(4) << "[imu] " << t
              << " s: " << count - reported << " Hz  ts=" << last.timestamp
              << "  max_step=" << max_step * 1000 << " ms  acc=("
              << last.acc[0] << "," << last.acc[1] << "," << last.acc[2]
              << ") g  gyro=(" << last.gyro[0] << "," << last.gyro[1] << ","
              << last.gyro[2] << ") rad/s  T=" << std::setprecision(1)
              << last.temperature;
    if (last.has_pps)
      std::cout << "  pps=.." << static_cast<unsigned>(last.pps_sec_lo) << "."
                << std::setw(7) << std::setfill('0') << last.pps_sub
                << std::setfill(' ');
    std::cout << "  lost=" << st.lost
              << " fpga_drops=" << st.fpga_drops
              << " ring_full=" << st.ring_full
              << " bad_hdr=" << st.bad_headers << " polls=" << st.polls
              << " spi=" << st.spi_read_ns << "ns/" << st.spi_pad_low << "+"
              << st.spi_pad_high
              << (st.link_up ? "" : "  FPGA NOT ANSWERING")
              << (st.open ? "" : "  waiting for the first video frame")
              << (st.paused ? "  PAUSED (FX3 upgrade)" : "") << std::endl;
    reported = count;
    max_step = 0.0;
  }
  if (!reader.Running()) std::cerr << "[imu] camera stopped answering" << std::endl;
  reader.Stop();
  if (csv) std::fclose(csv);
  return 0;
}
