#ifndef CYPERSTEREO_PPS_SENSOR_TIME_H_
#define CYPERSTEREO_PPS_SENSOR_TIME_H_

#include "cyperstereo.h"
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <locale>
#include <string>

CYPERSTEREO_BEGIN_NAMESPACE

// Copy while holding FrameInfo::mtx. A valid device clock can still be
// unsynchronized. Never use a host or image timestamp for a missing IMU time.
struct PpsSample {
  double device_ts;
  int64_t ns;
  int status;
  bool valid, synced, locked;

  template <class Pps>
  static PpsSample Image(const Pps &p, double ts) {
    return {ts, p.image_time_ns, p.status, p.valid && p.has_image_time,
            p.synced, p.locked};
  }

  template <class Pps, class Imu>
  static PpsSample ImuAt(const Pps &p, const Imu &imu, int i) {
    const int64_t ns = imu.pps_time_ns[i];
    return {imu.imu_timestamp[i], ns, p.status, p.valid && ns != 0,
            p.synced, p.locked};
  }

  const char *Source() const {
    return !synced ? "pps_sensor_time/unsynced" :
           locked ? "pps_sensor_time/locked" : "pps_sensor_time/synced";
  }
};

// One writer per path. The image key is the actual filename stem (or ROS
// frame counter), independent of device timestamp rounding and wall time.
class PpsCsv {
 public:
  explicit PpsCsv(const std::string &path) {
    if (path.empty()) return;
    out_.imbue(std::locale::classic());
    out_.open(path, std::ios::binary | std::ios::app);
    out_.seekp(0, std::ios::end);
    if (out_.tellp() == 0)
      out_ << "kind,image_key,device_ts,pps_sensor_time_ns,valid,synced,locked,status\n";
    out_ << std::fixed << std::setprecision(4);
  }

  void Image(const std::string &key, const PpsSample &p) { Row("img", key, p); }
  void Imu(const PpsSample &p) { Row("imu", "", p); }

  template <class Pps, class ImuData>
  bool Frame(const std::string &key, double ts, const Pps &pps, const ImuData &imu) {
    Image(key, PpsSample::Image(pps, ts));
    for (int i = 0; i < imu.imu_count; ++i)
      Row("imu", key, PpsSample::ImuAt(pps, imu, i));
    return Flush();
  }

  bool Flush() { return out_.is_open() && out_.flush().good(); }

 private:
  void Row(const char *kind, const std::string &key, const PpsSample &p) {
    out_ << kind << ',' << key << ',' << p.device_ts << ',';
    if (p.valid) out_ << p.ns;
    out_ << ',' << int(p.valid) << ',' << int(p.synced) << ',' << int(p.locked)
         << ',' << p.status << '\n';
  }
  std::ofstream out_;
};

CYPERSTEREO_END_NAMESPACE
#endif
