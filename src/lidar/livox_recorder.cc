#include "livox_recorder.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#include <direct.h>
#else
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <sys/stat.h>
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#include "livox_lidar_api.h"
#include "livox_lidar_def.h"

namespace cyperstereo {

namespace {

constexpr int64_t kDefaultEpoch = 1577836800;  // 2020-01-01 00:00:00 UTC
constexpr double kFramePeriod = 0.1;           // MID360 10 Hz frames

void MakeDir(const std::string &path) {
#ifdef _WIN32
  _mkdir(path.c_str());
#else
  mkdir(path.c_str(), 0755);
#endif
}

std::vector<std::string> LocalIpv4() {
  std::vector<std::string> out;
#ifdef _WIN32
  ULONG size = 16 * 1024;
  std::vector<unsigned char> buf(size);
  auto *addrs = reinterpret_cast<IP_ADAPTER_ADDRESSES *>(buf.data());
  ULONG rc = GetAdaptersAddresses(AF_INET, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST |
                                               GAA_FLAG_SKIP_DNS_SERVER,
                                  nullptr, addrs, &size);
  if (rc == ERROR_BUFFER_OVERFLOW) {
    buf.resize(size);
    addrs = reinterpret_cast<IP_ADAPTER_ADDRESSES *>(buf.data());
    rc = GetAdaptersAddresses(AF_INET, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST |
                                           GAA_FLAG_SKIP_DNS_SERVER,
                              nullptr, addrs, &size);
  }
  if (rc != NO_ERROR) return out;
  for (auto *a = addrs; a; a = a->Next) {
    if (a->OperStatus != IfOperStatusUp) continue;
    for (auto *u = a->FirstUnicastAddress; u; u = u->Next) {
      char ip[INET_ADDRSTRLEN] = {};
      auto *sin = reinterpret_cast<sockaddr_in *>(u->Address.lpSockaddr);
      if (inet_ntop(AF_INET, &sin->sin_addr, ip, sizeof ip)) out.push_back(ip);
    }
  }
#else
  ifaddrs *list = nullptr;
  if (getifaddrs(&list) != 0) return out;
  for (ifaddrs *i = list; i; i = i->ifa_next) {
    if (!i->ifa_addr || i->ifa_addr->sa_family != AF_INET) continue;
    char ip[INET_ADDRSTRLEN] = {};
    auto *sin = reinterpret_cast<sockaddr_in *>(i->ifa_addr);
    if (inet_ntop(AF_INET, &sin->sin_addr, ip, sizeof ip)) out.push_back(ip);
  }
  freeifaddrs(list);
#endif
  return out;
}

std::string TempDir() {
#ifdef _WIN32
  const char *t = std::getenv("TEMP");
  return t ? std::string(t) + "\\" : std::string(".\\");
#else
  return "/tmp/";
#endif
}

// MID360 default ports; the host side uses the lidar port + 1.
std::string WriteMid360Config(const std::string &host_ip) {
  const std::string path = TempDir() + "cyperstereo_livox_mid360.json";
  std::ofstream f(path);
  f << "{\n  \"MID360\": {\n"
       "    \"lidar_net_info\": {\"cmd_data_port\": 56100, \"push_msg_port\": 56200,"
       " \"point_data_port\": 56300, \"imu_data_port\": 56400, \"log_data_port\": 56500},\n"
       "    \"host_net_info\": [{\"host_ip\": \"" << host_ip << "\", \"multicast_ip\": \"224.1.1.5\","
       " \"cmd_data_port\": 56101, \"push_msg_port\": 56201, \"point_data_port\": 56301,"
       " \"imu_data_port\": 56401, \"log_data_port\": 56501}]\n  }\n}\n";
  return f.good() ? path : std::string();
}

struct PointPacket {
  uint64_t ns;
  uint8_t time_type;
  uint32_t interval_100ns;
  uint8_t data_type;
  uint16_t dot_num;
  std::vector<uint8_t> data;
};

struct ImuPacket {
  uint64_t ns;
  uint8_t time_type;
  LivoxLidarImuRawPoint imu;
};

#pragma pack(push, 1)
struct PcdPoint {
  float x, y, z, intensity;
  uint8_t tag;
  double timestamp;
};
#pragma pack(pop)

const char *TimeTypeName(int t) {
  switch (t) {
    case 0: return "0 (not synced)";
    case 1: return "1 (PTP)";
    case 2: return "2 (GPS/PPS)";
    default: return "?";
  }
}

}  // namespace

struct LivoxRecorder::Impl {
  Options opt;
  int64_t epoch = kDefaultEpoch;
  bool sdk_started = false;

  std::mutex mu;
  std::condition_variable cv;
  std::deque<PointPacket> points;
  std::deque<ImuPacket> imus;
  bool stop = false;
  std::thread writer, status;

  std::atomic<uint64_t> point_pkts{0}, imu_pkts{0};
  std::atomic<uint64_t> last_ns{0};
  std::atomic<int> last_type{-1};
  std::atomic<double> camera_ts{0.0};
  std::mutex info_mu;
  std::string lidar_desc;

  // Offset estimate from host arrival times: per status window, the largest
  // (sensor_ts - host_rx) of each stream is its lowest-latency sample, so the
  // difference of the two maxima is the lidar-camera clock offset up to the
  // difference of their minimum transport latencies (a few ms).
  std::mutex rx_mu;
  double rx_max_lidar = -1e300, rx_max_camera = -1e300;
  std::ofstream sync_csv;

  static double HostNow() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  // Writer-thread state.
  bool dirs_made = false;
  int64_t frame_id = INT64_MIN;
  std::vector<PcdPoint> frame;
  uint64_t frame_first_ns = 0;
  int frame_type = -1;
  std::ofstream imu_csv, frames_csv;
  bool warned_unsynced = false;
  std::function<void(const std::vector<LivoxPointView> &)> on_point;
  std::function<void(const LivoxImuView &)> on_imu;

  void EmitPoints(uint64_t ns, int time_type, uint32_t interval_100ns, uint8_t data_type,
                  uint16_t dot_num, const uint8_t *raw) {
    if (!on_point) return;
    std::vector<LivoxPointView> views;
    views.reserve(dot_num);
    const double t0 = ToCameraTime(ns, time_type);
    const double step = dot_num ? interval_100ns * 1e-7 / dot_num : 0.0;
    for (uint16_t i = 0; i < dot_num; ++i) {
      LivoxPointView pt{};
      if (data_type == kLivoxLidarCartesianCoordinateHighData) {
        const auto &s = reinterpret_cast<const LivoxLidarCartesianHighRawPoint *>(raw)[i];
        pt.x = s.x * 1e-3f; pt.y = s.y * 1e-3f; pt.z = s.z * 1e-3f;
        pt.intensity = s.reflectivity; pt.tag = s.tag;
      } else {
        const auto &s = reinterpret_cast<const LivoxLidarCartesianLowRawPoint *>(raw)[i];
        pt.x = s.x * 1e-2f; pt.y = s.y * 1e-2f; pt.z = s.z * 1e-2f;
        pt.intensity = s.reflectivity; pt.tag = s.tag;
      }
      pt.timestamp = t0 + i * step;
      views.push_back(pt);
    }
    on_point(views);
  }

  double ToCameraTime(uint64_t ns, int type) const {
    if (type == 2) return static_cast<double>(static_cast<int64_t>(ns) - epoch * 1000000000LL) * 1e-9;
    return static_cast<double>(ns) * 1e-9;
  }

  static void OnPoint(uint32_t, const uint8_t, LivoxLidarEthernetPacket *p, void *ctx) {
    if (!p) return;
    auto *self = static_cast<Impl *>(ctx);
    uint64_t ns;
    std::memcpy(&ns, p->timestamp, 8);
    self->point_pkts++;
    self->last_ns = ns;
    self->last_type = p->time_type;
    {
      const double d = self->ToCameraTime(ns, p->time_type) - HostNow();
      std::lock_guard<std::mutex> lk(self->rx_mu);
      if (d > self->rx_max_lidar) self->rx_max_lidar = d;
    }
    const bool want_cb = static_cast<bool>(self->on_point);
    if (!self->opt.save && !want_cb) return;
    size_t point_size = p->data_type == kLivoxLidarCartesianCoordinateHighData
                            ? sizeof(LivoxLidarCartesianHighRawPoint)
                            : p->data_type == kLivoxLidarCartesianCoordinateLowData
                                  ? sizeof(LivoxLidarCartesianLowRawPoint)
                                  : 0;
    if (point_size == 0) return;
    if (want_cb)
      self->EmitPoints(ns, p->time_type, p->time_interval, p->data_type, p->dot_num, p->data);
    if (!self->opt.save) return;
    PointPacket pkt{ns, p->time_type, p->time_interval, p->data_type, p->dot_num, {}};
    pkt.data.assign(p->data, p->data + point_size * p->dot_num);
    {
      std::lock_guard<std::mutex> lk(self->mu);
      self->points.push_back(std::move(pkt));
    }
    self->cv.notify_one();
  }

  static void OnImu(uint32_t, const uint8_t, LivoxLidarEthernetPacket *p, void *ctx) {
    if (!p) return;
    auto *self = static_cast<Impl *>(ctx);
    self->imu_pkts++;
    uint64_t ns;
    std::memcpy(&ns, p->timestamp, 8);
    LivoxLidarImuRawPoint sample;
    std::memcpy(&sample, p->data, sizeof sample);
    if (self->on_imu) {
      LivoxImuView view;
      view.timestamp = self->ToCameraTime(ns, p->time_type);
      view.gyro_x = sample.gyro_x; view.gyro_y = sample.gyro_y; view.gyro_z = sample.gyro_z;
      view.acc_x = sample.acc_x * static_cast<float>(self->opt.gravity);
      view.acc_y = sample.acc_y * static_cast<float>(self->opt.gravity);
      view.acc_z = sample.acc_z * static_cast<float>(self->opt.gravity);
      self->on_imu(view);
    }
    if (!self->opt.save) return;
    ImuPacket pkt{};
    pkt.ns = ns;
    pkt.time_type = p->time_type;
    pkt.imu = sample;
    {
      std::lock_guard<std::mutex> lk(self->mu);
      self->imus.push_back(pkt);
    }
    self->cv.notify_one();
  }

  static void OnInfoChange(const uint32_t handle, const LivoxLidarInfo *info, void *ctx) {
    if (!info) return;
    auto *self = static_cast<Impl *>(ctx);
    in_addr a;
    a.s_addr = handle;
    char ip[INET_ADDRSTRLEN] = {};
    inet_ntop(AF_INET, &a, ip, sizeof ip);
    {
      std::lock_guard<std::mutex> lk(self->info_mu);
      self->lidar_desc = std::string("SN ") + info->sn + " @ " + ip;
    }
    std::cout << "[lidar] found " << info->sn << " at " << ip
              << (self->opt.save ? ", saving to ./lidar" : "") << std::endl;
    SetLivoxLidarWorkMode(handle, kLivoxLidarNormal, nullptr, nullptr);
  }

  void EnsureDirs() {
    if (dirs_made) return;
    const std::string root = opt.out_dir + "/lidar";
    MakeDir(root);
    MakeDir(root + "/points");
    imu_csv.open(root + "/imu.csv", std::ios::app);
    frames_csv.open(root + "/frames.csv", std::ios::app);
    imu_csv.setf(std::ios::fixed, std::ios::floatfield);
    frames_csv.setf(std::ios::fixed, std::ios::floatfield);
    dirs_made = true;
  }

  void FlushFrame() {
    if (frame_id == INT64_MIN || frame.empty()) return;
    const double start = frame_id * kFramePeriod;
    const std::string name = std::to_string(static_cast<int64_t>(start * 10000 + 0.5)) + ".pcd";
    std::ofstream f(opt.out_dir + "/lidar/points/" + name, std::ios::binary);
    f << "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
         "FIELDS x y z intensity tag timestamp\nSIZE 4 4 4 4 1 8\nTYPE F F F F U F\n"
         "COUNT 1 1 1 1 1 1\nWIDTH " << frame.size() << "\nHEIGHT 1\n"
         "VIEWPOINT 0 0 0 1 0 0 0\nPOINTS " << frame.size() << "\nDATA binary\n";
    f.write(reinterpret_cast<const char *>(frame.data()),
            static_cast<std::streamsize>(frame.size() * sizeof(PcdPoint)));
    frames_csv << std::setprecision(4) << name << "," << start << "," << frame_first_ns << ","
               << frame_type << "," << frame.size() << "\n";
    frames_csv.flush();
    frame.clear();
  }

  void WritePoints(const PointPacket &pkt) {
    EnsureDirs();
    if (pkt.time_type != 2 && !warned_unsynced) {
      std::cerr << "[lidar] WARN time_type " << TimeTypeName(pkt.time_type)
                << ": lidar is not PPS/GPRMC synced, raw lidar time is saved" << std::endl;
      warned_unsynced = true;
    }
    const double t0 = ToCameraTime(pkt.ns, pkt.time_type);
    const double step = pkt.dot_num ? pkt.interval_100ns * 1e-7 / pkt.dot_num : 0.0;
    for (uint16_t i = 0; i < pkt.dot_num; ++i) {
      PcdPoint pt{};
      if (pkt.data_type == kLivoxLidarCartesianCoordinateHighData) {
        const auto &s = reinterpret_cast<const LivoxLidarCartesianHighRawPoint *>(pkt.data.data())[i];
        if (s.x == 0 && s.y == 0 && s.z == 0) continue;
        pt.x = s.x * 1e-3f; pt.y = s.y * 1e-3f; pt.z = s.z * 1e-3f;
        pt.intensity = s.reflectivity; pt.tag = s.tag;
      } else {
        const auto &s = reinterpret_cast<const LivoxLidarCartesianLowRawPoint *>(pkt.data.data())[i];
        if (s.x == 0 && s.y == 0 && s.z == 0) continue;
        pt.x = s.x * 1e-2f; pt.y = s.y * 1e-2f; pt.z = s.z * 1e-2f;
        pt.intensity = s.reflectivity; pt.tag = s.tag;
      }
      pt.timestamp = t0 + i * step;
      const int64_t id = static_cast<int64_t>(std::floor(pt.timestamp / kFramePeriod));
      if (id != frame_id) {
        FlushFrame();
        frame_id = id;
        frame_first_ns = pkt.ns;
        frame_type = pkt.time_type;
      }
      frame.push_back(pt);
    }
  }

  void WriteImu(const ImuPacket &pkt) {
    EnsureDirs();
    const auto &m = pkt.imu;
    imu_csv << std::setprecision(6) << ToCameraTime(pkt.ns, pkt.time_type) << ","
            << m.gyro_x << "," << m.gyro_y << "," << m.gyro_z << ","
            << m.acc_x * opt.gravity << "," << m.acc_y * opt.gravity << ","
            << m.acc_z * opt.gravity << "\n";
  }

  void WriterLoop() {
    for (;;) {
      std::deque<PointPacket> p;
      std::deque<ImuPacket> m;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return stop || !points.empty() || !imus.empty(); });
        p.swap(points);
        m.swap(imus);
        if (stop && p.empty() && m.empty()) break;
      }
      for (const auto &x : m) WriteImu(x);
      for (const auto &x : p) WritePoints(x);
      if (!m.empty()) imu_csv.flush();
    }
    FlushFrame();
  }

  void StatusLoop() {
    uint64_t prev_pts = 0, prev_imu = 0;
    auto prev = std::chrono::steady_clock::now();
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mu);
        if (cv.wait_for(lk, std::chrono::duration<double>(opt.status_period_s),
                        [&] { return stop; }))
          return;
      }
      const auto now = std::chrono::steady_clock::now();
      const double dt = std::chrono::duration<double>(now - prev).count();
      prev = now;
      const uint64_t pts = point_pkts, imu = imu_pkts;
      std::string desc;
      {
        std::lock_guard<std::mutex> lk(info_mu);
        desc = lidar_desc;
      }
      if (desc.empty() && pts == 0) continue;  // no lidar on this network
      const int type = last_type;
      const double lidar_ts = ToCameraTime(last_ns, type);
      const double cam = camera_ts;
      double max_l, max_c;
      {
        std::lock_guard<std::mutex> lk(rx_mu);
        max_l = rx_max_lidar;
        max_c = rx_max_camera;
        rx_max_lidar = rx_max_camera = -1e300;
      }
      const bool have_offset = max_l > -1e299 && max_c > -1e299;
      const double offset = max_l - max_c;
      std::ostringstream s;
      s << std::fixed << std::setprecision(0) << "[lidar] " << desc << "  points "
        << (pts - prev_pts) / dt << " pkt/s  imu " << (imu - prev_imu) / dt
        << " Hz  time_type " << TimeTypeName(type) << std::setprecision(4)
        << "  lidar_ts " << lidar_ts;
      if (cam > 0) s << "  camera_ts " << cam;
      if (have_offset)
        s << "  lidar-camera offset " << std::showpos << std::setprecision(1)
          << offset * 1000 << std::noshowpos << " ms (host arrival estimate)";
      std::cout << s.str() << std::endl;
      if (opt.save && have_offset) {
        if (!sync_csv.is_open()) {
          MakeDir(opt.out_dir + "/lidar");
          sync_csv.open(opt.out_dir + "/lidar/sync.csv", std::ios::app);
          sync_csv.setf(std::ios::fixed, std::ios::floatfield);
        }
        sync_csv << std::setprecision(6) << lidar_ts << "," << cam << "," << type << ","
                 << offset << "\n";
        sync_csv.flush();
      }
      prev_pts = pts;
      prev_imu = imu;
    }
  }
};

LivoxRecorder::LivoxRecorder() : impl_(new Impl) {}

LivoxRecorder::~LivoxRecorder() {
  Stop();
  delete impl_;
}

void LivoxRecorder::SetPointCallback(
    std::function<void(const std::vector<LivoxPointView> &)> cb) {
  impl_->on_point = std::move(cb);
}

void LivoxRecorder::SetImuCallback(std::function<void(const LivoxImuView &)> cb) {
  impl_->on_imu = std::move(cb);
}

bool LivoxRecorder::Start(const Options &options) {
  Impl &d = *impl_;
  if (d.sdk_started) return true;
  d.opt = options;
  const char *enable = std::getenv("CYPERSTEREO_LIVOX");
  if (enable && std::string(enable) == "0") return false;
  if (const char *e = std::getenv("CYPERSTEREO_LIVOX_EPOCH")) d.epoch = std::atoll(e);

  std::string config;
  if (const char *c = std::getenv("CYPERSTEREO_LIVOX_CONFIG")) {
    config = c;
  } else {
    std::string host;
    if (const char *h = std::getenv("CYPERSTEREO_LIVOX_HOST_IP")) host = h;
    for (const auto &ip : LocalIpv4())
      if (host.empty() && ip.compare(0, 10, "192.168.1.") == 0) host = ip;
    if (host.empty()) {
      std::cout << "[lidar] no 192.168.1.x interface, lidar disabled "
                   "(set CYPERSTEREO_LIVOX_HOST_IP to override)" << std::endl;
      return false;
    }
    config = WriteMid360Config(host);
    if (config.empty()) return false;
    std::cout << "[lidar] listening for Livox MID360 on " << host << std::endl;
  }

  DisableLivoxSdkConsoleLogger();
  if (!LivoxLidarSdkInit(config.c_str())) {
    std::cerr << "[lidar] Livox SDK init failed (" << config << ")" << std::endl;
    LivoxLidarSdkUninit();
    return false;
  }
  d.stop = false;
  d.writer = std::thread([&d] { d.WriterLoop(); });
  if (d.opt.status_period_s > 0) d.status = std::thread([&d] { d.StatusLoop(); });
  SetLivoxLidarPointCloudCallBack(&Impl::OnPoint, &d);
  SetLivoxLidarImuDataCallback(&Impl::OnImu, &d);
  SetLivoxLidarInfoChangeCallback(&Impl::OnInfoChange, &d);
  d.sdk_started = true;
  return true;
}

void LivoxRecorder::Stop() {
  Impl &d = *impl_;
  if (!d.sdk_started) return;
  LivoxLidarSdkUninit();
  {
    std::lock_guard<std::mutex> lk(d.mu);
    d.stop = true;
  }
  d.cv.notify_all();
  if (d.writer.joinable()) d.writer.join();
  if (d.status.joinable()) d.status.join();
  d.sdk_started = false;
  if (d.dirs_made)
    std::cout << "[lidar] stopped: " << d.point_pkts << " point packets, " << d.imu_pkts
              << " IMU samples" << std::endl;
}

void LivoxRecorder::NoteCameraTime(double camera_ts) {
  Impl &d = *impl_;
  d.camera_ts = camera_ts;
  const double delta = camera_ts - Impl::HostNow();
  std::lock_guard<std::mutex> lk(d.rx_mu);
  if (delta > d.rx_max_camera) d.rx_max_camera = delta;
}

}  // namespace cyperstereo
