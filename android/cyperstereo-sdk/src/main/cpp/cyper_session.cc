#include "cyper_session.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "camera_output.h"
#include "pps_sensor_time.h"
#include "thread_priority.h"

namespace cyperstereo {
namespace client {
namespace {

constexpr double kGravity = 9.7887;  // same scale as cyper_stream
constexpr size_t kWriteQueue = 12;   // frame sets; a full queue drops and counts

using Clock = std::chrono::steady_clock;

bool MakeDir(const std::string &path) {
#ifdef _WIN32
  return _mkdir(path.c_str()) == 0 || errno == EEXIST;
#else
  return mkdir(path.c_str(), 0775) == 0 || errno == EEXIST;
#endif
}

bool MakeDirs(const std::string &path) {
  for (size_t i = 1; i < path.size(); ++i)
    if (path[i] == '/' || path[i] == '\\') MakeDir(path.substr(0, i));
  return MakeDir(path);
}

// The IMU batches and the two image workers may append to the same file.
// Never hold the camera or IMU lock while writing. Open per batch so that
// already queued images retain their original directory across stop/start.
std::mutex pps_file_mutex;
template <class Write>
bool AppendPps(const std::string &dir, const Write &write) {
  std::lock_guard<std::mutex> lock(pps_file_mutex);
  PpsCsv csv(dir + "/pps_sensor_time.csv");
  write(csv);
  return csv.Flush();
}

// Bounded image writer; Push never blocks the processing thread.
class ImageWriter {
 public:
  struct Files {
    std::vector<std::pair<std::string, cv::Mat>> images;
    std::string dir, stamp;
    PpsSample time{};
    std::vector<PpsSample> snapshot_imu;
  };

  ImageWriter() {
    for (int i = 0; i < 2; ++i) threads_.emplace_back([this] { Run(); });
  }
  ~ImageWriter() {
    {
      std::lock_guard<std::mutex> lock(mtx_);
      done_ = true;
    }
    con_.notify_all();
    for (auto &t : threads_) t.join();
  }
  bool Push(Files files) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (queue_.size() >= kWriteQueue) return false;
    queue_.push_back(std::move(files));
    con_.notify_one();
    return true;
  }
  // Waits until everything queued so far is on disk.
  void Flush() {
    std::unique_lock<std::mutex> lock(mtx_);
    idle_.wait(lock, [this] { return queue_.empty() && busy_ == 0; });
  }
  uint64_t written() const { return written_; }
  uint64_t failed() const { return failed_; }
  uint64_t pending() {
    std::lock_guard<std::mutex> lock(mtx_);
    return queue_.size() + busy_;
  }

 private:
  void Run() {
    const std::vector<int> png{cv::IMWRITE_PNG_COMPRESSION, 1};
    const std::vector<int> jpg{cv::IMWRITE_JPEG_QUALITY, 95};
    for (;;) {
      Files files;
      {
        std::unique_lock<std::mutex> lock(mtx_);
        con_.wait(lock, [this] { return done_ || !queue_.empty(); });
        if (queue_.empty()) return;
        files = std::move(queue_.front());
        queue_.pop_front();
        ++busy_;
      }
      bool ok = true;
      for (auto &f : files.images) {
        const bool is_jpg = f.first.size() > 4 &&
            f.first.compare(f.first.size() - 4, 4, ".jpg") == 0;
        try {
          ok = cv::imwrite(f.first, f.second, is_jpg ? jpg : png) && ok;
        } catch (const cv::Exception &) {
          ok = false;
        }
      }
      if (ok) {
        ok = AppendPps(files.dir, [&](PpsCsv &csv) {
          csv.Image(files.stamp, files.time);
          for (const auto &sample : files.snapshot_imu) csv.Imu(sample);
        });
      }
      if (ok) ++written_; else ++failed_;
      std::lock_guard<std::mutex> lock(mtx_);
      --busy_;
      if (queue_.empty() && busy_ == 0) idle_.notify_all();
    }
  }

  std::mutex mtx_;
  std::condition_variable con_, idle_;
  std::deque<Files> queue_;
  int busy_ = 0;
  bool done_ = false;
  std::atomic<uint64_t> written_{0}, failed_{0};
  std::vector<std::thread> threads_;
};

}  // namespace

// One frame handed from the capture thread to the processing thread.
struct ProcessJob {
  cv::Mat raw[4];
  RawTelemetrySnapshot telemetry;
  uint32_t hardware = 0, software = 0;
  std::array<double, 4> gain{};
  std::array<double, 2> c56_gain{};
  std::array<bool, 4> nr_done{};
  double timestamp = 0;
  PpsSample time{};
  std::vector<PpsSample> snapshot_imu;
  int images = 0;
  bool preview = false, snapshot = false, record = false;
  int preview_width = 0, zoom = -1;
  std::string snapshot_dir, snapshot_format, record_dir, record_format;
};

struct Session::Impl {
  std::shared_ptr<uvc::device> device;
  CameraProfile profile{kProfileM60};
  int process_cameras = 0;
  bool six_image = false, mono = false, smartsens = false;

  FrameInfo frame_info;
  std::thread capture, processor;
  std::atomic<bool> stop{false};
  bool streaming = false;
  ImageWriter writer;

  mutable std::mutex state_mtx;
  SessionInfo info;
  std::string error;
  double preview_fps = 15;
  int preview_width = 1280, zoom = -1;
  bool snapshot_pending = false, snapshot_done = false, snapshot_ok = false;
  std::string snapshot_dir, snapshot_format = "png", snapshot_result;
  bool recording = false;
  std::string record_dir, record_format = "png", record_error;
  double record_rate = 0;
  uint64_t record_generation = 0;
  SessionStatus status;
  GnssFix gnss;
  uint64_t frames_at_status = 0;
  Clock::time_point status_time = Clock::now();
  std::atomic<uint64_t> frames{0};
  std::atomic<uint64_t> record_sets{0}, record_dropped{0}, imu_rows{0};
  uint64_t written_at_start = 0, failed_at_start = 0;

  std::mutex job_mtx;
  std::condition_variable job_cv;
  ProcessJob job;
  bool job_ready = false;

  std::mutex preview_mtx;
  std::condition_variable preview_cv;
  PreviewFrame preview;

  std::mutex imu_mtx;
  struct RecordedImu {
    ImuSample sample;
    PpsSample time;
  };
  std::vector<ImuSample> imu;
  std::vector<RecordedImu> record_imu;
  std::atomic<bool> record_imu_active{false};
  double last_imu_ts = -1e300;

  void Fail(const std::string &text) {
    {
      std::lock_guard<std::mutex> lock(state_mtx);
      if (error.empty()) error = text;
    }
    stop = true;
    frame_info.con.notify_all();
    job_cv.notify_all();
    preview_cv.notify_all();
  }

  void CollectImu(const IMUStreamData &d, const PpsTimeStreamData &pps) {
    std::lock_guard<std::mutex> lock(imu_mtx);
    const bool rec = record_imu_active;
    for (int i = 0; i < d.imu_count; ++i) {
      if (d.imu_timestamp[i] <= last_imu_ts) continue;
      last_imu_ts = d.imu_timestamp[i];
      const ImuSample s{d.imu_timestamp[i], d.acc_x[i] * kGravity, d.acc_y[i] * kGravity,
                        d.acc_z[i] * kGravity, d.gyro_x[i], d.gyro_y[i], d.gyro_z[i],
                        d.temperature[i]};
      imu.push_back(s);
      if (rec) record_imu.push_back({s, PpsSample::ImuAt(pps, d, i)});
    }
    if (imu.size() > 20000) imu.erase(imu.begin(), imu.end() - 20000);
  }

  int ImageCount(uint32_t hardware, uint32_t software) const {
    if (!smartsens) return 2;
    const int lanes = std::min(process_cameras, 4);
    if (lanes >= 4 && IsSmartSensHalfResLaneLayout(six_image, static_cast<int>(hardware),
                                                   static_cast<int>(software))) {
      // Keep the existing two-full-image preview for S6/A6.
      return CameraOutputCount(info.serial, lanes) == 5 ? 5 : 2;
    }
    return lanes;
  }

  void StopRecordingWithError(const std::string &text) {
    std::lock_guard<std::mutex> lock(state_mtx);
    recording = false;
    record_error = text;
    record_imu_active = false;
  }

  // Never blocks on processing or disk: SetStreamData stalls the USB callback
  // while a published frame is still unconsumed.
  void CaptureLoop() {
    ApplyThreadPriority(ThreadRole::kWorker, "cyper-capture");
    auto last_preview = Clock::now() - std::chrono::hours(1);
    FILE *imu_csv = nullptr, *gnss_csv = nullptr;
    uint64_t files_generation = 0, capture_count = 0;
    double last_record_ts = -1e9;
    bool record_retry = false;
    std::string last_gnss_time;
    std::vector<RecordedImu> rows;
    std::string imu_dir;
    auto write_imu = [&] {
      if (!imu_csv) return;
      {
        std::lock_guard<std::mutex> lock(imu_mtx);
        rows.swap(record_imu);
        record_imu.clear();
      }
      for (const auto &row : rows) {
        const auto &r = row.sample;
        std::fprintf(imu_csv, "%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", r.t, r.gx, r.gy, r.gz,
                     r.ax, r.ay, r.az);
      }
      if (!rows.empty() && !AppendPps(imu_dir, [&](PpsCsv &csv) {
            for (const auto &row : rows) csv.Imu(row.time);
          }))
        StopRecordingWithError("cannot write " + imu_dir + "/pps_sensor_time.csv");
      imu_rows += rows.size();
      rows.clear();
    };
    auto close_files = [&](bool flush_imu) {
      if (flush_imu) write_imu();
      if (imu_csv) std::fclose(imu_csv);
      if (gnss_csv) std::fclose(gnss_csv);
      imu_csv = gnss_csv = nullptr;
    };

    while (!stop) {
      if (!WaitForCameraFrame(frame_info, [this] { return !stop.load(); })) break;
      ++frames;
      const auto now = Clock::now();
      bool preview_due, snapshot, rec;
      int width, zoom_slot;
      double rate;
      uint64_t generation;
      std::string shot_dir, shot_format, rec_dir, rec_format;
      {
        std::lock_guard<std::mutex> lock(state_mtx);
        preview_due = preview_fps > 0 &&
            now - last_preview >= std::chrono::duration<double>(0.95 / preview_fps);
        snapshot = snapshot_pending;
        width = preview_width;
        zoom_slot = zoom;
        shot_dir = snapshot_dir;
        shot_format = snapshot_format;
        rec = recording;
        rec_dir = record_dir;
        rec_format = record_format;
        rate = record_rate;
        generation = record_generation;
      }

      if (rec && files_generation != generation) {
        // StartRecording already moved the IMU buffer to the new recording.
        close_files(false);
        files_generation = generation;
        last_record_ts = -1e9;
        capture_count = 0;
        record_retry = false;
        last_gnss_time.clear();
        imu_dir = rec_dir;
        imu_csv = std::fopen((rec_dir + "/imu/imu.csv").c_str(), "a");
        gnss_csv = std::fopen((rec_dir + "/gnss/gnss.csv").c_str(), "a");
        if (!imu_csv || !gnss_csv) {
          close_files(false);
          StopRecordingWithError("cannot create " + rec_dir + "/imu/imu.csv or gnss/gnss.csv");
          rec = false;
        }
      }
      if (!rec && imu_csv) close_files(true);

      std::unique_lock<std::mutex> frame_lock(frame_info.mtx);
      FrameStreamData &fs = frame_info.framestream;
      SessionStatus s;
      s.camera_fps = fs.frame_rate;
      s.imu_rate_hz = fs.imu_rate_hz;
      s.image_drops = frame_info.image_drop_count;
      s.imu_drops = frame_info.imu_drop_count;
      s.meta_bad = frame_info.meta_bad_count;
      s.image_timestamp = fs.image_timestamp;
      s.hardware_version = fs.hardware_version;
      s.software_version = fs.software_version;
      for (int i = 0; i < 4; ++i) {
        s.exposure_s[i] = fs.exposure_time[i];
        s.gain[i] = fs.camera_gain[i];
        s.temperature_c[i] = fs.camera_temperature[i];
      }
      const GNSSStreamData g = fs.gnss;
      const int images = ImageCount(fs.hardware_version, fs.software_version);

      // A recording frame that met a busy ISP is retried on the next frame;
      // it is lost only if the next scheduled one arrives first.
      bool scheduled = false;
      if (rec && rate <= 0) {
        const int interval =
            IsSmartSensFamilyHardware(static_cast<int>(fs.hardware_version)) ? 2
            : (process_cameras >= 2 ? 3 : 0);
        scheduled = interval > 0 && capture_count++ % interval == 0;
      } else if (rec && !record_retry) {
        scheduled = fs.image_timestamp - last_record_ts >=
                    1.0 / rate - 0.5 / std::max(1, profile.fps);
      }
      if (scheduled && record_retry) ++record_dropped;
      if (!rec) record_retry = false;
      const bool record_due = rec && (scheduled || record_retry);

      bool handed = false;
      if (preview_due || snapshot || record_due) {
        std::lock_guard<std::mutex> lock(job_mtx);
        if (!job_ready) {
          cv::Mat *planes[4] = {&fs.left_image, &fs.right_image, &fs.left_front_image,
                                &fs.right_front_image};
          // S5 has five display slots but still only four USB planes.
          for (int i = 0; i < std::min(images, 4); ++i) cv::swap(*planes[i], job.raw[i]);
          job.c56_gain = {fs.c56_camera_gain[0], fs.c56_camera_gain[1]};
          job.telemetry = fs.raw_telemetry;
          job.hardware = fs.hardware_version;
          job.software = fs.software_version;
          for (int i = 0; i < 4; ++i) {
            job.gain[i] = fs.isp_camera_gain[i];
            job.nr_done[i] = fs.fpga_bayer_nr[i];
          }
          job.timestamp = fs.image_timestamp;
          job.time = PpsSample::Image(fs.pps, fs.image_timestamp);
          job.snapshot_imu.clear();
          if (snapshot) {
            for (int i = 0; i < fs.imu.imu_count; ++i)
              job.snapshot_imu.push_back(PpsSample::ImuAt(fs.pps, fs.imu, i));
          }
          job.images = images;
          job.preview = preview_due;
          job.snapshot = snapshot;
          job.record = record_due;
          job.preview_width = width;
          job.zoom = zoom_slot;
          job.snapshot_dir = shot_dir;
          job.snapshot_format = shot_format;
          job.record_dir = rec_dir;
          job.record_format = rec_format;
          job_ready = handed = true;
        }
      }
      const double image_ts = fs.image_timestamp;
      frame_lock.unlock();
      if (handed) job_cv.notify_one();
      if (handed && preview_due) last_preview = now;
      if (record_due) {
        if (handed) last_record_ts = image_ts;
        record_retry = !handed;
      }

      write_imu();
      if (gnss_csv && g.valid && !g.gnss_utc_time.empty() && g.gnss_utc_time != last_gnss_time) {
        std::fprintf(gnss_csv, "%.6f,%s,%.6f,%.6f,%.6f,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                     g.gnss_timestamp, g.gnss_utc_time.c_str(), g.latitude, g.longitude,
                     g.altitude, g.fix_type, g.satellites_used, g.gps_geoid_height, g.velocity,
                     g.heading, g.hdop, g.vdop, g.pdop);
        last_gnss_time = g.gnss_utc_time;
      }

      std::lock_guard<std::mutex> lock(state_mtx);
      if (s.camera_fps == 0) s.camera_fps = status.camera_fps;
      s.frames = status.frames;
      s.host_fps = status.host_fps;
      status = s;
      if (g.valid) {
        gnss.valid = true;
        gnss.timestamp = g.gnss_timestamp;
        gnss.utc_time = g.gnss_utc_time;
        gnss.latitude = g.latitude;
        gnss.longitude = g.longitude;
        gnss.altitude = g.altitude;
        gnss.velocity = g.velocity;
        gnss.heading = g.heading;
        gnss.hdop = g.hdop;
        gnss.fix_type = g.fix_type;
        gnss.satellites = g.satellites_used;
      }
      info.images = images;
      if (handed && snapshot) snapshot_pending = false;
    }
    close_files(true);
  }

  void ProcessLoop() {
    ApplyThreadPriority(ThreadRole::kWorker, "cyper-isp");
    IspProcessor isp(CameraBgrIspMode());
    IspProcessor half_isp(isp.mode());
    HalfResIspPlanes halves;
    cv::Mat color[6];
    uint64_t sequence = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(job_mtx);
        job_cv.wait(lock, [this] { return job_ready || stop.load(); });
        if (stop) return;
      }
      try {
        Process(isp, half_isp, halves, color, &sequence);
      } catch (const std::exception &e) {
        Fail(std::string("ISP: ") + e.what());
        return;
      }
      std::lock_guard<std::mutex> lock(job_mtx);
      job_ready = false;
    }
  }

  void Process(IspProcessor &isp, IspProcessor &half_isp, HalfResIspPlanes &planes,
               cv::Mat color[6], uint64_t *sequence) {
    const int n = job.images;
    const int full = n == 5 ? 2 : n;
    for (int i = 0; i < full; ++i) color[i].create(job.raw[i].size(), CV_8UC3);
    if (!smartsens || mono) {
      for (int i = 0; i < full; ++i) cv::cvtColor(job.raw[i], color[i], cv::COLOR_GRAY2BGR);
    } else {
      cv::Mat *raw[4] = {&job.raw[0], &job.raw[1], &job.raw[2], &job.raw[3]};
      cv::Mat *out[4] = {&color[0], &color[1], &color[2], &color[3]};
      ApplyBayerCameraIsp(isp, raw, out, full, job.hardware, job.software, job.gain,
                          job.nr_done, job.telemetry);
    }
    const cv::Mat *shown[5] = {&color[0], &color[1], &color[2], &color[3], &color[4]};
    if (n == 5) {
      cv::Mat half_raw[4];
      planes.Split(job.raw[2], job.raw[3], half_raw);
      cv::Mat *half = color + 2;
      if (mono) {
        for (int i = 0; i < 3; ++i) cv::cvtColor(half_raw[i], half[i], cv::COLOR_GRAY2BGR);
      } else {
        const auto meta = SelectSixImageHalves(job.hardware, job.software,
                                               job.gain.data(), job.c56_gain.data());
        const auto half_job = [&](int i) {
          half[i].create(half_raw[i].size(), CV_8UC3);
          return IspFrameJob(planes.IspRaw(half_raw, i), half[i], meta.name[i], meta.gain[i],
                             meta.bayer[i], false, {}, planes.NrGainScale(), planes.demosaic_first);
        };
        half_isp.ApplyParallel({half_job(0), half_job(1), half_job(2)});
      }
      OrientSixImageHalves(job.hardware, half_raw, half);
      const int *order = SixImageHalfOutputOrder(job.hardware);
      for (int i = 0; i < 3; ++i) shown[i + 2] = &half[order[i]];
    } else if (smartsens && n >= 4 && V16QuadShowsC3ThenC4(static_cast<int>(job.hardware), false))
      std::swap(shown[2], shown[3]);

    const std::string stamp = std::to_string(static_cast<int64_t>(job.timestamp * 10000));
    if (job.snapshot) {
      std::string result;
      const bool ok = Save(shown, n, job.snapshot_dir, job.snapshot_format, stamp, true, &result);
      std::lock_guard<std::mutex> lock(state_mtx);
      snapshot_done = true;
      snapshot_ok = ok;
      snapshot_result = result;
    }
    if (job.record) {
      std::string result;
      if (Save(shown, n, job.record_dir, job.record_format, stamp, false, &result)) ++record_sets;
      else ++record_dropped;
    }
    if (job.preview) Publish(shown, n, sequence);
  }

  // Queues one frame set; *result is the stamp or the reason it was not queued.
  bool Save(const cv::Mat *const shown[], int n, const std::string &dir,
            const std::string &format, const std::string &stamp, bool snapshot, std::string *result) {
    ImageWriter::Files files;
    files.dir = dir;
    files.stamp = stamp;
    files.time = job.time;
    if (snapshot) files.snapshot_imu = job.snapshot_imu;
    for (int i = 0; i < n; ++i) {
      const std::string sub = dir + "/cam" + std::to_string(i + 1);
      if (!MakeDirs(sub)) {
        *result = "cannot create " + sub;
        return false;
      }
      cv::Mat image;
      if (mono) cv::cvtColor(*shown[i], image, cv::COLOR_BGR2GRAY);
      else image = shown[i]->clone();
      files.images.emplace_back(sub + "/" + stamp + "." + format, image);
    }
    if (!writer.Push(std::move(files))) {
      *result = "write queue full (storage too slow)";
      return false;
    }
    *result = stamp;
    return true;
  }

  void Publish(const cv::Mat *const shown[], int n, uint64_t *sequence) {
    const bool single = job.zoom >= 0 && job.zoom < n;
    const int tiles = single ? 1 : n;
    const int cols = tiles == 1 ? 1 : 2;
    const int rows = (tiles + cols - 1) / cols;
    const int cam_w = shown[0]->cols, cam_h = shown[0]->rows;
    const double scale = std::min(1.0, job.preview_width / static_cast<double>(cols * cam_w));
    const int tile_w = std::max(2, static_cast<int>(cam_w * scale)) & ~1;
    const int tile_h = std::max(2, static_cast<int>(cam_h * scale)) & ~1;
    cv::Mat canvas(rows * tile_h, cols * tile_w, CV_8UC3, cv::Scalar::all(0));
    for (int t = 0; t < tiles; ++t) {
      const cv::Mat &src = *shown[single ? job.zoom : t];
      cv::Mat roi = canvas(cv::Rect((t % cols) * tile_w, (t / cols) * tile_h, tile_w, tile_h));
      cv::resize(src, roi, roi.size(), 0, 0, cv::INTER_AREA);
    }
    PreviewFrame frame;
    frame.width = canvas.cols;
    frame.height = canvas.rows;
    frame.rgba.resize(static_cast<size_t>(frame.width) * frame.height * 4);
    cv::Mat rgba(frame.height, frame.width, CV_8UC4, frame.rgba.data());
    cv::cvtColor(canvas, rgba, cv::COLOR_BGR2RGBA);
    frame.sequence = ++*sequence;
    {
      std::lock_guard<std::mutex> lock(preview_mtx);
      std::swap(preview, frame);
    }
    preview_cv.notify_all();
  }
};

Session::Session(std::shared_ptr<uvc::device> device) : impl_(new Impl) {
  if (!device) throw std::invalid_argument("no device");
  Impl &d = *impl_;
  d.device = device;
  d.info.serial = uvc::get_serial_number(*device);
  d.info.name = uvc::get_name(*device);
  d.profile = SelectProfile(d.info.serial, *device);
  d.frame_info.Init(d.profile);
  d.frame_info.framestream.serial_num = d.info.serial;
  d.process_cameras = SmartSensProcessedCameraCount(d.info.serial, d.profile.num_cameras);
  d.six_image = IsSixImageSerial(d.info.serial);
  d.mono = IsMonoSensorSerial(d.info.serial);
  d.smartsens = IsSmartSensProfile(d.profile);
  d.info.profile = d.profile.name;
  d.info.frame_width = d.profile.frame_width;
  d.info.frame_height = d.profile.frame_height;
  d.info.fps = d.profile.fps;
  d.info.cam_width = d.profile.cam_width;
  d.info.images = d.ImageCount(d.profile.hardware_version, d.profile.software_version);
  // Swapped with FrameStreamData planes, which SetStreamData fills in place.
  for (auto &plane : d.job.raw)
    plane.create(d.profile.frame_height, d.profile.cam_width, CV_8U);
}

Session::~Session() { Stop(); }

SessionInfo Session::info() const {
  std::lock_guard<std::mutex> lock(impl_->state_mtx);
  return impl_->info;
}

void Session::Start() {
  Impl &d = *impl_;
  if (d.streaming) return;
  d.stop = false;
  Impl *p = impl_.get();
  if (!d.frame_info.async_imu) EnableAsyncImu(d.frame_info, *d.device);
  uvc::set_device_mode(*d.device, d.profile.frame_width, d.profile.frame_height,
                       static_cast<int>(Format::YUYV), d.profile.fps,
                       [p](const void *data, std::function<void()> continuation) {
                         SetStreamData(p->frame_info, data, continuation);
                         std::lock_guard<std::mutex> lock(p->frame_info.mtx);
                         p->CollectImu(p->frame_info.framestream.imu, p->frame_info.framestream.pps);
                       });
  uvc::start_streaming(*d.device, 0);
  d.streaming = true;
  {
    std::lock_guard<std::mutex> lock(d.state_mtx);
    d.status_time = Clock::now();
    d.frames_at_status = d.frames;
  }
  d.processor = std::thread(&Impl::ProcessLoop, p);
  d.capture = std::thread(&Impl::CaptureLoop, p);
}

void Session::Stop() {
  Impl &d = *impl_;
  StopRecording();
  d.stop = true;
  d.frame_info.con.notify_all();
  d.job_cv.notify_all();
  d.preview_cv.notify_all();
  if (d.capture.joinable()) d.capture.join();
  if (d.processor.joinable()) d.processor.join();
  if (d.streaming) {
    d.streaming = false;
    uvc::stop_streaming(*d.device);
  }
  {
    std::lock_guard<std::mutex> lock(d.job_mtx);
    d.job_ready = false;
  }
  d.writer.Flush();
}

std::string Session::error() const {
  std::lock_guard<std::mutex> lock(impl_->state_mtx);
  return impl_->error;
}

void Session::SetPreview(double fps, int max_width) {
  std::lock_guard<std::mutex> lock(impl_->state_mtx);
  impl_->preview_fps = std::max(0.0, fps);
  impl_->preview_width = std::max(64, max_width);
}

void Session::SetZoom(int slot) {
  std::lock_guard<std::mutex> lock(impl_->state_mtx);
  impl_->zoom = slot;
}

bool Session::WaitPreview(PreviewFrame *out, uint64_t after, int timeout_ms) {
  Impl &d = *impl_;
  std::unique_lock<std::mutex> lock(d.preview_mtx);
  d.preview_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                        [&] { return d.preview.sequence > after || d.stop.load(); });
  if (d.preview.sequence <= after) return false;
  *out = d.preview;
  return true;
}

void Session::DrainImu(std::vector<ImuSample> *out) {
  std::lock_guard<std::mutex> lock(impl_->imu_mtx);
  out->swap(impl_->imu);
  impl_->imu.clear();
}

GnssFix Session::LatestGnss() {
  std::lock_guard<std::mutex> lock(impl_->state_mtx);
  return impl_->gnss;
}

SessionStatus Session::Status() {
  Impl &d = *impl_;
  std::lock_guard<std::mutex> lock(d.state_mtx);
  const auto now = Clock::now();
  const uint64_t frames = d.frames;
  const double elapsed = std::chrono::duration<double>(now - d.status_time).count();
  if (elapsed > 0.2) {
    d.status.host_fps = (frames - d.frames_at_status) / elapsed;
    d.frames_at_status = frames;
    d.status_time = now;
  }
  d.status.frames = frames;
  return d.status;
}

void Session::RequestSnapshot(const std::string &dir, const std::string &format) {
  std::lock_guard<std::mutex> lock(impl_->state_mtx);
  impl_->snapshot_dir = dir;
  impl_->snapshot_format = format == "jpg" ? "jpg" : "png";
  impl_->snapshot_pending = true;
  impl_->snapshot_done = false;
}

bool Session::TakeSnapshotResult(bool *ok, std::string *result) {
  std::lock_guard<std::mutex> lock(impl_->state_mtx);
  if (!impl_->snapshot_done) return false;
  impl_->snapshot_done = false;
  *ok = impl_->snapshot_ok;
  *result = impl_->snapshot_result;
  return true;
}

bool Session::StartRecording(const std::string &dir, double rate_hz, const std::string &format,
                             std::string *error) {
  Impl &d = *impl_;
  if (format != "png" && format != "jpg") {
    if (error) *error = "format must be png or jpg";
    return false;
  }
  if (!MakeDirs(dir + "/imu") || !MakeDirs(dir + "/gnss")) {
    if (error) *error = "cannot create " + dir;
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(d.imu_mtx);
    d.record_imu.clear();
    d.record_imu_active = true;
  }
  std::lock_guard<std::mutex> lock(d.state_mtx);
  d.recording = true;
  d.record_dir = dir;
  d.record_format = format;
  d.record_rate = rate_hz > 0 ? std::max(0.1, rate_hz) : 0.0;
  d.record_error.clear();
  ++d.record_generation;
  d.record_sets = 0;
  d.record_dropped = 0;
  d.imu_rows = 0;
  d.written_at_start = d.writer.written();
  d.failed_at_start = d.writer.failed();
  return true;
}

void Session::StopRecording() {
  Impl &d = *impl_;
  d.record_imu_active = false;
  std::lock_guard<std::mutex> lock(d.state_mtx);
  d.recording = false;
}

RecordingStats Session::Recording() {
  Impl &d = *impl_;
  RecordingStats r;
  {
    std::lock_guard<std::mutex> lock(d.state_mtx);
    r.active = d.recording;
    r.dir = d.record_dir;
    r.error = d.record_error;
    r.written = d.writer.written() - d.written_at_start;
    r.failed = d.writer.failed() - d.failed_at_start;
  }
  r.sets = d.record_sets;
  r.dropped = d.record_dropped;
  r.pending = d.writer.pending();
  r.imu_rows = d.imu_rows;
  return r;
}

}  // namespace client
}  // namespace cyperstereo
