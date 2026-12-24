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
#include <chrono>
#include <csignal>
#include <condition_variable>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <mutex>
#include "string"
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <queue>
#include <array>
#include <condition_variable>
#include <thread>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif
#include "../src/usb/uvc/camera_output.h"
#include "../src/usb/uvc/six_camera_isp.h"
#include "../src/usb/uvc/pps_sensor_time.h"
#include "../src/usb/uvc/hdr_isp.h"
#include "../src/usb/uvc/tic_toc.h"
#include "../src/usb/uvc/thread_priority.h"
#include "../src/lidar/livox_recorder.h"


const double g = 9.7887;

CYPERSTEREO_USE_NAMESPACE

struct ImuRecord {
  PpsSample time;
  std::array<double, 6> values;
};
std::queue<ImuRecord> IMU;
struct ImageRecord {
  PpsSample time;
  uint32_t hardware_version;
  uint32_t software_version;
  std::array<double, 4> camera_gain{};
  std::array<double, 2> c56_gain{};  // six-camera C5/C6 AE gain
  int process_cameras{0};
  std::vector<cv::Mat> images;
  std::array<bool, 4> fpga_bayer_nr{};
  RawTelemetrySnapshot raw_telemetry{};
  bool recycle_raw = false;
  Mt9Ae mt9{};
};
std::queue<ImageRecord> IMAGE;
std::queue<std::vector<cv::Mat>> RECYCLED_RAW;  // guarded by m_buf; at most 8 sets
struct GnssRecord {
  double gnss_timestamp;
  std::string gnss_utc_time;
  double latitude;
  double longitude;
  double altitude;
  int fix_type;
  int satellites_used;
  double gps_geoid_height;
  double velocity;
  double heading;
  double hdop;
  double vdop;
  double pdop;
};
std::queue<GnssRecord> GNSS;
std::mutex m_buf;
std::condition_variable con;
bool capture_finished = false;  // guarded by m_buf
static volatile std::sig_atomic_t stop_requested = 0;
extern "C" void save_stop_handler(int) { stop_requested = 1; }
void GetData(std::queue<ImuRecord> &imu_data, std::queue<ImageRecord> &image_data, std::queue<GnssRecord> &gnss_data);
void DataFlow(int output_count, bool sc133_mono);
bool pps_error = false;  // read by main only after joining DataFlow
void InputIMAGE(const PpsSample &time, uint32_t hardware_version,
                uint32_t software_version,
                const std::array<double, 4> &camera_gain,
                const std::array<double, 2> &c56_gain,
                const std::array<bool, 4> &fpga_bayer_nr,
                 const RawTelemetrySnapshot &raw_telemetry,
                int process_cameras,
                std::vector<cv::Mat>& images, const Mt9Ae &mt9);
void InputIMU(const PpsSample &time, double gyro_x, double gyro_y, double gyro_z, double acc_x, double acc_y, double acc_z);
void InputGNSS(const cyperstereo::GNSSStreamData &gnss);

int main(int argc, char *argv[]) {
  // We parallelise the per-camera work ourselves, so disable OpenCV's internal
  // threading to avoid oversubscribing the cores.
  cv::setNumThreads(1);
  // Raise the main (capture) thread to real-time priority, just below the poll
  // and worker threads. All priorities are configured in thread_priority.h.
  cyperstereo::ApplyThreadPriority(cyperstereo::ThreadRole::kMain, "main");
  std::shared_ptr<cyperstereo::uvc::device> cyperstereo_device{nullptr};
  if (!cyperstereo::FindCyperstereoDevices(cyperstereo_device)) {
    return 1;
  }
  cyperstereo::FrameInfo frame_info{};
  // The USB serial number is a static device property, so read it once and use
  // it (or, when unset, the advertised UVC size) to auto-select the camera
  // profile (MT9V034, SC136HGS or AR0234) before starting the stream.
  const std::string serial_num =
      cyperstereo::uvc::get_serial_number(*cyperstereo_device);
  const cyperstereo::CameraProfile &profile =
      cyperstereo::SelectProfile(serial_num, *cyperstereo_device);
  frame_info.Init(profile);
  frame_info.framestream.serial_num = serial_num;
  const int num_cameras = profile.num_cameras;
  const int process_cameras =
      cyperstereo::SmartSensProcessedCameraCount(serial_num, num_cameras);
  const int output_count = cyperstereo::CameraOutputCount(serial_num, num_cameras);
  const auto make_dir = [](const std::string &dir) {
#ifdef _WIN32
    _mkdir(dir.c_str());
#else
    mkdir(dir.c_str(), 0755);
#endif
  };
  make_dir("imu");
  make_dir("gnss");
  for (int i = 1; i <= output_count; ++i)
    make_dir("cam" + std::to_string(i));
  std::cout << "camera: " << profile.name << "  serial: "
            << (serial_num.empty() ? "(none)" : serial_num) << "  "
            << profile.frame_width << "x" << profile.frame_height << "@"
            << profile.fps << "  cameras: "
            << output_count;
  if (process_cameras == 1 && num_cameras > 1)
    std::cout << "  process: C1 only (S1 color SKU)";
  else if (process_cameras == 3 && num_cameras > 3)
    std::cout << "  show: C1/C2/C4";
  std::cout << std::endl;
  const bool is_bayer = cyperstereo::IsSmartSensProfile(profile);
  cyperstereo::EnableAsyncImu(frame_info, *cyperstereo_device);
  cyperstereo::uvc::set_device_mode(
      *cyperstereo_device, profile.frame_width, profile.frame_height,
      static_cast<int>(cyperstereo::Format::YUYV), profile.fps,
      [&frame_info](const void *data, std::function<void()> continuation) {
        cyperstereo::SetStreamData(frame_info, data, continuation);
      });
  cyperstereo::uvc::start_streaming(*cyperstereo_device, 0);

  // A Livox lidar on the network is saved to ./lidar alongside cam*/imu/gnss.
  cyperstereo::LivoxRecorder lidar;
  cyperstereo::LivoxRecorder::Options lidar_options;
  lidar_options.save = true;
  lidar_options.gravity = g;
  lidar.Start(lidar_options);

  // Persistent per-camera buffers, swapped with the framestream planes under
  // the lock (O(1), like capture_image_imu) so the USB poll thread is never
  // blocked while we copy pixels. The unused planes stay allocated but idle for
  // the 2-camera (MT9V034) profile.
  cv::Mat left_image(profile.frame_height, profile.cam_width, CV_8U);
  cv::Mat right_image(profile.frame_height, profile.cam_width, CV_8U);
  cv::Mat left_front_image(profile.frame_height, profile.cam_width, CV_8U);
  cv::Mat right_front_image(profile.frame_height, profile.cam_width, CV_8U);

  std::signal(SIGINT, save_stop_handler);
  std::signal(SIGTERM, save_stop_handler);
  // --seconds N: stop by itself after N seconds (same clean shutdown as Ctrl+C).
  double record_seconds = 0;
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--seconds") record_seconds = std::atof(argv[i + 1]);
  const auto record_start = std::chrono::steady_clock::now();
  std::thread data_flow{DataFlow, output_count,
      cyperstereo::IsSc133Serial(serial_num) && cyperstereo::IsMonoSensorSerial(serial_num)};
  while (!stop_requested) {
    if (record_seconds > 0 &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - record_start).count() >=
            record_seconds)
      break;
    if (!WaitForCameraFrame(frame_info, [] { return !stop_requested; })) break;

    double image_timestamp = 0.0;
    RawTelemetrySnapshot raw_telemetry;
    uint32_t hardware_version = 0;
    uint32_t software_version = 0;
    std::array<double, 4> camera_gain{};
    std::array<double, 2> c56_gain{};
    std::array<bool, 4> fpga_bayer_nr{};
    cyperstereo::IMUStreamData imu_data{};
    PpsTimeStreamData pps{};
    Mt9Ae mt9;
    cyperstereo::GNSSStreamData gnss_data{};

    {
      std::lock_guard<std::mutex> lock(frame_info.mtx);
      image_timestamp = frame_info.framestream.image_timestamp;
      raw_telemetry = frame_info.framestream.raw_telemetry;
      hardware_version = frame_info.framestream.hardware_version;
      software_version = frame_info.framestream.software_version;
      cv::swap(frame_info.framestream.left_image, left_image);
      if (process_cameras >= 2)
        cv::swap(frame_info.framestream.right_image, right_image);
      if (process_cameras >= 3)
        cv::swap(frame_info.framestream.left_front_image, left_front_image);
      if (process_cameras >= 4)
        cv::swap(frame_info.framestream.right_front_image, right_front_image);
      if (is_bayer) {
        for (int i = 0; i < process_cameras; ++i) {
          camera_gain[i] = frame_info.framestream.isp_camera_gain[i];
          fpga_bayer_nr[i] = frame_info.framestream.fpga_bayer_nr[i];
        }
        for (int c = 0; c < 2; ++c)
          c56_gain[c] = frame_info.framestream.c56_camera_gain[c];
      }
      imu_data = frame_info.framestream.imu;
      pps = frame_info.framestream.pps;
      mt9 = frame_info.framestream.mt9_ae;
      gnss_data = frame_info.framestream.gnss;
    }
    lidar.NoteCameraTime(image_timestamp);

    std::vector<cv::Mat> images;
    images.push_back(left_image);
    if (process_cameras >= 2)
      images.push_back(right_image);
    if (process_cameras >= 3)
      images.push_back(left_front_image);
    if (process_cameras >= 4)
      images.push_back(right_front_image);
    InputIMAGE(PpsSample::Image(pps, image_timestamp), hardware_version, software_version,
               camera_gain, c56_gain, fpga_bayer_nr, raw_telemetry, process_cameras,
               images, mt9);
    // Selected AR0234 planes now belong to the save queue. Give capture the
    // recycled/empty planes before the next swap; it must never overwrite an
    // input still being read by the ISP. Skipped frames retain their buffers.
    cv::swap(left_image, images[0]);
    if (process_cameras >= 2) cv::swap(right_image, images[1]);
    if (process_cameras >= 3) cv::swap(left_front_image, images[2]);
    if (process_cameras >= 4) cv::swap(right_front_image, images[3]);
    for (int i = 0; i < imu_data.imu_count; ++i) {
      InputIMU(PpsSample::ImuAt(pps, imu_data, i), imu_data.gyro_x[i], imu_data.gyro_y[i],
               imu_data.gyro_z[i], imu_data.acc_x[i], imu_data.acc_y[i],
               imu_data.acc_z[i]);
    }
    static std::string last_gnss_time;
    if (!gnss_data.gnss_utc_time.empty() && gnss_data.valid == true &&
        gnss_data.gnss_utc_time != last_gnss_time) {
      InputGNSS(gnss_data);
      last_gnss_time = gnss_data.gnss_utc_time;
    }
  }
  cyperstereo::uvc::stop_streaming(*cyperstereo_device);
  lidar.Stop();
  {
    std::lock_guard<std::mutex> lock(m_buf);
    capture_finished = true;
  }
  con.notify_one();
  data_flow.join();  // drain queued images/IMU before exiting
  
  return pps_error ? 1 : 0;
}

void InputIMU(const PpsSample &time, double gyro_x, double gyro_y, double gyro_z, double acc_x, double acc_y, double acc_z) {
    m_buf.lock();
    std::array<double, 6> imu_data{gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z};
    IMU.push({time, imu_data});
    m_buf.unlock();
    con.notify_one();
}

void InputGNSS(const cyperstereo::GNSSStreamData &gnss) {
    std::lock_guard<std::mutex> lk(m_buf);
    GnssRecord record;
    record.gnss_timestamp = gnss.gnss_timestamp;
    record.gnss_utc_time = gnss.gnss_utc_time;
    record.latitude = gnss.latitude;
    record.longitude = gnss.longitude;
    record.altitude = gnss.altitude;
    record.fix_type = gnss.fix_type;
    record.satellites_used = gnss.satellites_used;
    record.gps_geoid_height = gnss.gps_geoid_height;
    record.velocity = gnss.velocity;
    record.heading = gnss.heading;
    record.hdop = gnss.hdop;
    record.vdop = gnss.vdop;
    record.pdop = gnss.pdop;
    GNSS.push(record);
    con.notify_one();
}


void InputIMAGE(const PpsSample &time, uint32_t hardware_version,
                 uint32_t software_version,
                 const std::array<double, 4> &camera_gain,
                 const std::array<double, 2> &c56_gain,
                 const std::array<bool, 4> &fpga_bayer_nr,
                 const RawTelemetrySnapshot &raw_telemetry,
                 int process_cameras,
                 std::vector<cv::Mat>& images, const Mt9Ae &mt9) {
    // SC136 / AR0234 are saved at the sensor frame rate, which is 30 Hz on
    // the quad firmware. MT9V034 keeps the historical one-frame-in-three
    // selection. The decision is made before copying RAW. IMU and GNSS are
    // queued separately.
    const int n = process_cameras > 0 ? process_cameras : static_cast<int>(images.size());
    const bool one_ok = n >= 1 && !images.empty() && !images[0].empty();
    const bool two_ok = n >= 2 && images.size() >= 2 && one_ok && !images[1].empty();
    const bool bayer = IsSmartSensFamilyHardware(static_cast<int>(hardware_version));
    static uint64_t capture_count = 0;  // single capture-thread producer
    const int interval = bayer && one_ok ? 1 : (two_ok ? 3 : 0);
    if (interval == 0 || capture_count++ % interval != 0) return;
    ImageRecord record{
        time, hardware_version, software_version, camera_gain,
        c56_gain, process_cameras, {}, fpga_bayer_nr, raw_telemetry};
    record.mt9 = mt9;
    record.recycle_raw = IsAr0234FamilyHardware(static_cast<int>(hardware_version)) &&
        !FastEnvTruthy("CYPERSTEREO_SAVE_COPY_RAW");
    if (record.recycle_raw) {
      record.images.swap(images);
      {
        std::lock_guard<std::mutex> lock(m_buf);
        if (!RECYCLED_RAW.empty()) {
          images.swap(RECYCLED_RAW.front());
          RECYCLED_RAW.pop();
        }
      }
      images.resize(record.images.size());
      // create() is allocation-free when a returned plane already matches.
      for (size_t i=0;i<images.size();++i)
        images[i].create(record.images[i].size(),record.images[i].type());
    } else {
      record.images.reserve(images.size());
      for (const auto &img : images) record.images.push_back(img.clone());
    }
    {
      std::lock_guard<std::mutex> lock(m_buf);
      IMAGE.push(std::move(record));
    }
    con.notify_one();
}

void DataFlow(int output_count, bool sc133_mono) {
  // This thread does the heavy per-camera work (WB + demosaic + PNG encode),
  // so run it at real-time worker priority (configured in thread_priority.h).
  cyperstereo::ApplyThreadPriority(cyperstereo::ThreadRole::kWorker, "dataflow");


  // Pre-allocated demosaic output buffers for the 4-camera (SmartSens) path,
  // reused every processed frame to avoid reallocating on the hot path. Sized
  // lazily on first use so the same binary works for either camera profile.
  cv::Mat left_color, right_color, left_front_color, right_front_color;
  const bool use_fast_balanced = FastBalancedIspEnabled();
  IspProcessor isp(use_fast_balanced ? IspMode::kFastBalancedBgr888
                                   : IspMode::kQualityReferenceBgr888);
  // Six-image firmware (S6/A6 serial): the four half images of lanes 2/3 keep
  // their own AWB/exposure state, separate from the full-width C1/C2.
  IspProcessor half_isp(isp.mode());
  std::unique_ptr<SixCameraIspProcessor> six_isp;
  const bool use_six_scheduler = use_fast_balanced &&
      !FastEnvTruthy("CYPERSTEREO_DISABLE_SIX_CAMERA_ISP");
  cv::Mat half_raw[4], half_color[4];
  HalfResIspPlanes half_planes;
  bool half_res_announced = false;
  std::cout << "ISP mode: "
            << (use_fast_balanced ? "fast-balanced" : "quality-reference")
            << std::endl;
  if (use_fast_balanced) {
    std::cout << "Fast ISP: gamma="
              << (FastBalancedGammaEnabled() ? "on" : "off")
              << " hue_guard="
              << (FastBalancedHueGuardEnabled() ? "on" : "off")
              << " bayer_nr="
              << (FastBalancedBayerNrEnabled() ? "adaptive>=3x" : "off")
              << " demosaic="
              << FastBalancedDemosaicName()
              << " saturation=" << IspSaturation() << std::endl;
  }
  PpsCsv pps_csv("pps_sensor_time.csv");
  std::ofstream ae;
  while (true) {
      std::queue<ImuRecord> imu_data;
      std::queue<ImageRecord> image_data;
      std::queue<GnssRecord> gnss_data;
      std::unique_lock<std::mutex> lk(m_buf);
      con.wait(lk, [&] {
        GetData(imu_data, image_data, gnss_data);
        return capture_finished || !imu_data.empty() || !image_data.empty() || !gnss_data.empty();});
      if (capture_finished && imu_data.empty() && image_data.empty() && gnss_data.empty()) break;
      lk.unlock();
      while (!imu_data.empty()) {
        double imu_timestamp = imu_data.front().time.device_ts;
        double gyro_x = imu_data.front().values[0];
        double gyro_y = imu_data.front().values[1];
        double gyro_z = imu_data.front().values[2];
        double acc_x = imu_data.front().values[3];
        double acc_y = imu_data.front().values[4];
        double acc_z = imu_data.front().values[5];
        std::cout.setf(std::ios::fixed, std::ios::floatfield);
        std::cout.precision(6);
       // std::cout << "imu_timestamp " << imu_timestamp << " " << gyro_x << " "<< gyro_y << " "<< gyro_z << " " << acc_x << " "<< acc_y << " " << acc_z << std::endl;
        std::ofstream foutC("./imu/imu.csv", std::ios::app);
        foutC.setf(std::ios::fixed, std::ios::floatfield);
        foutC.precision(4);
        foutC << imu_timestamp << ",";
        foutC.precision(6);
        foutC << gyro_x << ","
            << gyro_y << ","
            << gyro_z << ","
            << acc_x * g << ","
            << acc_y * g << ","
            << acc_z * g
            << std::endl;
        if (foutC) pps_csv.Imu(imu_data.front().time);
        foutC.close();
        imu_data.pop();
      }
      while (!gnss_data.empty()) {
        const auto &record = gnss_data.front();
        std::ofstream foutG("./gnss/gnss.csv", std::ios::app);
        foutG.setf(std::ios::fixed, std::ios::floatfield);
        foutG.precision(6);
        foutG << record.gnss_timestamp << ","
              << record.gnss_utc_time << ","
              << record.latitude << ","
              << record.longitude << ","
              << record.altitude << ","
              << record.fix_type << ","
              << record.satellites_used << ","
              << record.gps_geoid_height << ","
              << record.velocity << ","
              << record.heading << ","
              << record.hdop << ","
              << record.vdop << ","
              << record.pdop
              << std::endl;
        foutG.close();
        gnss_data.pop();
      }
      while (!image_data.empty()) {
        const ImageRecord &record = image_data.front();
        const std::string image_key = std::to_string(
            static_cast<int64_t>(record.time.device_ts * 10000));
        const std::string image_name = image_key + ".png";
        const std::vector<cv::Mat> &imgs = record.images;
        const size_t n = imgs.size();
        // SC136HGS S0/S1/S2 and AR0234: RAW Bayer -> white balance + demosaic, save as
        // colour. S1 processes and writes only C1. MT9V034 remains monochrome
        // and is saved as-is.
        const int process_n = record.process_cameras > 0
                                  ? record.process_cameras
                                  : static_cast<int>(n);
        const bool four_ok =
            process_n >= 4 && n >= 4 && !imgs[0].empty() &&
            !imgs[1].empty() && !imgs[2].empty() && !imgs[3].empty();
        const bool two_ok =
            process_n >= 2 && n >= 2 && !imgs[0].empty() && !imgs[1].empty();
        const bool three_ok =
            process_n >= 3 && n >= 3 && two_ok && !imgs[2].empty();
        const bool one_ok = process_n >= 1 && n >= 1 && !imgs[0].empty();
        const bool is_bayer =
            IsSmartSensFamilyHardware(static_cast<int>(record.hardware_version));
        // Six-image: lanes 2/3 are NOT full-width C4/C3 but four horizontally
        // binned images (V1.6: C3h|C4h, C5h|C6h; default board: C1h|C2h,
        // C3h|C4h).
        const bool half_res_lanes = four_ok &&
            IsSmartSensHalfResLaneLayout(
                output_count > 4,
                static_cast<int>(record.hardware_version),
                static_cast<int>(record.software_version));
        const int half_count = half_res_lanes ? output_count - 2 : 0;
        const SixImageHalves halves = SelectSixImageHalves(
            record.hardware_version, record.software_version,
            record.camera_gain.data(), record.c56_gain.data());
        // V1.6 halves C3..C6 go to ./cam3..6. On the default board ./cam1 and
        // ./cam2 already hold the full C1/C2, so the halves go to ./camNh.
        const bool v16_halves = halves.camera[0] == 3;
        std::string half_dirs[4];
        for (int i = 0; i < half_count; ++i)
          half_dirs[i] = "./cam" + std::to_string(halves.camera[i]) +
                         (v16_halves ? "/" : "h/");
        if (half_res_lanes && !half_res_announced) {
          if (!v16_halves) {
            for (int i = 0; i < half_count; ++i) {
#ifdef _WIN32
              _mkdir(half_dirs[i].c_str());
#else
              mkdir(half_dirs[i].c_str(), 0755);
#endif
            }
          }
          std::cout << "[half-res] " << record.hardware_version << "/"
                    << record.software_version << " " << output_count << "-image "
                    << (IsAr0234FamilyHardware(static_cast<int>(record.hardware_version))
                            ? "AR0234" : IsSc133FamilyHardware(record.hardware_version) ? "SC133HGS" : "SC136HGS")
                    << " " << SmartSensHalfResWidth(imgs[2].cols) << "x"
                    << SmartSensHalfResHeight(imgs[2].rows);
          for (int i = 0; i < half_count; ++i)
            std::cout << " C" << halves.camera[i] << "h -> " << half_dirs[i];
          std::cout << std::endl;
          half_res_announced = true;
        }
        bool saved = false;
        if (is_bayer && one_ok) {
          {  // The producer has already selected the frame.
            cv::Mat left_image = imgs[0];
            cv::Mat right_image = two_ok ? imgs[1] : cv::Mat{};
            cv::Mat left_front_image = three_ok ? imgs[2] : cv::Mat{};
            cv::Mat right_front_image = four_ok ? imgs[3] : cv::Mat{};
            
            // Run the selected ISP pipeline; fast-balanced is the default.
            cv::Mat *raws[4] = {&left_image, &right_image,
                               &left_front_image, &right_front_image};
            cv::Mat *colors[4] = {&left_color, &right_color,
                                 &left_front_color, &right_front_color};
            const int active =
                half_res_lanes ? 2 : (four_ok ? 4 : (three_ok ? 3 : (two_ok ? 2 : 1)));
            if (sc133_mono) {
              if (!four_ok) { image_data.pop(); continue; }
              RenderSc133Mono(record.hardware_version, half_res_lanes, raws, colors, half_raw, half_color);
            } else if (!half_res_lanes) {
              ApplyBayerCameraIsp(isp, raws, colors, active,
                  record.hardware_version, record.software_version,
                  record.camera_gain, record.fpga_bayer_nr, record.raw_telemetry);
            } else {
              half_planes.Split(imgs[2], imgs[3], half_raw);
              const uint32_t hw = record.hardware_version;
              const uint32_t sw = record.software_version;
              const double half_nr = half_planes.NrGainScale();
              const bool half_tall = half_planes.demosaic_first;
              cv::Mat &hr0 = half_planes.IspRaw(half_raw, 0), &hc0 = half_color[0];
              cv::Mat &hr1 = half_planes.IspRaw(half_raw, 1), &hc1 = half_color[1];
              cv::Mat &hr2 = half_planes.IspRaw(half_raw, 2), &hc2 = half_color[2];
              cv::Mat &hr3 = half_planes.IspRaw(half_raw, 3), &hc3 = half_color[3];
              const IspFrameJob jobs[] = {
                {left_image,left_color,"cam1",record.camera_gain[0],SelectDeliveredPlaneBayer(hw,sw, 0, IsAr0234FpgaOriented(record.raw_telemetry)),record.fpga_bayer_nr[0],record.raw_telemetry.RegionForPlane(0)},
                {right_image,right_color,"cam2",record.camera_gain[1],SelectDeliveredPlaneBayer(hw,sw, 1, IsAr0234FpgaOriented(record.raw_telemetry)),record.fpga_bayer_nr[1],record.raw_telemetry.RegionForPlane(1)},
                {hr0,hc0,halves.name[0],halves.gain[0],halves.bayer[0], false, {}, half_nr, half_tall},
                {hr1,hc1,halves.name[1],halves.gain[1],halves.bayer[1], false, {}, half_nr, half_tall},
                {hr2,hc2,halves.name[2],halves.gain[2],halves.bayer[2], false, {}, half_nr, half_tall},
                {hr3,hc3,halves.name[3],halves.gain[3],halves.bayer[3], false, {}, half_nr, half_tall}};
              // RK3576 runs the six images as one ISP39 batch; the CPU ISP
              // runs them where there is no hardware ISP or it does not take
              // the batch.
              const bool on_hardware =
                  isp.ApplyHardwareWith(jobs, 2, half_isp, jobs + 2, half_count);
              const bool six = output_count == 6 && use_six_scheduler &&
                  IsAr0234FamilyHardware(static_cast<int>(hw));
              if (!on_hardware && six) {
                if (!six_isp) six_isp.reset(new SixCameraIspProcessor());
                six_isp->Apply(jobs);
              } else if (!on_hardware) {
                isp.ApplyParallel(jobs, 2);
                half_isp.ApplyParallel(jobs + 2, half_count);
              }
              OrientSixImageHalves(hw, half_raw, half_color,
                                   IsAr0234FpgaOriented(record.raw_telemetry));
            }
            std::thread t2;
            if (two_ok) {
              t2 = std::thread([&] {
                cv::imwrite("./cam2/" + image_name, VisibleCameraImage(right_color, record.hardware_version));
              });
            }
            std::thread th[4];
            if (half_res_lanes) {
              for (int i = 0; i < half_count; ++i) {
                th[i] = std::thread([&, i] {
                  cv::imwrite(half_dirs[i] + image_name, half_color[i]);
                });
              }
            } else if (four_ok) {
              // Full-resolution quad: lanes 2/3 are C3/C4 and already ISP'd
              // into left_front_color / right_front_color.
              th[0] = std::thread([&] {
                cv::imwrite("./cam3/" + image_name, VisibleCameraImage(left_front_color, record.hardware_version));
              });
              th[1] = std::thread([&] {
                cv::imwrite("./cam4/" + image_name, VisibleCameraImage(right_front_color, record.hardware_version));
              });
            } else if (three_ok) {
              th[0] = std::thread([&] {
                cv::imwrite("./cam3/" + image_name, VisibleCameraImage(left_front_color, record.hardware_version));
              });
            }
            saved = cv::imwrite("./cam1/" + image_name, VisibleCameraImage(left_color, record.hardware_version));
            if (t2.joinable()) t2.join();
            for (auto &t : th)
              if (t.joinable()) t.join();

          }

        } else if (two_ok) {
          {  // The producer has already selected the frame.
            // MT9V034 is monochrome: save the two raw planes directly.
            saved = cv::imwrite("./cam1/" + image_name, imgs[0]);
            cv::imwrite("./cam2/" + image_name, imgs[1]);
          }

        }
        if (saved)
          pps_csv.Image(image_key, record.time);
        if (saved && record.mt9.present) {
          const auto &a = record.mt9;
          if (!ae.is_open()) {
            std::ifstream prior("mt9_exposure.csv", std::ios::binary | std::ios::ate);
            const bool empty = !prior || prior.tellg() == std::streampos(0);
            prior.close();
            ae.open("mt9_exposure.csv", std::ios::app);
            if (empty) ae << "image_key,seq_mod256,snapshot,c1_led_ticks_10ns,"
                             "left_c2_rows,left_ms,left_gain,left_bin,right_c1_rows,right_ms,right_gain,right_bin\n";
          }
          ae << image_key << ',' << a.sequence << ',' << a.snapshot << ',';
          if (a.led_ticks) ae << a.led_ticks;
          for (int p=0; p<2; ++p) {
            if (!a.rows[p]) { ae << ",,,,"; continue; }
            ae << ',' << a.rows[p] << ',' << std::fixed << std::setprecision(6)
               << a.seconds(p)*1000.0 << ',' << a.gain(p) << ',';
            if (a.bin[p]>=0) ae << a.bin[p];
          }
          ae << std::endl;
          if (!ae && !pps_error) {
            std::cerr << "[save] mt9_exposure.csv write failed" << std::endl;
            pps_error = true;
          }
        }
        // All ISP workers and PNG writers have joined before recycling.
        if (record.recycle_raw) {
          std::lock_guard<std::mutex> lock(m_buf);
          if (RECYCLED_RAW.size() < 8)
            RECYCLED_RAW.push(std::move(image_data.front().images));
        }
        image_data.pop();
      }
      if (!pps_error && !pps_csv.Flush()) {
        pps_error = true;
        std::cerr << "[save] pps_sensor_time.csv write failed" << std::endl;
      }
  }
}

void GetData(std::queue<ImuRecord> &imu_data, std::queue<ImageRecord> &image_data, std::queue<GnssRecord> &gnss_data) {
  imu_data.swap(IMU);
  image_data.swap(IMAGE);
  gnss_data.swap(GNSS);
}
