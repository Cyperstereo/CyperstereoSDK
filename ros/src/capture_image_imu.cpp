#include <ros/ros.h>
#include <image_transport/image_transport.h>
#include <cv_bridge/cv_bridge.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <glob.h>
#include <unistd.h>
#include <dirent.h>
#include <stdlib.h>
#include <string>
#include <stdio.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/TimeReference.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/Temperature.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>
#include <std_msgs/Header.h>
#include <boost/make_shared.hpp>
#include <array>
#include <cstring>
#include <map>
#include <mutex>
#include <opencv2/opencv.hpp>
#include "../../src/usb/uvc/camera_output.h"
#include "../../src/usb/uvc/six_camera_isp.h"
#include "../../src/usb/uvc/pps_sensor_time.h"
#include "../../src/lidar/livox_recorder.h"
using namespace std;

const double g = 9.7887;

CYPERSTEREO_USE_NAMESPACE

// BGR8 messages the ISP renders into directly.  A message is reused only once
// roscpp and every intra-process subscriber have released it (use_count()==1,
// i.e. only the pool holds it), so the ~3.9 MB pixel buffer is neither copied
// by cv_bridge nor reallocated and zero-filled every frame.
class Bgr8MessagePool {
 public:
  sensor_msgs::ImagePtr Acquire(int height, int width) {
    for (const auto &msg : pool_)
      if (msg.use_count() == 1 && static_cast<int>(msg->height) == height &&
          static_cast<int>(msg->width) == width)
        return msg;
    sensor_msgs::ImagePtr msg = boost::make_shared<sensor_msgs::Image>();
    msg->height = height;
    msg->width = width;
    msg->encoding = sensor_msgs::image_encodings::BGR8;
    msg->is_bigendian = 0;
    msg->step = static_cast<uint32_t>(width) * 3;
    msg->data.resize(static_cast<size_t>(msg->step) * height);
    if (pool_.size() < kMaxPooled) pool_.push_back(msg);
    return msg;
  }

 private:
  static constexpr size_t kMaxPooled = 4;
  std::vector<sensor_msgs::ImagePtr> pool_;
};

static void PublishLidarCloud(const ros::Publisher &pub,
                              const std::vector<cyperstereo::LivoxPointView> &pts) {
  if (pts.empty()) return;
  sensor_msgs::PointCloud2 cloud;
  cloud.header.stamp = ros::Time(pts.front().timestamp);
  cloud.header.frame_id = "lidar";
  cloud.height = 1;
  cloud.width = static_cast<uint32_t>(pts.size());
  cloud.is_bigendian = false;
  cloud.is_dense = false;
  cloud.point_step = 32;
  cloud.row_step = cloud.point_step * cloud.width;
  const uint8_t types[] = {sensor_msgs::PointField::FLOAT32, sensor_msgs::PointField::FLOAT32,
                           sensor_msgs::PointField::FLOAT32, sensor_msgs::PointField::FLOAT32,
                           sensor_msgs::PointField::UINT8, sensor_msgs::PointField::FLOAT64};
  const char *names[] = {"x", "y", "z", "intensity", "tag", "timestamp"};
  const uint32_t offsets[] = {0, 4, 8, 12, 16, 24};
  for (int i = 0; i < 6; ++i) {
    sensor_msgs::PointField field;
    field.name = names[i];
    field.offset = offsets[i];
    field.datatype = types[i];
    field.count = 1;
    cloud.fields.push_back(field);
  }
  cloud.data.resize(cloud.row_step);
  for (size_t i = 0; i < pts.size(); ++i) {
    uint8_t *d = cloud.data.data() + i * cloud.point_step;
    std::memcpy(d + 0, &pts[i].x, 4);
    std::memcpy(d + 4, &pts[i].y, 4);
    std::memcpy(d + 8, &pts[i].z, 4);
    std::memcpy(d + 12, &pts[i].intensity, 4);
    std::memcpy(d + 16, &pts[i].tag, 1);
    std::memcpy(d + 24, &pts[i].timestamp, 8);
  }
  pub.publish(cloud);
}

static cv::Mat WrapBgr8(const sensor_msgs::ImagePtr &msg) {
  return cv::Mat(static_cast<int>(msg->height), static_cast<int>(msg->width),
                 CV_8UC3, msg->data.data(), msg->step);
}

int main(int argc, char *argv[]) {
  ros::init(argc, argv, "capture_image_imu");
  ros::NodeHandle nh;
  // The four camera pipelines already run concurrently in the SDK's
  // persistent worker pool.  Letting OpenCV create another pool in every
  // camera job oversubscribes the CPU and increases frame latency.
  cv::setNumThreads(1);
  image_transport::ImageTransport it(nh);
  std::array<image_transport::Publisher, 6> image_pub;
  std::array<ros::Publisher, 6> temperature_pub;
  for (int i = 0; i < 6; ++i) {
    image_pub[i] = it.advertise("/cam" + std::to_string(i) + "/image_raw", 1000);
    temperature_pub[i] = nh.advertise<sensor_msgs::Temperature>(
        "/cam" + std::to_string(i) + "/temperature", 10);
  }
  auto pps_image = nh.advertise<sensor_msgs::TimeReference>("pps_sensor_time/image", 100);
  auto pps_imu = nh.advertise<sensor_msgs::TimeReference>("pps_sensor_time/imu", 1000);
  auto publish_pps = [](const ros::Publisher &pub, const std_msgs::Header &header,
                        const PpsSample &sample) {
    if (!sample.valid) return;
    sensor_msgs::TimeReference ref;
    ref.header = header;
    ref.time_ref.fromNSec(sample.ns);
    ref.source = sample.Source();
    pub.publish(ref);
  };
  std::string pps_path;
  ros::NodeHandle("~").param<std::string>("pps_csv", pps_path, "");
  PpsCsv pps_csv(pps_path);
  ros::Publisher IMU_pub = nh.advertise<sensor_msgs::Imu>("imu0", 1000);
  ros::Publisher lidar_pub = nh.advertise<sensor_msgs::PointCloud2>("/lidar/points", 100);
  ros::Publisher lidar_imu_pub = nh.advertise<sensor_msgs::Imu>("/lidar/imu", 1000);
  bool save_lidar = false;
  ros::NodeHandle("~").param("save_lidar", save_lidar, false);
  cyperstereo::LivoxRecorder lidar;
  lidar.SetPointCallback([&](const std::vector<cyperstereo::LivoxPointView> &pts) {
    PublishLidarCloud(lidar_pub, pts);
  });
  lidar.SetImuCallback([&](const cyperstereo::LivoxImuView &sample) {
    sensor_msgs::Imu imu_msg;
    imu_msg.header.stamp = ros::Time(sample.timestamp);
    imu_msg.header.frame_id = "lidar_imu";
    imu_msg.angular_velocity.x = sample.gyro_x;
    imu_msg.angular_velocity.y = sample.gyro_y;
    imu_msg.angular_velocity.z = sample.gyro_z;
    imu_msg.linear_acceleration.x = sample.acc_x;
    imu_msg.linear_acceleration.y = sample.acc_y;
    imu_msg.linear_acceleration.z = sample.acc_z;
    lidar_imu_pub.publish(imu_msg);
  });
  cyperstereo::LivoxRecorder::Options lidar_opt;
  lidar_opt.save = save_lidar;
  lidar_opt.gravity = g;
  lidar.Start(lidar_opt);
  int imu_seq = 1;
  std::shared_ptr<cyperstereo::uvc::device> cyperstereo_device{nullptr};
  if (!cyperstereo::FindCyperstereoDevices(cyperstereo_device)) {
    lidar.Stop();
    return 0;
  }
  cyperstereo::FrameInfo frame_info{};
  // Auto-select the camera profile (MT9V034, SC136HGS or AR0234) from the USB serial
  // prefix, or from UVC frame size when no SN is burned.
  const std::string serial_num =
      cyperstereo::uvc::get_serial_number(*cyperstereo_device);
  const cyperstereo::CameraProfile &profile =
      cyperstereo::SelectProfile(serial_num, *cyperstereo_device);
  frame_info.Init(profile);
  frame_info.framestream.serial_num = serial_num;
  const int num_cameras = profile.num_cameras;
  const int process_cameras =
      cyperstereo::SmartSensProcessedCameraCount(serial_num, num_cameras);
  const bool is_bayer = cyperstereo::IsSmartSensProfile(profile);
  // S6/A6 serial = six-image FPGA build (column 0 is the same as the quad).
  const bool six_image = IsSixImageSerial(serial_num);
  ROS_INFO("camera: %s  serial: %s  %dx%d@%d  cameras: %d%s",
           profile.name,
           serial_num.empty() ? "(none)" : serial_num.c_str(),
           profile.frame_width, profile.frame_height, profile.fps,
           CameraModeImageCount(six_image, process_cameras),
           (process_cameras == 1 && num_cameras > 1)
               ? "  process: C1 only (S1 color SKU)"
               : (process_cameras == 3 && num_cameras > 3) ? "  show: C1/C2/C4"
                                                           : "");
  ROS_INFO("ISP mode: %s", FastBalancedIspEnabled() ? "fast-balanced" : "quality-reference");
  cyperstereo::EnableAsyncImu(frame_info, *cyperstereo_device);
  cyperstereo::uvc::set_device_mode(
      *cyperstereo_device, profile.frame_width, profile.frame_height,
      static_cast<int>(cyperstereo::Format::YUYV), profile.fps,
      [&frame_info](const void *data, std::function<void()> continuation) {
        cyperstereo::SetStreamData(frame_info, data, continuation);
      });
  cyperstereo::uvc::start_streaming(*cyperstereo_device, 0);

  // Persistent per-camera buffers, swapped with the framestream planes under
  // the lock (O(1), like capture_image_imu) so the USB poll thread is never
  // blocked while we copy pixels. The *_color buffers hold the demosaiced BGR
  // output for the Bayer camera profiles and stay unused for MT9V034.
  cv::Mat left_image(profile.frame_height, profile.cam_width, CV_8U);
  cv::Mat right_image(profile.frame_height, profile.cam_width, CV_8U);
  cv::Mat left_front_image(profile.frame_height, profile.cam_width, CV_8U);
  cv::Mat right_front_image(profile.frame_height, profile.cam_width, CV_8U);
  Bgr8MessagePool color_pool[6];
  IspProcessor isp(CameraBgrIspMode()), half_isp(isp.mode());
  std::unique_ptr<SixCameraIspProcessor> six_isp;
  const bool use_six_scheduler = isp.UsesFastBalanced() &&
      !FastEnvTruthy("CYPERSTEREO_DISABLE_SIX_CAMERA_ISP");
  cv::Mat half_raw[4];
  HalfResIspPlanes half_planes;
  bool six_announced = false;

  while (ros::ok()) {
    if (!WaitForCameraFrame(frame_info, [] { return ros::ok(); })) break;

    double image_timestamp = 0.0;
    RawTelemetrySnapshot raw_telemetry;
    CameraSensorSnapshot sensors;
    uint32_t hardware_version = 0;
    bool ar0234_fpga_oriented = false;
    uint32_t software_version = 0;
    std::array<double, 4> camera_gain{{1.0, 1.0, 1.0, 1.0}};
    std::array<bool, 4> fpga_bayer_nr{};
    std::array<double, 2> c56_gain{{1.0, 1.0}}, c56_temperature{};
    bool c56_valid = false;
    cyperstereo::IMUStreamData imu_data{};
    PpsTimeStreamData pps{};
    uint64_t frame_seq;

    {
      std::lock_guard<std::mutex> lock(frame_info.mtx);
      image_timestamp = frame_info.framestream.image_timestamp;
      raw_telemetry = frame_info.framestream.raw_telemetry;
      sensors = CameraSensorSnapshot::FromFrame(frame_info.framestream);
      hardware_version = frame_info.framestream.hardware_version;
      ar0234_fpga_oriented = frame_info.framestream.ar0234_fpga_oriented;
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
      }
      c56_valid = frame_info.framestream.c56_telemetry_valid;
      for (int i = 0; i < 2; ++i) {
        c56_gain[i] = frame_info.framestream.c56_camera_gain[i];
        c56_temperature[i] = frame_info.framestream.c56_camera_temperature[i];
      }
      imu_data = frame_info.framestream.imu;
      pps = frame_info.framestream.pps;
      frame_seq = frame_info.frame_seq;
    }
    lidar.NoteCameraTime(image_timestamp);

    const bool half_res_lanes = is_bayer && process_cameras >= 4 &&
        IsSmartSensHalfResLaneLayout(six_image,
                                    static_cast<int>(hardware_version),
                                    static_cast<int>(software_version));
    const int output_cameras = half_res_lanes ? 6 : process_cameras;
    sensor_msgs::ImagePtr messages[6];
    if (is_bayer) {
      cv::Mat color[6];
      for (int i = 0; i < output_cameras; ++i) {
        const bool half = half_res_lanes && i >= 2;
        messages[i] = color_pool[i].Acquire(
            half ? SmartSensHalfResHeight(profile.frame_height) : profile.frame_height,
            half ? SmartSensHalfResWidth(profile.cam_width) : profile.cam_width);
        color[i] = WrapBgr8(messages[i]);
      }
      if (half_res_lanes) {
        const SixImageHalves halves = SelectSixImageHalves(
            hardware_version, software_version, camera_gain.data(),
            c56_gain.data());
        const int *half_order = SixImageHalfOutputOrder(hardware_version);
        if (!six_announced) {
          const char *mode =
              CameraModeName(static_cast<int>(hardware_version), true);
          ROS_INFO("%s six-image output: /cam0..5/image_raw = C1, C2 full, "
                   "C%dh C%dh C%dh C%dh half-width/half-height",
                   mode ? mode : "SmartSens", halves.camera[half_order[0]],
                   halves.camera[half_order[1]], halves.camera[half_order[2]],
                   halves.camera[half_order[3]]);
          six_announced = true;
        }
        // Headers onto the message buffers of /cam2../cam5, indexed by half.
        cv::Mat half_color[4];
        for (int i = 0; i < 4; ++i) half_color[half_order[i]] = color[2 + i];
        half_planes.Split(left_front_image, right_front_image, half_raw);
        const double half_nr = half_planes.NrGainScale();
        const bool half_tall = half_planes.demosaic_first;
        const IspFrameJob jobs[] = {
            {left_image, color[0], "cam1", camera_gain[0], SelectDeliveredPlaneBayer(hardware_version, software_version, 0, IsAr0234FpgaOriented(raw_telemetry)), fpga_bayer_nr[0], raw_telemetry.RegionForPlane(0)},
            {right_image, color[1], "cam2", camera_gain[1], SelectDeliveredPlaneBayer(hardware_version, software_version, 1, IsAr0234FpgaOriented(raw_telemetry)), fpga_bayer_nr[1], raw_telemetry.RegionForPlane(1)},
            {half_planes.IspRaw(half_raw, 0), half_color[0], halves.name[0], halves.gain[0], halves.bayer[0], false, {}, half_nr, half_tall},
            {half_planes.IspRaw(half_raw, 1), half_color[1], halves.name[1], halves.gain[1], halves.bayer[1], false, {}, half_nr, half_tall},
            {half_planes.IspRaw(half_raw, 2), half_color[2], halves.name[2], halves.gain[2], halves.bayer[2], false, {}, half_nr, half_tall},
            {half_planes.IspRaw(half_raw, 3), half_color[3], halves.name[3], halves.gain[3], halves.bayer[3], false, {}, half_nr, half_tall}};
        // RK3576 runs the six images as one ISP39 batch; the CPU ISP runs
        // them where there is no hardware ISP or it does not take the batch.
        const bool on_hardware =
            isp.ApplyHardwareWith(jobs, 2, half_isp, jobs + 2, 4);
        if (!on_hardware && use_six_scheduler) {
          if (!six_isp) six_isp.reset(new SixCameraIspProcessor());
          six_isp->Apply(jobs);
        } else if (!on_hardware) {
          isp.ApplyParallel(jobs, 2);
          half_isp.ApplyParallel(jobs + 2, 4);
        }
        OrientSixImageHalves(hardware_version, half_raw, half_color,
                             ar0234_fpga_oriented);
        for (int i = 0; i < 4; ++i) color[2 + i] = half_color[half_order[i]];
      } else {
        cv::Mat *raws[4] = {&left_image, &right_image, &left_front_image, &right_front_image};
        cv::Mat *colors[4] = {&color[0], &color[1], &color[2], &color[3]};
        ApplyBayerCameraIsp(isp, raws, colors, process_cameras,
            hardware_version, software_version, camera_gain, fpga_bayer_nr, raw_telemetry);
        // Planes arrive as C1,C2,C4,C3. Present V1.6 quad as C1,C2,C3,C4.
        if (process_cameras >= 4 &&
            V16QuadShowsC3ThenC4(static_cast<int>(hardware_version), false)) {
          cv::Mat held;
          color[2].copyTo(held);
          color[3].copyTo(color[2]);
          held.copyTo(color[3]);
        }
      }
      for (int i = 0; i < output_cameras; ++i) {
        // Preserve the message-owned destination; copy only if an ISP backend
        // unexpectedly reallocates it. Subscribers may still own older frames.
        if (color[i].data != messages[i]->data.data())
          messages[i] = cv_bridge::CvImage(std_msgs::Header(), "bgr8", color[i]).toImageMsg();
      }
    } else {
      messages[0] = cv_bridge::CvImage(std_msgs::Header(), "mono8", left_image).toImageMsg();
      messages[1] = cv_bridge::CvImage(std_msgs::Header(), "mono8", right_image).toImageMsg();
    }
    for (int i = 0; i < output_cameras; ++i) {
      if (!messages[i]) continue;
      messages[i]->header.stamp = ros::Time(image_timestamp);
      messages[i]->header.frame_id = "cam" + std::to_string(i);
    }

    if (messages[0])
      publish_pps(pps_image, messages[0]->header, PpsSample::Image(pps, image_timestamp));
    if (!pps_path.empty() && !pps_csv.Frame(std::to_string(frame_seq), image_timestamp, pps, imu_data)) {
      ROS_ERROR("Cannot write PPS CSV: %s", pps_path.c_str());
      pps_path.clear();
    }
    ROS_DEBUG("image_timestamp %.6f", image_timestamp);
    for (int i = 0; i < imu_data.imu_count; ++i) {
        double imu_timestamp = imu_data.imu_timestamp[i];
        double gyro_x = imu_data.gyro_x[i];
        double gyro_y = imu_data.gyro_y[i];
        double gyro_z = imu_data.gyro_z[i];
        double acc_x = imu_data.acc_x[i] * g;
        double acc_y = imu_data.acc_y[i] * g;
        double acc_z = imu_data.acc_z[i] * g;
        std::cout.setf(std::ios::fixed, std::ios::floatfield);
        std::cout.precision(6);
        ROS_DEBUG("imu_timestamp %.6f", imu_timestamp);

        sensor_msgs::Imu imu_msg;
        imu_msg.header.stamp = ros::Time(imu_timestamp);
        imu_msg.header.frame_id = "body";
        imu_msg.header.seq = imu_seq++;
        //acc  
        imu_msg.linear_acceleration.x = acc_x; 
        imu_msg.linear_acceleration.y = acc_y;
        imu_msg.linear_acceleration.z = acc_z;
        
        //gyro
        imu_msg.angular_velocity.x = gyro_x; 
        imu_msg.angular_velocity.y = gyro_y; 
        imu_msg.angular_velocity.z = gyro_z;

        publish_pps(pps_imu, imu_msg.header, PpsSample::ImuAt(pps, imu_data, i));
        IMU_pub.publish(imu_msg);
    }
    for (int i = 0; i < output_cameras; ++i) {
      const int sensor_index = half_res_lanes && i >= 2 && i < 4 ? 5 - i : i;
      const bool valid = i < 4 ? sensors.temperature_valid[sensor_index]
                              : c56_valid && std::isfinite(c56_temperature[i - 4]);
      if (valid) {
        sensor_msgs::Temperature temperature;
        temperature.header.stamp = ros::Time(image_timestamp);
        temperature.header.frame_id = "cam" + std::to_string(i);
        temperature.temperature = i < 4 ? sensors.temperature[sensor_index]
                                       : c56_temperature[i - 4];
        temperature.variance = 0.0;
        temperature_pub[i].publish(temperature);
      }
      if (messages[i]) image_pub[i].publish(messages[i]);
    }
    ros::spinOnce();
  }
  cyperstereo::uvc::stop_streaming(*cyperstereo_device);
  lidar.Stop();

  return 0;
}
