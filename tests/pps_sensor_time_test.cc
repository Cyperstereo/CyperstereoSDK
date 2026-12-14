#include "../src/usb/uvc/pps_sensor_time.h"
#include "../src/usb/uvc/smartsens_metadata.h"

#include <cstdio>
#include <iostream>
#include <sstream>

using namespace cyperstereo;

struct Block {
  bool valid, has_image_time;
  int64_t image_time_ns;
  int status;
  bool synced, locked;
};
struct Samples {
  int imu_count;
  double imu_timestamp[2];
  int64_t pps_time_ns[2];
};

int main() {
  const char *path = "test_pps_sensor_time.csv";
  std::remove(path);
  Block block{true, true, PpsTimeNs(1700000000, 9999999), 15, true, true};
  Samples imu{2, {1.0001, 1.0051}, {PpsTimeNs(1700000001, 1), 0}};
  {
    PpsCsv csv(path);
    if (!csv.Frame("7", 1.0, block, imu)) return 1;
  }
  {
    PpsCsv csv(path);
    block = {true, true, 123400, 0, false, false};
    csv.Image("8", PpsSample::Image(block, 2.0));
    block.has_image_time = false;
    csv.Image("9", PpsSample::Image(block, 3.0));
    block.valid = false;
    csv.Imu(PpsSample::ImuAt(block, imu, 0));
    if (!csv.Flush()) return 2;
  }
  std::ifstream in(path, std::ios::binary);
  std::ostringstream contents;
  contents << in.rdbuf();
  in.close();
  std::remove(path);
  const std::string expected =
      "kind,image_key,device_ts,pps_sensor_time_ns,valid,synced,locked,status\n"
      "img,7,1.0000,1700000000999999900,1,1,1,15\n"
      "imu,7,1.0001,1700000001000000100,1,1,1,15\n"
      "imu,7,1.0051,,0,1,1,15\n"
      "img,8,2.0000,123400,1,0,0,0\n"
      "img,9,3.0000,,0,0,0,0\n"
      "imu,,1.0001,,0,0,0,0\n";
  if (contents.str() != expected) {
    std::cerr << contents.str();
    return 3;
  }
  return 0;
}
