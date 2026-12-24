#include "../src/usb/uvc/cyperstereo_api.h"
#include "../src/usb/uvc/macos/frame_integrity.h"
#include <stdexcept>

namespace cyperstereo {
namespace uvc {
struct device {};
bool has_frame_size(const device &, int w, int h) { return w == 2560 && h == 960; }
bool xu_control_query(const device &, const xu &, uint8_t, xu_query, uint16_t, uint8_t *) {
  return false;
}
}
}

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)
using namespace cyperstereo;

void exercise(const std::string &serial, int hw, int count, bool mono) {
  const CameraProfile &profile = SelectProfileBySerial(serial);
  CHECK(IsSc133FamilyHardware(profile.hardware_version));
  CHECK(profile.frame_width == 2560 && profile.frame_height == 960 && profile.meta_row == 959);
  CHECK(profile.cam_width == 1280 && profile.fps == 30 && profile.num_cameras == 4);
  CHECK(IsMonoSensorSerial(serial) == mono);
  CHECK(CameraOutputCount(serial, 4) == count);
  CHECK(IsSmartSensHalfResLaneLayout(IsSixImageSerial(serial), hw, 7) == (count == 6));
  CHECK(IsSupportedSmartSensFirmware(hw, 7) && !IsSupportedSmartSensFirmware(hw, 6));
  FrameInfo info{profile};
  auto &fs = info.framestream;
  fs.serial_num = serial;
  std::vector<uint8_t> frame(2560 * 960 * 2);
  auto word = [&](int c, int w) {
    auto *p = frame.data() + 959*5120 + c*4;
    p[0] = static_cast<uint8_t>(w);
    p[1] = static_cast<uint8_t>(w >> 8);
  };
  for (int i=0; i<4; ++i) frame[i] = 41+i;
  word(0, hw); word(1, 7); word(3, 9900); word(4, 4);
  word(5, 9880); word(6, 4);
  for (int i=7; i<14; ++i) word(i, i);
  word(68, 0xAE0F);
  for (int i=0; i<4; ++i) { word(69+i, 100+i); word(77+i, 64*(1+i)); }
  word(106, 0x5313); word(107, 26667); word(109, 54);
  word(132, 0xC603); word(133, 66); word(134, 77); word(137, 512); word(138, 128);
  word(160, 0xf51e); word(161, 0x0700);
  uvc::macos::FrameIntegrityGuard guard;
  guard.Configure(2560,960);
  CHECK(guard.Check(frame.data(), frame.size()).ok);
  CHECK(!guard.Check(frame.data(), frame.size()-1).ok);
  SetStreamData(info, frame.data(), []{});
  CHECK(info.frame && fs.frame_rate == 30 && fs.hardware_version == uint32_t(hw));
  CHECK(fs.left_image.data[0]==41 && fs.right_image.data[0]==42);
  CHECK(fs.left_front_image.data[0]==43 && fs.right_front_image.data[0]==44);
  CHECK(fs.exposure_lines[2] == 103 && fs.camera_gain[2] == 4);
  CHECK(std::abs(fs.exposure_time[0]-0.0026667)<1e-10);
  CHECK(!fs.camera_temperature_valid[0] && fs.camera_temperature[0]==0.0);
  CHECK(fs.raw_telemetry.valid && fs.raw_telemetry.words[109]==54);
  CHECK(fs.c56_telemetry_valid == (count == 6));
  if (count == 6) {
    CHECK(fs.c56_exposure_lines[0]==66 && fs.c56_camera_gain[0]==8);
    CHECK(SixCamHalfImageCamera(hw,3)==6);
  }
  if (mono) {
    cv::Mat out[4], halves[4], small[4];
    cv::Mat *raw[4] = {&fs.left_image, &fs.right_image, &fs.left_front_image, &fs.right_front_image};
    cv::Mat *views[4] = {&out[0], &out[1], &out[2], &out[3]};
    fs.left_front_image.row(0).setTo(40);
    fs.left_front_image.row(1).setTo(60);
    RenderSc133Mono(hw, count == 6, raw, views, halves, small);
    CHECK(out[0].type()==CV_8UC1 && out[0].rows==959 && out[0].cols==1280);
    CHECK(out[0].data[0]==41 && fs.left_image.rows==960);
    if (count==6) {
      CHECK(small[0].type()==CV_8UC1 && small[0].rows==480 && small[0].cols==640);
      CHECK(small[0].data[0]==50);
    } else {
      CHECK(out[2].data[0]==40 && out[2].rows==959);
    }
  }
  word(3, 9950);
  for (auto bad : {std::make_pair(108,1), std::make_pair(108,2),
                   std::make_pair(108,0x100), std::make_pair(107,0),
                   std::make_pair(106,0), std::make_pair(0,2)}) {
    word(bad.first, bad.second);
    CHECK(!guard.Check(frame.data(), frame.size()).ok);
    SetStreamData(info,frame.data(),[]{});
    CHECK(!info.frame);
    word(0,hw); word(106,0x5313); word(107,32000); word(108,0);
  }
  CHECK(guard.Check(frame.data(),frame.size()).ok);
  SetStreamData(info,frame.data(),[]{});
  CHECK(info.frame && std::abs(fs.exposure_time[0]-0.0032)<1e-10);
}
int main() {
  CHECK(!IsValidCyperstereoSerial("H200009"));
  CHECK(SelectProfileBySerial("S600001").frame_height==1024);
  CHECK(SelectProfileBySerial("A000001").frame_height==1080);
  CHECK(SelectProfile("",uvc::device{}).frame_height==960);
  exercise("H000001",6,4,false); exercise("h0m0001",6,4,true);
  exercise("H600001",7,6,false); exercise("h6M0001",7,6,true);
}
