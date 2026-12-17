#include "../src/usb/uvc/smartsens_metadata.h"

#include <iostream>

using namespace cyperstereo;

#define CHECK(condition) do { if (!(condition)) { \
  std::cerr << "Layout check failed: " #condition << std::endl; return 1; \
} } while (false)

int main() {
  for (const char *sn : {"S500006", "S500009", "s500009", "S5M0001"}) {
    CHECK(SmartSensCameraCountFromSerial(sn) == 5);
    CHECK(IsSixImageSerial(sn));
    CHECK(SmartSensProcessedCameraCount(sn, 4) == 4);
    CHECK(CameraOutputCount(sn, 4) == 5);
    CHECK(CameraOutputCount(sn, 2) == 2);
    for (int hw : {2, 4}) {
      CHECK(IsSmartSensHalfResLaneLayout(IsSixImageSerial(sn), hw, 7));
      CHECK(!IsSmartSensHalfResLaneLayout(IsSixImageSerial(sn), hw, 6));
      CHECK(std::string(CameraModeNameForSerial(hw, sn)).find("five") != std::string::npos);
      for (int i = 0; i < CameraOutputCount(sn, 4) - 2; ++i)
        CHECK(SixCamHalfImageCamera(hw, i) == (hw == 4 ? 3 : 1) + i);
    }
  }
  for (const char *sn : {"S600007", "s600007", "A600001"}) {
    CHECK(IsSixImageSerial(sn));
    CHECK(CameraOutputCount(sn, 4) == 6);
  }
  for (const char *sn : {"S000001", "A000008", "A500006", "S", ""}) {
    CHECK(!IsSixImageSerial(sn));
    CHECK(CameraOutputCount(sn, 4) == 4);
  }
  CHECK(CameraOutputCount("S100001", 4) == 1);
  CHECK(CameraOutputCount("S200001", 2) == 2);
  CHECK(CameraOutputCount("A300001", 4) == 3);
  // MT9V034 C1 is on the right. A bad channel must not suppress the other one.
  uint16_t words[48]{};
  const auto read = [&](int col) { return words[col]; };
  CHECK(!DecodeMt9Ae(read).present);
  words[41] = 0xd934;
  words[42] = (53 << 9) | 481;
  words[43] = 0xa1c0;
  words[44] = (44 << 9) | 224;
  words[45] = 0xa2a1;
  words[46] = 123;
  words[47] = 0x2aea;
  const auto ae = DecodeMt9Ae(read);
  CHECK(ae.present && ae.snapshot && ae.sequence == 42 && ae.led_ticks == 655483);
  CHECK(ae.rows[0] == 224 && ae.bin[0] == 44 && ae.gain(0) == 2.0);
  CHECK(ae.rows[1] == 481 && ae.bin[1] == 53 && ae.gain(1) == 4.0);
  CHECK(ae.seconds(0) > 0.0069809 && ae.seconds(0) < 0.0069810);
  words[43] = 0xa140;
  CHECK(!DecodeMt9Ae(read).rows[1] && DecodeMt9Ae(read).rows[0] == 224);
  words[45] = 0xffff;
  CHECK(!DecodeMt9Ae(read).present);

  for (const int fps : {10, 15, 20, 30, 60}) {
    int ext = -1;
    const int legacy = fps <= 30 ? 24 : 0;
    CHECK(Mt9FrameRateFromMarkers(0xf500 | fps, 0x400 | legacy, &ext) == fps);
    CHECK(ext == legacy);
    CHECK(Mt9FrameRateFromMarkers(0xf500 | fps, 0x434, &ext) == fps && ext == 52);
    CHECK(Mt9FrameRateFromMarkers(0xf500 | fps, 0x435, &ext) == 0 && ext == 0);
  }
  CHECK(kMt9PpsImuHeaderCol == 634 && kMt9PpsMetadataCols == 747);
  return 0;
}
