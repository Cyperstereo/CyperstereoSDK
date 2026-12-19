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
  return 0;
}
