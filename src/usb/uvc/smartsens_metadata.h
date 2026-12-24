#ifndef CYPERSTEREO_SMARTSENS_METADATA_H_
#define CYPERSTEREO_SMARTSENS_METADATA_H_

#include <cstdint>
#include <cstdlib>
#include <string>

// Platform-neutral SmartSens firmware and metadata description.
//
// Keep this header free of OpenCV, UVC and SIMD dependencies: the same layout
// decisions must be compiled into the Windows sample, Linux/V4L2, ROS/ROS 2
// and both 32-bit and 64-bit ARM builds.
namespace cyperstereo {

// Cyperstereo SmartSens serials encode the SKU in character 1:
// S0xxxxxx=quad (C1/C2/C4/C3), S5xxxxx=first five of six, S6xxxxx=six-image,
// S1xxxxxx=mono color (process C1 only), S2xxxxxx=stereo (C1/C2).
// S0, S5 and S6 share the four-lane 2560x1024 transport and the same metadata
// column 0 (02 default board, 04 V1.6), so the serial alone selects the
// lane layout. The FX3 transport may still carry unused lanes for S1;
// consumers must skip those planes. Return 0 for another family/SKU so the
// caller can use UVC-size or legacy fallback.
// H0/H6 use the SC133HGS four-lane 2560x960 transport. Character 2
// optionally marks a monochrome module, just as it does for S and A.
inline bool IsSc133Serial(const std::string &sn) {
  return sn.size() >= 2 && (sn[0] == 'H' || sn[0] == 'h') &&
         (sn[1] == '0' || sn[1] == '6');
}

inline int SmartSensCameraCountFromSerial(const std::string &serial_number) {
  if (IsSc133Serial(serial_number)) return serial_number[1] == '6' ? 6 : 4;
  if (serial_number.size() < 2 ||
      (serial_number[0] != 'S' && serial_number[0] != 's'))
    return 0;
  if (serial_number[1] == '0') return 4;
  if (serial_number[1] == '1') return 1;
  if (serial_number[1] == '2') return 2;
  if (serial_number[1] == '5') return 5;
  if (serial_number[1] == '6') return 6;
  return 0;
}

// CYPERSTEREO_CAMERAS=1/2/4/6 overrides the count encoded in the serial, for a
// unit whose FX3 firmware was replaced with another camera count. 0: none.
inline int CameraCountOverride() {
  const char *v = std::getenv("CYPERSTEREO_CAMERAS");
  if (v == nullptr) return 0;
  const int n = std::atoi(v);
  return n == 1 || n == 2 || n == 4 || n == 6 ? n : 0;
}

inline bool IsSmartSensC1OnlySerial(const std::string &serial_number) {
  return SmartSensCameraCountFromSerial(serial_number) == 1;
}

// AR0234 serials encode the SKU in character 1: A0xxxxx=quad,
// A2xxxxx=stereo (C1/C2, 1920x1080), A3xxxxx=triple (C1/C2/C4 shown),
// A6xxxxx=six-image. Quad, triple and six-image use the four-lane
// 3840x1080 transport; stereo uses the two-lane transport. A3 reads all
// four lanes and shows only C1/C2/C4. All of them share metadata column 0
// (03 default board, 05 V1.6). Return 0 for another family/SKU.
inline int Ar0234CameraCountFromSerial(const std::string &serial_number) {
  if (serial_number.size() < 2 ||
      (serial_number[0] != 'A' && serial_number[0] != 'a'))
    return 0;
  if (serial_number[1] == '0') return 4;
  if (serial_number[1] == '2') return 2;
  if (serial_number[1] == '3') return 3;
  if (serial_number[1] == '6') return 6;
  return 0;
}

// Number of USB planes to read. S5 needs all four, including the C5|C6 pair.
// Use CameraOutputCount for the number of images after splitting.
// S1 still arrives on the S0/S2 lane layout; only C1 (image1/left) is used.
// A3 arrives on the quad 3840x1080 layout; only C1/C2/C4 are shown.
inline int SmartSensProcessedCameraCount(const std::string &serial_number,
                                         int profile_num_cameras) {
  if (IsSmartSensC1OnlySerial(serial_number)) return 1;
  if (Ar0234CameraCountFromSerial(serial_number) == 3) return 3;
  return profile_num_cameras;
}

// S5 / S6 / A6 transport. The FPGA reports the same column 0 for quad and six-image, so the
// serial is the only thing that says byte lanes 2/3 carry half images.
inline bool IsSixImageSerial(const std::string &serial_number) {
  const int sc = SmartSensCameraCountFromSerial(serial_number);
  return sc == 5 || sc == 6 ||
         Ar0234CameraCountFromSerial(serial_number) == 6;
}

// Character 2 'M' (e.g. A0M0004) marks monochrome sensors: the planes are
// already gray and must not go through the Bayer ISP.
inline bool IsMonoSensorSerial(const std::string &serial_number) {
  return serial_number.size() >= 3 &&
         (serial_number[2] == 'M' || serial_number[2] == 'm');
}

static constexpr int kSmartSensHardwareVersion = 2;
static constexpr int kSmartSensSoftwareVersion3 = 3;
static constexpr int kSmartSensSoftwareVersion4 = 4;
static constexpr int kSmartSensSoftwareVersion5 = 5;
static constexpr int kSmartSensSoftwareVersion6 = 6;
static constexpr int kSmartSensSoftwareVersion7 = 7;
static constexpr int kSmartSensSoftwareVersion8 = 8;

// Metadata column 0 = sensor and board (EZ_CAMERA_LINKER_Params.v
// CAM_HW_VERSION); column 1 = 07. Quad and six-image report the same value;
// the FX3 serial (S0/A0 quad, S5/S6/A6 packed) tells them apart.
//   02 = SC136HGS, default (0718) board    03 = AR0234, default board
//   04 = SC136HGS, V1.6 board              05 = AR0234, V1.6 board
// All four share the FX3 transport of their sensor (2560x1024 or 3840x1080),
// the timestamp/IMU columns and the column-68 marker.
static constexpr int kAr0234HardwareVersion = 3;
static constexpr int kAr0234SoftwareVersion7 = 7;
static constexpr int kSc136V16HardwareVersion = 4;
static constexpr int kAr0234V16HardwareVersion = 5;
static constexpr int kSc133HardwareVersion = 6;
static constexpr int kSc133V16HardwareVersion = 7;
static constexpr int kSc133FrameHeight = 960;
static constexpr int kSc133MarkerCol = 106;
static constexpr int kSc133Marker = 0x5313;
static constexpr int kSc133LineNsCol = 107;
static constexpr int kSc133FaultCol = 108;
static constexpr int kSc133DiagnosticCol = 109;

inline bool IsSc133FamilyHardware(int hardware_version) {
  return hardware_version == kSc133HardwareVersion ||
         hardware_version == kSc133V16HardwareVersion;
}

// The exposure timing comes from the actual register table, not SC136.
template <typename Word>
inline bool ValidSc133Frame(Word word) {
  return word(kSc133MarkerCol) == kSc133Marker &&
         word(kSc133LineNsCol) > 0 && word(kSc133FaultCol) == 0;
}

inline bool IsV16BoardHardware(int hardware_version) {
  return hardware_version == kSc136V16HardwareVersion ||
         hardware_version == kAr0234V16HardwareVersion ||
         hardware_version == kSc133V16HardwareVersion;
}

// Six-image units keep lanes 0/1 (C1/C2 full) and metadata columns 0..131 of
// the quad. Byte lanes 2/3 carry four horizontally 2:1 binned images:
//   V1.6 board:    lane2 = C3h | C4h, lane3 = C5h | C6h (physical C5/C6)
//   default board: lane2 = C1h | C2h, lane3 = C3h | C4h (no C5/C6 sensors)
// Physical camera (1-based) of half image 0..3 (lane2 left/right, lane3
// left/right).
inline int SixCamHalfImageCamera(int hardware_version, int half_index) {
  return IsV16BoardHardware(hardware_version) ? half_index + 3
                                              : half_index + 1;
}
// SC136HGS V1.6 six-image C5/C6 AE telemetry, same encodings as columns
// 69..80: column 132 = {0xC6, cam6/cam5 present}; then exposure (C5, C6),
// temperature (C5, C6) and gain (C5, C6). V1.6 quad has pixels there, so
// decode these columns only for six-image serials.
static constexpr int kSixCamC56MarkerCol = 132;
static constexpr int kSixCamC56MarkerHigh = 0xC6;
static constexpr int kSixCamC56ExposureCol = 133;
static constexpr int kSixCamC56TemperatureCol = 135;
static constexpr int kSixCamC56GainCol = 137;
static constexpr int kSixCamC56EndCol = 139;  // exclusive
// AR0234 V1.6 six-image (05/07) uses the same marker/exposure/gain columns with
// the AR0234 encodings (R0x3164 lines, R0x312A gain); columns 135/136 are 0
// and the C5/C6 register-readback mailboxes {addr, value, seq, status} follow
// at 139..142 (C5) and 143..146 (C6).
static constexpr int kAr0234SixCamC56MailboxCol = 139;
static constexpr int kAr0234SixCamC56EndCol = 147;  // exclusive

// Sensor family of a column-0 marker: the V1.6 codes map to the default-board
// code whose sensor, plane size, Bayer phase and telemetry they share.
inline int SensorFamilyHardwareVersion(int hardware_version) {
  if (hardware_version == kSc136V16HardwareVersion)
    return kSmartSensHardwareVersion;
  if (hardware_version == kAr0234V16HardwareVersion)
    return kAr0234HardwareVersion;
  if (hardware_version == kSc133V16HardwareVersion) return kSc133HardwareVersion;
  return hardware_version;
}

inline bool IsSmartSensFamilyHardware(int hardware_version) {
  const int family = SensorFamilyHardwareVersion(hardware_version);
  return family == kSmartSensHardwareVersion ||
         family == kAr0234HardwareVersion || family == kSc133HardwareVersion;
}

inline bool IsAr0234FamilyHardware(int hardware_version) {
  return SensorFamilyHardwareVersion(hardware_version) ==
         kAr0234HardwareVersion;
}

inline bool IsSc136FamilyHardware(int hardware_version) {
  return SensorFamilyHardwareVersion(hardware_version) ==
         kSmartSensHardwareVersion;
}

// Name of a column-0 marker plus the serial's quad/six choice. Null for
// MT9V034 and any other marker. ar0234_uxga: the 1600x1200 AR0234 bitstream
// (same marker, told apart by the UVC frame size).
inline const char *CameraModeName(int hardware_version, bool six_image,
                                  bool ar0234_uxga = false) {
  switch (hardware_version) {
    case kSmartSensHardwareVersion:
      return six_image ? "SC136HGS(six/02)" : "SC136HGS(quad/02)";
    case kAr0234HardwareVersion:
      if (ar0234_uxga)
        return six_image ? "AR0234(six/03 1600x1200)"
                         : "AR0234(quad/03 1600x1200)";
      return six_image ? "AR0234(six/03)" : "AR0234(quad/03)";
    case kSc133HardwareVersion:
      return six_image ? "SC133HGS(six/06)" : "SC133HGS(quad/06)";
    case kSc133V16HardwareVersion:
      return six_image ? "SC133HGS(V1.6 six/07)" : "SC133HGS(V1.6 quad/07)";
    case kSc136V16HardwareVersion:
      return six_image ? "SC136HGS(V1.6 six/04)" : "SC136HGS(V1.6 quad/04)";
    case kAr0234V16HardwareVersion:
      if (ar0234_uxga)
        return six_image ? "AR0234(V1.6 six/05 1600x1200)"
                         : "AR0234(V1.6 quad/05 1600x1200)";
      return six_image ? "AR0234(V1.6 six/05)" : "AR0234(V1.6 quad/05)";
    default:
      return nullptr;
  }
}

// Layout capacity for callers without a serial. Packed units occupy four USB
// byte lanes; lane_cameras is that transport count (4, or 2/1 for S2/S1).
inline int CameraModeImageCount(bool six_image, int lane_cameras) {
  return six_image && lane_cameras >= 4 ? 6 : lane_cameras;
}

// Logical output count, independent of the four-plane USB buffer size.
// S5 omits the last half image in the board's normal six-image order.
inline int CameraOutputCount(const std::string &serial_number, int profile_num_cameras) {
  const int lane_cameras = SmartSensProcessedCameraCount(serial_number, profile_num_cameras);
  if (lane_cameras >= 4 && SmartSensCameraCountFromSerial(serial_number) == 5)
    return 5;
  return CameraModeImageCount(IsSixImageSerial(serial_number), lane_cameras);
}

inline const char *CameraModeNameForSerial(int hardware_version,
                                           const std::string &serial_number,
                                           bool ar0234_uxga = false) {
  if (SmartSensCameraCountFromSerial(serial_number) == 5) {
    if (hardware_version == kSmartSensHardwareVersion) return "SC136HGS(five/02)";
    if (hardware_version == kSc136V16HardwareVersion) return "SC136HGS(V1.6 five/04)";
  }
  return CameraModeName(hardware_version, IsSixImageSerial(serial_number), ar0234_uxga);
}

// True when byte lanes 2/3 carry the four half-width images: a six-image
// serial (IsSixImageSerial) on 02/07, 03/07, 04/07 or 05/07 firmware.
inline bool IsSmartSensHalfResLaneLayout(bool six_image, int hardware_version,
                                         int software_version) {
  return six_image && IsSmartSensFamilyHardware(hardware_version) &&
         software_version == kSmartSensSoftwareVersion7;
}

// The host additionally bins 2:1 vertically in RAW, so each half image is
// (cam_width / 2) x (frame_height / 2): 640x512 for SC136HGS, 960x540 for
// AR0234.
inline int SmartSensHalfResWidth(int cam_width) { return cam_width / 2; }
inline int SmartSensHalfResHeight(int frame_height) { return frame_height / 2; }

static constexpr int kMetaImuBaseCol = 5;
static constexpr int kImuWordsPerSample = 9;
static constexpr int kSmartSensLegacyImuSamplesPerFrame = 7;
static constexpr int kSmartSensV5ImuSamplesPerFrame = 13;

// SC136HGS 02/07, 04/07 and AR0234 03/07, 05/07 with host-selectable frame
// rate (AR0234 sets FRAME_LENGTH_LINES per rate). Column 160 =
// {0xF5, fps}; column 161 = {0x07, n}: n extension IMU slots of nine words
// follow the seven legacy slots at columns 162.. and continue the same
// sample sequence. The FPGA zero-fills the extension slots after the last
// sample. 200 Hz IMU bitstreams send n = 24 below 30 Hz and n = 0 at 30/60 Hz
// (then the frame is identical to the fixed-rate firmware). 800 Hz IMU
// bitstreams (EZ_CAMERA_LINKER_Params.v IMU_RATE_HZ) send n = 24 at 30/60 Hz
// and n = 96 below 30 Hz and on slaves: up to 80 samples per 10 Hz frame.
// Older bitstreams have pixels at these columns, so trust them only when
// both markers match.
static constexpr int kFrameRateMarkerCol = 160;
static constexpr int kFrameRateMarkerHigh = 0xF5;
static constexpr int kImuExtInfoCol = 161;
static constexpr int kImuExtInfoHigh = kSmartSensLegacyImuSamplesPerFrame;
static constexpr int kImuExtBaseCol = 162;
// The 24-slot window: MT9V034 always uses it, and 200 Hz SmartSens
// bitstreams never exceed it.
static constexpr int kImuExtMaxSamplesPerFrame = 24;
static constexpr int kImuExtEndCol =
    kImuExtBaseCol + kImuExtMaxSamplesPerFrame * kImuWordsPerSample;
// SmartSens / AR0234 (legacy high byte 7) may advertise up to 96.
static constexpr int kSmartSensImuExtMaxSamplesPerFrame = 96;
static constexpr int kSmartSensImuExtEndCol =
    kImuExtBaseCol + kSmartSensImuExtMaxSamplesPerFrame * kImuWordsPerSample;

static constexpr int kImuMaxSamplesPerFrame =
    kSmartSensLegacyImuSamplesPerFrame + kSmartSensImuExtMaxSamplesPerFrame;
static_assert(kImuMaxSamplesPerFrame >= kSmartSensV5ImuSamplesPerFrame,
              "IMU arrays must hold the 13-slot software-05 layout");

// 60 Hz: SC136HGS bitstreams only (the camera's supported mask says which).
inline bool IsSupportedFrameRate(int fps) {
  return fps == 10 || fps == 15 || fps == 20 || fps == 30 || fps == 60;
}

// Firmware whose metadata row may carry the column-160/161 markers.
inline bool HasFrameRateMarkerLayout(int hardware_version, int software_version) {
  return ((IsSc136FamilyHardware(hardware_version) || IsSc133FamilyHardware(hardware_version)) &&
          software_version == kSmartSensSoftwareVersion7) ||
         (IsAr0234FamilyHardware(hardware_version) &&
          software_version == kAr0234SoftwareVersion7);
}

// Frame rate from the column-160 word, or 0 when the bitstream does not
// report it.
inline int FrameRateFromMarker(int marker_word) {
  const int fps = marker_word & 0xff;
  return (marker_word >> 8) == kFrameRateMarkerHigh && IsSupportedFrameRate(fps)
             ? fps
             : 0;
}

// MT9V034 bitstreams with host-selectable rate use the same columns 160/161
// with column 161 = {0x04, n}: their extension follows four legacy slots
// (columns 5..40). The fast IMU layout uses 52 extensions at every rate.
// MT9V034 telemetry v1, words 41..47. Display order is C2, C1.
// Zero readings mean unavailable. The pulse width is an independent C1
// measurement; keep it separate from the sensor's AEC status registers.
struct Mt9Ae {
  bool present{}, snapshot{};
  int sequence{}, led_ticks{};  // 10 ns ticks
  int rows[2]{}, gain_code[2]{}, bin[2]{-1,-1};
  double seconds(int p) const { return rows[p] * 0.000031165; }
  double gain(int p) const {
    const int x = gain_code[p];
    return (x < 32 ? x : (x & ~1)) / 16.0;
  }
};
template<class ReadWord> inline Mt9Ae DecodeMt9Ae(ReadWord word) {
  Mt9Ae a;
  if (word(41)!=0xd934 || (word(43)>>8)!=0xa1 || (word(45)>>8)!=0xa2 ||
      !(word(47)&0x80)) return a;
  a.present = true;
  a.sequence = word(47)>>8;
  a.snapshot = (word(47)&0x40)!=0;
  if (word(47)&0x20) a.led_ticks = ((word(47)&31)<<16) | word(46);
  for (int p=0; p<2; ++p) {
    const int off=44-2*p, rows=word(off)&511, code=word(off+1)&127;
    if (!(word(off+1)&128) || rows<1 || rows>481 || code<16 || code>64) continue;
    a.rows[p]=rows;
    a.gain_code[p]=code;
    const int bin=word(off)>>9;
    if (bin<=64) a.bin[p]=bin;
  }
  return a;
}

static constexpr int kMt9LegacyImuSamplesPerFrame = 4;
static constexpr int kMt9FastImuExtSlots = 52;
static constexpr int kMt9PpsImuHeaderCol = 634;
static constexpr int kMt9MaxImuSlots =
    kMt9LegacyImuSamplesPerFrame + kMt9FastImuExtSlots;
static constexpr int kMt9PpsMetadataCols =
    kMt9PpsImuHeaderCol + 1 + 2 * kMt9MaxImuSlots;
static_assert(kImuExtBaseCol + kMt9FastImuExtSlots * kImuWordsPerSample <=
                  kMt9PpsImuHeaderCol &&
              kMt9MaxImuSlots <= kImuMaxSamplesPerFrame &&
              kMt9PpsMetadataCols <= 752, "MT9 metadata bounds");

// Extension IMU slot count from the column-161 word (0 when absent/invalid).
// The high byte is the legacy slot count of the layout.
inline int ImuExtSlotsFromInfo(int info_word,
                               int legacy_slots = kImuExtInfoHigh) {
  const int n = info_word & 0xff;
  const int max_n = legacy_slots == kImuExtInfoHigh
                        ? kSmartSensImuExtMaxSamplesPerFrame
                        : kImuExtMaxSamplesPerFrame;
  return (info_word >> 8) == legacy_slots && n <= max_n ? n : 0;
}

// Exclusive end column of the extension the FPGA writes when column 161
// advertises ext_slots: the 24-slot window as before, longer when more slots
// are advertised.
inline int ImuExtEndColForSlots(int ext_slots) {
  return kImuExtBaseCol +
         (ext_slots > kImuExtMaxSamplesPerFrame ? ext_slots
                                                : kImuExtMaxSamplesPerFrame) *
             kImuWordsPerSample;
}

// MT9V034 rate markers. The MT9 version marker is unchanged (old SDKs keep
// working), so older bitstreams carry image pixels at columns 160/161: accept
// only exact legacy markers or the fast 52-slot variant.
// Returns the rate (0 when absent) and sets *ext_slots.
inline int Mt9FrameRateFromMarkers(int marker_word, int info_word,
                                   int *ext_slots) {
  *ext_slots = 0;
  const int fps = FrameRateFromMarker(marker_word);
  if (fps == 0) return 0;
  const int legacy_ext = fps <= 30 ? kImuExtMaxSamplesPerFrame : 0;
  const int n = info_word & 0xff;
  if ((info_word >> 8) != kMt9LegacyImuSamplesPerFrame ||
      (n != legacy_ext && n != kMt9FastImuExtSlots)) return 0;
  *ext_slots = n;
  return fps;
}

// First metadata column of IMU slot i: slots below legacy_slots are the
// legacy columns from 5 (5..67 for the seven SmartSens slots), later slots
// the extension at column 162.
inline int ImuSlotBaseCol(int slot,
                          int legacy_slots = kSmartSensLegacyImuSamplesPerFrame) {
  return slot < legacy_slots
             ? kMetaImuBaseCol + slot * kImuWordsPerSample
             : kImuExtBaseCol + (slot - legacy_slots) * kImuWordsPerSample;
}

// 1.5 frame periods.
inline double ImageGapThresholdForFps(int fps) { return 1.5 / fps; }

static constexpr double kImageGapThresholdSec = 0.040;
static constexpr double kSmartSensV5ImageGapThresholdSec = 0.080;

// SC136HGS row (line) time depends on the FPGA register table. Software 03/04
// use the legacy HTS=362 timing. Software 05 writes HTS=358 and runs SCLK at
// about 15.1875 MHz. Software 06 keeps that SCLK but raises HTS to 452, so its
// exposure telemetry must not be converted with the legacy line time.
static constexpr double kSmartSensLegacyLineTimeSec = 23.868131868e-6;
static constexpr double kSmartSensV5LineTimeSec = 23.572016461e-6;
static constexpr double kSmartSensV6LineTimeSec = 452.0 / 15187500.0;
// At 60 Hz the 02/07 and 04/07 bitstreams switch to the vendor 60 fps timing:
// 24 MHz EXTCLK (SCLK 24.3 MHz) and HTS=364.
static constexpr double kSmartSens60HzLineTimeSec = 364.0 / 24300000.0;
// AR0234 parallel row = 4 * LINE_LENGTH_PCK(612) PIXCLK at 85.714 MHz
// (24 MHz EXTCLK, PLL 50/2, VCO 600 MHz, vt_pix_clk_div 7).
static constexpr double kAr0234LineTimeSec = 2448.0 * 7.0 / 600000000.0;
// AR0234_1600X1200 bitstreams: PIXCLK 90 MHz (PLL 150/8, VCO 450 MHz,
// vt_pix_clk_div 5), row 27.2 us; exposure cap 735 rows (19.99 ms).
static constexpr double kAr0234UxgaLineTimeSec = 2448.0 * 5.0 / 450000000.0;
static constexpr int kAr0234UxgaFixedExposureLines = 735;

inline double Ar0234LineTimeSec(int frame_height) {
  return frame_height == 1200 ? kAr0234UxgaLineTimeSec : kAr0234LineTimeSec;
}
// AR0234 03/07 runs the sensor AE: exposure 2..700 rows (19.992 ms).
// Sensor digital gain is 1x (R0x305E = 0x0080).  Columns 69..72 are each
// camera's R0x3164 exposure and columns 73..76 its R0x312A gain, in host
// order C1, C2, C4, C3.
// R0x3060=0x0026: fine code t=6; applied coarse cap stays 4x.
// Total maximum 4*32/26=4.92308x is the nearest setting not exceeding5x.
// Pair this decoder with AGC5 firmware. SDK digital exposure begins
// opening above 90% of that ceiling (~4.431x).
static constexpr int kAr0234FixedExposureLines = 700;
static constexpr int kAr0234FineGainCode = 6;
static constexpr int kAr0234CoarseCap = 2;  // Table 23, 4x = 2^2
static constexpr double kAr0234AnalogGainMax = 4.0 * 32.0 / 26.0;

// gain_raw == 0 means the metadata word has not been read yet.
inline double Ar0234AnalogGainFromReadback(int gain_raw) {
  if (gain_raw == 0) return kAr0234AnalogGainMax;
  int coarse = (gain_raw >> 11) & 7;
  if (coarse > kAr0234CoarseCap) coarse = kAr0234CoarseCap;
  const int t = kAr0234FineGainCode;
  const double fine = (coarse == 0 || coarse == 2)
                          ? 32.0 / (32.0 - t)
                          : 1.0 / (1.0 - (t / 2) / 16.0);
  return static_cast<double>(1 << coarse) * fine;
}
// 1.5 frame periods of the 33.33 ms AR0234 frame.
static constexpr double kAr0234ImageGapThresholdSec = 0.050;
// Host image order C1, C2, C4, C3.  Each camera runs its own AE.
// Column 68 is the {0xAE, lo} marker described at kSmartSensAeMarkerHigh;
// six-image AR0234 sets the FPGA BayerNR bits for C1/C2 only.
static constexpr int kAr0234AeMarkerCol = 68;
static constexpr int kAr0234AeExpBaseCol = 69;    // R0x3164 lines
static constexpr int kAr0234AeGainBaseCol = 73;   // R0x312A
static constexpr int kAr0234FlashWidthUsCol = 77;
static constexpr int kAr0234FlashPeriod16UsCol = 78;
static constexpr int kAr0234C2PixDivCol = 79;     // C2 R0x302A
static constexpr int kAr0234C2FllCol = 80;        // C2 R0x300A

// Metadata is selected from the marker in columns 0/1. Software 03 has seven
// IMU slots and no AE telemetry; software 04 adds telemetry at columns 68..80.
// Software 05 carries twelve mandatory plus one optional IMU sample and moves
// that telemetry to columns 122..134. Software 06 returns to the software-04
// seven-slot/columns-68..80 layout, but uses the longer HTS=452 line time.
// Software 07 adds USB online upgrade and GNSS at columns 81..105.
// Software 08 adds USB online upgrade to 05: same 13 IMU slots, AE columns,
// 16 Hz timing and zero-filled unused slots; it does not contain GNSS.
// AR0234 03/07 keeps the software-06 seven-slot layout and the column-68
// marker but has no FPGA AEC (the sensor runs its own AE): columns 69..80
// hold the sensor exposure/gain readback. Readback layout 0x1005 carries the
// optional GNSS at 81..105 exactly as SC136HGS 02/07 and the register
// mailboxes at 106..125 (ar0234_diagnostics.h); layouts up to 0x1004 put the
// mailboxes at 81..100 and have no GNSS.
struct SmartSensMetadataLayout {
  int imu_samples_per_frame;
  int ae_marker_col;
  int exposure_base_col;
  int temperature_base_col;
  int gain_base_col;
  int end_col;  // exclusive
  double image_gap_threshold_sec;
  double line_time_sec;
  bool has_ae_telemetry;
  bool zero_fills_unused_imu;
};

inline bool IsSupportedSmartSensFirmware(int hardware_version,
                                         int software_version) {
  if (IsV16BoardHardware(hardware_version) || hardware_version == kSc133HardwareVersion)
    return software_version == kSmartSensSoftwareVersion7;
  if (hardware_version == kAr0234HardwareVersion)
    return software_version == kAr0234SoftwareVersion7;
  return hardware_version == kSmartSensHardwareVersion &&
         (software_version == kSmartSensSoftwareVersion3 ||
          software_version == kSmartSensSoftwareVersion4 ||
          software_version == kSmartSensSoftwareVersion5 ||
          software_version == kSmartSensSoftwareVersion6 ||
          software_version == kSmartSensSoftwareVersion7 ||
          software_version == kSmartSensSoftwareVersion8);
}

inline SmartSensMetadataLayout GetSmartSensMetadataLayout(
    int hardware_version, int software_version) {
  // V1.6 (04/05) has the default-board metadata layout of its sensor.
  if (IsV16BoardHardware(hardware_version))
    hardware_version = SensorFamilyHardwareVersion(hardware_version);
  if (hardware_version == kSc133HardwareVersion && software_version == 7) {
    // Temperature is unsupported. The row time is in metadata column 107.
    return SmartSensMetadataLayout{
        kSmartSensLegacyImuSamplesPerFrame, 68, 69, 73, 77,
        kSc133DiagnosticCol + 1, kImageGapThresholdSec, 0.0, true, false};
  }
  if (hardware_version == kAr0234HardwareVersion &&
      software_version == kAr0234SoftwareVersion7) {
    return SmartSensMetadataLayout{
        kSmartSensLegacyImuSamplesPerFrame,
        -1, -1, -1, -1, 81,
        kAr0234ImageGapThresholdSec,
        kAr0234LineTimeSec,
        false,
        false};
  }
  if (hardware_version == kSmartSensHardwareVersion &&
      (software_version == kSmartSensSoftwareVersion6 ||
       software_version == kSmartSensSoftwareVersion7)) {
    return SmartSensMetadataLayout{
        kSmartSensLegacyImuSamplesPerFrame,
        68, 69, 73, 77, software_version == kSmartSensSoftwareVersion7 ? 106 : 81,
        kImageGapThresholdSec,
        kSmartSensV6LineTimeSec,
        true,
        false};
  }
  if (hardware_version == kSmartSensHardwareVersion &&
      (software_version == kSmartSensSoftwareVersion5 ||
       software_version == kSmartSensSoftwareVersion8)) {
    return SmartSensMetadataLayout{
        kSmartSensV5ImuSamplesPerFrame,
        122, 123, 127, 131, 135,
        kSmartSensV5ImageGapThresholdSec,
        kSmartSensV5LineTimeSec,
        true,
        true};
  }
  if (hardware_version == kSmartSensHardwareVersion &&
      software_version == kSmartSensSoftwareVersion4) {
    return SmartSensMetadataLayout{
        kSmartSensLegacyImuSamplesPerFrame,
        68, 69, 73, 77, 81,
        kImageGapThresholdSec,
        kSmartSensLegacyLineTimeSec,
        true,
        false};
  }
  return SmartSensMetadataLayout{
      kSmartSensLegacyImuSamplesPerFrame,
      -1, -1, -1, -1, 68,
      kImageGapThresholdSec,
      kSmartSensLegacyLineTimeSec,
      false,
      false};
}

// Exposure line time of one frame; frame_rate is the column-160 rate (0 when
// the bitstream does not report it).
inline double SmartSensLineTimeSec(const SmartSensMetadataLayout &layout,
                                   int hardware_version, int frame_rate) {
  return IsSc136FamilyHardware(hardware_version) && frame_rate == 60
             ? kSmartSens60HzLineTimeSec
             : layout.line_time_sec;
}

static constexpr int kSmartSensMaxMetadataCols = kSmartSensImuExtEndCol;
static_assert(kSmartSensMaxMetadataCols <= 1280,
              "the metadata row must fit the 1280-pixel SC136HGS plane");

// FPGA `define PPS_GPRMC_IN (EZ_CAMERA_LINKER_Params.v): pps_sensor_time, the
// FPGA clock disciplined by an external 1 Hz PPS (GPIO2) and $xxRMC (GPIO3):
// UTC seconds since 1970 plus sub / 1e7 (sub in 0.1 us, 0..9999999).  It is
// captured at the instant of the image timestamp (columns 2..4) and of each
// IMU sample stamp, and appended to the metadata row:
//   148      {0xB5, status} (kPpsStatus* bits)
//   149/150  image sec[31:16], sec[15:0]
//   151/152  {0x00, sub[23:16]}, sub[15:0]
//   153      phase error at the last accepted PPS, int16, 0.1 us
//   154      rate correction, int16, LSB 2^-26 (0.0149 ppm), + = clock sped up
//   155      {time steps, RMC seconds fixes}, 8-bit counters since reset
//   1026     {0xB6, underrun seen since reset, n}: n = IMU samples placed in
//            this row's IMU slots
//   1027+2i  sample i of those, in slot order: {sec[7:0], sub[23:16]}, sub[15:0]
// Columns 148..155 are {0xB5, 0} and zeros when no image event was queued for
// the row.  Older bitstreams have image pixels at these columns, so trust the
// block only after kPpsConfirmFrames consecutive frames decode.
static constexpr int kPpsImageCol = 148;
static constexpr int kPpsImageMarkerHigh = 0xB5;
static constexpr int kPpsImuHeaderCol = 1026;
static constexpr int kPpsImuHeaderHigh = 0xB6;
static constexpr int kPpsMaxMetadataCols =
    kPpsImuHeaderCol + 1 + 2 * kImuMaxSamplesPerFrame;
static_assert(kPpsMaxMetadataCols <= 1280,
              "the pps_sensor_time block must fit the SC136HGS plane");
static constexpr uint32_t kPpsTicksPerSec = 10000000;
static constexpr int kPpsConfirmFrames = 3;
static constexpr double kPpsRateLsbPpm = 1e6 / 67108864.0;  // 2^-26

static constexpr int kPpsStatusSynced = 1 << 0;       // time set from GNSS once
static constexpr int kPpsStatusLocked = 1 << 1;       // tracking, last PPS good
static constexpr int kPpsStatusPpsOk = 1 << 2;        // a PPS within 1.5 s
static constexpr int kPpsStatusRmcOk = 1 << 3;        // a valid RMC within 2 s
static constexpr int kPpsStatusHoldover = 1 << 4;     // synced, PPS lost
static constexpr int kPpsStatusRmcMismatch = 1 << 5;  // RMC second differs
static constexpr int kPpsStatusOutlier = 1 << 6;      // last PPS rejected
static constexpr int kPpsStatusReacquire = 1 << 7;    // synced, waiting to re-set

struct PpsMetaBlock {
  bool has_image_time;  // false: no image event was queued for this row
  int status;
  uint32_t sec;
  uint32_t sub;
  int phase_error_ticks;
  int rate_raw;
  int steps;
  int rmc_fixes;
  int imu_entries;
  bool imu_underrun;
};

// cols148_155 = metadata words 148..155, header = word 1026 (MT9 uses 634).
inline bool DecodePpsMetaBlock(const uint16_t cols148_155[8], uint16_t header,
                               PpsMetaBlock *b) {
  const uint16_t *w = cols148_155;
  if ((w[0] >> 8) != kPpsImageMarkerHigh || (header >> 8) != kPpsImuHeaderHigh ||
      (w[3] >> 8) != 0)
    return false;
  const uint32_t sub = (static_cast<uint32_t>(w[3] & 0xff) << 16) | w[4];
  const int n = header & 0x7f;
  if (sub >= kPpsTicksPerSec || n > kImuMaxSamplesPerFrame) return false;
  b->status = w[0] & 0xff;
  b->sec = (static_cast<uint32_t>(w[1]) << 16) | w[2];
  b->sub = sub;
  b->has_image_time = b->status != 0 || b->sec != 0 || sub != 0;
  b->phase_error_ticks = static_cast<int16_t>(w[5]);
  b->rate_raw = static_cast<int16_t>(w[6]);
  b->steps = w[7] >> 8;
  b->rmc_fixes = w[7] & 0xff;
  b->imu_entries = n;
  b->imu_underrun = (header & 0x80) != 0;
  return true;
}

// Exclusive end column of a block whose header reports n IMU entries.
inline int PpsImuEndCol(int n) { return kPpsImuHeaderCol + 1 + 2 * n; }

// Seconds of an entry that carries only sec[7:0]: the value nearest ref_sec.
inline uint32_t PpsSecondsNear(uint32_t ref_sec, unsigned sec_lo8) {
  uint32_t s = (ref_sec & ~0xffu) | (sec_lo8 & 0xffu);
  const int32_t d = static_cast<int32_t>(s - ref_sec);
  if (d > 128) s -= 256;
  else if (d < -128) s += 256;
  return s;
}

// pps_sensor_time in ns since 1970 (a double cannot hold 0.1 us at 2^31 s).
inline int64_t PpsTimeNs(uint32_t sec, uint32_t sub) {
  return static_cast<int64_t>(sec) * 1000000000 + static_cast<int64_t>(sub) * 100;
}

// AE marker column (ae_marker_col) = {0xAE, lo}. lo[3:0] = cam4/3/2/1 present.
// lo[7:4] = per physical sensor C4/C3/C2/C1: the FPGA already applied the
// fast-ISP BayerNR to that sensor's RAW in this frame (bit-exact with the host
// filter), so the host must not filter it again. Older bitstreams send 0.
static constexpr int kSmartSensAeMarkerHigh = 0xAE;
static constexpr int kSmartSensFpgaBayerNrShift = 4;

}  // namespace cyperstereo

#endif  // CYPERSTEREO_SMARTSENS_METADATA_H_
