// UVC class-request and descriptor helpers shared by the libusb backend
// (Android / Linux / macOS diagnostic) and the AVFoundation backend, which
// uses libusb only for Extension Unit control on the default endpoint.
#ifndef CYPERSTEREO_UVC_LIBUSB_COMMON_H_
#define CYPERSTEREO_UVC_LIBUSB_COMMON_H_

#if __has_include(<libusb-1.0/libusb.h>)
#include <libusb-1.0/libusb.h>
#else
#include <libusb.h>
#endif

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../cyperstereo.h"

CYPERSTEREO_BEGIN_NAMESPACE

namespace uvc {
namespace usb {

constexpr uint8_t kClassVideo = 0x0E;
constexpr uint8_t kSubclassVideoControl = 0x01;
constexpr uint8_t kSubclassVideoStreaming = 0x02;
constexpr uint8_t kCsInterface = 0x24;

// VideoControl class-specific descriptor subtypes.
constexpr uint8_t kVcHeader = 0x01;
constexpr uint8_t kVcProcessingUnit = 0x05;
constexpr uint8_t kVcExtensionUnit = 0x06;

// VideoStreaming class-specific descriptor subtypes.
constexpr uint8_t kVsInputHeader = 0x01;
constexpr uint8_t kVsFormatUncompressed = 0x04;
constexpr uint8_t kVsFrameUncompressed = 0x05;
constexpr uint8_t kVsFormatMjpeg = 0x06;
constexpr uint8_t kVsFrameMjpeg = 0x07;

// Requests (UVC 1.5 table A-8).
constexpr uint8_t kSetCur = 0x01;
constexpr uint8_t kGetCur = 0x81;
constexpr uint8_t kGetMin = 0x82;
constexpr uint8_t kGetMax = 0x83;
constexpr uint8_t kGetRes = 0x84;
constexpr uint8_t kGetLen = 0x85;
constexpr uint8_t kGetInfo = 0x86;
constexpr uint8_t kGetDef = 0x87;

// VideoStreaming interface control selectors.
constexpr uint8_t kVsProbeControl = 0x01;
constexpr uint8_t kVsCommitControl = 0x02;

// Processing Unit control selectors.
constexpr uint8_t kPuBrightness = 0x02;
constexpr uint8_t kPuContrast = 0x03;
constexpr uint8_t kPuGain = 0x04;

constexpr unsigned kControlTimeoutMs = 3000;

inline uint16_t Le16(const uint8_t *p) {
  return static_cast<uint16_t>(p[0] | (p[1] << 8));
}
inline uint32_t Le32(const uint8_t *p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}
inline void PutLe16(uint8_t *p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
}
inline void PutLe32(uint8_t *p, uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}

// Class-specific request addressed to an entity of an interface. For an
// interface-level control (probe/commit) pass entity 0.
// Returns the number of bytes transferred or a negative libusb error.
inline int ClassRequest(libusb_device_handle *handle, uint8_t request,
                        uint8_t selector, uint8_t entity, uint8_t interface,
                        uint8_t *data, uint16_t length) {
  const bool set = (request & 0x80) == 0;
  const uint8_t type = static_cast<uint8_t>(
      (set ? LIBUSB_ENDPOINT_OUT : LIBUSB_ENDPOINT_IN) |
      LIBUSB_REQUEST_TYPE_CLASS | LIBUSB_RECIPIENT_INTERFACE);
  return libusb_control_transfer(
      handle, type, request, static_cast<uint16_t>(selector << 8),
      static_cast<uint16_t>((entity << 8) | interface), data, length,
      kControlTimeoutMs);
}

struct FrameDesc {
  uint8_t index = 0;
  int width = 0;
  int height = 0;
  uint32_t default_interval = 0;     // 100 ns units
  std::vector<uint32_t> intervals;   // discrete intervals, if any
  uint32_t min_interval = 0;         // continuous range (intervals empty)
  uint32_t max_interval = 0;
  uint32_t step_interval = 0;
};

struct FormatDesc {
  uint8_t index = 0;
  uint32_t fourcc = 0;  // first four GUID bytes, little endian ('YUY2')
  bool mjpeg = false;
  std::vector<FrameDesc> frames;
};

struct UvcTopology {
  int vc_interface = -1;
  int vs_interface = -1;
  uint16_t bcd_uvc = 0;
  int processing_unit = -1;
  std::vector<int> extension_units;
  uint8_t stream_endpoint = 0;
  bool stream_is_bulk = false;
  std::vector<FormatDesc> formats;

  bool valid() const { return vc_interface >= 0 && vs_interface >= 0; }

  // Probe/commit block length, by UVC revision.
  uint16_t probe_length() const {
    if (bcd_uvc >= 0x0150) return 48;
    if (bcd_uvc >= 0x0110) return 34;
    return 26;
  }

  bool has_frame_size(int width, int height) const {
    for (const auto &format : formats)
      for (const auto &frame : format.frames)
        if (frame.width == width && frame.height == height) return true;
    return false;
  }
};

inline FrameDesc ParseFrame(const uint8_t *d, int len) {
  FrameDesc frame;
  if (len < 26) return frame;
  frame.index = d[3];
  frame.width = Le16(d + 5);
  frame.height = Le16(d + 7);
  frame.default_interval = Le32(d + 21);
  const int type = d[25];
  if (type == 0 && len >= 38) {
    frame.min_interval = Le32(d + 26);
    frame.max_interval = Le32(d + 30);
    frame.step_interval = Le32(d + 34);
  } else {
    for (int i = 0; i < type && 26 + 4 * (i + 1) <= len; ++i)
      frame.intervals.push_back(Le32(d + 26 + 4 * i));
  }
  return frame;
}

inline void ParseVideoControl(const uint8_t *extra, int length,
                              UvcTopology *topo) {
  for (int pos = 0; pos + 3 <= length;) {
    const int len = extra[pos];
    if (len < 3 || pos + len > length) break;
    const uint8_t *d = extra + pos;
    if (d[1] == kCsInterface) {
      if (d[2] == kVcHeader && len >= 5) topo->bcd_uvc = Le16(d + 3);
      else if (d[2] == kVcProcessingUnit && len >= 4)
        topo->processing_unit = d[3];
      else if (d[2] == kVcExtensionUnit && len >= 4)
        topo->extension_units.push_back(d[3]);
    }
    pos += len;
  }
}

inline void ParseVideoStreaming(const uint8_t *extra, int length,
                                UvcTopology *topo) {
  FormatDesc *current = nullptr;
  for (int pos = 0; pos + 3 <= length;) {
    const int len = extra[pos];
    if (len < 3 || pos + len > length) break;
    const uint8_t *d = extra + pos;
    if (d[1] == kCsInterface) {
      switch (d[2]) {
        case kVsInputHeader:
          if (len >= 7) topo->stream_endpoint = d[6];
          break;
        case kVsFormatUncompressed:
        case kVsFormatMjpeg: {
          FormatDesc format;
          format.index = d[3];
          format.mjpeg = d[2] == kVsFormatMjpeg;
          format.fourcc = format.mjpeg
                              ? static_cast<uint32_t>('M' | ('J' << 8) |
                                                      ('P' << 16) | ('G' << 24))
                              : (len >= 9 ? Le32(d + 5) : 0);
          topo->formats.push_back(format);
          current = &topo->formats.back();
        } break;
        case kVsFrameUncompressed:
        case kVsFrameMjpeg:
          if (current) current->frames.push_back(ParseFrame(d, len));
          break;
        default:
          break;
      }
    }
    pos += len;
  }
}

// Walks the active configuration: first VideoControl interface, and the first
// VideoStreaming interface after it. Bulk streaming uses alt setting 0.
inline bool ParseTopology(libusb_device *dev, UvcTopology *topo) {
  libusb_config_descriptor *config = nullptr;
  if (libusb_get_active_config_descriptor(dev, &config) != 0 || !config)
    return false;
  for (int i = 0; i < config->bNumInterfaces; ++i) {
    const libusb_interface &intf = config->interface[i];
    if (intf.num_altsetting < 1) continue;
    const libusb_interface_descriptor &alt0 = intf.altsetting[0];
    if (alt0.bInterfaceClass != kClassVideo) continue;
    if (alt0.bInterfaceSubClass == kSubclassVideoControl &&
        topo->vc_interface < 0) {
      topo->vc_interface = alt0.bInterfaceNumber;
      ParseVideoControl(alt0.extra, alt0.extra_length, topo);
    } else if (alt0.bInterfaceSubClass == kSubclassVideoStreaming &&
               topo->vs_interface < 0) {
      topo->vs_interface = alt0.bInterfaceNumber;
      ParseVideoStreaming(alt0.extra, alt0.extra_length, topo);
      for (int e = 0; e < alt0.bNumEndpoints; ++e) {
        const libusb_endpoint_descriptor &ep = alt0.endpoint[e];
        if ((ep.bmAttributes & LIBUSB_TRANSFER_TYPE_MASK) ==
                LIBUSB_TRANSFER_TYPE_BULK &&
            (ep.bEndpointAddress & LIBUSB_ENDPOINT_IN)) {
          topo->stream_endpoint = ep.bEndpointAddress;
          topo->stream_is_bulk = true;
        }
      }
    }
  }
  libusb_free_config_descriptor(config);
  return topo->valid();
}

inline std::string ReadStringDescriptor(libusb_device_handle *handle,
                                        uint8_t index) {
  if (!handle || index == 0) return std::string();
  unsigned char buffer[256] = {};
  const int n = libusb_get_string_descriptor_ascii(handle, index, buffer,
                                                   sizeof(buffer));
  return n > 0 ? std::string(reinterpret_cast<char *>(buffer),
                             static_cast<size_t>(n))
               : std::string();
}

}  // namespace usb
}  // namespace uvc

CYPERSTEREO_END_NAMESPACE

#endif  // CYPERSTEREO_UVC_LIBUSB_COMMON_H_
