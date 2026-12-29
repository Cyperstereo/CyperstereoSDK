#ifndef CYPERSTEREO_UVC_MACOS_FRAME_INTEGRITY_H_
#define CYPERSTEREO_UVC_MACOS_FRAME_INTEGRITY_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "../smartsens_metadata.h"
#include "../sc136_frame_integrity.h"

namespace cyperstereo {
namespace uvc {
namespace macos {

struct Result {
  bool ok = false;
  const char* reason = "unconfigured";
  int flagged = 0;
  int checked = 0;
  double timestamp_seconds = -1.0;
};

// Checks tightly packed native YUY2 bytes before the SDK reads metadata or
// publishes image planes. AVFoundation's allocated CVPixelBuffer size cannot
// establish that the USB driver actually filled the entire frame: short frames
// can contain an old buffer tail with a valid but stale metadata timestamp.
//
// This is a corruption filter, not a USB transport repair. It cannot prove every
// accepted image complete (for example, a damaged head with a fresh valid tail).
// The payload continuity heuristic is the same as the Linux backend's detector.
// A highly periodic scene may resemble payload disorder; counters should remain
// visible to callers rather than presenting dropped frames as healthy capture.
//
// State is small and capture-thread-only: no frame copies, hashes or history.
// Configure/Reset must be called on every new capture session. Only accepted
// frames advance the timestamp baseline; a rejected frame cannot poison it.
class FrameIntegrityGuard {
 public:
  using Result = ::cyperstereo::uvc::macos::Result;

  void Configure(int width, int height) {
    row_bytes_ = expected_bytes_ = 0;
    lanes_ = sensor_family_ = 0;
    Reset();
    if (width <= 0 || height <= 0) return;
    const std::size_t w = static_cast<std::size_t>(width);
    const std::size_t h = static_cast<std::size_t>(height);
    const std::size_t maximum = (std::numeric_limits<std::size_t>::max)();
    if (w > maximum / 2 || w * 2 > maximum / h) return;
    row_bytes_ = w * 2;
    expected_bytes_ = row_bytes_ * h;

    // Transport width counts YUY2 pixels (2 bytes); the camera's metadata words
    // occupy byte lanes 0/1 of each 2- or 4-byte sensor pixel in the last row.
    if (height == kSc133FrameHeight && width == 2560) {
      lanes_ = 4;
      sensor_family_ = kSc133HardwareVersion;
    } else if (height == 1024 && (width == 2560 || width == 1280)) {
      lanes_ = width == 2560 ? 4 : 2;
      sensor_family_ = kSmartSensHardwareVersion;
    } else if ((height == 1080 && (width == 3840 || width == 1920)) ||
               (height == 1200 && (width == 3200 || width == 1600))) {
      lanes_ = (width == 3840 || width == 3200) ? 4 : 2;
      sensor_family_ = kAr0234HardwareVersion;
    }
    // MT9V034 and unknown layouts deliberately bypass metadata validation:
    // their lane ordering/clock semantics are not assumed to match SmartSens.
    // Their buffer-size and payload-continuity checks still apply.
  }

  void Reset() {
    have_timestamp_ = false;
    last_timestamp_ticks_ = 0;
  }

  Result Check(const std::uint8_t* data, std::size_t bytes) {
    Result result;
    if (!expected_bytes_) return result;
    if (!data) { result.reason = "null-data"; return result; }
    if (bytes != expected_bytes_) {
      result.reason = "frame-size";
      return result;
    }

    std::uint64_t ticks = 0;
    if (lanes_) {
      const std::size_t metadata_start = expected_bytes_ - row_bytes_;
      // Bounds are checked independently of the recognized geometry so future
      // layout additions cannot accidentally read outside a packed row.
      if (row_bytes_ < static_cast<std::size_t>(4 * lanes_ + 2)) {
        result.reason = "metadata-marker";
        return result;
      }
      const auto word = [&](std::size_t column) -> std::uint16_t {
        const std::size_t index = metadata_start + column * lanes_;
        return static_cast<std::uint16_t>(data[index]) |
               (static_cast<std::uint16_t>(data[index + 1]) << 8);
      };
      const int hardware = word(0), software = word(1);
      if (SensorFamilyHardwareVersion(hardware) != sensor_family_ ||
          !IsSupportedSmartSensFirmware(hardware, software)) {
        result.reason = "metadata-marker";
        return result;
      }
      if (sensor_family_ == kSc133HardwareVersion && !ValidSc133Frame(word)) {
        result.reason = "sc133-frame-status";
        return result;
      }
      const std::uint64_t half_days = word(2);
      const std::uint64_t subsecond = word(3);
      const std::uint64_t seconds = word(4);
      if (subsecond >= 10000 || seconds >= 43200) {
        result.reason = "metadata-timestamp";
        return result;
      }
      ticks = (half_days * 43200 + seconds) * 10000 + subsecond;
      result.timestamp_seconds = static_cast<double>(ticks) / 10000.0;
      if (have_timestamp_ && ticks <= last_timestamp_ticks_) {
        result.reason = "timestamp-nonmonotonic";
        return result;
      }
      // A normal 12-hour transition increments half_days and remains monotonic.
      // Do not infer a daily rollover from a backward timestamp: the protocol
      // does not establish such a wrap, and stale tails can look like a reset.
      // A caller starting a genuinely new device clock must explicitly Reset.
    }

    const bool torn = CheckPayloadOrder(data, bytes, &result);
    if (torn) {
      result.reason = "payload-order";
      return result;
    }
    if (lanes_) {
      last_timestamp_ticks_ = ticks;
      have_timestamp_ = true;
    }
    result.ok = true;
    result.reason = "ok";
    return result;
  }

 private:
  bool CheckPayloadOrder(const std::uint8_t* frame, std::size_t bytes,
                         Result* result) const {
    const auto sc136 = sc136_integrity::CheckPacked(frame, bytes, row_bytes_);
    if (sc136.checked) {
      result->checked = sc136.checked;
      result->flagged = sc136.flagged;
      return sc136.torn;
    }
    // Match linux/uvc-v4l2.cc frame_has_payload_order_slip: compare pixels
    // two Bayer rows apart across FX3 payload boundaries and inside payloads.
    // The 28,672-byte USB payload includes a 16-byte UVC header; packed image
    // data therefore has a 28,656-byte cadence. Step 4 keeps one camera lane.
    const std::size_t payload = 28656;
    const std::size_t step = 4;
    if (row_bytes_ == 0 || row_bytes_ >= payload / 2 ||
        bytes < 3 * payload)
      return false;
    const std::size_t distance = 2 * row_bytes_;
    std::size_t window = (std::min)(distance, payload - distance);
    window -= window % step;
    if (window < 16 * step) return false;
    const std::uint32_t samples = static_cast<std::uint32_t>(window / step);
    // Subtraction in the limit avoids size_t overflow on an invalid huge size.
    const std::size_t end = bytes - distance - window;
    for (std::size_t boundary = payload; boundary <= end; boundary += payload) {
      std::uint32_t seam = 0, inner = 0;
      for (std::size_t j = 0; j < window; j += step) {
        const int current = frame[boundary + j];
        const int before = frame[boundary + j - distance];
        const int after = frame[boundary + distance + j];
        seam += static_cast<std::uint32_t>(current > before ? current - before
                                                           : before - current);
        inner += static_cast<std::uint32_t>(after > current ? after - current
                                                           : current - after);
      }
      if (2 * seam > 4 * inner + 3 * samples) ++result->flagged;
      ++result->checked;
    }
    return result->checked >= 16 && result->flagged * 4 >= result->checked;
  }

  std::size_t row_bytes_ = 0;
  std::size_t expected_bytes_ = 0;
  int lanes_ = 0;
  int sensor_family_ = 0;
  bool have_timestamp_ = false;
  std::uint64_t last_timestamp_ticks_ = 0;
};

}  // namespace macos
}  // namespace uvc
}  // namespace cyperstereo

#endif  // CYPERSTEREO_UVC_MACOS_FRAME_INTEGRITY_H_
