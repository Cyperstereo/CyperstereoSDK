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
#ifndef CYPERSTEREO_UVC_V4L2_H_
#define CYPERSTEREO_UVC_V4L2_H_

#include "../uvc.h"
#include "../thread_priority.h"
#include "../sc136_frame_integrity.h"
#include "stream_watchdog.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/utsname.h>

#include <linux/usb/video.h>
#include <linux/usbdevice_fs.h>
#include <linux/uvcvideo.h>
#include <linux/videodev2.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <mutex>
#include <atomic>

CYPERSTEREO_BEGIN_NAMESPACE

namespace uvc {

// select() timeout (microseconds).  A larger window reduces busy-looping and
// avoids false "no data" judgments when the system is briefly loaded; 100ms
// keeps the polling thread responsive while not burning CPU.
#define UVC_V4L2_SELECT_TIMEOUT_US 100000

// The general watchdog tolerates five empty polls and fires on the sixth.
#define NO_DATA_MAX_COUNT 5
#define LIVING_MAX_COUNT 9000

// Number of V4L2 (kernel) capture buffers.  A deeper queue lets the kernel keep
// DMA'ing while the user thread is briefly preempted, and rides out short
// bursts of USB errors.  This is harmless headroom; it does NOT fix transfer
// errors (e.g. -EPROTO/-71) that originate at the USB/controller layer.
#define UVC_V4L2_BUFFER_COUNT 32


struct throw_error {
  throw_error() = default;

  explicit throw_error(const std::string &s) {
    ss << s;
  }

  ~throw_error() noexcept(false) {
    throw std::runtime_error(ss.str());
    // throw device_error(ss.str());
  }

  template<class T>
  throw_error &operator<<(const T &val) {
    ss << val;
    return *this;
  }

  std::ostringstream ss;
};

static int xioctl(int fh, int request, void *arg) {
  int r;
  do {
    r = ioctl(fh, request, arg);
  } while (r < 0 && errno == EINTR);
  return r;
}

// Some vendor ARM sysroots ship a C++11 libstdc++ without
// std::this_thread::sleep_for.  This file is Linux-only, so use the POSIX
// primitive directly and preserve the remaining delay if a signal interrupts
// the sleep.
static void sleep_for_milliseconds(unsigned int milliseconds) {
  timespec request;
  request.tv_sec = milliseconds / 1000U;
  request.tv_nsec = static_cast<long>(milliseconds % 1000U) * 1000000L;
  timespec remaining;
  while (nanosleep(&request, &remaining) < 0 && errno == EINTR) {
    request = remaining;
  }
}

// V4L2 sets DEVICE_CAPS on modern multi-node drivers and puts the capabilities
// of this particular /dev/videoX node in device_caps. Older/vendor kernels may
// not expose that flag (or even that struct member in their headers), so fall
// back to the legacy capabilities field without changing the selected ABI.
// FX3 producer ping-pong slip detector.
//
// The FX3 fills its GPIF sockets 0/1 alternately with CY_FX_UVC_BUF_FULL_SIZE
// (28656) data bytes each, while the MANUAL_MANY_TO_ONE DMA channel drains them
// strictly round-robin.  If one socket ever gains or loses a buffer relative to
// the other, every pair of payloads in every later frame reaches the host in
// swapped order.  On the dual-camera build a frame is 92 payloads (even), so
// the swapped frames still have exactly the right length, a correct metadata
// row and no V4L2 error flag -- every other check here passes them.
//
// For SC136 use both sides of each cut and its actual split column.
// Keep the older payload check below for other formats and overrides.
// Pixels 2 rows apart (same Bayer phase, same lane) are compared across each
// boundary and, as a reference, entirely inside the payload that follows it.
// The window is capped so the reference pairs never leave that payload, which
// keeps wide layouts (4 x AR0234: 7680-byte rows, 2 rows > half a payload)
// covered.
static bool frame_has_payload_order_slip(const uint8_t *frame, size_t len,
                                         size_t row_bytes, size_t payload_bytes,
                                         int *flagged_out, int *checked_out) {
  const auto sc136 = sc136_integrity::CheckPacked(frame, len, row_bytes, payload_bytes);
  if (sc136.checked) {
    if (flagged_out) *flagged_out = sc136.flagged;
    if (checked_out) *checked_out = sc136.checked;
    return sc136.torn;
  }
  const size_t step = 4;  // keeps one camera lane on 16- and 32-bit packing
  const size_t dist = 2 * row_bytes;
  int flagged = 0;
  int checked = 0;
  if (row_bytes == 0 || payload_bytes <= dist || len < 3 * payload_bytes)
    return false;
  size_t window = std::min(dist, payload_bytes - dist);
  window -= window % step;
  if (window < 16 * step)
    return false;
  for (size_t b = payload_bytes; b + dist + window <= len; b += payload_bytes) {
    uint32_t seam = 0;
    uint32_t inner = 0;
    for (size_t j = 0; j < window; j += step) {
      seam += static_cast<uint32_t>(std::abs(static_cast<int>(frame[b + j]) -
                                             static_cast<int>(frame[b + j - dist])));
      inner += static_cast<uint32_t>(std::abs(static_cast<int>(frame[b + dist + j]) -
                                              static_cast<int>(frame[b + j])));
    }
    const uint32_t samples = static_cast<uint32_t>(window / step);
    // seam_mean > 2 * inner_mean + 1.5 grey levels
    if (2 * seam > 4 * inner + 3 * samples)
      ++flagged;
    ++checked;
  }
  if (flagged_out) *flagged_out = flagged;
  if (checked_out) *checked_out = checked;
  return checked >= 16 && flagged * 4 >= checked;
}

static uint32_t effective_device_caps(const v4l2_capability &cap) {
#ifdef V4L2_CAP_DEVICE_CAPS
  if (cap.capabilities & V4L2_CAP_DEVICE_CAPS)
    return cap.device_caps;
#endif
  return cap.capabilities;
}

// True for strings that look like a PCI BDF (e.g. "0000:00:14.0"). Some kernels
// expose the USB host controller's PCI slot as usbN/serial; that must never be
// treated as a camera serial number.
static bool looks_like_pci_bdf(const std::string &s) {
  // Minimal shape: hex:hex:hex.digit  (at least one ':' and a '.' near the end)
  const auto colon = s.find(':');
  const auto dot = s.rfind('.');
  if (colon == std::string::npos || dot == std::string::npos || dot + 1 >= s.size())
    return false;
  if (dot < colon) return false;
  for (char c : s) {
    if (!(std::isxdigit(static_cast<unsigned char>(c)) || c == ':' || c == '.'))
      return false;
  }
  return true;
}

// Read the USB device serial number from sysfs. V4L2 exposes the video node
// under /sys/class/video4linux/<name>/device (= USB interface); the parent is
// the USB device, which may carry a "serial" attribute. Do NOT walk further
// up to the USB host: that path's "serial" is the PCI BDF of the xHCI
// controller (observed as "0000:00:14.0" when FX3 iSerial is unset).
static std::string read_serial_number(const std::string &video_device) {
  const std::string path =
      "/sys/class/video4linux/" + video_device + "/device/../serial";
  std::ifstream serial_file(path);
  if (!serial_file) return "";
  std::string serial;
  std::getline(serial_file, serial);
  // Trim trailing whitespace / CR.
  while (!serial.empty() &&
         std::isspace(static_cast<unsigned char>(serial.back())))
    serial.pop_back();
  if (serial.empty() || looks_like_pci_bdf(serial)) return "";
  return serial;
}

static std::string trim_sysfs_string(std::string s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
    s.pop_back();
  size_t start = 0;
  while (start < s.size() &&
         std::isspace(static_cast<unsigned char>(s[start]))) {
    ++start;
  }
  return start == 0 ? s : s.substr(start);
}

static std::string read_sysfs_line(const std::string &path) {
  std::ifstream f(path);
  if (!f) return "";
  std::string line;
  std::getline(f, line);
  return trim_sysfs_string(line);
}

static std::string read_sysfs_symlink_basename(const std::string &path) {
  char buf[PATH_MAX];
  const ssize_t len = ::readlink(path.c_str(), buf, sizeof(buf) - 1);
  if (len <= 0) return "";
  buf[len] = '\0';
  std::string target(buf);
  const auto slash = target.rfind('/');
  return slash == std::string::npos ? target : target.substr(slash + 1);
}

static std::string video_node_from_dev_path(const std::string &dev_path) {
  const auto slash = dev_path.rfind('/');
  return slash == std::string::npos ? dev_path : dev_path.substr(slash + 1);
}

// Host Linux UVC driver & kernel snapshot probed from /sys and uname() once at
// stream start (no root privileges or external dependencies required).  Lets
// customers immediately spot stock UVC_URBS=5 starvation, USB 2.0 downgrades,
// PREEMPT_RT scheduling sensitivity, nodrop=0 silent drops, and slow CMA
// STREAMON stalls without kernel disassembly or UART hookups.
struct uvc_host_env {
  std::string driver;          // e.g. "uvcvideo" or "uvcvideo_256"
  bool is_builtin = false;     // true when /sys/module/<drv> exists w/o initstate
  int nodrop = -1;             // 0, 1, or -1 if unknown
  int urbs_param = -1;         // >0 if kernel exposes urbs/uvc_urbs sysfs param
  int usb_speed_mbps = -1;     // 5000 (USB3), 480 (USB2), etc., or -1
  std::string kernel_release;  // utsname.release (e.g. "6.1.99")
  std::string kernel_version;  // utsname.version (e.g. "#1 SMP PREEMPT_RT ...")
  bool is_preempt_rt = false;

  bool has_patched_urbs_driver() const {
    if (urbs_param >= 32) return true;
    // Out-of-tree replacement modules (e.g. uvcvideo_256, uvcvideo_diag) carry
    // a distinct USB driver name alongside built-in uvcvideo.
    return !driver.empty() && driver != "uvcvideo";
  }
};

static uvc_host_env probe_uvc_host_env(const std::string &dev_path) {
  uvc_host_env env;
  const std::string node = video_node_from_dev_path(dev_path);
  const std::string sys_base = "/sys/class/video4linux/" + node;

  env.driver = read_sysfs_symlink_basename(sys_base + "/device/driver");
  if (!env.driver.empty()) {
    const std::string mod_dir = "/sys/module/" + env.driver;
    struct stat st;
    if (stat(mod_dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
      const std::string initstate = read_sysfs_line(mod_dir + "/initstate");
      env.is_builtin = initstate.empty();
    }
    const std::string nodrop_s =
        read_sysfs_line(mod_dir + "/parameters/nodrop");
    if (!nodrop_s.empty()) {
      if (nodrop_s == "Y" || nodrop_s == "y")
        env.nodrop = 1;
      else if (nodrop_s == "N" || nodrop_s == "n")
        env.nodrop = 0;
      else
        env.nodrop = std::atoi(nodrop_s.c_str());
    }
    std::string urbs_s = read_sysfs_line(mod_dir + "/parameters/urbs");
    if (urbs_s.empty())
      urbs_s = read_sysfs_line(mod_dir + "/parameters/uvc_urbs");
    if (!urbs_s.empty()) {
      const int n = std::atoi(urbs_s.c_str());
      if (n > 0) env.urbs_param = n;
    }
  }

  const std::string speed_s = read_sysfs_line(sys_base + "/device/../speed");
  if (!speed_s.empty()) {
    const int sp = std::atoi(speed_s.c_str());
    if (sp > 0) env.usb_speed_mbps = sp;
  }

  struct utsname uts;
  if (uname(&uts) == 0) {
    env.kernel_release = uts.release;
    env.kernel_version = uts.version;
  }
  const std::string proc_ver = read_sysfs_line("/proc/version");
  env.is_preempt_rt =
      (env.kernel_version.find("PREEMPT_RT") != std::string::npos) ||
      (proc_ver.find("PREEMPT_RT") != std::string::npos);

  return env;
}

struct buffer {
  void *start;
  size_t length;
};

struct context {
  context() {
    // VLOG(2) << __func__;
  }

  ~context() {
    // VLOG(2) << __func__;
  }
};

struct device {
  const std::shared_ptr<context> parent;

  std::string dev_name;  // Device name (typically of the form /dev/video*)

  std::string name;  // Device description name
  std::string serial_number;  // USB device serial number (if available)
  int vid, pid, mi;  // Vendor ID, product ID, and multiple interface index
  int fd = -1;       // File descriptor for this device

  int width, height, format, fps;
  video_channel_callback callback = nullptr;

  bool is_capturing = false;
  int last_start_error = 0;
  std::vector<buffer> buffers;
  // Buffers handed to the consumer and not yet requeued by its release
  // continuation.  A light restart must leave these to the consumer: vb2
  // rejects a second QBUF of the same index.  Guarded by device_mutex.
  std::vector<bool> buf_in_consumer;
  // Bumped whenever the buffer set is reallocated, so a release continuation
  // from the previous set cannot requeue an index of the new one.
  uint32_t buffer_generation = 0;

  std::thread thread;
  std::mutex device_mutex; // 新增互斥锁
  
  int no_data_count = 0;
  FastStreamWatchdog fast_watchdog;
  const bool fast_watchdog_enabled = [] {
    const char *v = std::getenv("CYPERSTEREO_UVC_FAST_WATCHDOG");
    return v && strcmp(v, "1") == 0;
  }();
  int living_count = 0;
  std::atomic<bool> stop{false};

  // --- stall diagnostics -----------------------------------------------------
  // Collected per-frame so that when a "stream time out" fires we can tell
  // WHERE the pipeline broke:
  //   - poll gap large  -> this (capture) thread was starved of CPU
  //                        (host overload / scheduling problem)
  //   - callback slow   -> consumer side too slow (SetStreamData / main-thread
  //                        mutex contention backing up into the poll thread)
  //   - both small      -> frames simply stopped arriving from the device
  //                        (USB link / FX3 / FPGA side; check dmesg for EPROTO)
  using diag_clock = std::chrono::steady_clock;
  diag_clock::time_point last_dqbuf_time{};    // last successful VIDIOC_DQBUF
  diag_clock::time_point last_poll_time{};     // previous poll() entry
  double max_poll_gap_ms = 0;    // worst poll-loop starvation since last report
  double max_cb_ms = 0;          // worst callback (consumer) time
  double max_frame_gap_ms = 0;   // worst inter-frame arrival gap
  uint64_t diag_frames = 0;

  // --- host UVC driver / kernel environment & frame-gap diagnostics ----------
  uvc_host_env host_env;
  bool host_env_logged = false;
  uint64_t frame_gap_events = 0;
  diag_clock::time_point last_frame_gap_log_time{};
  bool urb_starvation_hint_logged = false;

  void log_host_uvc_env(double streamon_ms) {
    host_env = probe_uvc_host_env(dev_name);

    // Slow STREAMON (>200 ms) happens e.g. when a kernel leaves CONFIG_MIGRATION
    // unset so dma_alloc_noncontiguous() logs cma_alloc ret: -38 for every URB
    // after VS_COMMIT_CONTROL, starving FX3 before the first URB is submitted.
    if (streamon_ms > 200.0) {
      std::cout << "[uvc-env] WARN VIDIOC_STREAMON took " << streamon_ms
                << "ms (>200ms) on " << dev_name
                << " - slow kernel DMA/CMA URB allocation can stall FX3 before "
                   "the first URB is submitted; check `dmesg | grep -i cma` "
                   "(CONFIG_MIGRATION unset causes cma_alloc ret: -38)"
                << std::endl;
    }

    if (host_env_logged)
      return;
    host_env_logged = true;

    const double avg_mbps =
        (width > 0 && height > 0 && fps > 0)
            ? (static_cast<double>(width) * static_cast<double>(height) * 2.0 *
               static_cast<double>(fps)) /
                  (1024.0 * 1024.0)
            : 0.0;

    std::cout << "[uvc-env] dev=" << dev_name
              << " driver=" << (host_env.driver.empty() ? "unknown" : host_env.driver)
              << (host_env.driver.empty()
                      ? ""
                      : (host_env.is_builtin ? " (builtin)" : " (module)"));
    if (host_env.urbs_param > 0)
      std::cout << " urbs=" << host_env.urbs_param;
    if (host_env.nodrop >= 0)
      std::cout << " nodrop=" << host_env.nodrop;
    if (host_env.usb_speed_mbps > 0)
      std::cout << " usb_speed=" << host_env.usb_speed_mbps << "M";
    if (!host_env.kernel_release.empty()) {
      std::cout << " kernel=" << host_env.kernel_release
                << (host_env.is_preempt_rt ? " (PREEMPT_RT)" : "");
    }
    if (avg_mbps > 0.0) {
      std::cout << " stream=" << width << "x" << height << "@" << fps
                << " (~" << static_cast<int>(std::lround(avg_mbps)) << "MB/s)";
    }
    std::cout << " streamon=" << streamon_ms << "ms" << std::endl;

    if (host_env.usb_speed_mbps > 0 && host_env.usb_speed_mbps < 5000 &&
        avg_mbps > 35.0) {
      std::cout << "[uvc-env] WARN USB link speed is "
                << host_env.usb_speed_mbps
                << "M (USB 2.0) for ~"
                << static_cast<int>(std::lround(avg_mbps))
                << " MB/s stream - check USB 3.0 cable/port!" << std::endl;
    }

    if (avg_mbps >= 80.0 && !host_env.has_patched_urbs_driver()) {
      std::cout << "[uvc-env] NOTE high-bandwidth stream (~"
                << static_cast<int>(std::lround(avg_mbps))
                << " MB/s) on standard '"
                << (host_env.driver.empty() ? "uvcvideo" : host_env.driver)
                << "'" << (host_env.is_preempt_rt ? " + PREEMPT_RT" : "")
                << ": stock Linux UVC_URBS=5 buffers only ~0.5 ms (~140 KB) "
                   "and drops frames under ISP/encode/IO load. If short frames "
                   "(missing N*" << slip_payload_bytes
                << "B), frame gaps, or [fx3-stats] anomaly+ appear, increase "
                   "kernel UVC_URBS to 64~256 (or install a patched uvcvideo "
                   "module such as uvcvideo_256.ko)."
                << std::endl;
    }

    if (avg_mbps >= 80.0 && host_env.nodrop == 0) {
      std::cout << "[uvc-env] NOTE uvcvideo.nodrop=0: kernel silently drops "
                   "short/errored frames before userspace sees them (drops "
                   "surface only as frame gaps or [fx3-stats] anomaly+). Set "
                   "uvcvideo.nodrop=1 when diagnosing drops."
                << std::endl;
    }
  }

  // --- errored / short frame filter ------------------------------------------
  // With uvcvideo.nodrop=1 the kernel DELIVERS buffers whose USB transfer had
  // an error or ended short instead of silently dropping them.  Such a buffer
  // is only partially rewritten: its TAIL still holds the bytes of the frame
  // that occupied the same mmap slot one queue-cycle ago (UVC_V4L2_BUFFER_COUNT
  // = 32 buffers -> 32 frames = ~1067ms old).  The embedded metadata row is
  // the LAST row of the frame, i.e. exactly in that stale tail, so one bad
  // transfer shows up as a ~1.1s timestamp jump (33 frame periods) while the
  // stream itself never stops.  Detect via V4L2_BUF_FLAG_ERROR / bytesused and
  // skip the frame instead of parsing stale metadata.
  uint32_t full_frame_bytes = 0;   // steady-state bytesused of a good frame
  uint64_t bad_frame_count = 0;

  // Full-length frames whose FX3 payloads arrive pair-swapped (see
  // frame_has_payload_order_slip).  The device stays in that state until its
  // pipe is re-armed, so such frames are dropped and, once confirmed on
  // consecutive frames, the stream is restarted (STREAMOFF -> CLEAR_FEATURE ->
  // FX3 ApplnStop, STREAMON -> ApplnStart re-arms DMA + GPIF at socket 0).
  // CYPERSTEREO_UVC_SLIP_DETECT=0 disables it; CYPERSTEREO_UVC_SLIP_PAYLOAD
  // overrides the FX3 payload data size (default 28656).
  const bool slip_detect_enabled = [] {
    const char *v = std::getenv("CYPERSTEREO_UVC_SLIP_DETECT");
    return v == nullptr || std::atoi(v) != 0;
  }();
  const size_t slip_payload_bytes = [] {
    const char *v = std::getenv("CYPERSTEREO_UVC_SLIP_PAYLOAD");
    const long n = v == nullptr ? 0 : std::atol(v);
    return n > 0 ? static_cast<size_t>(n) : static_cast<size_t>(28656);
  }();
  int slip_consecutive = 0;
  uint64_t slip_frame_count = 0;

  // Bad-frame STORM detector.  A single link error normally costs one short
  // frame.  But a link error can also knock the FX3's GPIF/DMA out of
  // alignment with its UVC framing, after which EVERY OTHER frame arrives
  // short (identical bytesused) indefinitely -- observed as 30fps dropping to
  // ~17fps with an endless [v4l2] BAD FRAME stream.  The device cannot heal
  // itself; restarting the video stream (STREAMOFF/ON) forces the firmware to
  // re-arm and realign.  Threshold: normal isolated events produce 1-3 bad
  // frames, a misalignment storm produces ~15/s, so 10 within 2s is decisive.
  diag_clock::time_point bad_window_start{};
  int bad_in_window = 0;
  // FAST-PATH misalignment detectors.  Two fingerprints of the
  // stuck-misaligned state, both far faster than the generic 10-frame
  // threshold (~550-600 ms at the observed ~15-18 bad/s alternating rate):
  //  1) Short frames with IDENTICAL bytesused repeating (stable offset,
  //     e.g. every other frame short by exactly 57312).  3 within the
  //     window is decisive (~200 ms).
  //  2) Bad-frame DENSITY: the misaligned offset can also drift, giving
  //     varying short lengths (observed 5054732 / 5186552 / 5185568 in one
  //     event, which fingerprint 1 misses), and EPROTO completions can mix
  //     zero-length ERROR buffers into the same burst (observed x86 event:
  //     3 shorts + zero-length errors took 549 ms to reach the generic
  //     10-frame threshold because zero-length was excluded here).
  //     Threshold history: 4 -> 6.  Firmware "solution five" now self-resyncs
  //     after 2 anomalous frames (~66 ms; was 3 until 2026-07),
  //     surfacing 2-3 bad frames here; a
  //     threshold of 4 would fire a redundant SECOND restart on top of the
  //     device's own recovery.  6 also stops penalizing transient URB-error
  //     bursts (AMD host: ~3 ERROR-flagged frames per burst, self-recovering
  //     -- a restart added 150 ms of outage for nothing).  A genuine wedge on
  //     old firmware still trips 6-in-window ~130 ms later than 4 did.
  // Zero-length restart artifacts never reach this detector: they are
  // filtered by the post-STREAMON grace period, so any zero-length buffer
  // seen here is a genuine mid-stream transfer error.  Deliberately NOT
  // reset by the good frames interleaved in the alternating pattern; reset
  // on window expiry/restart.
  uint32_t last_short_bytesused = 0;
  int identical_short_count = 0;
  int short_in_window = 0;
  // Storms made only of zero-length ERROR buffers are an EPROTO burst; the
  // FX3 (seqresync firmware) realigns its endpoint by itself, so the restart
  // is deferred this long and cancelled if a good frame arrives first.
  // CYPERSTEREO_UVC_EPROTO_GRACE_MS=0 restores the immediate restart.
  int nonzero_bad_in_window = 0;
  const double eproto_grace_ms = [] {
    const char *v = std::getenv("CYPERSTEREO_UVC_EPROTO_GRACE_MS");
    return v == nullptr ? 100.0 : std::atof(v);
  }();
  diag_clock::time_point eproto_storm_since{};
  // Time of the last successful STREAMON; used to identify the burst of
  // zero-length cancelled buffers our own restart produces (see the
  // restart-artifact grace period in poll()).
  diag_clock::time_point capture_start_time{};

  // --- stuck-fd / dead-driver recovery -----------------------------------------
  // After a severe EPROTO burst the uvcvideo driver can wedge ("Failed to
  // resubmit video URB (-1)" in dmesg): STREAMOFF/ON on the same fd no longer
  // brings frames back, and the fd sits in POLLERR state where select()
  // reports readable but DQBUF returns EAGAIN.  Without a guard that pair
  // hot-spins at SCHED_FIFO priority ("sched: RT throttling activated",
  // observed on Orange Pi 5 followed by a WaitForStream timeout abort).
  //  - eagain_streak: consecutive readable-but-EAGAIN wakes; each sleeps 1 ms
  //    to cap the spin, and a long streak (~300 ms solid) forces a restart.
  //  - restarts_since_frame: STREAMOFF/ON cycles without a single good frame
  //    in between; 3 in a row means the driver state is wedged and only
  //    closing and reopening the device node will clear it.
  int eagain_streak = 0;
  int restarts_since_frame = 0;
  diag_clock::time_point last_restart_time{};
  // Grows the retry interval while restarts keep failing to produce frames;
  // reset on the first good frame.  Bounds the worst-case buffer churn: an
  // unthrottled retry loop re-REQBUFS'ing 32 x 5 MB buffer sets against a
  // wedged device OOM-killed the whole board (vb2_vmalloc in the OOM stack).
  double restart_backoff_ms = 500.0;
  // First restart after a good frame only cycles STREAMOFF/QBUF/STREAMON and
  // keeps the 32 x 5 MB mmap set: the single-burst EPROTO case needs nothing
  // more, and skipping S_FMT/REQBUFS/mmap shortens the outage.  A second
  // restart without a good frame in between falls back to the full rebuild.
  // CYPERSTEREO_UVC_LIGHT_RESTART=0 disables it.
  const bool light_restart_enabled = [] {
    const char *v = std::getenv("CYPERSTEREO_UVC_LIGHT_RESTART");
    return v == nullptr || std::atoi(v) != 0;
  }();
  // Test hook: CYPERSTEREO_UVC_TEST_RESTART_MS=N forces a restart_stream()
  // every N ms of healthy streaming, to measure the restart outage without
  // waiting for a real EPROTO burst.  Unset/0 = off.
  const double test_restart_ms = [] {
    const char *v = std::getenv("CYPERSTEREO_UVC_TEST_RESTART_MS");
    return v == nullptr ? 0.0 : std::atof(v);
  }();
  diag_clock::time_point test_restart_last{};
  // With CYPERSTEREO_UVC_TEST_USB_RESET=1 the forced restart takes the
  // FX3-hang path (USB port reset) instead of the light restart.
  const bool test_usb_reset = [] {
    const char *v = std::getenv("CYPERSTEREO_UVC_TEST_USB_RESET");
    return v != nullptr && std::atoi(v) != 0;
  }();
  // Set by restart_stream(); cleared (and reported) by the next good frame.
  diag_clock::time_point restart_begin_time{};
  const char *restart_kind = "";
  // Set when REQBUFS(0) fails: the kernel is still holding the old buffer
  // set (vb2 refuses to release while it thinks the queue is busy, e.g.
  // after a failed STREAMOFF on a wedged device).  Retrying REQBUFS(32) on
  // the same fd then allocates a FRESH 160 MB set each cycle while the old
  // ones linger -- the OOM mechanism above.  Only close() releases them
  // unconditionally, so escalate straight to reopen_device().
  bool kernel_bufs_stuck = false;

  // USB-level device reset (usbfs USBDEVFS_RESET) -- equivalent to a
  // physical replug.  Last-resort escalation: a severe EPROTO episode can
  // corrupt the FX3's control endpoint state so badly that it answers the
  // UVC probe/commit with garbage (observed: dwMaxVideoFrameSize ~252 MB,
  // byte pattern 0x0F0F0F11) and no amount of reopening the video node
  // helps.  Only a port reset makes the firmware reinitialize its USB
  // block.  Requires root (we already run under sudo for RT priorities).
  bool usb_reset_device() {
    const std::string video = dev_name.substr(5);  // "videoN"
    int busnum = -1, devnum = -1;
    std::ifstream("/sys/class/video4linux/" + video + "/device/../busnum")
        >> busnum;
    std::ifstream("/sys/class/video4linux/" + video + "/device/../devnum")
        >> devnum;
    if (busnum < 0 || devnum < 0) {
      std::cout << "[v4l2] usb reset: cannot resolve bus/dev for " << video
                << std::endl;
      return false;
    }
    char usbfs[64];
    snprintf(usbfs, sizeof(usbfs), "/dev/bus/usb/%03d/%03d", busnum, devnum);
    const int ufd = open(usbfs, O_WRONLY);
    if (ufd < 0) {
      std::cout << "[v4l2] usb reset: open " << usbfs << " failed: "
                << strerror(errno) << std::endl;
      return false;
    }
    const int rc = ioctl(ufd, USBDEVFS_RESET, 0);
    const int reset_errno = errno;
    close(ufd);
    // ENODEV after the ioctl means the device dropped off and re-enumerated
    // during the reset -- which is exactly the effect we wanted.
    const bool ok = (rc == 0) || (reset_errno == ENODEV);
    std::cout << "[v4l2] USB port reset of " << usbfs
              << (rc == 0 ? " done"
                          : (ok ? " done (device re-enumerated)" : " FAILED"))
              << std::endl;
    if (!ok)
      return false;
    // Wait for a matching video node to come back after re-enumeration (the
    // FX3 takes ~2 s on this kernel).  The node is often RENUMBERED
    // (video0 -> video2), so rediscover by VID/PID instead of waiting on
    // the old name.
    for (int i = 0; i < 60; ++i) {
      sleep_for_milliseconds(100);
      if (rediscover_dev_name())
        return true;
    }
    std::cout << "[v4l2] usb reset: no matching video node came back"
              << std::endl;
    return false;
  }

  // Scan /sys/class/video4linux for a video-capture node whose modalias
  // matches this device's VID/PID; update dev_name if found.  Needed after
  // a disconnect/reset because udev renumbers the nodes.
  bool rediscover_dev_name() {
    DIR *dir = opendir("/sys/class/video4linux");
    if (!dir)
      return false;
    char want[32];
    snprintf(want, sizeof(want), "usb:v%04Xp%04X", vid, pid);
    bool found = false;
    while (dirent *entry = readdir(dir)) {
      const std::string name = entry->d_name;
      if (name.substr(0, 5) != "video")
        continue;
      std::string modalias;
      if (!(std::ifstream("/sys/class/video4linux/" + name +
                          "/device/modalias") >> modalias))
        continue;
      if (modalias.compare(0, strlen(want), want) != 0)
        continue;
      // Two nodes match (video capture + metadata); take the one that
      // reports the video-capture capability.
      const std::string cand = "/dev/" + name;
      const int tfd = open(cand.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC, 0);
      if (tfd < 0)
        continue;
      v4l2_capability cap = {};
      const bool is_capture =
          ioctl(tfd, VIDIOC_QUERYCAP, &cap) == 0 &&
          (effective_device_caps(cap) & V4L2_CAP_VIDEO_CAPTURE);
      close(tfd);
      if (!is_capture)
        continue;
      if (cand != dev_name) {
        std::cout << "[v4l2] device node moved: " << dev_name << " -> "
                  << cand << std::endl;
        dev_name = cand;
      }
      found = true;
      break;
    }
    closedir(dir);
    return found;
  }

  // Consecutive reopen_device() cycles that still produced no frame; two in
  // a row escalates to the USB port reset above.  Reset on good frames.
  int reopens_since_frame = 0;

  // FX3 firmware hang: STREAMON still succeeds but no data ever arrives and
  // every control transfer times out (~5 s each), so the light -> full ->
  // reopen x2 ladder spends tens of seconds before the port reset that
  // actually fixes it.  With fast reset on, a restart that did not bring a
  // frame back (or a timed-out XU query) goes straight to the port reset.
  // CYPERSTEREO_UVC_FAST_USB_RESET=0 restores the old ladder.
  bool fx3_unresponsive = false;
  const bool fast_usb_reset_enabled = [] {
    const char *v = std::getenv("CYPERSTEREO_UVC_FAST_USB_RESET");
    return v == nullptr || std::atoi(v) != 0;
  }();

  // Port reset BEFORE touching the old fd: on a hung FX3, STREAMOFF (and
  // the close() of a streaming fd) block ~5 s in usb_clear_halt, whereas
  // after the reset the old node is unregistered and those calls fail fast.
  void usb_reset_restart() {
    restart_kind = "usb-reset";
    std::cout << "[v4l2] "
              << (fx3_unresponsive ? "FX3 control endpoint timed out"
                                   : "restart brought no frames back")
              << " -> USB port reset (FX3 presumed hung)" << std::endl;
    fx3_unresponsive = false;
    reopens_since_frame = 0;
    const auto t0 = diag_clock::now();
    usb_reset_device();
    const auto t1 = diag_clock::now();
    stop_capture();
    reopen_device();
    const auto t2 = diag_clock::now();
    if (fd == -1)
      return;  // poll() keeps retrying through its fd == -1 branch
    bool started;
    {
      std::lock_guard<std::mutex> lock(device_mutex);
      started = start_capture();
    }
    if (!started) {
      std::cout << "[v4l2] stream restart after USB reset failed, will retry"
                << std::endl;
      return;
    }
    std::cout << "[v4l2] usb-reset restart: reset=" << ms_between(t0, t1)
              << "ms stop+reopen=" << ms_between(t1, t2)
              << "ms start=" << ms_between(t2, diag_clock::now()) << "ms"
              << std::endl;
  }

  void reopen_device() {
    std::lock_guard<std::mutex> lock(device_mutex);
    std::cout << "[v4l2] driver appears wedged (repeated restarts without "
                 "frames), reopening " << dev_name << std::endl;
    if (fd != -1) {
      close(fd);   // releases any kernel buffer set vb2 refused to free
      fd = -1;
    }
    kernel_bufs_stuck = false;

    if (++reopens_since_frame >= 2) {
      reopens_since_frame = 0;
      usb_reset_device();
    }

    // Give uvcvideo a moment to release the old file-handle state.
    sleep_for_milliseconds(200);
    fd = open(dev_name.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC, 0);
    if (fd < 0 && errno == ENOENT) {
      // Node gone: the device disconnected and re-enumerated under a new
      // number (e.g. /dev/video0 -> /dev/video2).  Look it up by VID/PID
      // instead of burning a whole retry cycle waiting for the port reset
      // escalation to do the same rediscovery.
      if (rediscover_dev_name())
        fd = open(dev_name.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC, 0);
    }
    if (fd < 0) {
      fd = -1;
      std::cout << "[v4l2] reopen failed: " << strerror(errno)
                << " (will retry on next watchdog cycle)" << std::endl;
    }
  }

  // All stream restarts funnel through here so the wedged-driver escalation
  // sees every attempt regardless of which detector triggered it.
  void restart_stream() {
    fast_watchdog.reset();
    eproto_storm_since = {};
    // Rate limit with exponential backoff: each attempt sets up 32 x 5 MB
    // of kernel buffers; on a wedged device an unthrottled retry loop
    // churns that setup several times per second, ballooning kernel memory
    // until the OOM killer takes the whole board down (observed on Orange
    // Pi 5, vb2_vmalloc in the OOM stack).  500 ms -> 1 s -> 2 s -> ... ->
    // 8 s cap while failing; reset to 500 ms by the first good frame.
    const auto now = diag_clock::now();
    if (last_restart_time.time_since_epoch().count() != 0 &&
        ms_between(last_restart_time, now) < restart_backoff_ms)
      return;
    last_restart_time = now;
    restart_backoff_ms = std::min(restart_backoff_ms * 2.0, 8000.0);
    restart_begin_time = now;
    // Do NOT poll the FX3 counters here: if the firmware has hung, the
    // control transfer blocks for the full USB timeout (~5 s) while holding
    // device_mutex and stalls the watchdog escalation.  The snapshot is taken
    // after the first good frame instead (see poll()).

    if (fast_usb_reset_enabled && fd != -1 &&
        (fx3_unresponsive || restarts_since_frame >= 1)) {
      ++restarts_since_frame;
      usb_reset_restart();
      return;
    }

    const bool try_light = light_restart_enabled && restarts_since_frame == 0 &&
                           !kernel_bufs_stuck && fd != -1;
    ++restarts_since_frame;
    if (try_light) {
      if (light_restart()) {
        restart_kind = "light";
        return;
      }
      std::cout << "[v4l2] light restart failed, falling back to full restart"
                << std::endl;
    }

    restart_kind = "full";
    stop_capture();
    const auto stopped = diag_clock::now();
    if (fd == -1 || kernel_bufs_stuck || restarts_since_frame >= 3) {
      restarts_since_frame = 0;
      reopen_device();
      if (fd == -1)
        return;
    }
    bool started;
    {
      std::lock_guard<std::mutex> lock(device_mutex);
      started = start_capture();
    }
    if (!started) {
      std::cout << "[v4l2] stream restart failed, will retry" << std::endl;
      return;
    }
    std::cout << "[v4l2] full restart: stop=" << ms_between(now, stopped)
              << "ms start=" << ms_between(stopped, diag_clock::now()) << "ms"
              << std::endl;
  }

  // STREAMOFF -> requeue every buffer the consumer does not hold -> STREAMON,
  // keeping the negotiated format and the mmap'd buffer set.  Holds
  // device_mutex throughout so a consumer release cannot interleave its QBUF
  // with ours.  On failure the stream may be left off with is_capturing
  // still set; the caller's stop_capture() then tears it down normally.
  bool light_restart() {
    std::lock_guard<std::mutex> lock(device_mutex);
    if (!is_capturing || fd == -1 || buffers.empty() ||
        buf_in_consumer.size() != buffers.size())
      return false;
    const auto t0 = diag_clock::now();
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMOFF, &type) < 0) {
      std::cout << "[v4l2] light restart: STREAMOFF failed: "
                << strerror(errno) << std::endl;
      return false;
    }
    const auto t1 = diag_clock::now();
    int queued = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
      if (buf_in_consumer[i])
        continue;
      v4l2_buffer buf = {};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      buf.index = i;
      if (xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
        std::cout << "[v4l2] light restart: QBUF " << i << " failed: "
                  << strerror(errno) << std::endl;
        return false;
      }
      ++queued;
    }
    const auto t_streamon = diag_clock::now();
    if (xioctl(fd, VIDIOC_STREAMON, &type) < 0) {
      std::cout << "[v4l2] light restart: STREAMON failed: "
                << strerror(errno) << std::endl;
      return false;
    }
    const auto t2 = diag_clock::now();
    capture_start_time = t2;
    last_dqbuf_time = {};
    const double streamon_ms = ms_between(t_streamon, t2);
    std::cout << "[v4l2] light restart: streamoff=" << ms_between(t0, t1)
              << "ms requeue+streamon=" << ms_between(t1, t2) << "ms queued="
              << queued << "/" << buffers.size() << std::endl;
    if (streamon_ms > 200.0) {
      log_host_uvc_env(streamon_ms);
    }
    return true;
  }
  // Log throttling: during a storm (e.g. ~200 zero-length cancelled buffers
  // at stream start) printing every bad frame floods the console.  Print
  // details for the first few per window, silently count the rest, and emit
  // one aggregated summary line once enough have accumulated.
  uint64_t bad_suppressed = 0;

  // --- FX3 link-error telemetry (firmware "solution three") -------------------
  // The FX3 firmware exposes its error counters through UVC Extension Unit 3,
  // selector 2.  Wire format (LE uint32 each, running totals since boot):
  //   32 bytes (2026-07 firmware+):
  //     [0] usb3 phy_err  [1] usb3 lnk_err  [2] ep_underrun
  //     [3] dma_reset TOTAL
  //     [4] ..caused by frame watchdog     (producer stall / drain stall)
  //     [5] ..caused by commit failure     (USB consumer stalled)
  //     [6] ..caused by frame-size anomaly (FPGA->FX3 data corruption)
  //     [7] DMA buffer pool free bytes (static snapshot, not a counter)
  //   16 bytes (older firmware): fields [0..3] only.
  // The uvcvideo driver validates the query size against the device's
  // GET_LEN (mismatch = ENOBUFS without reaching the device), so probing
  // 32 then 16 auto-selects the right format.  Polled every 30 s and printed
  // as [fx3-stats] with per-window deltas; the per-cause split attributes
  // each device self-recovery to "host stall" vs "FPGA corruption" without
  // a UART hookup.  Firmware without the control at all fails both probes,
  // after which polling is disabled for the session.
  static constexpr uint8_t kFx3XuUnit = 3;
  static constexpr uint8_t kFx3XuLinkErrorStatsSelector = 2;
  static constexpr double kFx3StatsPollPeriodMs = 30000.0;
  bool fx3_stats_supported = true;
  uint16_t fx3_stats_len = 32;      // negotiated: 32 (new fw) or 16 (old fw)
  bool fx3_stats_len_probed = false;
  diag_clock::time_point last_fx3_stats_poll{};
  uint32_t fx3_stats_prev[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  bool fx3_stats_have_prev = false;

  static double ms_between(diag_clock::time_point a, diag_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }

  void print_stall_diagnosis() {
    const auto now = diag_clock::now();
    const double since_last_frame =
        last_dqbuf_time.time_since_epoch().count() == 0
            ? -1.0 : ms_between(last_dqbuf_time, now);

    double load1 = -1.0;
    std::ifstream la("/proc/loadavg");
    if (la) la >> load1;

    std::cout << "[stall-diag] last_frame_age=" << since_last_frame << "ms"
              << "  max_poll_gap=" << max_poll_gap_ms << "ms"
              << "  max_callback=" << max_cb_ms << "ms"
              << "  max_frame_gap=" << max_frame_gap_ms << "ms"
              << "  frames_since_last_report=" << diag_frames
              << "  loadavg1m=" << load1 << std::endl;

    // One-line verdict. Thresholds: the poll loop normally iterates every
    // <=100ms (select timeout) and a 30fps frame arrives every ~33ms.
    if (max_poll_gap_ms > 300.0) {
      std::cout << "[stall-diag] verdict: capture thread was STARVED of CPU "
                   "(host overload) - check system load / RT priority" << std::endl;
    } else if (max_cb_ms > 100.0) {
      std::cout << "[stall-diag] verdict: consumer callback too SLOW "
                   "(main-thread/processing backlog stalled the poll thread)" << std::endl;
    } else {
      std::cout << "[stall-diag] verdict: host side healthy - device STOPPED "
                   "sending (USB link/FX3/FPGA; check `dmesg | grep -i uvc` "
                   "for EPROTO -71)" << std::endl;
    }
    max_poll_gap_ms = max_cb_ms = max_frame_gap_ms = 0;
    diag_frames = 0;
  }
  

  device(std::shared_ptr<context> parent, const std::string &name)
      : parent(parent), dev_name("/dev/" + name) {
    // VLOG(2) << __func__ << ": " << dev_name;

    struct stat st;
    if (stat(dev_name.c_str(), &st) < 0) {  // file status
      throw_error() << "Cannot identify '" << dev_name << "': " << errno << ", "
                    << strerror(errno);
    }
    if (!S_ISCHR(st.st_mode)) {  // character device?
      throw_error() << dev_name << " is no device";
    }

    if (!(std::ifstream("/sys/class/video4linux/" + name + "/name") >>
          this->name))
      throw_error() << "Failed to read name";

    std::string modalias;
    if (!(std::ifstream(
              "/sys/class/video4linux/" + name + "/device/modalias") >>
          modalias))
      throw_error() << "Failed to read modalias";
    if (modalias.size() < 14 || modalias.substr(0, 5) != "usb:v" ||
        modalias[9] != 'p')
      throw_error() << "Not a usb format modalias";
    if (!(std::istringstream(modalias.substr(5, 4)) >> std::hex >> vid))
      throw_error() << "Failed to read vendor ID";
    if (!(std::istringstream(modalias.substr(10, 4)) >> std::hex >> pid))
      throw_error() << "Failed to read product ID";
    if (!(std::ifstream(
              "/sys/class/video4linux/" + name + "/device/bInterfaceNumber") >>
          std::hex >> mi))
      throw_error() << "Failed to read interface number";

    serial_number = read_serial_number(name);

    fd = open(dev_name.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC, 0);
    if (fd < 0) {
      throw_error() << "Cannot open '" << dev_name << "': " << errno << ", "
                    << strerror(errno);
    }
    // A throwing constructor does not run ~device().  Keep the just-opened fd
    // guarded until all capability checks have completed so enumeration of an
    // unsupported node cannot leak a V4L2 handle into the capture process.
    struct ConstructorFdGuard {
      int *fd;
      ~ConstructorFdGuard() {
        if (fd != nullptr && *fd != -1) {
          close(*fd);
          *fd = -1;
        }
      }
      void release() { fd = nullptr; }
    } fd_guard{&fd};

    v4l2_capability cap;
    if (xioctl(fd, VIDIOC_QUERYCAP, &cap) < 0) {
      if (errno == EINVAL)
        throw_error() << dev_name << " is no V4L2 device";
      else
        throw_error() << "VIDIOC_QUERYCAP error " << errno << ", "
                      << strerror(errno);
    }
    const uint32_t caps = effective_device_caps(cap);
    if (!(caps & V4L2_CAP_VIDEO_CAPTURE))
      throw_error() << dev_name + " is no video capture device";
    if (!(caps & V4L2_CAP_STREAMING))
      throw_error() << dev_name + " does not support streaming I/O";

    // Select video input, video standard and tune here.
    v4l2_cropcap cropcap;
    cropcap.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_CROPCAP, &cropcap) == 0) {
      v4l2_crop crop;
      crop.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      crop.c = cropcap.defrect;  // reset to default
      if (xioctl(fd, VIDIOC_S_CROP, &crop) < 0) {
        switch (errno) {
          case EINVAL:
            break;  // Cropping not supported
          default:
            break;  // Errors ignored
        }
      }
    } else {
      throw_error() << dev_name + " is no video capture device";
    }  // Errors ignored
    fd_guard.release();
  }

  ~device() {
    // VLOG(2) << __func__;
    stop_streaming();
    no_data_count = 0;
    if (fd != -1 && close(fd) < 0) {
      std::cout << "close" << std::endl;
    }
  }

  bool pu_control_range(
      uint32_t id, int32_t *min, int32_t *max, int32_t *def) const {
    struct v4l2_queryctrl query;
    query.id = id;
    if (xioctl(fd, VIDIOC_QUERYCTRL, &query) < 0) {
      std::cout << "pu_control_range failed" << std::endl;
      return false;
    }
    if (min)
      *min = query.minimum;
    if (max)
      *max = query.maximum;
    if (def)
      *def = query.default_value;
    return true;
  }

  bool pu_control_query(uint32_t id, int query, int32_t *value) const {
    // CHECK_NOTNULL(value);
    struct v4l2_control control = {id, *value};
    if (xioctl(fd, query, &control) < 0) {
      std::cout << "pu_control_query failed" << std::endl;
      return false;
    }
    *value = control.value;
    return true;
  }

  bool xu_control_query(
      const xu &xu, uint8_t selector, uint8_t query, uint16_t size,
      uint8_t *data) const {
    // CHECK_NOTNULL(data);
    uvc_xu_control_query q = {xu.unit, selector, query, size, data};
    if (xioctl(fd, UVCIOC_CTRL_QUERY, &q) < 0) {
      last_xu_errno = errno;
      std::cout << "xu_control_query failed (selector " << int(selector)
                << ": " << strerror(last_xu_errno) << ")" << std::endl;
      return false;
    }
    last_xu_errno = 0;
    return true;
  }
  mutable int last_xu_errno = 0;

  void set_format(
      int width, int height, int fourcc, int fps,
      video_channel_callback callback) {
    this->width = width;
    this->height = height;
    this->format = fourcc;
    this->fps = fps;
    this->callback = callback;
  }

  // Undo a partially-completed start_capture(): unmap what was mapped and
  // release the kernel buffers.  Safe to call with any intermediate state.
  void abort_capture_setup() {
    for (size_t i = 0; i < buffers.size(); i++) {
      if (buffers[i].start != nullptr && buffers[i].start != MAP_FAILED)
        munmap(buffers[i].start, buffers[i].length);
      buffers[i].start = nullptr;
    }
    buffers.clear();
    buf_in_consumer.clear();
    v4l2_requestbuffers req = {};
    req.count = 0;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0) {
      std::cout << "[v4l2] WARN kernel refused to release buffers ("
                << strerror(errno) << "), will reopen device" << std::endl;
      kernel_bufs_stuck = true;
    }
  }

  // Returns true only if the stream is genuinely running with a fully valid
  // buffer set.  On ANY setup failure it rolls back and returns false --
  // previously it pressed on and set is_capturing=true regardless, which on
  // a wedged device left poll() dereferencing unmapped/MAP_FAILED buffers
  // (segfault) while the retry churn of half-built 32 x 5 MB buffer sets
  // drove the kernel into the OOM killer (both observed on Orange Pi 5).
  // Caller must hold device_mutex.
  bool start_capture(bool suppress_busy_log = false) {
    last_start_error = 0;
    if (is_capturing) {
      std::cout << "Start capture failed, is capturing already" << std::endl;
      return true;
    }
    if (fd == -1)
      return false;

    v4l2_format fmt = {};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = width;
    fmt.fmt.pix.height = height;
    fmt.fmt.pix.pixelformat = format;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
      last_start_error = errno;
      if (!suppress_busy_log || last_start_error != EBUSY) {
        std::cout << "VIDIOC_S_FMT failed: " << strerror(last_start_error)
                  << std::endl;
      }
      return false;
    }
    // Validate what the driver actually negotiated.  A wedged device can
    // answer the UVC probe/commit with garbage, and S_FMT "succeeds" with
    // a corrupt frame size; REQBUFS below then multiplies that by 32
    // buffers in one vmalloc burst -- observed on Orange Pi 5 as the OOM
    // killer taking out the whole board seconds after start.  YUYV is
    // 2 bytes/pixel, so anything beyond ~2x the expected size is garbage.
    {
      const uint32_t expected =
          static_cast<uint32_t>(width) * static_cast<uint32_t>(height) * 2;
      if (fmt.fmt.pix.width != static_cast<uint32_t>(width) ||
          fmt.fmt.pix.height != static_cast<uint32_t>(height) ||
          fmt.fmt.pix.sizeimage < expected ||
          fmt.fmt.pix.sizeimage > expected * 2) {
        std::cout << "[v4l2] S_FMT negotiated bogus format: "
                  << fmt.fmt.pix.width << "x" << fmt.fmt.pix.height
                  << " sizeimage=" << fmt.fmt.pix.sizeimage
                  << " (expected " << width << "x" << height
                  << " ~" << expected << " bytes) -> device wedged, "
                     "aborting this start attempt" << std::endl;
        return false;
      }
    }

    v4l2_streamparm parm = {};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_G_PARM, &parm) < 0)
      std::cout << "VIDIOC_G_PARM " << std::endl;
    parm.parm.capture.timeperframe.numerator = 1;
    parm.parm.capture.timeperframe.denominator = fps;
    if (xioctl(fd, VIDIOC_S_PARM, &parm) < 0)
      std::cout << "VIDIOC_S_PARM" << std::endl;

    // Init memory mapped IO
    v4l2_requestbuffers req = {};
    req.count = UVC_V4L2_BUFFER_COUNT;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0) {
      last_start_error = errno;
      if (errno == EINVAL)
        std::cout << "does not support memory mapping " << std::endl;
      else
        std::cout << "VIDIOC_REQBUFS failed: " << strerror(errno) << std::endl;
      return false;
    }
    if (req.count < 2) {
      std::cout << "Insufficient buffer memory" << std::endl;
      abort_capture_setup();
      return false;
    }

    buffers.resize(req.count);
    buf_in_consumer.assign(req.count, false);
    ++buffer_generation;
    for (size_t i = 0; i < buffers.size(); ++i) {
      buffers[i].start = nullptr;
      buffers[i].length = 0;
    }
    for (size_t i = 0; i < buffers.size(); ++i) {
      v4l2_buffer buf = {};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      buf.index = i;
      if (xioctl(fd, VIDIOC_QUERYBUF, &buf) < 0) {
        std::cout << "VIDIOC_QUERYBUF failed: " << strerror(errno) << std::endl;
        abort_capture_setup();
        return false;
      }
      buffers[i].length = buf.length;
      buffers[i].start = mmap(
          NULL, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
          buf.m.offset);
      if (buffers[i].start == MAP_FAILED) {
        std::cout << "mmap failed: " << strerror(errno) << std::endl;
        buffers[i].start = nullptr;
        abort_capture_setup();
        return false;
      }
    }

    // Start capturing
    for (size_t i = 0; i < buffers.size(); ++i) {
      v4l2_buffer buf = {};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      buf.index = i;
      if (xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
        std::cout << "VIDIOC_QBUF failed: " << strerror(errno) << std::endl;
        abort_capture_setup();
        return false;
      }
    }

    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    for (int i = 0; i < 10; ++i) {
      const auto streamon_t0 = diag_clock::now();
      if (xioctl(fd, VIDIOC_STREAMON, &type) < 0) {
        last_start_error = errno;
        sleep_for_milliseconds(100);
      } else {
        const auto streamon_t1 = diag_clock::now();
        capture_start_time = streamon_t1;
        fast_watchdog.reset();
        last_dqbuf_time = {};
        is_capturing = true;
        log_host_uvc_env(ms_between(streamon_t0, streamon_t1));
        return true;
      }
    }
    std::cout << "VIDIOC_STREAMON failed: " << strerror(errno) << std::endl;
    abort_capture_setup();
    return false;
  }

  void stop_capture() {
    std::lock_guard<std::mutex> lock(device_mutex);
    if (!is_capturing)
      return;
    is_capturing = false;
    last_dqbuf_time = {};
    // Stop streamining
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMOFF, &type) < 0)
      std::cout << "VIDIOC_STREAMOFF" << std::endl;

    for (size_t i = 0; i < buffers.size(); i++) {
      if (buffers[i].start == nullptr || buffers[i].start == MAP_FAILED)
        continue;
      if (munmap(buffers[i].start, buffers[i].length) < 0)
        std::cout << "munmap" << std::endl;
      buffers[i].start = nullptr;
    }
    buffers.clear();
    buf_in_consumer.clear();

    // Close memory mapped IO
    struct v4l2_requestbuffers req = {};
    req.count = 0;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0) {
      if (errno == EINVAL) {
        std::cout << dev_name << "does not support memory mapping" << std::endl;
      } else {
        // vb2 refused to drop the buffer set (wedged queue).  Flag it so
        // the next restart goes through reopen_device() instead of
        // stacking a fresh 160 MB allocation on top of the stuck one.
        std::cout << "[v4l2] WARN kernel refused to release buffers ("
                  << strerror(errno) << "), will reopen device" << std::endl;
        kernel_bufs_stuck = true;
      }
    }
  }

  void poll() {
    // Bail out early if the device has been closed (e.g. during a soft
    // restart triggered by stop_capture()/start_capture()).  Continuing to
    // select() on a stale/closed fd reports EBADF and would falsely inflate
    // no_data_count, producing spurious "stream time out" warnings during the
    // restart transition.
    if (fd == -1 || !is_capturing) {
      fast_watchdog.reset();
      no_data_count = 0;
      // Not capturing: sleep so this loop cannot hot-spin at SCHED_FIFO
      // priority, then keep retrying recovery here (nothing else would).
      // Recovery is throttled by the SAME rate limiter for both branches
      // (restart_stream checks it internally): each attempt can allocate a
      // fresh 32 x 5 MB kernel buffer set while the kernel releases old
      // sets asynchronously, so an unthrottled loop out-allocates the
      // release worker and OOMs the board (observed on Orange Pi 5 after
      // a mid-stream device re-enumeration behind a USB hub).
      sleep_for_milliseconds(250);
      if (fd == -1) {
        const auto now = diag_clock::now();
        if (last_restart_time.time_since_epoch().count() != 0 &&
            ms_between(last_restart_time, now) < restart_backoff_ms)
          return;
        last_restart_time = now;
        restart_backoff_ms = std::min(restart_backoff_ms * 2.0, 8000.0);

        // Only try to reopen once a matching device node is actually back
        // (after a disconnect it takes udev a moment to recreate it, and
        // it usually comes back under a NEW number -- rediscover by
        // VID/PID rather than waiting for the old name).
        if (!rediscover_dev_name())
          return;
        reopen_device();
        if (fd != -1) {
          std::lock_guard<std::mutex> lock(device_mutex);
          start_capture();
        }
      } else {
        restart_stream();
      }
      return;
    }

    // Poll-loop starvation detector: consecutive poll() entries are normally
    // <= ~100ms apart (the select timeout). A much larger gap means THIS
    // thread did not get CPU time -> host-side scheduling problem.
    {
      const auto now = diag_clock::now();
      if (last_poll_time.time_since_epoch().count() != 0) {
        const double gap = ms_between(last_poll_time, now);
        if (gap > max_poll_gap_ms) max_poll_gap_ms = gap;
        if (gap > 300.0) {
          std::cout << "[stall-diag] WARN poll loop starved for " << gap
                    << "ms (capture thread lost the CPU)" << std::endl;
        }
      }
      last_poll_time = now;
    }

    struct timeval tv = {0, UVC_V4L2_SELECT_TIMEOUT_US};
    if (eproto_storm_since.time_since_epoch().count() != 0) {
      const double waited = ms_between(eproto_storm_since, diag_clock::now());
      if (waited >= eproto_grace_ms) {
        std::cout << "[v4l2] BAD FRAME STORM (EPROTO, no good frame within "
                  << waited << " ms) -> restarting stream" << std::endl;
        eproto_storm_since = {};
        bad_in_window = 0;
        identical_short_count = 0;
        last_short_bytesused = 0;
        short_in_window = 0;
        nonzero_bad_in_window = 0;
        restart_stream();
        return;
      }
      tv.tv_usec = 10000;
    }

    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(fd, &fds);

    const auto requested_us = tv.tv_usec;
    const int ready = select(fd + 1, &fds, NULL, NULL, &tv);
    const bool early_restart = fast_watchdog_enabled && fast_watchdog.on_poll(
        ready, requested_us, !stop && light_restart_enabled && fps == 30 &&
        eproto_storm_since.time_since_epoch().count() == 0 &&
        restart_begin_time.time_since_epoch().count() == 0 &&
        restarts_since_frame == 0 && !fx3_unresponsive && !kernel_bufs_stuck);
    if (ready < 0) {
      if (errno == EINTR)
        return;
      // fd may have just been closed by stop_capture(); don't treat this as a
      // stream stall, just exit this iteration quietly.
      if (errno == EBADF)
        return;
      std::cout << "select: " << strerror(errno) << std::endl;
      sleep_for_milliseconds(1);
      return;
    }

    if (FD_ISSET(fd, &fds)) {
      v4l2_buffer buf;
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      if (xioctl(fd, VIDIOC_DQBUF, &buf) < 0) {
        if (errno == EAGAIN) {
          // select() said readable but there is no buffer.  Normally a rare
          // spurious wake; but with the fd in POLLERR state (wedged driver)
          // this repeats immediately and would hot-spin at SCHED_FIFO
          // priority.  Cap the loop rate and escalate a solid streak.
          ++eagain_streak;
          sleep_for_milliseconds(1);
          if (eagain_streak >= 300) {
            eagain_streak = 0;
            std::cout << "[v4l2] fd stuck readable-but-empty for ~300 ms "
                         "(POLLERR spin) -> restarting stream" << std::endl;
            restart_stream();
          }
          return;
        }
        if (errno == ENODEV) {
          // The device fell off the bus (USB3 link death or re-enumeration;
          // the kernel disconnected it).  Every further ioctl on this fd can
          // only return ENODEV too, so counting watchdog ticks or trying
          // STREAMOFF first just adds ~1 s of dead time (observed x86 link
          // death: 5 DQBUF ENODEV spins + 500 ms watchdog before recovery
          // started).  Escalate straight to the reopen / rediscover /
          // port-reset ladder.  Sleep because a dead fd keeps select()
          // returning readable instantly, and restart_stream() returns
          // without blocking while inside its retry backoff window.
          std::cout << "[v4l2] device disconnected (DQBUF ENODEV) -> "
                       "immediate reopen/rediscover" << std::endl;
          no_data_count = 0;
          kernel_bufs_stuck = true;  // REQBUFS(0) on a dead fd cannot work
          sleep_for_milliseconds(50);
          restart_stream();
          return;
        }
        std::cout << "VIDIOC_DQBUF failed: " << strerror(errno) << std::endl;
        // buf is NOT valid here; falling through would process garbage
        // (and requeue a bogus buffer index). Count it against the stream
        // watchdog instead.
        no_data_count++;
        if (no_data_count > NO_DATA_MAX_COUNT) {
          no_data_count = 0;
          living_count = 0;
          std::cout << " failed: v4l2 get stream time out, Try to reboot!" << std::endl;
          print_stall_diagnosis();
          restart_stream();
        }
        return;
      }

      // Frame arrived: update inter-frame gap stats (healthy 30fps ~= 33ms).
      eagain_streak = 0;
      {
        const auto now = diag_clock::now();
        if (last_dqbuf_time.time_since_epoch().count() != 0) {
          const double gap = ms_between(last_dqbuf_time, now);
          if (gap > max_frame_gap_ms) max_frame_gap_ms = gap;
          // Detect missing frames even when uvcvideo.nodrop=0 (where the kernel
          // silently discards short/errored frames without surfacing V4L2 errors).
          if (fps > 0 && capture_start_time.time_since_epoch().count() != 0 &&
              ms_between(capture_start_time, now) > 1000.0) {
            const double expected_ms = 1000.0 / static_cast<double>(fps);
            if (gap > expected_ms * 1.85) {
              ++frame_gap_events;
              const long missed = std::max(
                  1L, static_cast<long>(std::lround(gap / expected_ms)) - 1L);
              const bool should_log =
                  frame_gap_events <= 3 ||
                  last_frame_gap_log_time.time_since_epoch().count() == 0 ||
                  ms_between(last_frame_gap_log_time, now) >= 30000.0;
              if (should_log) {
                last_frame_gap_log_time = now;
                std::cout << "[v4l2] FRAME GAP detected: gap=" << gap << "ms (~"
                          << missed << " missed frame"
                          << (missed > 1 ? "s" : "") << " at " << fps
                          << "fps)  max_poll_gap=" << max_poll_gap_ms
                          << "ms  max_cb=" << max_cb_ms
                          << "ms  total_gap_events=" << frame_gap_events
                          << std::endl;
                if (!urb_starvation_hint_logged &&
                    !host_env.has_patched_urbs_driver() &&
                    max_poll_gap_ms < 100.0 && max_cb_ms < expected_ms) {
                  urb_starvation_hint_logged = true;
                  std::cout
                      << "[uvc-env] HINT frame drop occurred while userspace "
                         "poll & callback were healthy -> likely kernel "
                         "uvcvideo URB starvation (stock Linux UVC_URBS=5 = "
                         "~0.5 ms buffer). Check `dmesg | grep -iE "
                         "\"uvc|xhci|cma\"`, test low-load capture-only mode, "
                         "and increase UVC_URBS to 64~256 (or install "
                         "uvcvideo_256.ko)."
                      << std::endl;
                }
              }
            }
          }
        }
        last_dqbuf_time = now;
        ++diag_frames;
      }

      // Errored / short transfer? (delivered because of uvcvideo.nodrop=1)
      // Its tail -- including the metadata row -- is stale (~32 frames old),
      // so requeue it immediately and do NOT hand it to the consumer.
      {
        const bool flag_error = (buf.flags & V4L2_BUF_FLAG_ERROR) != 0;
        const bool short_frame =
            full_frame_bytes > 0 && buf.bytesused < full_frame_bytes;
        if (flag_error || short_frame) fast_watchdog.reset();

        // Restart artifacts: our own STREAMOFF/ON (watchdog or storm
        // recovery) cancels all queued buffers, which then come back as a
        // burst of zero-length ERROR buffers microseconds after STREAMON.
        // They carry no data loss, but if fed to the storm detector they
        // trip the generic 10-frame threshold instantly and trigger a
        // SECOND restart of the just-restarted stream (observed on Orange
        // Pi 5: 600 ms watchdog restart followed back-to-back by a
        // "10 bad frames in 0.021 ms" storm restart, stretching the total
        // gap to 800 ms).  Discard them quietly during a grace period
        // after STREAMON.  A genuine post-restart error storm (the old
        // -71 EPROTO loop) keeps producing them past the grace period and
        // still trips the detector.
        if (flag_error && buf.bytesused == 0 &&
            capture_start_time.time_since_epoch().count() != 0 &&
            ms_between(capture_start_time, diag_clock::now()) < 1000.0) {
          if (xioctl(fd, VIDIOC_QBUF, &buf) < 0)
            std::cout << "VIDIOC_QBUF (restart-artifact requeue)" << std::endl;
          no_data_count = 0;
          return;
        }

        if (flag_error || short_frame) {
          ++bad_frame_count;
          // Only print details for the first few bad frames per window;
          // storms of hundreds of cancelled buffers get one summary later.
          if (bad_in_window < 3) {
            std::cout << "[v4l2] BAD FRAME skipped: flags=0x" << std::hex
                      << buf.flags << std::dec << (flag_error ? " (ERROR)" : "")
                      << "  bytesused=" << buf.bytesused << "/"
                      << full_frame_bytes
                      << "  seq=" << buf.sequence
                      << "  total_bad=" << bad_frame_count;
            if (short_frame && buf.bytesused > 0 &&
                full_frame_bytes > buf.bytesused) {
              const uint32_t missing = full_frame_bytes - buf.bytesused;
              std::cout << "  missing=" << missing << "B";
              if (slip_payload_bytes > 0 && missing % slip_payload_bytes == 0) {
                const uint32_t nbufs =
                    missing / static_cast<uint32_t>(slip_payload_bytes);
                std::cout << " (" << nbufs << " x FX3 DMA buf";
                if (!host_env.has_patched_urbs_driver()) {
                  std::cout << " -> likely host uvcvideo URB starvation if "
                               "stock UVC_URBS=5!";
                }
                std::cout << ")";
              }
            }
            std::cout << "  (metadata tail would be ~32 frames stale)"
                      << std::endl;
          } else {
            ++bad_suppressed;
          }
          if (xioctl(fd, VIDIOC_QBUF, &buf) < 0)
            std::cout << "VIDIOC_QBUF (bad-frame requeue)" << std::endl;
          no_data_count = 0;

          // Storm detection: many bad frames in a short window means the
          // device-side framing is stuck misaligned -> restart the stream.
          {
            const auto now = diag_clock::now();
            if (bad_in_window == 0 ||
                ms_between(bad_window_start, now) > 2000.0) {
              bad_window_start = now;
              bad_in_window = 0;
              identical_short_count = 0;
              last_short_bytesused = 0;
              short_in_window = 0;
              nonzero_bad_in_window = 0;
            }
            ++bad_in_window;
            if (buf.bytesused > 0) ++nonzero_bad_in_window;

            // Fast paths: see the detector comments at the member
            // declarations.  (1) identical-length short frames = stable
            // misalignment; (2) short-frame density = drifting misalignment.
            const char *fingerprint = nullptr;
            if (short_frame && buf.bytesused > 0) {
              if (buf.bytesused == last_short_bytesused) {
                if (++identical_short_count >= 3)
                  fingerprint = "3 identical-length short frames";
              } else {
                last_short_bytesused = buf.bytesused;
                identical_short_count = 1;
              }
            }
            // Density counts EVERY bad frame (short, zero-length or
            // error-flagged): restart artifacts were already filtered by the
            // grace period above, so this many within the window means the
            // link/framing is broken, not isolated noise.  (Threshold
            // rationale at the member declaration.)
            if (!fingerprint && ++short_in_window >= 6)
              fingerprint = "6 bad frames";

            if ((fingerprint || bad_in_window >= 10) &&
                nonzero_bad_in_window == 0 && eproto_grace_ms > 0.0) {
              if (eproto_storm_since.time_since_epoch().count() == 0) {
                eproto_storm_since = now;
                std::cout << "[v4l2] EPROTO storm (" << bad_in_window
                          << " zero-length ERROR frames) -> waiting up to "
                          << eproto_grace_ms
                          << " ms for device self-resync" << std::endl;
              }
              if (ms_between(eproto_storm_since, now) < eproto_grace_ms)
                fingerprint = nullptr;
            }
            if ((fingerprint || bad_in_window >= 10) &&
                (eproto_storm_since.time_since_epoch().count() == 0 ||
                 ms_between(eproto_storm_since, now) >= eproto_grace_ms)) {
              eproto_storm_since = {};
              nonzero_bad_in_window = 0;
              std::cout << "[v4l2] BAD FRAME STORM ("
                        << (fingerprint ? fingerprint : "10 bad frames")
                        << " in " << ms_between(bad_window_start, now)
                        << " ms) -> device framing stuck misaligned, "
                           "restarting stream" << std::endl;
              bad_in_window = 0;
              identical_short_count = 0;
              last_short_bytesused = 0;
              short_in_window = 0;
              restart_stream();
            }
          }
          return;
        }

        // Good full-length frame: the stream is genuinely delivering again,
        // so clear the wedged-driver escalation counters and retry backoff.
        restarts_since_frame = 0;
        reopens_since_frame = 0;
        fx3_unresponsive = false;
        restart_backoff_ms = 500.0;
        if (eproto_storm_since.time_since_epoch().count() != 0) {
          std::cout << "[v4l2] EPROTO storm self-healed, first good frame +"
                    << ms_between(eproto_storm_since, diag_clock::now())
                    << "ms, no restart seq=" << buf.sequence << std::endl;
          eproto_storm_since = {};
          bad_in_window = 0;
          short_in_window = 0;
          nonzero_bad_in_window = 0;
        }
        if (restart_begin_time.time_since_epoch().count() != 0) {
          std::cout << "[v4l2] first good frame " << restart_kind
                    << " restart+" << ms_between(restart_begin_time,
                                                  diag_clock::now())
                    << "ms seq=" << buf.sequence << std::endl;
          restart_begin_time = {};
          last_fx3_stats_poll = {};  // second snapshot once the stream is back
        }
        if (test_restart_ms > 0) {
          const auto now = diag_clock::now();
          if (test_restart_last.time_since_epoch().count() == 0) {
            test_restart_last = now;
          } else if (ms_between(test_restart_last, now) >= test_restart_ms) {
            test_restart_last = now;
            std::cout << "[v4l2] TEST forced restart" << std::endl;
            if (xioctl(fd, VIDIOC_QBUF, &buf) < 0)
              std::cout << "VIDIOC_QBUF (test-restart requeue)" << std::endl;
            fx3_unresponsive = test_usb_reset;
            restart_stream();
            return;
          }
        }
        if (buf.bytesused > full_frame_bytes)
          full_frame_bytes = buf.bytesused;

        if (slip_detect_enabled && buf.bytesused == full_frame_bytes &&
            buf.index < buffers.size()) {
          int flagged = 0;
          int checked = 0;
          if (frame_has_payload_order_slip(
                  static_cast<const uint8_t *>(buffers[buf.index].start),
                  buf.bytesused, static_cast<size_t>(width) * 2,
                  slip_payload_bytes, &flagged, &checked)) {
            fast_watchdog.reset();
            ++slip_frame_count;
            ++slip_consecutive;
            if (slip_consecutive <= 3 || slip_frame_count % 100 == 0) {
              std::cout << "[v4l2] PAYLOAD ORDER SLIP: " << flagged << "/"
                        << checked << " payload boundaries discontinuous, "
                        << "frame dropped  seq=" << buf.sequence
                        << "  total_slip=" << slip_frame_count << std::endl;
            }
            if (xioctl(fd, VIDIOC_QBUF, &buf) < 0)
              std::cout << "VIDIOC_QBUF (slip-frame requeue)" << std::endl;
            no_data_count = 0;
            if (slip_consecutive >= 2) {
              std::cout << "[v4l2] FX3 producer sockets out of step on "
                        << slip_consecutive
                        << " consecutive frames -> restarting stream"
                        << std::endl;
              slip_consecutive = 0;
              restart_stream();
            }
            return;
          }
          slip_consecutive = 0;
        }

        // Aggregated summary of log-suppressed bad frames.  Only emit once a
        // few have accumulated (single suppressed frames between the good
        // frames of an alternating burst would otherwise spam one line each;
        // the running total_bad in the detail lines already carries the
        // count for those).
        if (bad_suppressed >= 5) {
          std::cout << "[v4l2] bad-frame burst: " << bad_suppressed
                    << " further bad frames suppressed from logging"
                    << "  (total_bad=" << bad_frame_count << ")" << std::endl;
          bad_suppressed = 0;
        }
      }

      if (fast_watchdog_enabled && light_restart_enabled &&
          capture_start_time.time_since_epoch().count() != 0 &&
          fast_watchdog.on_good_frame(fps, ms_between(capture_start_time, last_dqbuf_time))) {
        std::cout << "[v4l2] 30fps fast watchdog armed (2 x 100 ms)" << std::endl;
      }

      if (callback) {
        const auto cb_start = diag_clock::now();
        uint32_t gen;
        {
          std::lock_guard<std::mutex> lock(device_mutex);
          gen = buffer_generation;
          if (buf.index < buf_in_consumer.size())
            buf_in_consumer[buf.index] = true;
        }
        callback(buffers[buf.index].start, [buf, gen, this]() mutable {
          std::lock_guard<std::mutex> lock(device_mutex);
          if (gen != buffer_generation)
            return;
          if (buf.index < buf_in_consumer.size())
            buf_in_consumer[buf.index] = false;
          if (is_capturing && fd != -1) {
            if (xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
              // Never throw and never call stop_capture() here: throwing
              // from this continuation terminated the process on a wedged
              // device (QBUF fails EIO/EINVAL after a URB-resubmit failure),
              // and stop_capture() would self-deadlock on device_mutex.
              // Losing one buffer from the queue is fine -- the no-data
              // watchdog rebuilds the whole buffer set on restart.
              std::cout << "[v4l2] WARN buffer requeue failed: "
                        << strerror(errno) << std::endl;
            }
          }
        }
        );
        // Consumer-side cost of this frame (deinterleave + meta parse + any
        // wait on the main-thread mutex). If this exceeds the 33ms frame
        // budget the pipeline is falling behind on the host.
        const double cb_ms = ms_between(cb_start, diag_clock::now());
        if (cb_ms > max_cb_ms) max_cb_ms = cb_ms;
        if (cb_ms > 100.0) {
          std::cout << "[stall-diag] WARN consumer callback took " << cb_ms
                    << "ms (frame budget is ~33ms)" << std::endl;
        }
        if (living_count < LIVING_MAX_COUNT) {
          living_count++;
        } else {
          living_count = 0;
          std::cout << "UVC pulse detection,Please ignore." << std::endl;
        }
      }

      no_data_count = 0;
    } else if (eproto_storm_since.time_since_epoch().count() == 0) {
      no_data_count++;
    }

    if (!stop && (early_restart || no_data_count > NO_DATA_MAX_COUNT)) {
      no_data_count = 0;
      living_count = 0;
      if (early_restart)
        std::cout << "[v4l2] fast watchdog: 2 consecutive timeouts" << std::endl;
      std::cout << " failed: v4l2 get stream time out, Try to reboot!" << std::endl;
      print_stall_diagnosis();
      restart_stream();
    }
  }

  void poll_fx3_link_stats() {
    if (!fx3_stats_supported)
      return;
    // Runs on the capture thread: never query a device that is not
    // currently delivering frames, a hung FX3 blocks the query ~5 s and
    // freezes the no-data watchdog with it.
    if (no_data_count != 0 || restart_begin_time.time_since_epoch().count() != 0)
      return;

    const auto now = diag_clock::now();
    if (last_fx3_stats_poll.time_since_epoch().count() != 0 &&
        ms_between(last_fx3_stats_poll, now) < kFx3StatsPollPeriodMs)
      return;
    last_fx3_stats_poll = now;

    uint8_t data[32] = {0};
    {
      std::lock_guard<std::mutex> lock(device_mutex);
      if (fd == -1 || !is_capturing)
        return;
      const xu stats_xu{kFx3XuUnit, 0, {}};
      if (!xu_control_query(stats_xu, kFx3XuLinkErrorStatsSelector,
                            UVC_GET_CUR, fx3_stats_len, data)) {
        if (last_xu_errno == ETIMEDOUT) {
          std::cout << "[fx3-stats] query timed out -> FX3 unresponsive, "
                       "next restart goes straight to USB reset" << std::endl;
          fx3_unresponsive = true;
          return;
        }
        // First failure with the 32-byte format: probe the pre-2026-07
        // 16-byte format (the kernel rejects a size that mismatches the
        // device's GET_LEN, so old firmware fails the 32-byte query).
        if (!fx3_stats_len_probed && fx3_stats_len == 32 &&
            xu_control_query(stats_xu, kFx3XuLinkErrorStatsSelector,
                             UVC_GET_CUR, 16, data)) {
          fx3_stats_len = 16;
          std::cout << "[fx3-stats] 16-byte stats format (older firmware: "
                       "no per-cause reset counters)" << std::endl;
        } else {
          std::cout << "[fx3-stats] link-error stats XU not available "
                       "(older firmware?), disabling polling" << std::endl;
          fx3_stats_supported = false;
          return;
        }
      }
      fx3_stats_len_probed = true;
    }

    const int nvals = fx3_stats_len / 4;  // 8 (new fw) or 4 (old fw)
    uint32_t vals[8] = {0};
    for (int i = 0; i < nvals; ++i) {
      vals[i] = static_cast<uint32_t>(data[i * 4]) |
                (static_cast<uint32_t>(data[i * 4 + 1]) << 8) |
                (static_cast<uint32_t>(data[i * 4 + 2]) << 16) |
                (static_cast<uint32_t>(data[i * 4 + 3]) << 24);
    }

    std::cout << "[fx3-stats] usb3_phy_err=" << vals[0]
              << "  usb3_lnk_err=" << vals[1]
              << "  ep_underrun=" << vals[2]
              << "  dma_reset=" << vals[3];
    if (nvals >= 8) {
      std::cout << " (wd=" << vals[4] << " commit=" << vals[5]
                << " anomaly=" << vals[6] << ")"
                << "  pool_free=" << (vals[7] / 1024) << "KB";
    }
    if (fx3_stats_have_prev) {
      // Counters are running totals since FX3 boot and are never reset by
      // the SDK.  Any counter moving BACKWARD therefore means the FX3
      // rebooted (its globals reinitialized) -- don't print the huge
      // wrapped-unsigned deltas that would otherwise result.
      if (vals[0] < fx3_stats_prev[0] || vals[1] < fx3_stats_prev[1] ||
          vals[2] < fx3_stats_prev[2] || vals[3] < fx3_stats_prev[3]) {
        std::cout << "  (counters RESTARTED -> FX3/device rebooted since "
                     "last poll)";
      } else {
        std::cout << "  (delta/" << (kFx3StatsPollPeriodMs / 1000.0) << "s: +"
                  << (vals[0] - fx3_stats_prev[0]) << " +"
                  << (vals[1] - fx3_stats_prev[1]) << " +"
                  << (vals[2] - fx3_stats_prev[2]) << " +"
                  << (vals[3] - fx3_stats_prev[3]) << ")";
        if (vals[3] > fx3_stats_prev[3]) {
          // dma_reset increments = device-side in-stream self-recoveries.
          // With the FLAGB stream-gate firmware+FPGA each one costs only a
          // few whole frames.  The per-cause split (new firmware) says which
          // side to blame; without it, only the generic hint is printed.
          std::cout << "\n[fx3-stats] note: device self-resynced "
                    << (vals[3] - fx3_stats_prev[3])
                    << "x in this window";
          if (nvals >= 8) {
            const uint32_t wd = vals[4] - fx3_stats_prev[4];
            const uint32_t cf = vals[5] - fx3_stats_prev[5];
            const uint32_t an = vals[6] - fx3_stats_prev[6];
            std::cout << " [watchdog+" << wd << " commit_fail+" << cf
                      << " anomaly+" << an << "]";
            if (an > 0 && wd == 0 && cf == 0) {
              if (!host_env.has_patched_urbs_driver()) {
                std::cout << " -> short-frame anomaly self-healed: MOST "
                             "COMMONLY caused by HOST uvcvideo URB starvation "
                             "(stock Linux UVC_URBS=5 = ~0.5 ms buffer -> FX3 "
                             "10-buf DMA ring fills -> GPIF drops 1-2 buffers "
                             "-> short frame -> anomaly++; verify with idle "
                             "capture-only mode or raise kernel UVC_URBS to "
                             "64~256), OR FPGA->FX3 GPIF/thermal corruption if "
                             "it still reproduces with UVC_URBS>=64";
              } else {
                std::cout << " -> short-frame anomaly self-healed (driver="
                          << host_env.driver
                          << "): check host USB/xHCI stall under load or "
                             "FPGA->FX3 GPIF/thermal corruption";
              }
            } else if (an == 0 && (wd > 0 || cf > 0)) {
              std::cout << " -> producer/consumer stall (host USB drain or "
                           "sensor stall), NOT data corruption";
            }
          } else {
            std::cout << " (device-internal recovery, not a USB/host "
                         "problem)";
          }
        }
      }
    } else {
      std::cout << "  (totals since device boot)";
    }
    std::cout << std::endl;

    for (int i = 0; i < nvals; ++i)
      fx3_stats_prev[i] = vals[i];
    fx3_stats_have_prev = true;

    poll_fx3_prot_stats();
    poll_fx3_skew_stats();
  }

  // XU selector 8 (firmware 2026-11+): USB3 protocol-layer flags of the
  // video IN endpoint, sampled per consumed DMA buffer.  RETRY counts DPPs
  // the host rejected and the FX3 replayed -- the recovered precursors of
  // the -71 incidents.  Selectors 5..7 are the firmware upgrade channels;
  // never send them anything but GET_CUR.  Firmware that does not advertise
  // selector 8 fails the query; the schema byte guards against any echo.
  static constexpr uint8_t kFx3XuProtStatsSelector = 8;
  bool fx3_prot_supported = true;
  uint32_t fx3_prot_prev[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  bool fx3_prot_have_prev = false;

  void poll_fx3_prot_stats() {
    if (!fx3_prot_supported)
      return;
    uint8_t data[32] = {0};
    {
      std::lock_guard<std::mutex> lock(device_mutex);
      if (fd == -1 || !is_capturing)
        return;
      const xu stats_xu{kFx3XuUnit, 0, {}};
      if (!xu_control_query(stats_xu, kFx3XuProtStatsSelector, UVC_GET_CUR,
                            sizeof(data), data)) {
        if (last_xu_errno == ETIMEDOUT) {
          fx3_unresponsive = true;
          return;
        }
        std::cout << "[fx3-prot] protocol stats XU not available (firmware "
                     "without selector 8), disabling" << std::endl;
        fx3_prot_supported = false;
        return;
      }
    }
    uint32_t v[8];
    for (int i = 0; i < 8; ++i)
      v[i] = static_cast<uint32_t>(data[i * 4]) |
             (static_cast<uint32_t>(data[i * 4 + 1]) << 8) |
             (static_cast<uint32_t>(data[i * 4 + 2]) << 16) |
             (static_cast<uint32_t>(data[i * 4 + 3]) << 24);
    const uint32_t burst = (v[0] >> 8) & 0xFF;
    const uint32_t schema = v[0] & 0xFF;
    if (schema < 1 || schema > 3 || burst == 0 || burst > 16 ||
        (v[0] >> 27) != 0) {
      std::cout << "[fx3-prot] firmware without protocol stats (selector 8 "
                   "word0=0x" << std::hex << v[0] << std::dec
                << "), disabling" << std::endl;
      fx3_prot_supported = false;
      return;
    }
    std::cout << "[fx3-prot] v" << schema << " burst=" << burst
              << " retry=" << v[1] << " oos=" << v[2]
              << " host_bterm=" << v[3] << " dev_bterm=" << v[4];
    // v1: [5] = retry peak per loop.  v2/v3: [5] = endpoint resets (15..0),
    // bulk-stream errors (v2) / sequence-error self-resyncs (v3) in 30..16,
    // BTERM interrupt dropped (31).
    if (schema == 1)
      std::cout << " retry_peak/loop=" << v[5];
    else
      std::cout << " ep_reset=" << (v[5] & 0xFFFF)
                << (schema == 2 ? " stream_err=" : " seq_resync=")
                << ((v[5] >> 16) & 0x7FFF)
                << ((v[5] >> 31) ? " bterm_irq=off" : "");
    std::cout << " samples=" << v[6]
              << std::hex << " lnk_status=0x" << (v[7] & 0xFFFF)
              << " phy_status=0x" << (v[7] >> 16)
              << " epi_masks=0x" << ((v[0] >> 16) & 0x7FF) << std::dec;
    // Same reboot rule as selector 2: totals only move forward.
    if (fx3_prot_have_prev && v[6] >= fx3_prot_prev[6] &&
        v[1] >= fx3_prot_prev[1]) {
      std::cout << "  (delta: retry+" << (v[1] - fx3_prot_prev[1])
                << " oos+" << (v[2] - fx3_prot_prev[2])
                << " host_bterm+" << (v[3] - fx3_prot_prev[3])
                << " dev_bterm+" << (v[4] - fx3_prot_prev[4]);
      if (schema >= 2)
        std::cout << " ep_reset+"
                  << ((v[5] & 0xFFFF) - (fx3_prot_prev[5] & 0xFFFF));
      if (schema == 3)
        std::cout << " seq_resync+"
                  << (((v[5] >> 16) & 0x7FFF) -
                      ((fx3_prot_prev[5] >> 16) & 0x7FFF));
      std::cout << " samples+" << (v[6] - fx3_prot_prev[6]) << ")";
    }
    std::cout << std::endl;
    for (int i = 0; i < 8; ++i)
      fx3_prot_prev[i] = v[i];
    fx3_prot_have_prev = true;
  }

  // XU selector 9 (firmware 2026-11-02+): producer-socket skew self-check.
  // A skew swaps every chunk pair of the frame (888 px band shifts every
  // ~3.7 rows on AR0234) without changing the frame size, so only the device
  // can see it.  The per-frame log covers the first frames after the restart
  // that preceded the first detection (or the latest restart if none), to
  // find what created the skew.  Layout: uvc.h CY_FX_UVC_XU_SKEW_STATS_*.
  static constexpr uint8_t kFx3XuSkewStatsSelector = 9;
  static constexpr int kFx3SkewStatsLen = 64;
  bool fx3_skew_supported = true;
  bool fx3_skew_have_prev = false;
  uint32_t fx3_skew_prev[4] = {0, 0, 0, 0};

  void poll_fx3_skew_stats() {
    if (!fx3_skew_supported)
      return;
    uint8_t data[kFx3SkewStatsLen] = {0};
    {
      std::lock_guard<std::mutex> lock(device_mutex);
      if (fd == -1 || !is_capturing)
        return;
      const xu stats_xu{kFx3XuUnit, 0, {}};
      if (!xu_control_query(stats_xu, kFx3XuSkewStatsSelector, UVC_GET_CUR,
                            sizeof(data), data)) {
        if (last_xu_errno == ETIMEDOUT) {
          fx3_unresponsive = true;
          return;
        }
        std::cout << "[fx3-skew] socket-skew stats XU not available "
                     "(firmware without selector 9), disabling" << std::endl;
        fx3_skew_supported = false;
        return;
      }
    }
    uint32_t v[kFx3SkewStatsLen / 4];
    for (int i = 0; i < kFx3SkewStatsLen / 4; ++i)
      v[i] = static_cast<uint32_t>(data[i * 4]) |
             (static_cast<uint32_t>(data[i * 4 + 1]) << 8) |
             (static_cast<uint32_t>(data[i * 4 + 2]) << 16) |
             (static_cast<uint32_t>(data[i * 4 + 3]) << 24);
    if ((v[0] & 0xFF) != 1) {
      std::cout << "[fx3-skew] unknown schema word0=0x" << std::hex << v[0]
                << std::dec << ", disabling" << std::endl;
      fx3_skew_supported = false;
      return;
    }
    const bool frozen = (v[0] >> 8) & 1;
    const uint32_t skew_resync = v[0] >> 16;
    const uint32_t start_gpif_running = v[5] & 0xFFFF;
    std::cout << "[fx3-skew] skew_resync=" << skew_resync
              << " suspect_frames=" << v[1] << " zero_events=" << v[2]
              << " full_buf_ends=" << (v[3] & 0xFFFF)
              << " gpif_other=" << (v[3] >> 16)
              << " starts=" << (v[4] & 0xFFFF)
              << " resyncs=" << (v[4] >> 16)
              << " start_with_gpif_running=" << start_gpif_running
              << std::hex << " start_gpif_state=0x" << ((v[5] >> 16) & 0xFF)
              << " resync_gpif_state=0x" << (v[5] >> 24) << std::dec
              << " zero_count_bufs=" << (v[7] >> 24);
    if (skew_resync > 0)
      std::cout << " last_detect_frame=" << (v[6] & 0xFFFF)
                << " zero_in_frame=" << (v[6] >> 16);
    std::cout << std::endl;

    // The frame log only changes on a restart or a detection; print it the
    // first time, and whenever a skew / unexpected GPIF start shows up.
    const bool changed = !fx3_skew_have_prev || skew_resync != fx3_skew_prev[0] ||
                         v[1] != fx3_skew_prev[1] ||
                         start_gpif_running != fx3_skew_prev[2] ||
                         (v[3] >> 16) != fx3_skew_prev[3];
    if (changed) {
      const uint32_t kind = (v[7] >> 16) & 0xFF;
      std::cout << "[fx3-skew] " << (frozen ? "FROZEN log (skew detected)"
                                            : "log of latest restart")
                << " kind=" << (kind == 1 ? "start" : "resync")
                << std::hex << "(0x" << kind << std::dec << ")"
                << " frames_since=" << (v[7] & 0xFFFF) << ":";
      static const char* const kEnd[8] = {"none", "PART0", "PART1", "FULL0",
                                          "FULL1", "?5", "?6", "other"};
      for (int i = 0; i < 8; ++i) {
        const uint32_t r = v[8 + i];
        if (r == 0)
          break;
        std::cout << " #" << i << "{c=" << (r & 0x3FF)
                  << " z=" << ((r >> 10) & 0x1FF)
                  << " end=" << kEnd[(r >> 19) & 7]
                  << " ends=" << ((r >> 22) & 3)
                  << " eof=" << (((r >> 24) & 0xFF) * 128) << "}";
      }
      std::cout << std::endl;
    }
    fx3_skew_prev[0] = skew_resync;
    fx3_skew_prev[1] = v[1];
    fx3_skew_prev[2] = start_gpif_running;
    fx3_skew_prev[3] = v[3] >> 16;
    fx3_skew_have_prev = true;
  }

  void start_streaming() {
    std::unique_lock<std::mutex> lock(device_mutex);
    if (!callback) {
      throw_error() << "[v4l2] cannot start " << dev_name
                    << ": video callback is empty";
    }

    if (thread.joinable() || is_capturing) {
      throw_error() << "[v4l2] streaming thread already running for "
                    << dev_name;
    }

    bool started = start_capture();
    if (!started && last_start_error == EBUSY) {
      // After the previous process closes its V4L2 fd, some uvcvideo/vb2
      // versions keep S_FMT busy for a short asynchronous teardown window.
      // Retry only here, before any recovery thread exists.  This also handles
      // a user restarting the sample immediately at the shell prompt without
      // confusing a transient release delay with a wedged camera.  A genuine
      // second owner remains bounded and fails below; it is never reopened or
      // USB-reset behind that owner's back.
      constexpr int kBusyRetryCount = 20;
      constexpr int kBusyRetryDelayMs = 100;
      std::cout << "[v4l2] " << dev_name
                << " is still being released; waiting up to "
                << kBusyRetryCount * kBusyRetryDelayMs << " ms" << std::endl;
      for (int attempt = 0;
           attempt < kBusyRetryCount && last_start_error == EBUSY;
           ++attempt) {
        sleep_for_milliseconds(kBusyRetryDelayMs);
        started = start_capture(true);
        if (started)
          break;
      }
      if (started) {
        std::cout << "[v4l2] " << dev_name
                  << " released; capture started" << std::endl;
      }
    }
    if (!started) {
      if (last_start_error == EBUSY) {
        throw_error()
            << "[v4l2] " << dev_name
            << " is busy; another process still owns the camera. Stop the old "
               "capture process (check `fuser -v "
            << dev_name << "`) and retry.";
      }
      throw_error() << "[v4l2] cannot start capture on " << dev_name
                    << (last_start_error == 0
                            ? std::string()
                            : std::string(": ") +
                                  strerror(last_start_error));
    }

    try {
      thread = std::thread([this]() {
        // Highest priority: a late dequeue means a permanently dropped frame.
        // CYPERSTEREO_UVC_POLL_CPU moves only this thread (RK3576: CPU6).
        ApplyPollThreadPlacement("uvc-poll");
        while (!stop) {
          poll();
          poll_fx3_link_stats();
        }
      });
    } catch (...) {
      // stop_capture() takes device_mutex itself.
      lock.unlock();
      stop_capture();
      throw;
    }
  }

  void stop_streaming() {
    if (thread.joinable()) {
      stop = true;
      thread.join();
      stop = false;
    }
    // Also covers the narrow case where STREAMON succeeded but constructing
    // the polling std::thread threw: the kernel queue must still be released.
    stop_capture();
  }
};

std::shared_ptr<context> create_context() {
  return std::make_shared<context>();
}

std::vector<std::shared_ptr<device>> query_devices(
    std::shared_ptr<context> context) {
  std::vector<std::shared_ptr<device>> devices;

  DIR *dir = opendir("/sys/class/video4linux");
  if (!dir) {
    std::cout << "Cannot access /sys/class/video4linux" << std::endl;
    return devices;
  }
  while (dirent *entry = readdir(dir)) {
    std::string name = entry->d_name;
    if (name == "." || name == "..")
      continue;

    // Resolve a pathname to ignore virtual video devices
    std::string path = "/sys/class/video4linux/" + name;
    char buff[PATH_MAX];
    ssize_t len = ::readlink(path.c_str(), buff, sizeof(buff) - 1);
    if (len != -1) {
      buff[len] = '\0';
      std::string real_path = std::string(buff);
      if (real_path.find("virtual") != std::string::npos)
        continue;
    }

    try {
      auto one_device = std::make_shared<device>(context, name);
      devices.push_back(one_device);
    } catch (const std::exception &e) {
      std::cout << "Not a USB video device" << std::endl;
    }
  }
  closedir(dir);

  return devices;
}

std::string get_name(const device &device) {
  return device.name;
}

int get_vendor_id(const device &device) {
  return device.vid;
}

int get_product_id(const device &device) {
  return device.pid;
}

std::string get_video_name(const device &device) {
  return device.dev_name;
}

std::string get_serial_number(const device &device) {
  return device.serial_number;
}

bool has_frame_size(const device &device, int width, int height) {
  if (device.fd < 0 || width <= 0 || height <= 0) return false;
  for (int fi = 0;; ++fi) {
    v4l2_fmtdesc fmtdesc{};
    fmtdesc.index = static_cast<__u32>(fi);
    fmtdesc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(device.fd, VIDIOC_ENUM_FMT, &fmtdesc) < 0) break;
    for (int si = 0;; ++si) {
      v4l2_frmsizeenum frmsize{};
      frmsize.index = static_cast<__u32>(si);
      frmsize.pixel_format = fmtdesc.pixelformat;
      if (xioctl(device.fd, VIDIOC_ENUM_FRAMESIZES, &frmsize) < 0) break;
      if (frmsize.type == V4L2_FRMSIZE_TYPE_DISCRETE) {
        if (static_cast<int>(frmsize.discrete.width) == width &&
            static_cast<int>(frmsize.discrete.height) == height)
          return true;
      } else if (frmsize.type == V4L2_FRMSIZE_TYPE_STEPWISE ||
                 frmsize.type == V4L2_FRMSIZE_TYPE_CONTINUOUS) {
        const int min_w = static_cast<int>(frmsize.stepwise.min_width);
        const int max_w = static_cast<int>(frmsize.stepwise.max_width);
        const int min_h = static_cast<int>(frmsize.stepwise.min_height);
        const int max_h = static_cast<int>(frmsize.stepwise.max_height);
        if (width >= min_w && width <= max_w && height >= min_h &&
            height <= max_h)
          return true;
      }
    }
  }
  return false;
}

static uint32_t get_cid(Option option) {
  switch (option) {
    case Option::GAIN:
      return V4L2_CID_GAIN;
    case Option::BRIGHTNESS:
      return V4L2_CID_BRIGHTNESS;
    case Option::CONTRAST:
      return V4L2_CID_CONTRAST;
    default:
      std::cout << "No v4l2 cid for" << std::endl;
      return 0;
  }
}

bool pu_control_range(
    const device &device, Option option, int32_t *min, int32_t *max,
    int32_t *def) {
  return device.pu_control_range(get_cid(option), min, max, def);
}

bool pu_control_query(
    const device &device, Option option, pu_query query, int32_t *value) {
  int code;
  switch (query) {
    case PU_QUERY_SET:
      code = VIDIOC_S_CTRL;
      break;
    case PU_QUERY_GET:
      code = VIDIOC_G_CTRL;
      break;
    default:
      std::cout << "pu_control_query request code is unaccepted" << std::endl;
      return false;
  }
  return device.pu_control_query(get_cid(option), code, value);
}

bool xu_control_range(
    const device &device, const xu &xu, uint8_t selector, uint8_t id,
    int32_t *min, int32_t *max, int32_t *def) {
  bool ret = true;

  std::uint8_t data[3]{static_cast<uint8_t>(id | 0x80), 0, 0};

  if (!xu_control_query(device, xu, selector, XU_QUERY_SET, 3, data)) {
    std::cout << "xu_control_range query failed" << std::endl;
    ret = false;
  }

  if (xu_control_query(device, xu, selector, XU_QUERY_MIN, 3, data)) {
    *min = (data[1] << 8) | (data[2]);
  } else {
    std::cout << "xu_control_range query min failed" << std::endl;
    ret = false;
  }
  if (xu_control_query(device, xu, selector, XU_QUERY_MAX, 3, data)) {
    *max = (data[1] << 8) | (data[2]);
  } else {
    std::cout << "xu_control_range query max failed" << std::endl;
    ret = false;
  }
  if (xu_control_query(device, xu, selector, XU_QUERY_DEF, 3, data)) {
    *def = (data[1] << 8) | (data[2]);
  } else {
    std::cout << "xu_control_range query def failed" << std::endl;
    ret = false;
  }
  return ret;
}

bool xu_control_query(
    const device &device, const xu &xu, uint8_t selector, xu_query query,
    uint16_t size, uint8_t *data) {
  uint8_t code;
  switch (query) {
    case XU_QUERY_SET:
      code = UVC_SET_CUR;
      break;
    case XU_QUERY_GET:
      code = UVC_GET_CUR;
      break;
    case XU_QUERY_MIN:
      code = UVC_GET_MIN;
      break;
    case XU_QUERY_MAX:
      code = UVC_GET_MAX;
      break;
    case XU_QUERY_DEF:
      code = UVC_GET_DEF;
      break;
    default:
      std::cout << "xu_control_query request code is unaccepted" << std::endl;
      return false;
  }
  return device.xu_control_query(xu, selector, code, size, data);
}

void set_device_mode(
    device &device, int width, int height, int fourcc, int fps,  // NOLINT
    video_channel_callback callback) {
  device.set_format(width, height, fourcc, fps, callback);
}

void start_streaming(device &device, int /*num_transfer_bufs*/) {  // NOLINT
  device.start_streaming();
}

void stop_streaming(device &device) {  // NOLINT
  device.stop_streaming();
}

}  // namespace uvc

CYPERSTEREO_END_NAMESPACE

// Video4Linux (V4L) driver-specific documentation
//   https://linuxtv.org/downloads/v4l-dvb-apis/v4l-drivers/index.html
#endif  // CYPERSTEREO_UVC_V4L2_H_
