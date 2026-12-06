// User-space UVC backend on libusb.
//
// Android: the app opens the camera through UsbManager and passes the usbfs
// descriptor to open_device_from_fd(); query_devices() cannot enumerate there.
// Linux / macOS: query_devices() enumerates normally. On Linux this detaches
// uvcvideo while the camera is claimed; on macOS it needs root to take the
// interfaces from the system UVC driver, so it is a diagnostic build only.
//
// Only bulk VideoStreaming endpoints (the FX3 firmware) are supported.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../thread_priority.h"
#include "../uvc.h"
#include "uvc_libusb_common.h"

CYPERSTEREO_BEGIN_NAMESPACE

namespace uvc {

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kFourccYuy2 =
    static_cast<uint32_t>('Y' | ('U' << 8) | ('Y' << 16) | ('2' << 24));
constexpr size_t kFramePoolSize = 4;
// Linux/Android cap the memory of in-flight usbfs URBs (usbfs_memory_mb,
// 16 MiB by default and not adjustable without root).
constexpr size_t kMaxInFlightBytes = 12u << 20;

int EnvInt(const char *name, int fallback, int lo, int hi) {
  const char *v = std::getenv(name);
  if (!v || !v[0]) return fallback;
  const int n = std::atoi(v);
  return n < lo ? lo : (n > hi ? hi : n);
}

std::runtime_error Error(const std::string &what, int rc) {
  std::ostringstream os;
  os << "[libusb] " << what << ": " << libusb_error_name(rc);
  return std::runtime_error(os.str());
}

uint32_t UvcFourcc(int sdk_fourcc) {
  return static_cast<uint32_t>(sdk_fourcc) ==
                 static_cast<uint32_t>(Format::YUYV)
             ? kFourccYuy2
             : static_cast<uint32_t>(sdk_fourcc);
}

std::string PortPath(libusb_device *dev) {
  uint8_t ports[8] = {};
  const int n = libusb_get_port_numbers(dev, ports, sizeof(ports));
  std::ostringstream os;
  os << "usb:" << static_cast<int>(libusb_get_bus_number(dev));
  for (int i = 0; i < n; ++i) os << (i == 0 ? '-' : '.') << int(ports[i]);
  return os.str();
}

const char *SpeedName(int speed) {
  switch (speed) {
    case LIBUSB_SPEED_LOW: return "USB 1.x low speed";
    case LIBUSB_SPEED_FULL: return "USB 1.x full speed";
    case LIBUSB_SPEED_HIGH: return "USB 2.0";
    case LIBUSB_SPEED_SUPER: return "USB 3.x 5 Gbps";
    default: return speed > LIBUSB_SPEED_SUPER ? "USB 3.x 10+ Gbps" : "unknown";
  }
}

}  // namespace

struct context {
  libusb_context *ctx = nullptr;

  explicit context(bool no_device_discovery) {
    if (no_device_discovery) {
      // Value 2 is LIBUSB_OPTION_NO_DEVICE_DISCOVERY, spelled
      // LIBUSB_OPTION_WEAK_AUTHORITY before libusb 1.0.27.
      libusb_set_option(nullptr, static_cast<libusb_option>(2));
    }
    const int rc = libusb_init(&ctx);
    if (rc != 0) throw Error("libusb_init", rc);
    const int level = EnvInt("CYPERSTEREO_LIBUSB_DEBUG", 0, 0, 4);
    if (level > 0) libusb_set_option(ctx, LIBUSB_OPTION_LOG_LEVEL, level);
  }

  ~context() {
    if (ctx) libusb_exit(ctx);
  }
};

struct FrameBuffer {
  std::vector<uint8_t> data;
  size_t used = 0;
};

struct device {
  const std::shared_ptr<context> parent;
  libusb_device *dev = nullptr;
  libusb_device_handle *handle = nullptr;
  const bool owns_handle;
  usb::UvcTopology topo;
  int vid = 0;
  int pid = 0;
  std::string name;
  std::string serial;
  std::string path;

  // Negotiated mode.
  const usb::FormatDesc *format = nullptr;
  const usb::FrameDesc *frame = nullptr;
  uint32_t interval = 0;
  int fps = 0;
  size_t frame_bytes = 0;
  uint32_t payload_bytes = 0;
  video_channel_callback callback;

  std::mutex control_mutex;  // start/stop/claim
  bool claimed_vc = false;
  bool claimed_vs = false;

  std::atomic<bool> streaming{false};
  std::atomic<bool> stopping{false};
  std::atomic<bool> disconnected{false};
  std::atomic<bool> restart_requested{false};
  std::atomic<int> in_flight{0};
  std::vector<libusb_transfer *> transfers;
  std::thread event_thread;

  // Frame assembly: touched only by the libusb event thread.
  FrameBuffer *assembling = nullptr;
  bool dropping = false;
  bool frame_error = false;
  bool frame_overflow = false;
  int current_fid = -1;
  size_t dropped_bytes = 0;

  // Buffer pool shared by the event and delivery threads.
  std::mutex pool_mutex;
  std::condition_variable pool_cv;
  std::vector<std::unique_ptr<FrameBuffer>> storage;
  std::vector<FrameBuffer *> free_buffers;
  std::deque<FrameBuffer *> ready;
  bool delivery_stop = false;
  std::thread delivery_thread;

  // Statistics, event thread only.
  uint64_t frames_ok = 0;
  uint64_t frames_short = 0;
  uint64_t frames_error = 0;
  uint64_t frames_dropped = 0;
  uint64_t payloads_bad = 0;
  uint64_t transfer_errors = 0;
  uint64_t restarts = 0;
  Clock::time_point last_frame;
  Clock::time_point last_restart;
  Clock::time_point last_report;
  int bad_logged_in_window = 0;
  Clock::time_point bad_window_start;

  device(std::shared_ptr<context> parent, libusb_device_handle *handle,
         bool owns_handle)
      : parent(std::move(parent)), handle(handle), owns_handle(owns_handle) {
    dev = libusb_ref_device(libusb_get_device(handle));
    libusb_device_descriptor desc{};
    libusb_get_device_descriptor(dev, &desc);
    vid = desc.idVendor;
    pid = desc.idProduct;
    name = usb::ReadStringDescriptor(handle, desc.iProduct);
    serial = usb::ReadStringDescriptor(handle, desc.iSerialNumber);
    path = PortPath(dev);
    usb::ParseTopology(dev, &topo);
  }

  ~device() {
    try {
      stop_streaming();
    } catch (...) {
    }
    if (claimed_vs) libusb_release_interface(handle, topo.vs_interface);
    if (claimed_vc) libusb_release_interface(handle, topo.vc_interface);
    if (owns_handle) libusb_close(handle);
    libusb_unref_device(dev);
  }

  // Linux usbfs refuses interface-recipient requests on an interface bound to
  // another driver, so the VideoControl interface is claimed (detaching
  // uvcvideo) before the first control request. macOS sends class requests on
  // the default pipe without claiming, which keeps the system driver attached.
  void ensure_vc_claimed() {
    if (claimed_vc) return;
#if defined(__APPLE__)
    claimed_vc = libusb_claim_interface(handle, topo.vc_interface) == 0;
#else
    libusb_set_auto_detach_kernel_driver(handle, 1);
    const int rc = libusb_claim_interface(handle, topo.vc_interface);
    if (rc != 0) throw Error("claim VideoControl interface", rc);
    claimed_vc = true;
#endif
  }

  void ensure_vs_claimed() {
    if (claimed_vs) return;
    libusb_set_auto_detach_kernel_driver(handle, 1);
    const int rc = libusb_claim_interface(handle, topo.vs_interface);
    if (rc != 0) throw Error("claim VideoStreaming interface", rc);
    // Alternate setting 0 carries the bulk endpoint.
    libusb_set_interface_alt_setting(handle, topo.vs_interface, 0);
    claimed_vs = true;
  }

  bool control(uint8_t request, uint8_t selector, uint8_t entity,
               uint8_t *data, uint16_t size) {
    {
      std::lock_guard<std::mutex> lock(control_mutex);
      ensure_vc_claimed();
    }
    const int rc = usb::ClassRequest(
        handle, request, selector, entity,
        static_cast<uint8_t>(topo.vc_interface), data, size);
    if (rc == size) return true;
    if (rc == LIBUSB_ERROR_NO_DEVICE) disconnected = true;
    std::cout << "[libusb] control request 0x" << std::hex << int(request)
              << " entity " << std::dec << int(entity) << " selector "
              << int(selector) << " failed: "
              << (rc < 0 ? libusb_error_name(rc) : "short transfer")
              << std::endl;
    return false;
  }

  void select_mode(int width, int height, int sdk_fourcc, int requested_fps) {
    const uint32_t fourcc = UvcFourcc(sdk_fourcc);
    for (const auto &f : topo.formats) {
      if (f.fourcc != fourcc) continue;
      for (const auto &fr : f.frames) {
        if (fr.width != width || fr.height != height) continue;
        const uint32_t want =
            requested_fps > 0 ? 10000000u / static_cast<uint32_t>(requested_fps)
                              : fr.default_interval;
        uint32_t best = fr.default_interval;
        if (!fr.intervals.empty()) {
          best = fr.intervals.front();
          for (uint32_t i : fr.intervals) {
            const auto d = [want](uint32_t v) {
              return v > want ? v - want : want - v;
            };
            if (d(i) < d(best)) best = i;
          }
        } else if (fr.max_interval > 0) {
          best = want < fr.min_interval
                     ? fr.min_interval
                     : (want > fr.max_interval ? fr.max_interval : want);
        }
        format = &f;
        frame = &fr;
        interval = best ? best : want;
        fps = requested_fps;
        frame_bytes = static_cast<size_t>(width) * height * 2;
        return;
      }
    }
    std::ostringstream os;
    os << "[libusb] no matching format " << width << "x" << height
       << " fourcc 0x" << std::hex << fourcc << " on " << path;
    throw std::runtime_error(os.str());
  }

  // Probe/commit (UVC 1.5 section 4.3.1.1). Returns the payload size.
  void negotiate() {
    uint16_t length = topo.probe_length();
    std::vector<uint8_t> probe(48, 0);
    usb::PutLe16(&probe[0], 1);  // bmHint: keep dwFrameInterval
    probe[2] = format->index;
    probe[3] = frame->index;
    usb::PutLe32(&probe[4], interval);
    const uint8_t vs = static_cast<uint8_t>(topo.vs_interface);

    int rc = usb::ClassRequest(handle, usb::kSetCur, usb::kVsProbeControl, 0,
                               vs, probe.data(), length);
    if (rc < 0 && length > 26) {
      // Some firmware advertises a newer bcdUVC than its probe block.
      length = 26;
      rc = usb::ClassRequest(handle, usb::kSetCur, usb::kVsProbeControl, 0,
                             vs, probe.data(), length);
    }
    if (rc < 0) throw Error("SET_CUR probe", rc);
    rc = usb::ClassRequest(handle, usb::kGetCur, usb::kVsProbeControl, 0, vs,
                           probe.data(), length);
    if (rc < 0) throw Error("GET_CUR probe", rc);
    if (probe[2] != format->index || probe[3] != frame->index)
      throw std::runtime_error("[libusb] camera rejected the requested format");
    rc = usb::ClassRequest(handle, usb::kSetCur, usb::kVsCommitControl, 0, vs,
                           probe.data(), length);
    if (rc < 0) throw Error("SET_CUR commit", rc);

    const uint32_t committed = usb::Le32(&probe[22]);
    payload_bytes = static_cast<uint32_t>(EnvInt(
        "CYPERSTEREO_UVC_PAYLOAD_BYTES",
        committed > 0 ? static_cast<int>(committed) : 32768, 512, 4 << 20));
  }

  void allocate_pool() {
    std::lock_guard<std::mutex> lock(pool_mutex);
    if (!storage.empty() && storage.front()->data.size() == frame_bytes) return;
    storage.clear();
    free_buffers.clear();
    ready.clear();
    for (size_t i = 0; i < kFramePoolSize; ++i) {
      storage.emplace_back(new FrameBuffer);
      storage.back()->data.resize(frame_bytes);
      free_buffers.push_back(storage.back().get());
    }
  }

  void release_buffer(FrameBuffer *fb) {
    std::lock_guard<std::mutex> lock(pool_mutex);
    fb->used = 0;
    free_buffers.push_back(fb);
  }

  void reset_assembly() {
    if (assembling) release_buffer(assembling);
    assembling = nullptr;
    dropping = false;
    frame_error = false;
    frame_overflow = false;
    current_fid = -1;
    dropped_bytes = 0;
  }

  void begin_frame() {
    std::lock_guard<std::mutex> lock(pool_mutex);
    if (free_buffers.empty()) {
      dropping = true;  // consumer still holds every buffer
      return;
    }
    assembling = free_buffers.back();
    free_buffers.pop_back();
    assembling->used = 0;
  }

  void log_bad_frame(const char *kind, size_t bytes) {
    const auto now = Clock::now();
    if (now - bad_window_start > std::chrono::seconds(5)) {
      bad_window_start = now;
      bad_logged_in_window = 0;
    }
    if (bad_logged_in_window++ < 3) {
      std::cout << "[libusb] " << kind << " frame dropped: " << bytes << "/"
                << frame_bytes << " bytes  (ok=" << frames_ok
                << " short=" << frames_short << " err=" << frames_error << ")"
                << std::endl;
    }
  }

  void finish_frame() {
    if (dropping) {
      ++frames_dropped;
      if (dropped_bytes == frame_bytes) last_frame = Clock::now();
    } else if (assembling) {
      const size_t bytes = assembling->used;
      if (!frame_error && !frame_overflow && bytes == frame_bytes) {
        ++frames_ok;
        last_frame = Clock::now();
        {
          std::lock_guard<std::mutex> lock(pool_mutex);
          ready.push_back(assembling);
        }
        pool_cv.notify_one();
        assembling = nullptr;
      } else {
        if (frame_error) {
          ++frames_error;
          log_bad_frame("error-flagged", bytes);
        } else {
          ++frames_short;
          log_bad_frame(frame_overflow ? "oversized" : "short", bytes);
        }
        release_buffer(assembling);
        assembling = nullptr;
      }
    }
    dropping = false;
    frame_error = false;
    frame_overflow = false;
    dropped_bytes = 0;
  }

  // One UVC payload: header (bHeaderLength, bmHeaderInfo, ...) then data.
  void on_payload(const uint8_t *buf, int len) {
    if (len <= 0) return;
    const int header = buf[0];
    if (header < 2 || header > len) {
      ++payloads_bad;
      frame_error = true;
      return;
    }
    const uint8_t info = buf[1];
    const int fid = info & 0x01;
    const bool started = dropping || (assembling && assembling->used > 0);
    if (started && current_fid >= 0 && fid != current_fid) finish_frame();
    current_fid = fid;
    if (!assembling && !dropping) begin_frame();
    if (info & 0x40) frame_error = true;

    const size_t n = static_cast<size_t>(len - header);
    if (assembling) {
      if (assembling->used + n > frame_bytes) {
        frame_overflow = true;
      } else {
        std::memcpy(assembling->data.data() + assembling->used, buf + header,
                    n);
        assembling->used += n;
      }
    } else {
      dropped_bytes += n;
    }
    if (info & 0x02) finish_frame();
  }

  static void LIBUSB_CALL OnTransfer(libusb_transfer *t) {
    auto *self = static_cast<device *>(t->user_data);
    switch (t->status) {
      case LIBUSB_TRANSFER_COMPLETED:
        self->on_payload(t->buffer, t->actual_length);
        break;
      case LIBUSB_TRANSFER_CANCELLED:
        break;
      case LIBUSB_TRANSFER_NO_DEVICE:
        self->disconnected = true;
        break;
      case LIBUSB_TRANSFER_STALL:
        self->restart_requested = true;
        break;
      default:
        ++self->transfer_errors;
        self->frame_error = true;
        break;
    }
    if (t->status != LIBUSB_TRANSFER_CANCELLED && !self->stopping &&
        !self->disconnected && !self->restart_requested) {
      const int rc = libusb_submit_transfer(t);
      if (rc == 0) return;
      if (rc == LIBUSB_ERROR_NO_DEVICE) self->disconnected = true;
      else self->restart_requested = true;
    }
    --self->in_flight;
  }

  void allocate_transfers() {
    free_transfers();
    const int fallback = static_cast<int>(
        std::max<size_t>(4, std::min<size_t>(64, kMaxInFlightBytes / payload_bytes)));
    const int count = EnvInt("CYPERSTEREO_UVC_TRANSFERS", fallback, 2, 256);
    for (int i = 0; i < count; ++i) {
      libusb_transfer *t = libusb_alloc_transfer(0);
      if (!t) throw std::runtime_error("[libusb] cannot allocate transfer");
      auto *buffer = new uint8_t[payload_bytes];
      libusb_fill_bulk_transfer(t, handle, topo.stream_endpoint, buffer,
                                static_cast<int>(payload_bytes), &OnTransfer,
                                this, 0);
      transfers.push_back(t);
    }
  }

  void free_transfers() {
    for (libusb_transfer *t : transfers) {
      delete[] t->buffer;
      libusb_free_transfer(t);
    }
    transfers.clear();
  }

  void submit_all() {
    for (libusb_transfer *t : transfers) {
      const int rc = libusb_submit_transfer(t);
      if (rc != 0) {
        if (rc == LIBUSB_ERROR_NO_DEVICE) disconnected = true;
        throw Error("submit bulk transfer", rc);
      }
      ++in_flight;
    }
  }

  void cancel_all() {
    for (libusb_transfer *t : transfers) libusb_cancel_transfer(t);
  }

  void restart() {
    ++restarts;
    last_restart = Clock::now();
    std::cout << "[libusb] no complete frame; restarting stream on " << path
              << " (restart #" << restarts << ")" << std::endl;
    try {
      // CLEAR_FEATURE(ENDPOINT_HALT) is the UVC bulk stop request; the FX3
      // re-arms its DMA on the following commit.
      libusb_clear_halt(handle, topo.stream_endpoint);
      negotiate();
      reset_assembly();
      if (payload_bytes != static_cast<uint32_t>(transfers.front()->length))
        allocate_transfers();
      submit_all();
      restart_requested = false;
      last_frame = Clock::now();
    } catch (const std::exception &e) {
      std::cout << e.what() << "; retrying" << std::endl;
      cancel_all();
    }
  }

  void report() {
    std::cout << "[libusb] " << path << " ok=" << frames_ok
              << " short=" << frames_short << " err=" << frames_error
              << " dropped(consumer busy)=" << frames_dropped
              << " bad_payload=" << payloads_bad
              << " transfer_err=" << transfer_errors
              << " restarts=" << restarts << std::endl;
  }

  void event_loop() {
    ApplyPollThreadPlacement("uvc-libusb");
    bool announced_disconnect = false;
    uint64_t reported_bad = 0;
    while (true) {
      timeval tv{0, 100000};
      libusb_handle_events_timeout_completed(parent->ctx, &tv, nullptr);
      const auto now = Clock::now();
      if (stopping) {
        if (in_flight == 0) break;
        cancel_all();
        continue;
      }
      if (disconnected) {
        if (!announced_disconnect) {
          announced_disconnect = true;
          std::cout << "[libusb] camera " << path << " disconnected"
                    << std::endl;
          report();
        }
        if (in_flight == 0) break;
        continue;
      }
      if (!restart_requested && now - last_frame > std::chrono::seconds(3) &&
          now - last_restart > std::chrono::seconds(3))
        restart_requested = true;
      if (restart_requested) {
        if (in_flight > 0) cancel_all();
        else if (now - last_restart > std::chrono::seconds(1)) restart();
      }
      const uint64_t bad = frames_short + frames_error + payloads_bad;
      if (bad != reported_bad && now - last_report > std::chrono::seconds(30)) {
        reported_bad = bad;
        last_report = now;
        report();
      }
    }
  }

  void delivery_loop() {
    ApplyThreadPriority(ThreadRole::kWorker, "uvc-deliver");
    while (true) {
      FrameBuffer *fb = nullptr;
      {
        std::unique_lock<std::mutex> lock(pool_mutex);
        pool_cv.wait(lock, [this] { return delivery_stop || !ready.empty(); });
        if (delivery_stop) return;
        fb = ready.front();
        ready.pop_front();
      }
      auto returned = std::make_shared<std::atomic<bool>>(false);
      auto give_back = [this, fb, returned] {
        if (!returned->exchange(true)) release_buffer(fb);
      };
      try {
        callback(fb->data.data(), give_back);
      } catch (const std::exception &e) {
        std::cout << "[libusb] frame callback threw: " << e.what() << std::endl;
      }
      // Consumers copy the frame before returning; never keep it beyond that.
      give_back();
    }
  }

  void start_streaming() {
    std::lock_guard<std::mutex> lock(control_mutex);
    if (!callback)
      throw std::runtime_error("[libusb] cannot start: video callback is empty");
    if (!format || !frame)
      throw std::runtime_error("[libusb] cannot start: call set_device_mode first");
    if (streaming) throw std::runtime_error("[libusb] already streaming");
    if (!topo.stream_is_bulk)
      throw std::runtime_error(
          "[libusb] isochronous VideoStreaming is not supported");

    const int speed = libusb_get_device_speed(dev);
    const double mbps = frame_bytes * static_cast<double>(fps > 0 ? fps : 30) / 1e6;
    std::cout << "[libusb] " << path << " link " << SpeedName(speed) << ", need "
              << mbps << " MB/s" << std::endl;
    if (speed != LIBUSB_SPEED_UNKNOWN && speed < LIBUSB_SPEED_SUPER)
      std::cout << "[libusb] WARNING: this camera needs a USB 3 port; frames "
                   "will be incomplete on "
                << SpeedName(speed) << std::endl;

    ensure_vc_claimed();
    ensure_vs_claimed();
    negotiate();
    std::cout << "[libusb] committed " << frame->width << "x" << frame->height
              << " interval " << interval << "x100ns, payload "
              << payload_bytes << " bytes" << std::endl;
    allocate_pool();
    allocate_transfers();

    stopping = false;
    restart_requested = false;
    reset_assembly();
    last_frame = last_restart = last_report = bad_window_start = Clock::now();
    {
      std::lock_guard<std::mutex> pool_lock(pool_mutex);
      delivery_stop = false;
    }
    delivery_thread = std::thread([this] { delivery_loop(); });
    try {
      submit_all();
    } catch (...) {
      stopping = true;
      cancel_all();
      while (in_flight > 0)
        libusb_handle_events_timeout_completed(parent->ctx, nullptr, nullptr);
      stop_delivery();
      throw;
    }
    streaming = true;
    event_thread = std::thread([this] { event_loop(); });
  }

  void stop_delivery() {
    {
      std::lock_guard<std::mutex> lock(pool_mutex);
      delivery_stop = true;
    }
    pool_cv.notify_all();
    if (delivery_thread.joinable()) delivery_thread.join();
    std::lock_guard<std::mutex> lock(pool_mutex);
    for (FrameBuffer *fb : ready) {
      fb->used = 0;
      free_buffers.push_back(fb);
    }
    ready.clear();
  }

  void stop_streaming() {
    std::lock_guard<std::mutex> lock(control_mutex);
    if (!streaming) return;
    stopping = true;
    cancel_all();
    if (event_thread.joinable()) event_thread.join();
    while (in_flight > 0) {
      timeval tv{0, 100000};
      libusb_handle_events_timeout_completed(parent->ctx, &tv, nullptr);
    }
    if (!disconnected) libusb_clear_halt(handle, topo.stream_endpoint);
    stop_delivery();
    reset_assembly();
    free_transfers();
    streaming = false;
    stopping = false;
    report();
  }
};

namespace {

// Takes ownership of the handle; it is closed when the result is nullptr.
std::shared_ptr<device> MakeDevice(std::shared_ptr<context> ctx,
                                   libusb_device_handle *handle) {
  auto dev = std::make_shared<device>(std::move(ctx), handle, true);
  if (!dev->topo.valid()) return nullptr;
  return dev;
}

bool HasVideoInterface(libusb_device *dev) {
  usb::UvcTopology topo;
  return usb::ParseTopology(dev, &topo);
}

}  // namespace

std::shared_ptr<context> create_context() {
#if defined(__ANDROID__)
  return std::make_shared<context>(true);
#else
  return std::make_shared<context>(false);
#endif
}

std::vector<std::shared_ptr<device>> query_devices(
    std::shared_ptr<context> context) {
  std::vector<std::shared_ptr<device>> devices;
  libusb_device **list = nullptr;
  const ssize_t n = libusb_get_device_list(context->ctx, &list);
  if (n <= 0) {
#if defined(__ANDROID__)
    std::cout << "[libusb] Android cannot enumerate USB devices; open the "
                 "camera with UsbManager and call open_device_from_fd()"
              << std::endl;
#endif
    if (list) libusb_free_device_list(list, 1);
    return devices;
  }
  for (ssize_t i = 0; i < n; ++i) {
    libusb_device *d = list[i];
    if (!HasVideoInterface(d)) continue;
    libusb_device_handle *handle = nullptr;
    const int rc = libusb_open(d, &handle);
    if (rc != 0) {
      std::cout << "[libusb] cannot open " << PortPath(d) << ": "
                << libusb_error_name(rc)
                << (rc == LIBUSB_ERROR_ACCESS
                        ? " (install the udev rule or run with privileges)"
                        : "")
                << std::endl;
      continue;
    }
    if (auto dev = MakeDevice(context, handle)) devices.push_back(dev);
  }
  libusb_free_device_list(list, 1);
  return devices;
}

std::shared_ptr<device> open_device_from_fd(std::shared_ptr<context> context,
                                            intptr_t sys_fd) {
  libusb_device_handle *handle = nullptr;
  const int rc = libusb_wrap_sys_device(context->ctx, sys_fd, &handle);
  if (rc != 0) throw Error("libusb_wrap_sys_device", rc);
  return MakeDevice(std::move(context), handle);
}

std::string get_name(const device &device) { return device.name; }
int get_vendor_id(const device &device) { return device.vid; }
int get_product_id(const device &device) { return device.pid; }
std::string get_video_name(const device &device) { return device.path; }
std::string get_serial_number(const device &device) { return device.serial; }

bool has_frame_size(const device &device, int width, int height) {
  return device.topo.has_frame_size(width, height);
}

namespace {

int PuSelector(Option option) {
  switch (option) {
    case Option::GAIN: return usb::kPuGain;
    case Option::BRIGHTNESS: return usb::kPuBrightness;
    case Option::CONTRAST: return usb::kPuContrast;
    default: return -1;
  }
}

bool PuRead(device &dev, Option option, uint8_t request, int32_t *value) {
  const int selector = PuSelector(option);
  if (selector < 0 || dev.topo.processing_unit < 0) return false;
  uint8_t data[2] = {};
  if (!dev.control(request, static_cast<uint8_t>(selector),
                   static_cast<uint8_t>(dev.topo.processing_unit), data, 2))
    return false;
  const uint16_t raw = usb::Le16(data);
  *value = option == Option::BRIGHTNESS ? static_cast<int16_t>(raw) : raw;
  return true;
}

}  // namespace

bool pu_control_range(const device &device, Option option, int32_t *min,
                      int32_t *max, int32_t *def) {
  auto &dev = const_cast<struct device &>(device);
  return PuRead(dev, option, usb::kGetMin, min) &&
         PuRead(dev, option, usb::kGetMax, max) &&
         PuRead(dev, option, usb::kGetDef, def);
}

bool pu_control_query(const device &device, Option option, pu_query query,
                      int32_t *value) {
  auto &dev = const_cast<struct device &>(device);
  if (query == PU_QUERY_GET) return PuRead(dev, option, usb::kGetCur, value);
  if (query != PU_QUERY_SET) return false;
  const int selector = PuSelector(option);
  if (selector < 0 || dev.topo.processing_unit < 0) return false;
  uint8_t data[2];
  usb::PutLe16(data, static_cast<uint32_t>(*value));
  return dev.control(usb::kSetCur, static_cast<uint8_t>(selector),
                     static_cast<uint8_t>(dev.topo.processing_unit), data, 2);
}

bool xu_control_query(const device &device, const xu &xu, uint8_t selector,
                      xu_query query, uint16_t size, uint8_t *data) {
  uint8_t request;
  switch (query) {
    case XU_QUERY_SET: request = usb::kSetCur; break;
    case XU_QUERY_GET: request = usb::kGetCur; break;
    case XU_QUERY_MIN: request = usb::kGetMin; break;
    case XU_QUERY_MAX: request = usb::kGetMax; break;
    case XU_QUERY_DEF: request = usb::kGetDef; break;
    default:
      std::cout << "xu_control_query request code is unaccepted" << std::endl;
      return false;
  }
  return const_cast<struct device &>(device).control(request, selector,
                                                     xu.unit, data, size);
}

bool xu_control_range(const device &device, const xu &xu, uint8_t selector,
                      uint8_t id, int32_t *min, int32_t *max, int32_t *def) {
  bool ok = true;
  uint8_t data[3]{static_cast<uint8_t>(id | 0x80), 0, 0};
  if (!xu_control_query(device, xu, selector, XU_QUERY_SET, 3, data))
    ok = false;
  if (xu_control_query(device, xu, selector, XU_QUERY_MIN, 3, data))
    *min = (data[1] << 8) | data[2];
  else
    ok = false;
  if (xu_control_query(device, xu, selector, XU_QUERY_MAX, 3, data))
    *max = (data[1] << 8) | data[2];
  else
    ok = false;
  if (xu_control_query(device, xu, selector, XU_QUERY_DEF, 3, data))
    *def = (data[1] << 8) | data[2];
  else
    ok = false;
  return ok;
}

void set_device_mode(device &device, int width, int height, int fourcc,
                     int fps, video_channel_callback callback) {
  device.select_mode(width, height, fourcc, fps);
  device.callback = std::move(callback);
}

void start_streaming(device &device, int /*num_transfer_bufs*/) {
  device.start_streaming();
}

void stop_streaming(device &device) { device.stop_streaming(); }

}  // namespace uvc

CYPERSTEREO_END_NAMESPACE
