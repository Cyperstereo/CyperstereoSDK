// macOS backend: frames from AVFoundation (system UVC driver, no root),
// Extension/Processing Unit controls through libusb class requests on the
// default endpoint (no interface claim, so the system driver keeps streaming).
//
// Build with -fobjc-arc. The camera's YUY2 is CoreVideo 'yuvs'; requesting
// any other pixel format makes AVFoundation convert, which would destroy the
// interleaved planes and the metadata row.

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <IOKit/IOKitLib.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../libusb/uvc_libusb_common.h"
#include "../uvc.h"
#include "../camera_frame_rate.h"
#include "frame_integrity.h"

namespace cyperstereo {
namespace uvc {
struct device;
void HandleSampleBuffer(device *owner, CMSampleBufferRef sample);
void HandleDroppedSample(device *owner, CMSampleBufferRef sample);
}  // namespace uvc
}  // namespace cyperstereo

@interface CyperFrameDelegate
    : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property(nonatomic, assign) cyperstereo::uvc::device *owner;
@end

@implementation CyperFrameDelegate
- (void)captureOutput:(AVCaptureOutput *)output
    didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
           fromConnection:(AVCaptureConnection *)connection {
  if (self.owner) cyperstereo::uvc::HandleSampleBuffer(self.owner, sampleBuffer);
}
- (void)captureOutput:(AVCaptureOutput *)output
      didDropSampleBuffer:(CMSampleBufferRef)sampleBuffer
           fromConnection:(AVCaptureConnection *)connection {
  if (self.owner) cyperstereo::uvc::HandleDroppedSample(self.owner, sampleBuffer);
}
@end

CYPERSTEREO_BEGIN_NAMESPACE

namespace uvc {

namespace {

std::string ToStd(NSString *s) { return s ? std::string(s.UTF8String) : std::string(); }

// UVC devices report modelID "UVC Camera VendorID_1204 ProductID_248".
bool ParseModelId(NSString *model, int *vid, int *pid) {
  NSRegularExpression *re = [NSRegularExpression
      regularExpressionWithPattern:@"VendorID_(\\d+) ProductID_(\\d+)"
                           options:0
                             error:nil];
  NSTextCheckingResult *m =
      [re firstMatchInString:model options:0 range:NSMakeRange(0, model.length)];
  if (!m) return false;
  *vid = [[model substringWithRange:[m rangeAtIndex:1]] intValue];
  *pid = [[model substringWithRange:[m rangeAtIndex:2]] intValue];
  return true;
}

// UVC uniqueID is "0x" + locationID + VID (4 hex digits) + PID (4).
// Apple omits leading zeroes in locationID (e.g. 0x24000004b400f9).
uint32_t ParseLocationId(NSString *unique_id) {
  std::string s = ToStd(unique_id);
  if (s.rfind("0x", 0) == 0 || s.rfind("0X", 0) == 0) s = s.substr(2);
  if (s.size() <= 8 || s.size() > 16 ||
      s.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos)
    return 0;
  return static_cast<uint32_t>(
      std::strtoul(s.substr(0, s.size() - 8).c_str(), nullptr, 16));
}

int EnvInt(const char *name, int fallback, int low, int high) {
  const char *value = std::getenv(name);
  if (!value || !*value) return fallback;
  char *end = nullptr;
  const long n = std::strtol(value, &end, 10);
  return end != value && *end == '\0' && n >= low && n <= high
             ? static_cast<int>(n) : fallback;
}

// Every path, including a throwing SDK callback, must release the source.
struct PixelBufferReadLock {
  CVPixelBufferRef image;
  bool locked;
  explicit PixelBufferReadLock(CVPixelBufferRef image) : image(image),
      locked(CVPixelBufferLockBaseAddress(image, kCVPixelBufferLock_ReadOnly) ==
             kCVReturnSuccess) {}
  ~PixelBufferReadLock() {
    if (locked) CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
  }
};

std::string CfString(CFTypeRef value) {
  if (!value || CFGetTypeID(value) != CFStringGetTypeID()) return std::string();
  char buffer[256] = {};
  if (!CFStringGetCString(static_cast<CFStringRef>(value), buffer,
                          sizeof(buffer), kCFStringEncodingUTF8))
    return std::string();
  return buffer;
}

int64_t CfNumber(CFTypeRef value) {
  int64_t n = -1;
  if (value && CFGetTypeID(value) == CFNumberGetTypeID())
    CFNumberGetValue(static_cast<CFNumberRef>(value), kCFNumberSInt64Type, &n);
  return n;
}

// Reads the serial string from the IORegistry; needs no device access.
std::string SerialFromRegistry(uint32_t location_id, int vid, int pid) {
  std::string serial;
  io_iterator_t it = IO_OBJECT_NULL;
  // Port 0 selects the default main port on every macOS release.
  if (IOServiceGetMatchingServices(0, IOServiceMatching("IOUSBHostDevice"),
                                   &it) != KERN_SUCCESS)
    return serial;
  io_service_t service;
  while ((service = IOIteratorNext(it)) != IO_OBJECT_NULL) {
    auto prop = [service](const char *key) {
      CFStringRef k = CFStringCreateWithCString(nullptr, key, kCFStringEncodingUTF8);
      CFTypeRef v = IORegistryEntryCreateCFProperty(service, k, nullptr, 0);
      CFRelease(k);
      return v;
    };
    CFTypeRef loc = prop("locationID");
    CFTypeRef v = prop("idVendor");
    CFTypeRef p = prop("idProduct");
    const bool match = CfNumber(loc) == location_id && CfNumber(v) == vid &&
                       CfNumber(p) == pid;
    if (loc) CFRelease(loc);
    if (v) CFRelease(v);
    if (p) CFRelease(p);
    if (match) {
      CFTypeRef s = prop("USB Serial Number");
      serial = CfString(s);
      if (s) CFRelease(s);
    }
    IOObjectRelease(service);
    if (match) break;
  }
  IOObjectRelease(it);
  return serial;
}

// libusb's Darwin backend derives bus and port path from the locationID:
// bus in the top byte, then one port per nibble until a zero nibble.
bool LibusbMatchesLocation(libusb_device *dev, uint32_t location_id) {
  if (location_id == 0) return false;
  if (libusb_get_bus_number(dev) != (location_id >> 24)) return false;
  uint8_t ports[8] = {};
  const int n = libusb_get_port_numbers(dev, ports, sizeof(ports));
  int expected = 0;
  for (int shift = 20; shift >= 0; shift -= 4) {
    const uint8_t port = (location_id >> shift) & 0xF;
    if (port == 0) break;
    if (expected >= n || ports[expected] != port) return false;
    ++expected;
  }
  return expected == n;
}

bool EnsureCameraAccess() {
  switch ([AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo]) {
    case AVAuthorizationStatusAuthorized:
      return true;
    case AVAuthorizationStatusNotDetermined: {
      dispatch_semaphore_t done = dispatch_semaphore_create(0);
      __block BOOL granted = NO;
      [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                               completionHandler:^(BOOL ok) {
                                 granted = ok;
                                 dispatch_semaphore_signal(done);
                               }];
      dispatch_semaphore_wait(done,
                              dispatch_time(DISPATCH_TIME_NOW, 120 * NSEC_PER_SEC));
      return granted;
    }
    default:
      return false;
  }
}

NSArray<AVCaptureDevice *> *ExternalVideoDevices() {
  NSArray<AVCaptureDeviceType> *types;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  if (@available(macOS 14.0, *)) {
    types = @[ AVCaptureDeviceTypeExternal ];
  } else {
    types = @[ AVCaptureDeviceTypeExternalUnknown ];
  }
#pragma clang diagnostic pop
  AVCaptureDeviceDiscoverySession *session = [AVCaptureDeviceDiscoverySession
      discoverySessionWithDeviceTypes:types
                            mediaType:AVMediaTypeVideo
                             position:AVCaptureDevicePositionUnspecified];
  return session.devices;
}

}  // namespace

struct context {
  libusb_context *usb = nullptr;
  context() {
    if (libusb_init(&usb) != 0) {
      usb = nullptr;
      std::cout << "[avf] libusb unavailable; camera controls are disabled"
                << std::endl;
    }
  }
  ~context() {
    if (usb) libusb_exit(usb);
  }
};

struct device {
  const std::shared_ptr<context> parent;
  AVCaptureDevice *av = nil;
  AVCaptureSession *session = nil;
  AVCaptureVideoDataOutput *output = nil;
  CyperFrameDelegate *delegate = nil;
  dispatch_queue_t queue = nil;

  int vid = 0;
  int pid = 0;
  uint32_t location_id = 0;
  std::string name;
  std::string serial;
  std::string unique_id;

  int width = 0;
  int height = 0;
  int fps = 0;
  AVCaptureDeviceFormat *format = nil;
  video_channel_callback callback;
  std::vector<uint8_t> packed;

  std::mutex usb_mutex;
  bool usb_tried = false;
  libusb_device_handle *usb = nullptr;
  usb::UvcTopology topo;

  std::atomic<uint64_t> frames{0};
  std::atomic<uint64_t> dropped{0};
  std::atomic<uint64_t> delivered{0};
  std::atomic<uint64_t> rejected{0};
  std::atomic<uint64_t> restarts{0};
  std::atomic<bool> warned_format{false};
  macos::FrameIntegrityGuard integrity;
  unsigned consecutive_bad = 0;  // frame queue only
  int restart_after_bad = 3;
  std::atomic<bool> stopping{true};
  std::atomic<bool> recovering{false};
  std::mutex recovery_mutex;
  std::condition_variable recovery_cv;
  bool recovery_pending = false;  // protected by recovery_mutex
  std::thread recovery_thread;
  std::chrono::steady_clock::time_point report_time;
  std::chrono::steady_clock::time_point first_sample_time, last_sample_time;
  uint64_t report_frames = 0;

  device(std::shared_ptr<context> parent, AVCaptureDevice *av)
      : parent(std::move(parent)), av(av) {
    name = ToStd(av.localizedName);
    unique_id = ToStd(av.uniqueID);
    ParseModelId(av.modelID, &vid, &pid);
    location_id = ParseLocationId(av.uniqueID);
    serial = SerialFromRegistry(location_id, vid, pid);
  }

  ~device() {
    stop_streaming();
    if (usb) libusb_close(usb);
  }

  bool ensure_usb() {
    std::lock_guard<std::mutex> lock(usb_mutex);
    if (usb_tried) return usb != nullptr;
    usb_tried = true;
    if (!parent->usb) return false;
    libusb_device **list = nullptr;
    const ssize_t n = libusb_get_device_list(parent->usb, &list);
    for (ssize_t i = 0; i < n && !usb; ++i) {
      libusb_device_descriptor desc{};
      libusb_get_device_descriptor(list[i], &desc);
      if (desc.idVendor != vid || desc.idProduct != pid) continue;
      if (!LibusbMatchesLocation(list[i], location_id)) continue;
      usb::UvcTopology t;
      if (!usb::ParseTopology(list[i], &t)) continue;
      // Without exclusive access libusb still sends default-pipe requests.
      const int rc = libusb_open(list[i], &usb);
      if (rc == 0) topo = t;
      else {
        usb = nullptr;
        std::cout << "[avf] libusb_open failed: " << libusb_error_name(rc)
                  << std::endl;
      }
    }
    if (list) libusb_free_device_list(list, 1);
    if (!usb)
      std::cout << "[avf] cannot reach " << name << " over libusb; XU/PU "
                << "controls are unavailable" << std::endl;
    return usb != nullptr;
  }

  bool control(uint8_t request, uint8_t selector, uint8_t entity,
               uint8_t *data, uint16_t size) {
    if (!ensure_usb()) return false;
    const int rc = usb::ClassRequest(usb, request, selector, entity,
                                     static_cast<uint8_t>(topo.vc_interface),
                                     data, size);
    if (rc == size) return true;
    std::cout << "[avf] control request 0x" << std::hex << int(request)
              << " entity " << std::dec << int(entity) << " selector "
              << int(selector) << " failed: "
              << (rc < 0 ? libusb_error_name(rc) : "short transfer")
              << std::endl;
    return false;
  }

  bool has_frame_size(int w, int h) const {
    for (AVCaptureDeviceFormat *f in av.formats) {
      const CMVideoDimensions d =
          CMVideoFormatDescriptionGetDimensions(f.formatDescription);
      if (d.width == w && d.height == h) return true;
    }
    return false;
  }

  void select_mode(int w, int h, int requested_fps) {
    AVCaptureDeviceFormat *best = nil;
    for (AVCaptureDeviceFormat *f in av.formats) {
      const CMVideoDimensions d =
          CMVideoFormatDescriptionGetDimensions(f.formatDescription);
      if (d.width != w || d.height != h) continue;
      const FourCharCode sub = CMFormatDescriptionGetMediaSubType(f.formatDescription);
      if (sub != kCVPixelFormatType_422YpCbCr8_yuvs) continue;
      if (!best) best = f;
      for (AVFrameRateRange *r in f.videoSupportedFrameRateRanges)
        if (requested_fps >= r.minFrameRate - 0.01 &&
            requested_fps <= r.maxFrameRate + 0.01) best = f;
    }
    if (!best) {
      std::ostringstream os;
      os << "[avf] " << name << " offers no native YUY2 " << w << "x" << h;
      throw std::runtime_error(os.str());
    }
    format = best;
    width = w;
    height = h;
    fps = requested_fps;
  }

  void configure_frame_rate() {
    if (fps <= 0) return;
    for (AVFrameRateRange *r in format.videoSupportedFrameRateRanges) {
      if (fps < r.minFrameRate - 0.01 || fps > r.maxFrameRate + 0.01) continue;
      // UVC devices commonly advertise rates such as 30.00003 Hz rather
      // than the exact rational 30/1. AVFoundation rejects CMTimeMake(1, 30)
      // for those fixed-rate formats even though maxFrameRate rounds to 30.
      // Clamp only to advertised bounds. Using minFrameDuration alone
      // would silently select maximum FPS in a continuous range.
      CMTime duration = CMTimeMake(1, fps);
      if (CMTimeCompare(duration, r.minFrameDuration) < 0)
        duration = r.minFrameDuration;
      if (CMTimeCompare(duration, r.maxFrameDuration) > 0)
        duration = r.maxFrameDuration;
      av.activeVideoMinFrameDuration = duration;
      av.activeVideoMaxFrameDuration = duration;
      return;
    }
    std::cout << "[avf] " << fps << " fps not offered for this format; using "
              << "the camera default" << std::endl;
  }

  void start_streaming() {
    if (!callback)
      throw std::runtime_error("[avf] cannot start: video callback is empty");
    if (!format)
      throw std::runtime_error("[avf] cannot start: call set_device_mode first");
    if (session) throw std::runtime_error("[avf] already streaming");
    if (!EnsureCameraAccess())
      throw std::runtime_error(
          "[avf] camera access denied: allow this app under System Settings > "
          "Privacy & Security > Camera");

    // Query the active FPGA rate, never StoreCameraFrameRate (Flash).
    // The historical profile defaults to 30 even when the camera runs at 60.
    CameraFrameRateInfo rate;
    std::string rate_error;
    if (QueryCameraFrameRate(*this, &rate, &rate_error)) {
      const int requested_fps = fps;
      // Some devices split rates across distinct native format objects.
      select_mode(width, height, rate.active_fps);
      bool supported = false;
      for (AVFrameRateRange *r in format.videoSupportedFrameRateRanges)
        supported |= rate.active_fps >= r.minFrameRate - 0.01 &&
                     rate.active_fps <= r.maxFrameRate + 0.01;
      if (supported) {
        std::cout << "[avf] active camera rate " << rate.active_fps
                  << " Hz; host request " << requested_fps << " -> " << rate.active_fps
                  << " Hz (read-only query)" << std::endl;
        fps = rate.active_fps;
      } else {
        select_mode(width, height, requested_fps);
        std::cout << "[avf] camera rate " << rate.active_fps
                  << " Hz is not advertised for this format; host request remains "
                  << fps << " Hz" << std::endl;
      }
    } else {
      std::cout << "[avf] active rate query unavailable: " << rate_error
                << "; using host request " << fps << " Hz" << std::endl;
    }
    integrity.Configure(width, height);
    consecutive_bad = 0;
    restart_after_bad = EnvInt("CYPERSTEREO_AVF_RESTART_AFTER_BAD", 3, 2, 120);
    frames = 0; dropped = 0; delivered = 0; rejected = 0; restarts = 0;
    warned_format = false;
    recovery_pending = false;
    recovering = false;

    NSError *error = nil;
    AVCaptureDeviceInput *input = [AVCaptureDeviceInput deviceInputWithDevice:av
                                                                        error:&error];
    if (!input)
      throw std::runtime_error("[avf] cannot open camera: " +
                               ToStd(error.localizedDescription));

    session = [[AVCaptureSession alloc] init];
    output = [[AVCaptureVideoDataOutput alloc] init];
    // Empty settings explicitly request device-native samples on macOS.
    // Still verify 'yuvs' on every sample; conversion destroys raw lanes.
    output.videoSettings = @{};
    output.alwaysDiscardsLateVideoFrames =
        EnvInt("CYPERSTEREO_AVF_DROP_LATE", 1, 0, 1) != 0;
    delegate = [[CyperFrameDelegate alloc] init];
    delegate.owner = this;
    queue = dispatch_queue_create(
        "cyperstereo.avf.frames",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
                                                QOS_CLASS_USER_INTERACTIVE, 0));
    [output setSampleBufferDelegate:delegate queue:queue];

    [session beginConfiguration];
    if (![session canAddInput:input] || ![session canAddOutput:output]) {
      [session commitConfiguration];
      session = nil;
      throw std::runtime_error("[avf] cannot attach camera to capture session");
    }
    [session addInput:input];
    [session addOutput:output];
    [session commitConfiguration];

    // activeFormat must be set after the input joins the session, otherwise
    // the session preset overrides it.
    if (![av lockForConfiguration:&error]) {
      session = nil;
      throw std::runtime_error("[avf] cannot configure camera: " +
                               ToStd(error.localizedDescription));
    }
    @try {
      av.activeFormat = format;
      configure_frame_rate();
    } @finally {
      [av unlockForConfiguration];
    }
    report_time = std::chrono::steady_clock::now();
    first_sample_time = {};
    last_sample_time = {};
    report_frames = 0;
    stopping = false;
    [session startRunning];
    recovery_thread = std::thread([this] { recovery_loop(); });
    std::cout << "[avf] streaming " << name << " " << width << "x" << height
              << " host=" << 1.0 / CMTimeGetSeconds(av.activeVideoMinFrameDuration)
              << " Hz; native output, integrity guard enabled, drop_late="
              << int(output.alwaysDiscardsLateVideoFrames) << std::endl;
  }

  void stop_streaming() {
    if (!session) return;
    {
      // Change the wait predicate under the same mutex as recovery_cv.wait,
      // otherwise shutdown can lose a wakeup and hang while joining.
      std::lock_guard<std::mutex> lock(recovery_mutex);
      stopping = true;
    }
    recovery_cv.notify_all();
    if (recovery_thread.joinable()) recovery_thread.join();
    [session stopRunning];
    [output setSampleBufferDelegate:nil queue:nil];
    // Drain a callback that may already be running on the frame queue.
    dispatch_sync(queue, ^{
                  });
    delegate.owner = nullptr;
    print_stats("stopped", true);
    session = nil;
    output = nil;
    delegate = nil;
    queue = nil;
  }

  void print_stats(const char *event, bool total = false) {
    // Use arrival times, not stopRunning latency or a very short final window.
    const auto now = last_sample_time;
    const double seconds = std::chrono::duration<double>(
        now - (total ? first_sample_time : report_time)).count();
    const uint64_t n = frames.load();
    const uint64_t previous = total ? (n ? 1 : 0) : report_frames;
    std::cout << "[avf] " << event << " " << name << ": received=" << n
              << " delivered=" << delivered.load() << " rejected=" << rejected.load()
              << " avf_dropped=" << dropped.load() << " restarts=" << restarts.load()
              << " observed_hz=" << (seconds > 0 ? (n - previous) / seconds : 0)
              << std::endl;
    report_time = now;
    report_frames = n;
  }

  void reject_frame(const char *reason, int flagged = 0, int checked = 0) {
    const uint64_t count = ++rejected;
    ++consecutive_bad;
    if (count <= 8 || count % 120 == 0)
      std::cout << "[avf] rejected frame: " << reason << " total=" << count
                << " consecutive=" << consecutive_bad << " seams=" << flagged
                << '/' << checked << std::endl;
    if (consecutive_bad < static_cast<unsigned>(restart_after_bad) || stopping)
      return;
    bool expected = false;
    if (!recovering.compare_exchange_strong(expected, true)) return;
    {
      std::lock_guard<std::mutex> lock(recovery_mutex);
      recovery_pending = true;
    }
    recovery_cv.notify_one();
  }

  void recovery_loop() {
    @autoreleasepool {
      std::unique_lock<std::mutex> lock(recovery_mutex);
      auto last_restart = std::chrono::steady_clock::time_point{};
      while (!stopping) {
        recovery_cv.wait(lock, [this] { return stopping || recovery_pending; });
        if (stopping) break;
        recovery_pending = false;
        // Bound restart frequency; stop interrupts the wait immediately.
        if (last_restart.time_since_epoch().count() != 0 &&
            recovery_cv.wait_until(lock, last_restart + std::chrono::seconds(1),
                                   [this] { return stopping.load(); })) break;
        lock.unlock();
        bool retry = false;
        @try {
          std::cout << "[avf] recovering after consecutive corrupt frames" << std::endl;
          // Never stopRunning / dispatch_sync on the delegate's own queue.
          [session stopRunning];
          dispatch_sync(queue, ^{
            integrity.Reset();
            consecutive_bad = 0;
          });
          if (!stopping) {
            ++restarts;
            recovering = false;
            [session startRunning];
            if (!session.running) {
              std::cout << "[avf] recovery did not start the session; retrying" << std::endl;
              recovering = true;
              retry = true;
            }
          }
        } @catch (NSException *exception) {
          std::cout << "[avf] stream recovery failed: "
                    << ToStd(exception.reason) << std::endl;
          // Stay gated, but schedule a rate-limited retry instead of freezing
          // forever: gated callbacks cannot request another recovery.
          recovering = true;
          retry = true;
        }
        last_restart = std::chrono::steady_clock::now();
        lock.lock();
        if (retry && !stopping) recovery_pending = true;
      }
    }
  }

  void on_sample(CMSampleBufferRef sample) {
    if (stopping || recovering) return;
    const uint64_t n = ++frames;
    last_sample_time = std::chrono::steady_clock::now();
    if (n == 1) {
      first_sample_time = report_time = last_sample_time;
      report_frames = 1;
    }
    if (n % 600 == 0) print_stats("stats");
    if (!CMSampleBufferIsValid(sample) || !CMSampleBufferDataIsReady(sample)) {
      reject_frame("sample-not-ready");
      return;
    }
    CVImageBufferRef image = CMSampleBufferGetImageBuffer(sample);
    if (!image) { reject_frame("missing-image"); return; }
    PixelBufferReadLock image_lock(image);
    if (!image_lock.locked) { reject_frame("buffer-lock"); return; }
    const size_t w = CVPixelBufferGetWidth(image);
    const size_t h = CVPixelBufferGetHeight(image);
    const OSType pixel = CVPixelBufferGetPixelFormatType(image);
    if (w != static_cast<size_t>(width) || h != static_cast<size_t>(height) ||
        pixel != kCVPixelFormatType_422YpCbCr8_yuvs ||
        CVPixelBufferIsPlanar(image)) {
      if (!warned_format.exchange(true))
        std::cout << "[avf] unexpected frame " << w << "x" << h
                  << " pixel format 0x" << std::hex << pixel << std::dec
                  << "; frames are ignored" << std::endl;
      reject_frame("pixel-format-or-size");
      return;
    }
    const auto *base = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddress(image));
    const size_t stride = CVPixelBufferGetBytesPerRow(image);
    const size_t row = w * 2;
    if (!base || stride < row) { reject_frame("buffer-stride"); return; }
    const void *data = base;
    if (stride != row) {
      packed.resize(row * h);
      for (size_t y = 0; y < h; ++y)
        std::memcpy(packed.data() + y * row, base + y * stride, row);
      data = packed.data();
    }
    const auto result = integrity.Check(static_cast<const uint8_t *>(data), row * h);
    if (!result.ok) {
      reject_frame(result.reason, result.flagged, result.checked);
      return;
    }
    consecutive_bad = 0;
    try {
      // The SDK copies the frame before the callback returns.
      callback(data, [] {});
      ++delivered;
    } catch (const std::exception &e) {
      std::cout << "[avf] frame callback threw: " << e.what() << std::endl;
    }
  }
};

// Runs on the USER_INTERACTIVE frame queue; GCD worker threads must not
// change their own QoS, so no ApplyThreadPriority here.
void HandleSampleBuffer(device *owner, CMSampleBufferRef sample) {
  owner->on_sample(sample);
}

void HandleDroppedSample(device *owner, CMSampleBufferRef sample) {
  const uint64_t count = ++owner->dropped;
  if (count <= 3 || count % 120 == 0) {
    CFTypeRef reason = CMGetAttachment(sample,
        kCMSampleBufferAttachmentKey_DroppedFrameReason, nullptr);
    std::cout << "[avf] system dropped sample: "
              << (reason ? ToStd([(__bridge id)reason description]) : "unknown")
              << " total=" << count << std::endl;
  }
}

std::shared_ptr<context> create_context() { return std::make_shared<context>(); }

std::vector<std::shared_ptr<device>> query_devices(
    std::shared_ptr<context> context) {
  std::vector<std::shared_ptr<device>> devices;
  @autoreleasepool {
    for (AVCaptureDevice *av in ExternalVideoDevices())
      devices.push_back(std::make_shared<device>(context, av));
  }
  return devices;
}

std::string get_name(const device &device) { return device.name; }
int get_vendor_id(const device &device) { return device.vid; }
int get_product_id(const device &device) { return device.pid; }
std::string get_video_name(const device &device) {
  return "avf:" + device.unique_id;
}
std::string get_serial_number(const device &device) { return device.serial; }

bool has_frame_size(const device &device, int width, int height) {
  return device.has_frame_size(width, height);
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
  if (selector < 0 || !dev.ensure_usb() || dev.topo.processing_unit < 0)
    return false;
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
  if (selector < 0 || !dev.ensure_usb() || dev.topo.processing_unit < 0)
    return false;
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
  if (!xu_control_query(device, xu, selector, XU_QUERY_SET, 3, data)) ok = false;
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
  if (static_cast<uint32_t>(fourcc) != static_cast<uint32_t>(Format::YUYV))
    std::cout << "[avf] only YUYV is passed through unconverted" << std::endl;
  device.select_mode(width, height, fps);
  device.callback = std::move(callback);
}

void start_streaming(device &device, int /*num_transfer_bufs*/) {
  device.start_streaming();
}

void stop_streaming(device &device) { device.stop_streaming(); }

}  // namespace uvc

CYPERSTEREO_END_NAMESPACE
