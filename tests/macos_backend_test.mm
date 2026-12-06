// Standalone verifier; default mode never enumerates or opens camera devices.
// --live exercises injected recovery. --live-stop-race races recovery with stop.
#include "../src/usb/uvc/macos/uvc-avfoundation.mm"

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <mutex>
#include <thread>

namespace {
using Clock = std::chrono::steady_clock;
namespace uvc = cyperstereo::uvc;

void Require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

class Watchdog {
 public:
  explicit Watchdog(int seconds) : thread_([this, seconds] {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!cv_.wait_for(lock, std::chrono::seconds(seconds), [this] { return done_; })) {
      std::cerr << "FAIL: verifier exceeded watchdog (possible stop/recovery deadlock)" << std::endl;
      std::_Exit(124);
    }
  }) {}
  ~Watchdog() {
    { std::lock_guard<std::mutex> lock(mutex_); done_ = true; }
    cv_.notify_all();
    thread_.join();
  }
 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool done_ = false;
  std::thread thread_;
};

bool Wait(const std::function<bool()>& condition, int timeout_seconds) {
  const auto deadline = Clock::now() + std::chrono::seconds(timeout_seconds);
  while (!condition()) {
    if (Clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return true;
}

void OfflineTests() {
  using uvc::ParseLocationId;
  Require(ParseLocationId(@"0x24000004b400f9") == 0x00240000u, "14-digit uniqueID");
  Require(ParseLocationId(@"0x0024000004b400f9") == 0x00240000u, "16-digit uniqueID");
  Require(ParseLocationId(@"0XABCDEF0104B400F9") == 0xABCDEF01u, "uppercase uniqueID");
  Require(ParseLocationId(@"24000004b400f9") == 0x00240000u, "prefix-free hex uniqueID");
  Require(ParseLocationId(@"0x104b400f9") == 1, "single-digit location");
  Require(ParseLocationId(nil) == 0, "nil uniqueID");
  for (NSString* bad in @[@"", @"0x", @"04b400f9", @"0x04b400f9",
                          @"0x24000004b400fg", @"0x12400000004b400f9",
                          @" 0x24000004b400f9", @"0x24000004b400f9 ",
                          @"0x+24000004b400f9", @"camera-24000004b400f9"])
    Require(ParseLocationId(bad) == 0, "malformed uniqueID rejected");
  std::cout << "PASS: offline location parsing (no camera accessed)" << std::endl;
}

struct Observer {
  std::atomic<std::uint64_t> count{0}, backward{0}, duplicate{0}, bad_marker{0};
  std::uint64_t last_ticks = 0;
  bool have_timestamp = false;

  void Reset() {
    count = backward = duplicate = bad_marker = 0;
    last_ticks = 0;
    have_timestamp = false;
  }
  void OnFrame(const void* data, const std::function<void()>& continuation) {
    const auto* row = static_cast<const std::uint8_t*>(data) + 1023 * 5120;
    const auto word = [row](int col) {
      return std::uint16_t(row[col * 4]) | (std::uint16_t(row[col * 4 + 1]) << 8);
    };
    if ((word(0) != 2 && word(0) != 4) ||
        !cyperstereo::IsSupportedSmartSensFirmware(word(0), word(1))) ++bad_marker;
    const std::uint64_t ticks = (std::uint64_t(word(2)) * 43200 + word(4)) * 10000 + word(3);
    if (have_timestamp) {
      if (ticks < last_ticks) {
        ++backward;
        std::cout << "[observer] BACKWARD last=" << last_ticks << " current=" << ticks << std::endl;
      }
      if (ticks == last_ticks) ++duplicate;
    }
    have_timestamp = true;
    last_ticks = ticks;
    ++count;
    continuation();
  }
  void Check() const {
    std::cout << "[observer] count=" << count << " backward=" << backward
      << " duplicate=" << duplicate << " bad_marker=" << bad_marker << std::endl;
    Require(backward == 0 && duplicate == 0 && bad_marker == 0,
            "consumer received nonmonotonic or invalid metadata");
  }
};

void Inject(uvc::device* device) {
  dispatch_sync(device->queue, ^{
    for (int i = 0; i < device->restart_after_bad; ++i)
      device->reject_frame("test-injected");
  });
}

std::shared_ptr<uvc::device> OpenCyper(const std::shared_ptr<uvc::context>& context) {
  for (auto& device : uvc::query_devices(context)) {
    if (uvc::get_vendor_id(*device) == Cyperstereo_VID &&
        uvc::get_product_id(*device) == Cyperstereo_PID) {
      std::cout << "[test-device] " << device->name << " serial=" << device->serial
        << " location=0x" << std::hex << device->location_id << std::dec << std::endl;
      return device;
    }
  }
  throw std::runtime_error("Cyper camera is not connected");
}

void LiveTests(bool stop_race) {
  Watchdog watchdog(40);
  // Keep the observer alive until device destruction has drained callbacks,
  // including when an assertion throws while streaming is still active.
  Observer observer;
  auto context = uvc::create_context();
  auto device = OpenCyper(context);
  uvc::set_device_mode(*device, 2560, 1024, static_cast<int>(cyperstereo::Format::YUYV), 30,
    [&observer](const void* data, std::function<void()> continuation) {
      observer.OnFrame(data, continuation);
    });
  if (!stop_race) {
    device->start_streaming();
    Require(Wait([&] { return observer.count >= 120; }, 5), "120 initial frames within 5 seconds");
    const auto before_restart = device->restarts.load();
    const auto before_frames = observer.count.load();
    Inject(device.get());
    Require(Wait([&] {
      return device->restarts > before_restart && observer.count >= before_frames + 120;
    }, 8), "injected recovery and 120 additional frames within 8 seconds");
    const auto began_stop = Clock::now();
    device->stop_streaming();
    std::cout << "[test] stop_ms=" << std::chrono::duration<double, std::milli>(Clock::now() - began_stop).count()
      << " restarts=" << device->restarts << std::endl;
    observer.Check();
    Require(device->stopping && !device->recovery_thread.joinable() && !device->session,
            "stop drained recovery worker and closed capture session");
    // Repeat normal start/stop on the same device instance to cover all reset
    // state, including destroyed delegate queues and a re-created worker.
    for (int i = 0; i < 3; ++i) {
      observer.Reset();
      device->start_streaming();
      Require(Wait([&] { return observer.count >= 10; }, 5), "10 frames after repeated start");
      device->stop_streaming();
      observer.Check();
      Require(!device->recovery_thread.joinable(), "normal restart worker joined");
    }
    std::cout << "PASS: live injected recovery plus three start/stop cycles" << std::endl;
  } else {
    for (int i = 0; i < 3; ++i) {
      observer.Reset();
      device->start_streaming();
      Require(Wait([&] { return observer.count >= 10; }, 5), "10 frames before stop race");
      Inject(device.get());
      const auto began_stop = Clock::now();
      device->stop_streaming();
      const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - began_stop).count();
      std::cout << "[stop-race] iteration=" << i << " stop_ms=" << elapsed << std::endl;
      observer.Check();
      Require(device->stopping && !device->recovery_thread.joinable() && !device->session,
              "racing stop drained recovery worker and closed capture session");
    }
    std::cout << "PASS: three injected recovery / immediate stop races" << std::endl;
  }
}
}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    try {
      OfflineTests();
      if (argc == 1) return 0;
      if (argc == 2 && std::strcmp(argv[1], "--live") == 0) LiveTests(false);
      else if (argc == 2 && std::strcmp(argv[1], "--live-stop-race") == 0) LiveTests(true);
      else { std::cerr << "Usage: macos_backend_test [--live|--live-stop-race]\n"; return 2; }
      return 0;
    } catch (const std::exception& error) {
      std::cerr << "FAIL: " << error.what() << std::endl;
      return 1;
    }
  }
}
