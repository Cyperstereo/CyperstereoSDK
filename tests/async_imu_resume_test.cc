// Offline, link OpenCV and threads only. Example (from tests/):
// c++ -std=c++14 -O2 -pthread async_imu_resume_test.cc $(pkg-config --cflags --libs opencv4)
// The sole USB implementation here is a synthetic selector-10 endpoint.
// Exercise the real reader, row verification, Take(), and frame decoder.
#include "../src/usb/uvc/cyperstereo_api.h"

#include <stdexcept>

namespace {
void check(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}
constexpr int kStart = 10000;  // 0.1 ms ticks
}  // namespace

namespace cyperstereo {
namespace uvc {
struct device {
  explicit device(int period) : step(period) {}
  const int step;
  mutable std::mutex mutex;
  mutable int next = kStart;
  int through = kStart - 1;
  mutable bool done = true;

  void advance(int timestamp) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      through = timestamp;
      done = false;
    }
    for (int i = 0; i < 3000; ++i) {
      {
        std::lock_guard<std::mutex> lock(mutex);
        if (done) return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("selector 10 reader timed out");
  }
};

bool xu_control_query(const device &d, const xu &, uint8_t selector,
                      xu_query query, uint16_t size, uint8_t *data) {
  std::lock_guard<std::mutex> lock(d.mutex);
  if (size != 288 || selector != 10) return false;
  if (query == XU_QUERY_SET) return data[0] == 'R';
  if (query != XU_QUERY_GET) return false;
  std::memset(data, 0, size);
  data[0] = 'I';
  data[1] = 'M';
  data[2] = 1;
  data[17] = 5;
  const unsigned seq = (d.next - kStart) / d.step;
  for (int j = 0; j < 4; ++j) data[4+j] = uint8_t(seq >> (8*j));
  // An empty poll confirms callbacks from the preceding poll have returned.
  if (d.next > d.through) d.done = true;
  while (d.next <= d.through && data[3] < 13) {
    const int words[] = {0, d.next % 10000, d.next / 10000, 1,2,3,4,5,6,16};
    auto *p = data + 20 + 20 * data[3]++;
    for (int i = 0; i < 10; ++i) {
      p[2*i] = uint8_t(words[i] >> 8);
      p[2*i+1] = uint8_t(words[i]);
    }
    d.next += d.step;
  }
  data[16] = d.next <= d.through;
  return true;
}
}  // namespace uvc
}  // namespace cyperstereo

namespace {
using namespace cyperstereo;

// Raw 02/07 SC136 quad frames with two low metadata lanes.
struct Frames {
  FrameInfo info{kProfileSmartSensQuad};
  std::vector<uint8_t> raw = std::vector<uint8_t>(2560 * 1024 * 2);

  void word(int col, int value) {
    auto *p = raw.data() + 1023 * 5120 + 4 * col;
    p[0] = uint8_t(value);
    p[1] = uint8_t(value >> 8);
  }

  std::vector<int> submit(int image, int marker, int first, int n, int step) {
    std::memset(raw.data() + 1023 * 5120, 0, 5120);
    word(0, 2);
    word(1, 7);
    word(3, image % 10000);
    word(4, image / 10000);
    if (marker) {
      word(160, 0xf500 | marker);
      word(161, 0x0700 | (step < 50 ? 96 : marker < 30 ? 24 : 0));
    }
    for (int i = 0; i < n; ++i) {
      const int t = first + i * step, col = ImuSlotBaseCol(i);
      word(col, t % 10000);
      word(col+1, t / 10000);
      for (int k = 0; k < 6; ++k) word(col+2+k, k+1);
      word(col+8, 16);
    }
    SetStreamData(info, raw.data(), [] {});
    check(info.frame && info.framestream.frame_rate == marker, "bad frame");
    info.frame.reset();
    std::vector<int> samples;
    const auto &imu = info.framestream.imu;
    for (int i = 0; i < imu.imu_count; ++i)
      samples.push_back(int(std::llround(imu.imu_timestamp[i] * 10000)));
    return samples;
  }
};

void check_async(int marker, int hz, bool late) {
  const int fps = marker ? marker : 30;
  const int step = 10000 / hz;
  uvc::device endpoint(step);
  Frames frames;
  check(EnableAsyncImu(frames.info, endpoint), "XU unavailable");
  int next = kStart;
  for (int i = 0; i <= 3 * fps; ++i) {
    const int image = kStart + int(std::lround(10000.0 * i / fps));
    const int n = (image - next) / step + 1;
    endpoint.advance(image);
    frames.submit(image, marker, next, n, step);
    next += n * step;
  }
  check(frames.info.async_imu->source() == AsyncImuFeed::Source::kAsync,
        "did not match 400 samples against the metadata");
  // No images for 3 seconds. In the late case, deliver all remaining
  // samples from the pause only after the first resumed image.
  int prev = 40000;
  for (int i = 0; i <= fps; ++i) {
    const int image = 70000 + int(std::lround(10000.0 * i / fps));
    const bool empty = late && i == 0;
    endpoint.advance(empty ? image - 2000 : image);
    auto result = frames.submit(image, marker, 0, 0, step);
    if (empty) {
      check(result.empty(), "published stale data while XU lagged");
      continue;
    }
    if (prev == 40000) prev = image - int(std::lround(10000.0 / fps));
    std::vector<int> expected;
    for (int t = (prev / step + 1) * step; t <= image; t += step)
      expected.push_back(t);
    check(result == expected, "stale, missed, or duplicated IMU after gap");
    if (i == int(late))
      std::cout << "resume marker=" << marker << " IMU=" << hz
                << " late=" << late << " count=" << result.size()
                << " oldest_ticks=" << image - result.front() << '\n';
    prev = image;
  }
  if (hz == 200) {
    endpoint.advance(prev + 5000);
    check(frames.submit(prev + 5000, marker, 0, 0, step).size() == 100,
          "exactly 0.5 s should keep all samples");
  }
}
}  // namespace

int main() {
  try {
    Frames row;
    row.submit(812571, 30, 812271, 7, 50);
    check(row.submit(948681, 30, 943671, 7, 50).empty(), "501 ms accepted");
    check(row.submit(949014, 30, 944021, 7, 50).size() == 7, "499.3 ms lost");
    check_async(30, 200, false);
    check_async(30, 200, true);
    check_async(10, 200, false);
    check_async(30, 400, false);
    check_async(0, 200, false);
    std::cout << "PASS asynchronous IMU pause and resume\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
