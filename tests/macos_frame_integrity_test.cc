// Standalone: c++ -std=c++14 -O2 tests/macos_frame_integrity_test.cc -o TEST
// Optional real capture regression: TEST /path/to/capture-fixtures
#include "../src/usb/uvc/macos/frame_integrity.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

using cyperstereo::uvc::macos::FrameIntegrityGuard;
using cyperstereo::uvc::macos::Result;

static void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << std::endl;
    std::exit(1);
  }
}
static void Reason(const Result& result, const char* expected) {
  Require(!result.ok && std::strcmp(result.reason, expected) == 0,
          std::string("expected ") + expected + ", got " + result.reason);
}
struct Image {
  int width, height, lanes;
  std::vector<std::uint8_t> pixels;
  Image(int w = 2560, int h = 1024, int l = 4)
      : width(w), height(h), lanes(l), pixels(static_cast<std::size_t>(w) * h * 2) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width * 2 / lanes; ++x) {
        for (int lane = 0; lane < lanes; ++lane) {
          pixels[static_cast<std::size_t>(y) * width * 2 + x * lanes + lane] =
              static_cast<std::uint8_t>(32 + (x / 8) % 48 + (y / 8) % 48 +
                                        ((x & 1) + (y & 1)) * 12 + lane * 3);
        }
      }
    }
  }
  void Word(int column, std::uint16_t value) {
    const std::size_t i = static_cast<std::size_t>(height - 1) * width * 2 +
                          column * lanes;
    pixels[i] = value & 255;
    pixels[i + 1] = value >> 8;
  }
  void Metadata(int hardware = 2, int software = 7, std::uint64_t ticks = 100000) {
    Word(0, hardware); Word(1, software);
    Word(2, static_cast<std::uint16_t>(ticks / 432000000));
    Word(3, static_cast<std::uint16_t>(ticks % 10000));
    Word(4, static_cast<std::uint16_t>((ticks / 10000) % 43200));
  }
  Result Check(FrameIntegrityGuard& guard) const {
    return guard.Check(pixels.data(), pixels.size());
  }
  void SwapPayloads() {
    const std::size_t payload = 28656;
    for (std::size_t i = 0; i + 2 * payload <= pixels.size(); i += 2 * payload)
      std::swap_ranges(pixels.begin() + i, pixels.begin() + i + payload,
                       pixels.begin() + i + payload);
  }
};

static void SyntheticTests() {
  FrameIntegrityGuard guard;
  Image image; image.Metadata();
  Reason(image.Check(guard), "unconfigured");
  guard.Configure(2560, 1024);
  Reason(guard.Check(nullptr, image.pixels.size()), "null-data");
  Reason(guard.Check(image.pixels.data(), image.pixels.size() - 1), "frame-size");
  Reason(guard.Check(image.pixels.data(), image.pixels.size() + 1), "frame-size");
  Require(image.Check(guard).ok, "smooth Bayer frame accepted");
  Reason(image.Check(guard), "timestamp-nonmonotonic");
  image.Metadata(2, 7, 100334);
  Require(image.Check(guard).ok, "new timestamp accepted");
  image.Metadata(2, 7, 100000);
  Reason(image.Check(guard), "timestamp-nonmonotonic");
  image.Metadata(2, 7, 100167);
  Reason(image.Check(guard), "timestamp-nonmonotonic");

  // A future timestamp in an invalid marker must not poison the baseline.
  image.Metadata(0, 0, 999000000);
  Reason(image.Check(guard), "metadata-marker");
  image.Metadata(2, 7, 100501);
  Require(image.Check(guard).ok, "invalid marker does not advance timestamp");
  image.Word(3, 10000);
  Reason(image.Check(guard), "metadata-timestamp");
  image.Metadata(2, 7, 100668); image.Word(4, 43200);
  Reason(image.Check(guard), "metadata-timestamp");
  image.Metadata(2, 7, 100668);
  Require(image.Check(guard).ok, "invalid timestamp does not advance baseline");

  Image swapped; swapped.SwapPayloads(); swapped.Metadata(2, 7, 9000000);
  const Result corrupt = swapped.Check(guard);
  Reason(corrupt, "payload-order");
  Require(corrupt.checked >= 16 && corrupt.flagged * 4 >= corrupt.checked,
          "swapped payload continuity counters");
  image.Metadata(2, 7, 100835);
  Require(image.Check(guard).ok, "payload rejection does not advance timestamp");

  image.Metadata(2, 7, 1);
  Reason(image.Check(guard), "timestamp-nonmonotonic");
  guard.Reset();
  Require(image.Check(guard).ok, "explicit Reset accepts restarted clock");
  image.Metadata(2, 7, 431999999);
  Require(image.Check(guard).ok, "last 0.1ms before half-day boundary");
  image.Metadata(2, 7, 432000000);
  Require(image.Check(guard).ok, "half-day counter increment accepted");
  image.Metadata(2, 7, 863999999);
  Require(image.Check(guard).ok, "before daily boundary");
  image.Metadata(2, 7, 1);
  Reason(image.Check(guard), "timestamp-nonmonotonic");

  struct Mode { int width, height, lanes, hardware; };
  for (const Mode mode : {Mode{2560, 1024, 4, 2}, Mode{1280, 1024, 2, 2},
                         Mode{3840, 1080, 4, 3}, Mode{1920, 1080, 2, 3},
                         Mode{3200, 1200, 4, 3}, Mode{1600, 1200, 2, 3}}) {
    Image sample(mode.width, mode.height, mode.lanes);
    guard.Configure(mode.width, mode.height);
    sample.Metadata(mode.hardware, 7);
    Require(sample.Check(guard).ok, "supported geometry/lanes accepted");
    sample.Metadata(mode.hardware + 2, 7, 100167);
    Require(sample.Check(guard).ok, "V1.6 board marker accepted");
    sample.Metadata(mode.hardware == 2 ? 3 : 2, 7, 100334);
    Reason(sample.Check(guard), "metadata-marker");
  }
  guard.Configure(2560, 1024);
  for (int software = 3; software <= 8; ++software) {
    image.Metadata(2, software, 100000 + software);
    Require(image.Check(guard).ok, "supported SC136 firmware accepted");
  }
  image.Metadata(4, 6, 200000);
  Reason(image.Check(guard), "metadata-marker");
  image.Metadata(2, 9, 200000);
  Reason(image.Check(guard), "metadata-marker");

  Image unknown(64, 64, 2);
  guard.Configure(64, 64);
  const Result unknown_result = unknown.Check(guard);
  Require(unknown_result.ok && unknown_result.timestamp_seconds < 0,
          "unknown geometry bypasses metadata assumptions");
  Require(unknown.Check(guard).ok, "unknown repeated bytes are not timestamps");
  Image mt9(752, 480, 2);
  guard.Configure(752, 480);
  const Result mt9_result = mt9.Check(guard);
  Require(mt9_result.ok && mt9_result.timestamp_seconds < 0,
          "MT9 metadata byte ordering is not guessed");
  guard.Configure(-1, 1024);
  Reason(image.Check(guard), "unconfigured");
  guard.Configure(2560, 0);
  Reason(image.Check(guard), "unconfigured");
}

static std::vector<std::uint8_t> Load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  Require(static_cast<bool>(in), "open fixture " + path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
static void CaptureTests(const std::string& directory) {
  FrameIntegrityGuard guard;
  guard.Configure(2560, 1024);
  for (int seq : {27, 29, 30, 40, 41, 42}) {
    const auto data = Load(directory + "/probe-30-yuvs/frame-" +
                           std::to_string(seq) + ".bin");
    const Result result = guard.Check(data.data(), data.size());
    if (seq == 30) Reason(result, "timestamp-nonmonotonic");
    else Require(result.ok, "good real 30-Hz-request frame " + std::to_string(seq));
  }
  guard.Reset();
  for (int seq : {40, 41, 42, 43, 474, 476}) {
    const auto data = Load(directory + "/probe-60-yuvs/frame-" +
                           std::to_string(seq) + ".bin");
    const Result result = guard.Check(data.data(), data.size());
    if (seq == 476) Reason(result, "timestamp-nonmonotonic");
    else Require(result.ok, "good real 60-Hz-request frame " + std::to_string(seq));
  }
}

int main(int argc, char** argv) {
  SyntheticTests();
  if (argc > 1) CaptureTests(argv[1]);
  std::cout << "macOS frame integrity tests passed"
            << (argc > 1 ? " (including captured raw regressions)" : "") << std::endl;
}
