// No camera or OpenCV required. Exercise the packed and split SC136 paths.
#include "../src/usb/uvc/sc136_frame_integrity.h"
#include "../src/usb/uvc/macos/frame_integrity.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
namespace guard = cyperstereo::sc136_integrity;

static void Exercise(int n) {
  const int width = 1280, height = 1024, pitch = width * n;
  const int data_end = pitch * (height - 1);
  const int block = 28656;
  std::vector<std::uint8_t> frame(pitch * height);
  const auto inspect = [&] {
    return guard::CheckPacked(frame.data(), frame.size(), pitch);
  };
  const auto compare = [&](bool torn) {
    auto packed = inspect();
    CHECK(packed.checked > 80 && packed.torn == torn);
    std::vector<std::uint8_t> planes[4];
    guard::Plane views[4];
    // Deliberately unaligned starts, different pitches, no telemetry row.
    for (int p = 0; p < n; ++p) {
      const std::size_t step = width + 5 + p;
      planes[p].assign(1 + step * (height - 1), 0xff);
      for (int y = 0; y < height - 1; ++y)
        for (int x = 0; x < width; ++x)
          planes[p][1 + y * step + x] = frame[y * pitch + x * n + p];
      views[p] = {planes[p].data() + 1, step};
    }
    const auto split = guard::CheckPlanes(views, n);
    CHECK(split.torn == packed.torn && split.flagged == packed.flagged);
    CHECK(split.checked == packed.checked);
    views[0].pitch = 1;
    CHECK(!guard::CheckPlanes(views, n).checked);
  };

  CHECK(!guard::CheckPacked(nullptr, frame.size(), pitch).checked);
  CHECK(!guard::CheckPacked(frame.data(), frame.size() - 1, pitch).checked);
  CHECK(!guard::CheckPacked(frame.data(), frame.size() + 1, pitch).checked);
  CHECK(!guard::CheckPacked(frame.data(), frame.size(), pitch, 16368).checked);
  CHECK(!guard::CheckPacked(frame.data(), pitch * 960, pitch).checked);
  CHECK(!guard::CheckPlanes(nullptr, n).checked);
  compare(false);

  // A single horizontal edge and a natural stripe of the same length
  // as a DMA buffer both pass. A whole foreign buffer at the exact
  // transport position has two sharp, localized cuts and is rejected.
  auto stripe = [&](int start, int length) {
    std::fill(frame.begin(), frame.end(), 15);
    std::fill_n(frame.begin() + start, length, 132);
  };
  stripe(6 * block, data_end - 6 * block);
  compare(false);
  stripe(6 * block + 128 * n, block);
  compare(false);
  stripe(6 * block, block);
  compare(true);

  // Phase-aligned stripes can exceed the previous 25% payload vote.
  for (int period : {4, 5, 6, 7, 8, 11, 12, 16, 41}) {
    for (int y = 0; y < height - 1; ++y)
      std::fill_n(frame.data() + y * pitch, pitch, 12 + 180 * ((y / period) & 1));
    CHECK(!inspect().torn);
  }
  std::fill(frame.begin(), frame.end(), 14);
  for (int y = 547; y < 866; y += 4)
    std::fill_n(frame.data() + y * pitch, pitch, 137);
  // Arbitrary data in the last row must not influence the decision.
  std::fill(frame.begin() + data_end, frame.end(), 0xff);
  compare(false);

  for (int y = 0; y < height - 1; ++y)
    for (int x = 0; x < width; ++x)
      for (int lane = 0; lane < n; ++lane)
        frame[y * pitch + x * n + lane] =
            17 + ((x / 8 + y / 11 + lane * 7) % 61) + (x % 2 + y % 2) * 9;
  std::fill(frame.begin() + data_end, frame.end(), 0);
  frame[data_end] = 2;
  frame[data_end + n] = 7;
  frame[data_end + 4 * n] = 10;
  const auto good = frame;
  compare(false);
  // A small burst near the top, with an intact tail and metadata.
  for (int i = 0; i < 10; i += 2)
    std::swap_ranges(frame.begin() + i * block, frame.begin() + (i + 1) * block,
                     frame.begin() + (i + 1) * block);
  compare(true);
  cyperstereo::uvc::macos::FrameIntegrityGuard mac;
  mac.Configure(pitch / 2, height);
  auto bad = mac.Check(frame.data(), frame.size());
  CHECK(!bad.ok && std::strcmp(bad.reason, "payload-order") == 0);
  // The rejected image must not advance the timestamp baseline.
  CHECK(mac.Check(good.data(), good.size()).ok);
  frame = good;
  compare(false);

  // Stale alternate GPIF buffers mid-frame.
  for (int i = 32; i < 44; i += 2)
    std::copy_n(good.data() + (i - 2) * block, block, frame.data() + i * block);
  compare(true);
  // A full slip must also be detected on an S1 with black auxiliary lanes.
  frame = good;
  for (int i = 0; i < data_end; i += n)
    std::fill_n(frame.data() + i + 1, n - 1, 0);
  compare(false);
  for (int i = 0; i + 2 * block <= data_end; i += 2 * block)
    std::swap_ranges(frame.begin() + i, frame.begin() + i + block,
                     frame.begin() + i + block);
  compare(true);
}

int main() {
  Exercise(2);
  Exercise(4);
  std::cout << "PASS SC136 stripes, padded planes, metadata, DMA slips and recovery\n";
}
