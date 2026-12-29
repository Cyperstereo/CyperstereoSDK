#ifndef CYPERSTEREO_SC136_FRAME_INTEGRITY_H_
#define CYPERSTEREO_SC136_FRAME_INTEGRITY_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace cyperstereo {
namespace sc136_integrity {

// SC136HGS FX3: 28 KiB minus 12 header and 4 footer bytes. In a
// deinterleaved plane the cuts therefore advance by 14328 (S2) or
// 7164 (four-lane) pixels, NOT by an integer number of scanlines.
constexpr int kPayloadBytes = 28 * 1024 - 16;
constexpr int kWidth = 1280;
constexpr int kVisibleRows = 1023;  // last row is telemetry
struct Result {
  int checked = 0;
  int flagged = 0;
  bool torn = false;
};

struct Plane {
  const std::uint8_t* data;
  std::size_t pitch;
};

namespace detail {
constexpr int kDistance = 2 * kWidth;  // same Bayer phase
constexpr int kStep = 8;

// Sum |pixel[i] - pixel[i-2 rows]| over a flattened interval. Each
// interval starts at an even column. Sample both column phases, and
// respect row padding. Stride is one for split planes or 2/4 on the wire.
template <int Stride>
inline int Difference(const Plane& plane, int start, int length) {
  int sum = 0;
  const int end = start + length;
  for (int i = start; i < end;) {
    const int y = i / kWidth;
    int x = i % kWidth;
    const int stop = (std::min)(kWidth, x + (end - i));
    const auto* a = plane.data + y * plane.pitch;
    const auto* b = a - 2 * plane.pitch;
    for (; x < stop; x += kStep, i += kStep) {
      sum += std::abs(int(a[x * Stride]) - int(b[x * Stride]));
      sum += std::abs(int(a[(x + 1) * Stride]) - int(b[(x + 1) * Stride]));
    }
  }
  return sum;
}

// Check the actual two horizontal Bayer pairs across a cut against
// their immediate neighbours. This is only corroborating evidence for
// a short damaged run, never by itself a reason to discard a frame.
template <int Stride>
inline bool SharpCut(const Plane& plane, int b) {
  const int x = b % kWidth;
  if (x < 4 || x > kWidth - 4) return false;
  const auto* p = plane.data + (b / kWidth) * plane.pitch + x * Stride;
  int across = 0, nearby = 0;
  for (int i = 0; i < 2; ++i) {
    const int a = p[(i - 4) * Stride], l = p[(i - 2) * Stride];
    const int r = p[i * Stride], z = p[(i + 2) * Stride];
    across += std::abs(l - r);
    nearby += std::abs(a - l) + std::abs(r - z);
  }
  return across > nearby + 8;
}

// A tear produces a jump at a payload boundary (b), spanning two rows
// in the difference signal. A natural horizontal edge can be just as
// strong in both cameras. It rarely starts AND stops at the particular
// column splitting each record, for several records in a row.
template <int Stride>
inline Result Inspect(const Plane* planes, int n) {
  const int payload = kPayloadBytes / n;
  constexpr int samples = 2 * kDistance / kStep;
  constexpr int margin = 80;
  constexpr int local_samples = 2 * margin / kStep;
  const int needed = n == 4 ? 3 : 2;
  int recent[5] = {}, index = 0, strong = 0, localized = 0;
  int splits[4] = {};
  int previous_sharp = 0;
  Result result;
  for (int b = payload; b + 2 * kDistance <= kWidth * kVisibleRows;
       b += payload) {
    ++result.checked;
    const int x = b % kWidth;
    int votes = 0;
    bool sharp = false;
    bool split = false;
    for (int p = 0; p < n; ++p) {
      const Plane& m = planes[p];
      // Compare to equal windows inside the two adjacent payloads.
      // Require more than twice their mean plus two grey levels.
      const int across = Difference<Stride>(m, b, kDistance);
      if (across <= 2 * samples) continue;
      const int before = Difference<Stride>(m, b - kDistance, kDistance);
      if (across <= before + 2 * samples) continue;
      const int after = Difference<Stride>(m, b + kDistance, kDistance);
      if (across <= before + after + 2 * samples) continue;
      ++votes;
      if (SharpCut<Stride>(m, b)) sharp = true;
      if (x < margin || x > kWidth - margin) continue;
      // Test both ends of the jump within a scanline. A horizontal
      // stripe continues on either side of x and fails this test.
      const int tail = b + kDistance;
      if (2 * Difference<Stride>(m, b, margin) >
              3 * Difference<Stride>(m, b - margin, margin) + 4 * local_samples &&
          2 * Difference<Stride>(m, tail - margin, margin) >
              3 * Difference<Stride>(m, tail, margin) + 4 * local_samples) {
        ++splits[p];
        split = true;
      }
    }
    // 0 = no consensus, 1 = consensus, 2 = also localized at the cut.
    const int hit = votes < needed ? 0 : (split ? 2 : 1);
    // An isolated stale block has just two cuts. Require matching
    // multi-camera jumps AND a sharp horizontal change exactly at
    // both cuts. At least one must also have the longer split-column
    // confirmation (a cut near a row end cannot be checked that way).
    const int sharp_hit = sharp ? hit : 0;
    if (previous_sharp && sharp_hit && (previous_sharp == 2 || sharp_hit == 2))
      result.torn = true;
    previous_sharp = sharp_hit;
    // Short recovery bursts can affect much less than 25% of the frame.
    // In five consecutive cuts require three cross-camera jumps and at
    // least two confirmed splits. Never carry evidence into a new frame.
    strong += (hit != 0) - (recent[index] != 0);
    localized += (hit == 2) - (recent[index] == 2);
    recent[index] = hit;
    index = (index + 1) % 5;
    if (hit || split) ++result.flagged;
    if (strong >= 3 && localized >= 2) result.torn = true;
  }
  // S1 can travel with blank auxiliary lanes. For a lone informative
  // plane demand confirmed split columns over at least 1/4 of the frame.
  for (int p = 0; p < n; ++p)
    if (splits[p] * 4 >= result.checked) result.torn = true;
  return result;
}
}  // namespace detail

// Caller validates 1280 columns and at least 1023 visible rows per plane.
inline Result CheckPlanes(const Plane* planes, int n) {
  if (!planes || (n != 2 && n != 4)) return {};
  for (int p = 0; p < n; ++p)
    if (!planes[p].data || planes[p].pitch < kWidth) return {};
  return detail::Inspect<1>(planes, n);
}

// checked == 0 means this is not a supported SC136 transport. Fall back
// to the caller's existing checks for other formats and custom payloads.
inline Result CheckPacked(const std::uint8_t* data, std::size_t bytes,
                          std::size_t pitch, std::size_t payload = kPayloadBytes) {
  if (!data || payload != kPayloadBytes ||
      (pitch != 2 * kWidth && pitch != 4 * kWidth) ||
      bytes != pitch * (kVisibleRows + 1)) return {};
  const int n = static_cast<int>(pitch / kWidth);
  Plane planes[4];
  for (int p = 0; p < n; ++p) planes[p] = {data + p, pitch};
  return n == 2 ? detail::Inspect<2>(planes, n) : detail::Inspect<4>(planes, n);
}

}  // namespace sc136_integrity
}  // namespace cyperstereo
#endif
