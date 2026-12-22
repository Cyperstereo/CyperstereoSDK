#ifndef CYPERSTEREO_AR0234_LUMA_H_
#define CYPERSTEREO_AR0234_LUMA_H_

#include <algorithm>
#include <cmath>
#include <cstring>
#include <opencv2/core/core.hpp>
#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>
#if defined(CV_NEON) && CV_NEON && CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR < 11
#include "opencv4_neon_ops.h"
#endif

namespace cyperstereo {
namespace ar0234_luma {

// Linear 8-bit luma after WB, before guided reconstruction and tone. No
// history across frames or cameras. The noise gate tracks analogue gain
// and the display exposure that was actually applied to this frame.
struct Settings {
  int threshold, smooth, sharpen;
  Settings(double gain, double exposure) {
    if (!std::isfinite(gain)) gain = 1.0;
    if (!std::isfinite(exposure)) exposure = 1.0;
    const double g = (std::min)(8.0, (std::max)(1.0, gain));
    const double e = (std::min)(3.0, (std::max)(1.0, exposure));
    const double noise = (std::min)(1.0, (g - 1.0) / 7.0 + 0.22 * (e - 1.0));
    threshold = 3 + static_cast<int>(6 * noise + 0.5);
    smooth = 5 + static_cast<int>(8 * noise + 0.5);
    sharpen = 11 - static_cast<int>(3 * noise + 0.5);
  }
};

inline int Min(int a, int b) { return (std::min)(a, b); }
inline int Max(int a, int b) { return (std::max)(a, b); }
template<class T> inline T Splat(int v) { return v; }
#if CV_SIMD128
using I16 = cv::v_int16x8;
inline I16 Min(I16 a, I16 b) { return cv::v_min(a, b); }
inline I16 Max(I16 a, I16 b) { return cv::v_max(a, b); }
template<> inline I16 Splat<I16>(int v) {
  return cv::v_setall_s16(static_cast<short>(v));
}
#endif

// Use the same signed fixed-point equations for SIMD and the scalar tail.
// A single hot centre pixel cannot create a gradient between opposite taps.
template<class T>
inline T Filter(T c, T near_sum, T l, T r, T u, T d, T band, const Settings &s) {
  const T zero = Splat<T>(0), sixteen = Splat<T>(16);
  const T threshold = Splat<T>(s.threshold);
  const T dx = Max(l, r) - Min(l, r);
  const T dy = Max(u, d) - Min(u, d);
  // Q4 crossfade over the 8 DN above the estimated noise floor.
  const T edge = Min(sixteen, Max(zero, Max(dx, dy) - threshold) << 1);
  const T four_c = c << 2;
  // A narrow line may have identical samples on its two sides. Taper
  // smoothing to zero when its centre departs strongly from the near ring.
  const T diff = near_sum - four_c;
  const T flat = Min(sixteen - edge,
                     Max(zero, (threshold << 3) - (Max(diff, zero - diff) >> 1)));
  // Bound the residual to 8 DN and the boost to the local intensity range.
  // A step already at its local extrema receives no bright or dark halo.
  const T hi = Max(Max(l, r), Max(u, d));
  const T lo = Min(Min(l, r), Min(u, d));
  const T residual = four_c - (l + r + u + d);
  const T detail = Max(zero - (sixteen << 1), Min(sixteen << 1, residual));
  // Recover weak, spatially coherent contours. The wider residual is
  // measured in 1/100 DN. Fade it out on noise and large transitions.
  const T magnitude = Max(band, zero - band);
  const T pass = Max(zero, Min(magnitude - Splat<T>(10 * s.threshold),
                               Splat<T>(512) - magnitude));
  const T extra = Min(pass, Max(zero - pass, band));
  const T boost = detail * Splat<T>(s.sharpen) * edge + extra * Splat<T>(4);
  // Limit the combined boost to the available headroom after blending.
  // The narrow smoothing term already lies inside the near neighbours.
  const T mix = flat * Splat<T>(s.smooth);
  const T room = Splat<T>(1024) - (mix << 2);
  const T up = Min(sixteen, Max(zero, hi - c)) * room;
  const T down = Min(sixteen, Max(zero, c - lo)) * room;
  // The two Q4 weights sum to at most 16, |diff| * flat <= 113 * 16
  // and |extra| <= 256. One signed Q10 rounding fits in 16-bit lanes.
  const T delta = diff * mix + Max(zero - down, Min(up, boost));
  return c + ((delta + Splat<T>(512) + (delta >> 15)) >> 10);
}

inline void Process(const cv::Mat &src, cv::Mat &dst, const Settings &s) {
  CV_Assert(src.type() == CV_8UC1 && src.data != dst.data);
  dst.create(src.size(), CV_8U);
  constexpr int radius = 4;
  if (src.cols <= 2 * radius || src.rows <= 2 * radius) {
    src.copyTo(dst);
    return;
  }
  // Retain the 5x5 sums instead of rounding their averages to bytes.
  // The 4-neighbour residual and all partial sums fit signed 16 bits.
  // Bound each worker's temporary storage. Include both the outer taps
  // and the box radius so only true frame edges use border replication.
  constexpr int stripe = 128, halo = radius + 2;
  static thread_local cv::Mat guide;
  guide.create((std::min)(src.rows, stripe + 2 * halo), src.cols, CV_16S);
  int first = 0, end = 0;
  for (int y = 0; y < src.rows; ++y) {
    const uchar *p = src.ptr<uchar>(y);
    uchar *out = dst.ptr<uchar>(y);
    if (y < radius || y >= src.rows - radius) {
      std::memcpy(out, p, src.cols);
      continue;
    }
    const uchar *up = src.ptr<uchar>(y-1), *down = src.ptr<uchar>(y+1);
    const uchar *u = src.ptr<uchar>(y-2), *d = src.ptr<uchar>(y+2);
    if (end < src.rows && y + halo >= end) {
      first = (std::max)(0, y - halo);
      end = (std::min)(src.rows, y + stripe + halo);
      cv::Mat sums = guide.rowRange(0, end - first);
      cv::boxFilter(src.rowRange(first, end), sums, CV_16S, {5, 5}, {-1, -1}, false,
                    cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
    }
    const short *g = guide.ptr<short>(y - first);
    const short *gu = guide.ptr<short>(y - first - radius);
    const short *gd = guide.ptr<short>(y - first + radius);
    std::memcpy(out, p, radius);
    int x = radius;
#if CV_SIMD128
    const auto read8 = [](const uchar *ptr) {
      return cv::v_reinterpret_as_s16(cv::v_load_expand(ptr));
    };
    for (; x + 8 <= src.cols - radius; x += 8) {
      const I16 band = (cv::v_load(g+x) << 2) - cv::v_load(g+x-radius)
                      - cv::v_load(g+x+radius) - cv::v_load(gu+x) - cv::v_load(gd+x);
      const I16 near_sum = read8(p+x-1) + read8(p+x+1) + read8(up+x) + read8(down+x);
      const I16 v = Filter(read8(p+x), near_sum, read8(p+x-2), read8(p+x+2),
                           read8(u+x), read8(d+x), band, s);
      cv::v_pack_u_store(out+x, v);
    }
#endif
    for (; x < src.cols - radius; ++x) {
      const int band = 4*g[x] - g[x-radius] - g[x+radius] - gu[x] - gd[x];
      const int near_sum = p[x-1] + p[x+1] + up[x] + down[x];
      out[x] = static_cast<uchar>(Filter<int>(p[x], near_sum, p[x-2], p[x+2],
          u[x], d[x], band, s));
    }
    std::memcpy(out+x, p+x, radius);
  }
}

}  // namespace ar0234_luma
}  // namespace cyperstereo
#endif
