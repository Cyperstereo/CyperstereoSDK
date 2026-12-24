#include "../src/usb/uvc/cyperstereo_api.h"

#include <limits>

namespace {
using namespace cyperstereo;

void CheckRouting(bool enabled) {
  FastIspAr0234Profile().store(false);
  CV_Assert(!UseAr0234Luma({1920, 1080}));
  FastIspAr0234Profile().store(true);
  for (const auto size : {cv::Size(1920, 1080), cv::Size(1600, 1200),
                          cv::Size(960, 540), cv::Size(800, 600),
                          cv::Size(960, 1080), cv::Size(800, 1200)})
    CV_Assert(UseAr0234Luma(size) == enabled);
  for (const auto size : {cv::Size(1280, 1024), cv::Size(1280, 960),
                          cv::Size(640, 512), cv::Size(752, 480)})
    CV_Assert(!UseAr0234Luma(size));
}

// The unfiltered first two rows expose the actual per-frame CFA LUTs.
// Check all lanes, including the scalar tail, against an independent
// reference for both stock and high-precision arithmetic at 4.923x gain.
void CheckBayer(bool enabled) {
  cv::Mat raw(1080, 1920, CV_8U), dst;
  cv::RNG rng(507);
  rng.fill(raw, cv::RNG::NORMAL, 30, 4);
  rng.fill(raw.rowRange(300, 600), cv::RNG::NORMAL, 128, 5);
  rng.fill(raw.rowRange(600, 900), cv::RNG::NORMAL, 251, 4);
  for (int y = 0; y < 2; ++y)
    for (int x = 0; x < 512; ++x)
      raw.at<uchar>(y, x) = static_cast<uchar>(x / 2);
  const auto before = raw.clone();
  WhiteBalance wb;
  wb.ApplyWithBayerNr(raw, dst, 4.923076923, BayerConversion::kColorBayerBg2Bgr);
  CV_Assert(cv::norm(raw, before, cv::NORM_INF) == 0);
  const int black = static_cast<int>(IspBlackLevel());
  for (int y : {2, 201, 400, 501, 700, 805, 1077}) {
    const auto *row = raw.ptr<uchar>(y);
    for (int x = 2; x < raw.cols - 2; ++x) {
      const int c = row[x];
      const int threshold = (enabled ? 5 : 3) + ((3 * (std::max)(0, c - black) + 128) >> 8);
      int diff = 0;
      for (int n : {row[x-2], row[x+2], raw.at<uchar>(y-2,x), raw.at<uchar>(y+2,x)})
        if (std::abs(n - c) <= threshold) diff += n - c;
      const double correction = enabled ? diff * 164.0 / 2048
          : (std::floor(diff / 8.0 + 0.5) * 123.0 / 256);
      const int index = c + static_cast<int>(std::round(correction));
      CV_Assert(index >= 0 && index <= 255);
      CV_Assert(dst.at<uchar>(y,x) == dst.at<uchar>(y & 1, 2 * index + (x & 1)));
    }
  }
}

#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
// Low-frequency ramps drift across the CFA lattice. A nearest-neighbour
// regression introduces extra steps at multiples of two or four, even
// when the Bayer denoiser and the isolated reconstruction kernel pass.
void CheckGrid(bool chroma) {
  cv::Mat raw(1080, 1920, CV_8U), bgr, packed, ycc;
  CV_Assert(UseAr0234Luma(raw.size()));
  for (int y = 0; y < raw.rows; ++y) {
    auto *p = raw.ptr<uchar>(y);
    for (int x = 0; x < raw.cols; ++x) {
      double sample;
      if (chroma) {
        const double r = 42 * std::sin(2*CV_PI*(x + 0.19*y)/139);
        const double b = 42 * std::cos(2*CV_PI*(y - 0.17*x)/151);
        const double g = -(0.299*r + 0.114*b)/0.587;
        sample = 104 + (((x ^ y) & 1) ? g : ((x & 1) ? b : r));
      } else {
        sample = 57 + 16 * std::sin(2*CV_PI*(x + 0.235*y)/223)
                    + 14 * std::cos(2*CV_PI*(y - 0.327*x)/197);
      }
      p[x] = cv::saturate_cast<uchar>(sample);
    }
  }
  const auto original = raw.clone();
  const auto cfa = BayerConversion::kColorBayerBg2Bgr;
  WhiteBalance wb, packed_wb;
  for (int i = 0; i < 3; ++i) {
    ApplyFastBalancedISP(raw, bgr, wb, "grid", 4.9230769, cfa);
    ApplyFastBalancedISPUyvy422(raw, packed, packed_wb, "grid", 4.9230769, cfa);
  }
  CV_Assert(cv::norm(raw, original, cv::NORM_INF) == 0);
  CV_Assert(bgr.size() == raw.size() && bgr.type() == CV_8UC3);
  CV_Assert(packed.size() == raw.size() && packed.type() == CV_8UC2);
  cv::cvtColor(bgr, ycc, cv::COLOR_BGR2YCrCb);
  double dx[4] = {}, dy[4] = {};
  constexpr int margin = 24;
  for (int y = 0; y < raw.rows; ++y) {
    const auto *p = ycc.ptr<cv::Vec3b>(y);
    const auto *u = packed.ptr<uchar>(y);
    for (int x = 0; x < raw.cols; x += 2, u += 4) {
      CV_Assert(u[0] == (p[x][2] + p[x+1][2] + 1)/2 && u[1] == p[x][0] &&
                u[2] == (p[x][1] + p[x+1][1] + 1)/2 && u[3] == p[x+1][0]);
    }
    if (y < margin || y >= raw.rows - margin) continue;
    const auto *prev = ycc.ptr<cv::Vec3b>(y-1);
    for (int x = margin; x < raw.cols - margin; ++x) {
      const auto diff = [&](const cv::Vec3b &other) {
        if (!chroma) return double(std::abs(p[x][0] - other[0]));
        return 0.5 * (std::abs(p[x][1] - other[1]) + std::abs(p[x][2] - other[2]));
      };
      dx[x & 3] += diff(p[x-1]);
      dy[y & 3] += diff(prev[x]);
    }
  }
  const double count = (raw.cols - 2*margin) * (raw.rows - 2*margin) / 4.0;
  for (const auto *v : {dx, dy}) {
    const double d2 = (v[0] + v[2] - v[1] - v[3]) / (2*count);
    const double d4 = (v[0] - (v[1] + v[2] + v[3])/3) / count;
    std::cout << (chroma ? "CrCb" : "Y") << (v == dx ? "-x" : "-y")
              << " d2=" << d2 << " d4=" << d4 << std::endl;
    // Reject a flat image too. Allow small backend rounding differences.
    CV_Assert((v[0]+v[1]+v[2]+v[3]) / (4*count) > 0.2);
    CV_Assert(std::abs(d2) < 0.2 && std::abs(d4) < 0.2);
  }
}

void CheckReconstruction() {
  cv::RNG rng(807);
  const auto &tone = GetFastBalancedToneLuts();
  // Non-contiguous output and an unaligned tile boundary. Use the physical
  // sample coordinates as a reference, independent of the production taps.
  for (int width : {4, 20, 28, 48, 128, 1600, 1920}) {
    const int height = 72;
    cv::Mat y8(height, width, CV_8U);
    cv::Mat a(height/4, width/4, CV_16U), b(a.size(), CV_16U);
    cv::Mat cr(height/2, width/2, CV_8U), cb(cr.size(), CV_8U);
    for (auto *p : {&y8, &cr, &cb}) rng.fill(*p, cv::RNG::UNIFORM, 0, 256);
    rng.fill(a, cv::RNG::UNIFORM, 0, 4097);
    rng.fill(b, cv::RNG::UNIFORM, 0, 4081);
    a.row(0).setTo(4096);
    b.row(0).setTo(0);
    cv::Mat storage(height+2, width+4, CV_8UC3, cv::Scalar::all(77));
    cv::Mat dst = storage(cv::Rect(2, 1, width, height));
    for (bool with_tone : {false, true}) {
      for (int start : {0, 37}) {
        cv::Mat part = dst.rowRange(start, start == 0 ? 37 : height);
        Ar0234DisplayRows(y8, a, b, cr, cb, part, start, with_tone ? &tone : nullptr);
      }
      for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
          const auto sample = [&](const cv::Mat &m, double scale, double offset) {
            const double u = (std::min)(m.cols-1., (std::max)(0., (x-offset)/scale));
            const double v = (std::min)(m.rows-1., (std::max)(0., (y-offset)/scale));
            const int i = int(u), j = int(v);
            const auto row = [&](int r) {
              const auto at = [&](int c) {
                return m.type() == CV_8U ? int(m.at<uchar>(r,c)) : int(m.at<ushort>(r,c));
              };
              return (1-u+i)*at(i) + (u-i)*at((std::min)(i+1, m.cols-1));
            };
            return (1-v+j)*row(j) + (v-j)*row((std::min)(j+1, m.rows-1));
          };
          const double luma = y8.at<uchar>(y,x)*sample(a,4,0)/4096 + sample(b,4,0)/16;
          const double dr = sample(cr,2,0.5)-128, db = sample(cb,2,0.5)-128;
          const auto clip = [](double n) { return cv::saturate_cast<uchar>(int(std::floor(n+0.5))); };
          cv::Vec3b ref(clip(luma+454*db/256), clip(luma-(183*dr+88*db)/256),
                        clip(luma+359*dr/256));
          if (with_tone) ApplyFastBalancedTonePixel(ref[0], ref[1], ref[2], tone);
          CV_Assert(dst.at<cv::Vec3b>(y,x) == ref);
        }
      }
    }
    dst.setTo(cv::Scalar::all(77));
    CV_Assert(cv::countNonZero(storage.reshape(1) != 77) == 0);
  }
}

void CheckTailsAndGuards() {
  cv::RNG rng(361);
  for (int width = 4; width <= 49; ++width) {
    // Cross two stripe boundaries, including a short final stripe.
    const int height = (width >= 46) ? 273 : 26;
    cv::Mat parent(height + 5, width + 9, CV_8U);
    rng.fill(parent, cv::RNG::UNIFORM, 0, 256);
    const auto before = parent.clone();
    const cv::Mat src = parent(cv::Rect(2, 1, width, height));
    cv::Mat storage(height + 4, width + 13, CV_8U, cv::Scalar(77));
    cv::Mat dst = storage(cv::Rect(3, 2, width, height));
    const ar0234_luma::Settings s(4.92, 1.4);
    ar0234_luma::Process(src, dst, s);
    CV_Assert(cv::norm(parent, before, cv::NORM_INF) == 0);
    for (int y = 0; y < src.rows; ++y) {
      for (int x = 0; x < src.cols; ++x) {
        const auto pixel = [&](int dy, int dx) { return src.at<uchar>(y+dy, x+dx); };
        int expected = pixel(0, 0);
        if (x >= 4 && y >= 4 && x+4 < width && y+4 < src.rows) {
          const auto box = [&](int dy, int dx) {
            int value = 0;
            for (int j = -2; j <= 2; ++j)
              for (int i = -2; i <= 2; ++i)
                value += src.at<uchar>(
                    (std::max)(0, (std::min)(src.rows - 1, y + j + dy)),
                    (std::max)(0, (std::min)(width - 1, x + i + dx)));
            return value;
          };
          const int band = 4*box(0,0) - box(0,-4) - box(0,4) - box(-4,0) - box(4,0);
          const int sum = pixel(-1,0) + pixel(1,0) + pixel(0,-1) + pixel(0,1);
          expected = ar0234_luma::Filter<int>(expected, sum, pixel(0,-2), pixel(0,2),
              pixel(-2,0), pixel(2,0), band, s);
          CV_Assert(expected >= 0 && expected <= 255);
        }
        CV_Assert(dst.at<uchar>(y, x) == expected);
      }
    }
    dst.setTo(77);
    CV_Assert(cv::countNonZero(storage != 77) == 0);
  }
}

void CheckResponse() {
  const ar0234_luma::Settings s(4.92, 1.0);
  const ar0234_luma::Settings bad(std::numeric_limits<double>::quiet_NaN(), 0);
  CV_Assert(bad.threshold == ar0234_luma::Settings(1, 1).threshold);
  cv::Mat src(180, 320, CV_8U), dst;
  for (int v : {0, 1, 32, 128, 254, 255}) {
    src.setTo(v);
    src.colRange(160, 320).setTo(255 - v);
    ar0234_luma::Process(src, dst, s);
    CV_Assert(cv::norm(src, dst, cv::NORM_INF) == 0);
  }
  cv::RNG rng(101);
  rng.fill(src, cv::RNG::NORMAL, 74, 3);
  ar0234_luma::Process(src, dst, s);
  cv::Scalar m0, m1, sd0, sd1;
  cv::meanStdDev(src, m0, sd0);
  cv::meanStdDev(dst, m1, sd1);
  CV_Assert(sd1[0] < sd0[0] * 0.85 && std::abs(m1[0] - m0[0]) < 0.1);
  // Blurred step with known plateaus. Increase its slope without ringing.
  src.setTo(50);
  src.colRange(160, 320).setTo(150);
  cv::GaussianBlur(src, src, {9, 9}, 1.6);
  ar0234_luma::Process(src, dst, s);
  const auto slope = [](const cv::Mat &m) {
    return m.at<uchar>(50, 161) - m.at<uchar>(50, 158);
  };
  CV_Assert(slope(dst) > slope(src));
  CV_Assert(!cv::countNonZero(dst < 50) && !cv::countNonZero(dst > 150));
}
#endif
}  // namespace

int main(int argc, char **argv) {
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
  if (argc == 2 && std::string(argv[1]) == "--grid") {
    cv::setNumThreads(1);
    GetThreadPriorityConfig().enable = false;
    FastIspAr0234Profile().store(true);
    CheckGrid(false);
    CheckGrid(true);
    return 0;
  }
#else
  (void)argv;
#endif
  const bool enabled = CYPERSTEREO_AR0234_HIGH_PRECISION_ISP && argc == 1;
  CheckRouting(enabled);
  CheckBayer(enabled);
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
  CheckReconstruction();
  CheckTailsAndGuards();
  CheckResponse();
#endif
  return 0;
}
