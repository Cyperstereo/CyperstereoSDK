#ifndef CYPERSTEREO_API_H_
#define CYPERSTEREO_API_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <vector>
#include <condition_variable>
#include <iomanip>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <mutex>
#include <thread>
#include "string"
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/core/hal/intrin.hpp>
#if defined(CV_NEON) && CV_NEON && CV_VERSION_MAJOR == 4 && \
    CV_VERSION_MINOR < 11
#include "opencv4_neon_ops.h"
#endif
#include "uvc.h"
#include "bayer_format.h"
#include "smartsens_metadata.h"
#include "camera_frame_rate.h"
#include "imu_async.h"
#include "ar0234_diagnostics.h"
#include "ar0234_temperature.h"
#include "ar0234_exposure_meter.h"
#ifndef CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
#define CYPERSTEREO_AR0234_HIGH_PRECISION_ISP 0
#endif
#include "raw_telemetry.h"
#include "sc136_aec_guard.h"
#include "isp_black_level.h"
#include "tic_toc.h"
#include "thread_priority.h"

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
    defined(_M_IX86)
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#define CYPERSTEREO_HAVE_AVX2_OUTPUT 1
#define CYPERSTEREO_AVX2_TARGET __attribute__((target("avx2")))
#elif defined(__AVX2__)
#define CYPERSTEREO_HAVE_AVX2_OUTPUT 1
#define CYPERSTEREO_AVX2_TARGET
#endif
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define CYPERSTEREO_HAVE_NEON 1
#endif

#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
#include "cyper_chroma_fullstream_neon.h"
#endif

#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
#include "cyper_chroma_fullstream_avx2.h"
#endif

CYPERSTEREO_BEGIN_NAMESPACE

// ISP output formats are intentionally separate from the USB transport
// formats declared by uvc.h.  In particular, kUyvy422Bt601FullRange is the
// processed ISP result, not the camera's packed input stream.  Its byte order
// for every two horizontal pixels is Cb, Y0, Cr, Y1. Digital exposure and
// RGB clipping/tone match BGR. Full-range chroma is averaged horizontally
// after tone; no limited-range remapping is applied.
enum class IspPixelFormat : uint8_t {
  kBgr888,
  kUyvy422Bt601FullRange,
};

// Optional NV12 destination. When set, the output kernel keeps only a two-row
// BGR scratch and stores BT.601 NV12 directly. Y starts at data; interleaved
// UV starts at data + hor_stride * ver_stride.
struct IspNv12Target {
  uint8_t *data = nullptr;
  int hor_stride = 0;
  int ver_stride = 0;
};

// Opt-in single-frame scheduler for RK3588's four Cortex-A76 cores. Three
// persistent helpers are pinned to CPU4..6; the submitting thread executes
// shard 3 on CPU7. No worker is spawned per frame or per stage.
class FastIspStagePool {
 public:
  FastIspStagePool() {
    try {
      for (int i = 0; i < 3; ++i)
        workers_[i] = std::thread([this, i] { WorkerLoop(i); });
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        ++generation_;
      }
      go_.notify_all();
      for (auto &worker : workers_)
        if (worker.joinable()) worker.join();
      throw;
    }
  }

  ~FastIspStagePool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
      ++generation_;
    }
    go_.notify_all();
    for (auto &worker : workers_)
      if (worker.joinable()) worker.join();
  }

  FastIspStagePool(const FastIspStagePool &) = delete;
  FastIspStagePool &operator=(const FastIspStagePool &) = delete;

  bool TryAcquireFrame() {
    std::lock_guard<std::mutex> lock(mode_mutex_);
    if (batch_users_ != 0 || frame_active_) return false;
    frame_active_ = true;
    return true;
  }

  void ReleaseFrame() {
    {
      std::lock_guard<std::mutex> lock(mode_mutex_);
      frame_active_ = false;
    }
    mode_changed_.notify_all();
  }

  void BeginMultiCameraBatch() {
    std::unique_lock<std::mutex> lock(mode_mutex_);
    ++batch_users_;
    mode_changed_.wait(lock, [this] { return !frame_active_; });
  }

  void EndMultiCameraBatch() {
    {
      std::lock_guard<std::mutex> lock(mode_mutex_);
      --batch_users_;
    }
    mode_changed_.notify_all();
  }

  template <class Function>
  void Run(Function function) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      job_ = function;
      error_ = nullptr;
      pending_ = 3;
      ++generation_;
    }
    go_.notify_all();
    std::exception_ptr caller_error;
    try {
      function(3);
    } catch (...) {
      caller_error = std::current_exception();
    }
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this] { return pending_ == 0; });
    const std::exception_ptr helper_error = error_;
    job_ = nullptr;
    lock.unlock();
    if (caller_error) std::rethrow_exception(caller_error);
    if (helper_error) std::rethrow_exception(helper_error);
  }

 private:
  void WorkerLoop(int worker) {
    ApplyThreadPriority(ThreadRole::kWorker, "isp-frame-shard");
#if defined(CYPERSTEREO_RK3588)
    PinThreadToCpu(4 + worker);
#endif
    uint64_t seen = 0;
    for (;;) {
      std::unique_lock<std::mutex> lock(mutex_);
      go_.wait(lock, [this, seen] {
        return stop_ || generation_ != seen;
      });
      if (stop_) return;
      seen = generation_;
      const std::function<void(int)> job = job_;
      lock.unlock();
      std::exception_ptr error;
      try {
        job(worker);
      } catch (...) {
        error = std::current_exception();
      }
      lock.lock();
      if (error && !error_) error_ = error;
      --pending_;
      if (pending_ == 0) done_.notify_one();
    }
  }

  std::array<std::thread, 3> workers_;
  std::mutex mutex_;
  std::condition_variable go_, done_;
  std::mutex mode_mutex_;
  std::condition_variable mode_changed_;
  std::function<void(int)> job_;
  std::exception_ptr error_;
  uint64_t generation_ = 0;
  int pending_ = 0;
  int batch_users_ = 0;
  bool stop_ = false;
  bool frame_active_ = false;
};

inline bool FastIspSingleFrameParallelEnabled() {
#if defined(CYPERSTEREO_RK3588) && defined(__aarch64__)
  static const bool enabled = [] {
    const char *value = std::getenv("CYPERSTEREO_FAST_INTRA_FRAME");
    return value && std::strcmp(value, "0") != 0 &&
           std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "false") != 0;
  }();
  return enabled;
#else
  return false;
#endif
}

inline FastIspStagePool &GetFastIspStagePool() {
  static FastIspStagePool pool;
  return pool;
}

inline bool &FastIspFrameParallelActive() {
  static thread_local bool active = false;
  return active;
}

inline void FastIspShardRange(int count, int shard,
                              int &begin, int &end) {
  begin = count * shard / 4;
  end = count * (shard + 1) / 4;
}

class FastIspFrameParallelGuard {
 public:
  FastIspFrameParallelGuard() {
    if (!FastIspSingleFrameParallelEnabled()) return;
    FastIspStagePool &candidate = GetFastIspStagePool();
    if (!candidate.TryAcquireFrame()) return;
    pool_ = &candidate;
    FastIspFrameParallelActive() = true;
#if defined(CYPERSTEREO_RK3588)
    static thread_local bool pinned = false;
    if (!pinned) {
      PinThreadToCpu(7);
      pinned = true;
    }
#endif
  }

  ~FastIspFrameParallelGuard() {
    if (!pool_) return;
    FastIspFrameParallelActive() = false;
    pool_->ReleaseFrame();
  }

  FastIspFrameParallelGuard(const FastIspFrameParallelGuard &) = delete;
  FastIspFrameParallelGuard &operator=(const FastIspFrameParallelGuard &) =
      delete;

 private:
  FastIspStagePool *pool_ = nullptr;
};

// OpenCV 4.11 (PR opencv#26109) removed the arithmetic/bitwise/shift/
// comparison operators on universal intrinsics in favour of
// v_add/v_sub/v_mul/v_and/v_or/v_xor/v_not/v_gt/v_lt/v_shl/v_shr
// (they clash with the RISC-V RVV built-in vector types). Our
// CV_SIMD128 fallback loops are written with operators -- which keeps them
// bit-exact and still builds against the 4.5.x that ships with most
// distros. Restore the operators for newer OpenCV, scoped to this SDK's
// namespace so ordinary lookup finds them inside our code while we never
// redefine (and clash with) OpenCV's own operators on < 4.11.
#if (CV_VERSION_MAJOR > 4) || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 11)
#define CYPERSTEREO_VOP_BIN(OP, FUN, TYPE)             \
  static inline cv::TYPE operator OP(const cv::TYPE &a, \
                                     const cv::TYPE &b) { return cv::FUN(a, b); }
#define CYPERSTEREO_VOP_UNARY(OP, FUN, TYPE) \
  static inline cv::TYPE operator OP(const cv::TYPE &a) { return cv::FUN(a); }
#define CYPERSTEREO_VOP_ALL(TYPE)      \
  CYPERSTEREO_VOP_BIN(+, v_add, TYPE)  \
  CYPERSTEREO_VOP_BIN(-, v_sub, TYPE)  \
  CYPERSTEREO_VOP_BIN(*, v_mul, TYPE)  \
  CYPERSTEREO_VOP_BIN(&, v_and, TYPE)  \
  CYPERSTEREO_VOP_BIN(|, v_or, TYPE)   \
  CYPERSTEREO_VOP_BIN(^, v_xor, TYPE)  \
  CYPERSTEREO_VOP_BIN(>, v_gt, TYPE)   \
  CYPERSTEREO_VOP_BIN(<, v_lt, TYPE)   \
  CYPERSTEREO_VOP_UNARY(~, v_not, TYPE)
CYPERSTEREO_VOP_ALL(v_uint16x8)
CYPERSTEREO_VOP_ALL(v_uint32x4)
CYPERSTEREO_VOP_ALL(v_int16x8)
CYPERSTEREO_VOP_ALL(v_int32x4)
#undef CYPERSTEREO_VOP_ALL
#undef CYPERSTEREO_VOP_UNARY
#undef CYPERSTEREO_VOP_BIN
#define CYPERSTEREO_VOP_SHIFT(TYPE)                                       \
  static inline cv::TYPE operator<<(const cv::TYPE &a, int n) {           \
    return cv::v_shl(a, n);                                               \
  }                                                                      \
  static inline cv::TYPE operator>>(const cv::TYPE &a, int n) {           \
    return cv::v_shr(a, n);                                               \
  }
CYPERSTEREO_VOP_SHIFT(v_uint16x8)
CYPERSTEREO_VOP_SHIFT(v_uint32x4)
CYPERSTEREO_VOP_SHIFT(v_int16x8)
CYPERSTEREO_VOP_SHIFT(v_int32x4)
#undef CYPERSTEREO_VOP_SHIFT
#endif

#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
// The luma kernel also needs the OpenCV 4.11+ intrinsic operators above.
CYPERSTEREO_END_NAMESPACE
#include "ar0234_luma.h"
CYPERSTEREO_BEGIN_NAMESPACE
#endif

static inline void DeinterleaveFourPlanes(
    const unsigned char *src, int src_stride,
    unsigned char *p0, unsigned char *p1,
    unsigned char *p2, unsigned char *p3,
    int dst_stride, int width, int height) {
#if defined(CYPERSTEREO_HAVE_NEON)
  for (int row = 0; row < height; ++row) {
    const unsigned char *s = src + static_cast<size_t>(row) * src_stride;
    const size_t off = static_cast<size_t>(row) * dst_stride;
    unsigned char *d0 = p0 + off;
    unsigned char *d1 = p1 + off;
    unsigned char *d2 = p2 + off;
    unsigned char *d3 = p3 + off;
    int col = 0;
    for (; col + 16 <= width; col += 16) {
      const uint8x16x4_t v = vld4q_u8(s + 4 * col);
      vst1q_u8(d0 + col, v.val[0]);
      vst1q_u8(d1 + col, v.val[1]);
      vst1q_u8(d2 + col, v.val[2]);
      vst1q_u8(d3 + col, v.val[3]);
    }
    for (; col < width; ++col) {
      const int si = 4 * col;
      d0[col] = s[si];
      d1[col] = s[si + 1];
      d2[col] = s[si + 2];
      d3[col] = s[si + 3];
    }
  }
#else
  // x86 and other targets: cv::split on a CV_8UC4 view is SIMD-optimized
  // (measured 0.32 ms vs 0.47 ms scalar for 1280x1024x4). This runs on the
  // capture thread at the highest RT priority, so every saved cycle there
  // is a cycle it cannot steal from the ISP workers.
  const cv::Mat s4(height, width, CV_8UC4, const_cast<unsigned char *>(src),
                   static_cast<size_t>(src_stride));
  cv::Mat outs[4] = {
      cv::Mat(height, width, CV_8U, p0, static_cast<size_t>(dst_stride)),
      cv::Mat(height, width, CV_8U, p1, static_cast<size_t>(dst_stride)),
      cv::Mat(height, width, CV_8U, p2, static_cast<size_t>(dst_stride)),
      cv::Mat(height, width, CV_8U, p3, static_cast<size_t>(dst_stride))};
  cv::split(s4, outs);
#endif
}

// A3 AR0234: FX3 keeps the low 24 bits of the quad bus and packs them with
// no padding. Byte order is the quad's first three lanes: C1, C2, C4.
static inline void DeinterleaveThreePlanes(
    const unsigned char *src, int src_stride,
    unsigned char *p0, unsigned char *p1, unsigned char *p2,
    int dst_stride, int width, int height) {
#if defined(CYPERSTEREO_HAVE_NEON)
  for (int row = 0; row < height; ++row) {
    const unsigned char *s = src + static_cast<size_t>(row) * src_stride;
    const size_t off = static_cast<size_t>(row) * dst_stride;
    unsigned char *d0 = p0 + off;
    unsigned char *d1 = p1 + off;
    unsigned char *d2 = p2 + off;
    int col = 0;
    for (; col + 16 <= width; col += 16) {
      const uint8x16x3_t v = vld3q_u8(s + 3 * col);
      vst1q_u8(d0 + col, v.val[0]);
      vst1q_u8(d1 + col, v.val[1]);
      vst1q_u8(d2 + col, v.val[2]);
    }
    for (; col < width; ++col) {
      const int si = 3 * col;
      d0[col] = s[si];
      d1[col] = s[si + 1];
      d2[col] = s[si + 2];
    }
  }
#else
  const cv::Mat s3(height, width, CV_8UC3, const_cast<unsigned char *>(src),
                   static_cast<size_t>(src_stride));
  cv::Mat outs[3] = {
      cv::Mat(height, width, CV_8U, p0, static_cast<size_t>(dst_stride)),
      cv::Mat(height, width, CV_8U, p1, static_cast<size_t>(dst_stride)),
      cv::Mat(height, width, CV_8U, p2, static_cast<size_t>(dst_stride))};
  cv::split(s3, outs);
#endif
}

static inline void DeinterleaveTwoPlanes(
    const unsigned char *src, int src_stride,
    unsigned char *p0, unsigned char *p1,
    int dst_stride, int width, int height) {
  for (int row = 0; row < height; ++row) {
    const unsigned char *s = src + static_cast<size_t>(row) * src_stride;
    const size_t off = static_cast<size_t>(row) * dst_stride;
    unsigned char *d0 = p0 + off;
    unsigned char *d1 = p1 + off;
    int col = 0;
#if defined(CYPERSTEREO_HAVE_NEON)
    for (; col + 16 <= width; col += 16) {
      const uint8x16x2_t v = vld2q_u8(s + 2 * col);
      vst1q_u8(d0 + col, v.val[0]);
      vst1q_u8(d1 + col, v.val[1]);
    }
#endif
    for (; col < width; ++col) {
      d0[col] = s[2 * col];
      d1[col] = s[2 * col + 1];
    }
  }
}

static constexpr int kSmartSensCamWidth = 1280;
static constexpr int kFx3FrameWidthStereo = kSmartSensCamWidth;
static constexpr int kFx3FrameWidth = kSmartSensCamWidth * 2;
static constexpr int kFx3FrameHeight = 1024;
static constexpr int kFx3FrameFps = 30;
static constexpr int kFx3FramePixels = kFx3FrameWidth * kFx3FrameHeight;
static constexpr int kFx3HalfFrameWidth = kSmartSensCamWidth;
static constexpr int kFx3HalfFramePixels = kFx3HalfFrameWidth * kFx3FrameHeight;

// AR0234 quad and triple (A3): four 1920x1080 RAW8 planes on the same four
// byte lanes, so the YUY2 transport is 3840x1080. A3 shows C1/C2/C4 and
// drops C3. Stereo (A2) keeps one byte lane per camera, so its YUY2
// transport is 1920x1080.
static constexpr int kAr0234CamWidth = 1920;
static constexpr int kAr0234FrameWidth = kAr0234CamWidth * 2;
static constexpr int kAr0234FrameWidthStereo = kAr0234CamWidth;
static constexpr int kAr0234FrameHeight = 1080;
// AR0234_1600X1200 bitstreams (FX3 UVC_AR0234_1600X1200): 1600x1200 planes,
// YUY2 3200x1200 (quad/triple/six) or 1600x1200 (stereo). Column 0 is the
// same 03/05, so only the advertised UVC size tells the two modes apart.
static constexpr int kAr0234UxgaCamWidth = 1600;
static constexpr int kAr0234UxgaFrameWidth = kAr0234UxgaCamWidth * 2;
static constexpr int kAr0234UxgaFrameWidthStereo = kAr0234UxgaCamWidth;
static constexpr int kAr0234UxgaFrameHeight = 1200;

// Six-image half lanes (S5/S6/A6 serials; see smartsens_metadata.h): split the
// two full-width "third/fourth" planes into the four horizontally binned
// camera images, output order lane2 left, lane2 right, lane3 left, lane3
// right (C3h C4h C5h C6h on V1.6, C1h C2h C3h C4h on the default board).
// The halves are COPIED into continuous Mats (allocated on first use / size
// change) so the ISP kernels, which assume continuous rows, can run on them.
inline void SplitHalfResLanes(const cv::Mat &lane2, const cv::Mat &lane3,
                              cv::Mat half[4]) {
  CV_Assert(lane2.type() == CV_8U && lane3.type() == CV_8U);
  CV_Assert(lane2.size() == lane3.size() && (lane2.cols % 2) == 0);
  const int w = SmartSensHalfResWidth(lane2.cols);
  const cv::Rect left(0, 0, w, lane2.rows);
  const cv::Rect right(w, 0, w, lane2.rows);
  lane2(left).copyTo(half[0]);
  lane2(right).copyTo(half[1]);
  lane3(left).copyTo(half[2]);
  lane3(right).copyTo(half[3]);
}

// Vertical 2:1 same-Bayer-colour bin with 3:1 weights:
//   out[2n]   = (3*in[4n]   + in[4n+2]   + 2) >> 2  // even rows stay BG / RG
//   out[2n+1] = (in[4n+1]   + 3*in[4n+3] + 2) >> 2  // odd  rows stay GB / GR
// A plain (a+b)/2 puts the two output rows of a 2x2 cell at source rows
// 4n+1 and 4n+2 (spacing 1, 3, 1, 3 ...), which demosaics into zipper /
// mosaic texture; the 3:1 weights centre them at 4n+0.5 and 4n+2.5.
// Height must be a multiple of 4 (1024 -> 512, 1080 -> 540).  Phase is
// preserved so the per-camera BayerConversion still applies.
inline void BayerVBin2SameColor(const cv::Mat &src, cv::Mat &dst) {
  CV_Assert(src.type() == CV_8U && src.rows >= 4 && (src.rows % 4) == 0);
  const int out_rows = src.rows / 2;
  const int cols = src.cols;
  dst.create(out_rows, cols, CV_8U);
  for (int oy = 0; oy < out_rows; ++oy) {
    const int iy = ((oy >> 1) << 2) + (oy & 1);
    const unsigned char *a = src.ptr<unsigned char>(iy);
    const unsigned char *b = src.ptr<unsigned char>(iy + 2);
    const unsigned char *near_row = (oy & 1) ? b : a;
    const unsigned char *far_row = (oy & 1) ? a : b;
    unsigned char *d = dst.ptr<unsigned char>(oy);
    int x = 0;
#if defined(CYPERSTEREO_HAVE_NEON)
    const uint8x8_t three = vdup_n_u8(3);
    for (; x + 16 <= cols; x += 16) {
      const uint8x16_t vn = vld1q_u8(near_row + x);
      const uint8x16_t vf = vld1q_u8(far_row + x);
      const uint16x8_t lo =
          vmlal_u8(vmovl_u8(vget_low_u8(vf)), vget_low_u8(vn), three);
      const uint16x8_t hi =
          vmlal_u8(vmovl_u8(vget_high_u8(vf)), vget_high_u8(vn), three);
      // Rounding narrow shift is exactly (3*n+f+2)>>2.
      vst1q_u8(d + x, vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2)));
    }
#endif
    for (; x < cols; ++x)
      d[x] = static_cast<unsigned char>(
          (3u * near_row[x] + far_row[x] + 2u) >> 2);
  }
}

// Split the six-image half lanes, then vertically 2:1 bin so the ISP runs on
// four (cam_width/2) x (frame_height/2) RAW images.
inline void SplitAndVBinHalfResLanes(const cv::Mat &lane2, const cv::Mat &lane3,
                                     cv::Mat quarter[4]) {
  CV_Assert(lane2.type() == CV_8U && lane3.type() == CV_8U);
  CV_Assert(lane2.size() == lane3.size() && (lane2.cols % 2) == 0);
  // Preserve the old behavior for callers reusing an input allocation as an
  // output. Normal persistent output planes are independent allocations.
  bool aliases_input = false;
  for (int i=0;i<4;++i)
    aliases_input |= quarter[i].datastart &&
        (quarter[i].datastart == lane2.datastart || quarter[i].datastart == lane3.datastart);
  if (aliases_input) {
    cv::Mat v2, v3;
    BayerVBin2SameColor(lane2, v2);
    BayerVBin2SameColor(lane3, v3);
    SplitHalfResLanes(v2, v3, quarter);
    return;
  }
  const int w = lane2.cols / 2;
  // Each destination is written once: no two full-width intermediate Mats,
  // and no second full-image copy. ROI row strides are handled by ptr(y).
  BayerVBin2SameColor(lane2.colRange(0,w), quarter[0]);
  BayerVBin2SameColor(lane2.colRange(w,2*w), quarter[1]);
  BayerVBin2SameColor(lane3.colRange(0,w), quarter[2]);
  BayerVBin2SameColor(lane3.colRange(w,2*w), quarter[3]);
}

// IspFrameJob::nr_gain_scale for the SplitAndVBinHalfResLanes images:
// noise std of the 2x(H) * 2x(V) binned RAW relative to the full-res RAW.
constexpr double kHalfResNrGainScale = 0.6;
// Same for the horizontally binned only halves: sqrt(3^2 + 1^2) / 4.
constexpr double kHalfResTallNrGainScale = 0.8;

// Default ON: demosaic the (cam_width/2) x frame_height halves exactly as the
// FPGA delivers them (horizontal 2:1 bin only), then average the demosaiced
// rows 2:1 and run NR, tone and output at half height (IspFrameJob::
// half_height), instead of binning the RAW vertically before the demosaic.
// Set CYPERSTEREO_HALF_DEMOSAIC_FIRST=0 to restore the RAW vertical bin.
// Output row k is centred on source rows 2k+0.5 in both modes, so the image
// geometry (and any calibration) is unchanged.  Only the demosaic front end
// runs at full height.
inline bool HalfResDemosaicFirstEnabled() {
  static const bool enabled = [] {
    const char *v = std::getenv("CYPERSTEREO_HALF_DEMOSAIC_FIRST");
    const bool off =
        v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
              std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
              std::strcmp(v, "OFF") == 0);
    return !off;
  }();
  return enabled;
}

// Per-stream state for the four six-image halves.  Usage per frame:
//   Split(lane2, lane3, raw);                     // raw: binned RAW (always)
//   ISP job i: IspRaw(raw, i) -> color[i], NrGainScale(),
//              half_height = demosaic_first
// color[i] is the final half image in both modes.  raw[] always receives the
// vertically binned RAW so preview, saving and publishing keep their
// (cam_width/2) x (frame_height/2) RAW.
struct HalfResIspPlanes {
  const bool demosaic_first = HalfResDemosaicFirstEnabled();
  cv::Mat tall_raw[4];

  void Split(const cv::Mat &lane2, const cv::Mat &lane3, cv::Mat raw[4]) {
    if (!demosaic_first) {
      SplitAndVBinHalfResLanes(lane2, lane3, raw);
      return;
    }
    SplitHalfResLanes(lane2, lane3, tall_raw);
    for (int i = 0; i < 4; ++i) BayerVBin2SameColor(tall_raw[i], raw[i]);
  }
  cv::Mat &IspRaw(cv::Mat raw[4], int i) {
    return demosaic_first ? tall_raw[i] : raw[i];
  }
  // The front end (BayerNR) sees the tall RAW; the ISP lowers NR after the
  // row average by kHalfHeightPostFrontNrRatio.
  double NrGainScale() const {
    return demosaic_first ? kHalfResTallNrGainScale : kHalfResNrGainScale;
  }
};

// image5 is half-camera C5 (quarter[2]). Flip it vertically after demosaic:
// doing it on the RAW would turn RGGB/BGGR into a phase this ISP does not
// demosaic. The RAW copy is flipped only so preview and saved RAW match.
inline void MirrorImage5Vertical(cv::Mat &raw, cv::Mat &color) {
  if (!raw.empty()) cv::flip(raw, raw, 0);
  if (!color.empty()) cv::flip(color, color, 0);
}

// Per half image (SplitAndVBinHalfResLanes order): physical camera, ISP job
// name, Bayer conversion and AE gain.
struct SixImageHalves {
  int camera[4];
  const char *name[4];
  BayerConversion bayer[4];
  double gain[4];
};

// plane_gain[] is display-plane order C1,C2,C4,C3; c56_gain[] is the V1.6
// C5/C6 telemetry.
inline SixImageHalves SelectSixImageHalves(uint32_t hardware_version,
                                           uint32_t software_version,
                                           const double plane_gain[4],
                                           const double c56_gain[2]) {
  static const char *const kNames[7] = {
      "", "half-cam1", "half-cam2", "half-cam3", "half-cam4", "half-cam5",
      "half-cam6"};
  static const int kPlaneByCamera[4] = {0, 1, 3, 2};
  SixImageHalves h{};
  for (int i = 0; i < 4; ++i) {
    const int c = SixCamHalfImageCamera(static_cast<int>(hardware_version), i);
    h.camera[i] = c;
    h.name[i] = kNames[c];
    h.bayer[i] =
        SelectCameraBayerConversion(hardware_version, software_version, c);
    h.gain[i] = c >= 5 ? c56_gain[c - 5] : plane_gain[kPlaneByCamera[c - 1]];
  }
  return h;
}

// USB planes stay C1, C2, C4, C3. V1.6 quad shows them as image1..4 =
// C1, C2, C3, C4, so the displayed image3 and image4 are exchanged.
inline bool V16QuadShowsC3ThenC4(int hardware_version, bool six_image) {
  return !six_image && IsV16BoardHardware(hardware_version);
}

// Six-image output slots image3..image6 (ROS /cam2../cam5) -> half index.
// V1.6 is C3h C4h C5h C6h. The default board is C1h C2h C3h C4h.
inline const int *SixImageHalfOutputOrder(uint32_t hardware_version) {
  static const int kV16[4] = {0, 1, 2, 3};
  static const int kDefault[4] = {0, 1, 2, 3};
  return IsV16BoardHardware(static_cast<int>(hardware_version)) ? kV16
                                                                 : kDefault;
}

// Orient the demosaiced halves like the full images of the same sensors.
// V1.6: C5 (socket J9, half 2) is mounted upside down. Default-board
// AR0234: C1h/C2h come from the sensors that OrientAr0234Image12 rotates
// 180 degrees. Both flips run after demosaic so the RAW Bayer phase is
// never changed. ar0234_fpga_oriented: the FPGA already did that rotation.
inline void OrientSixImageHalves(uint32_t hardware_version, cv::Mat raw[4],
                                 cv::Mat color[4],
                                 bool ar0234_fpga_oriented = false) {
  const int hw = static_cast<int>(hardware_version);
  if (IsV16BoardHardware(hw)) {
    MirrorImage5Vertical(raw[2], color[2]);
  } else if (IsAr0234FamilyHardware(hw) && !ar0234_fpga_oriented) {
    for (int i = 0; i < 2; ++i) {
      if (!raw[i].empty()) cv::flip(raw[i], raw[i], -1);
      if (!color[i].empty()) cv::flip(color[i], color[i], -1);
    }
  }
}

// Keep all 960 rows in the USB buffer and present rows 0..958 to applications.
// Packed C3..C6 lanes have no metadata and are already 640x480 after binning.
inline cv::Mat VisibleCameraImage(const cv::Mat &image, int hardware_version) {
  return IsSc133FamilyHardware(hardware_version) && image.rows == kSc133FrameHeight
             ? image.rowRange(0, kSc133FrameHeight - 1) : image;
}

// H0M/H6M: no Bayer processing. Average adjacent mono rows on the packed
// lanes rather than using a colour-preserving Bayer vertical bin.
inline void RenderSc133Mono(int hardware_version, bool packed,
                            cv::Mat *const raw[4], cv::Mat *const output[4],
                            cv::Mat half_raw[4], cv::Mat half_output[4]) {
  for (int i = 0; i < (packed ? 2 : 4); ++i)
    VisibleCameraImage(*raw[i], hardware_version).copyTo(*output[i]);
  if (!packed) return;
  SplitHalfResLanes(*raw[2], *raw[3], half_raw);
  for (int i = 0; i < 4; ++i)
    cv::resize(half_raw[i], half_output[i], cv::Size(half_raw[i].cols, half_raw[i].rows / 2),
               0, 0, cv::INTER_AREA);
  OrientSixImageHalves(hardware_version, half_raw, half_output);
}

static constexpr int kMt9FrameWidth = 752;
static constexpr int kMt9FrameHeight = 480;
static constexpr int kMt9FrameFps = 60;

static constexpr double kImuGapThresholdSec = 0.007;
// The IMU rate (200, 400 or 800 Hz; camera_param_tool "imu", applied at
// power-up) is told from the mean in-frame spacing.  400 Hz: 2.5 ms, one
// lost sample is a 5 ms step.  800 Hz: 1.25 ms in 0.1 ms stamps (alternately
// 1.2 / 1.3 ms), one lost sample is a 2.4..2.6 ms step.  The current rate is
// kept while the spacing stays within kImuRateKeep{Low,High} x its period
// (the bands overlap, so a frame with a lost sample does not flip it).
static constexpr double kImuGapThreshold400HzSec = 0.004;
static constexpr double kImuGapThreshold800HzSec = 0.002;
static constexpr double kImuRateKeepLow = 0.7;
static constexpr double kImuRateKeepHigh = 1.6;

inline int ImuRateForPeriod(double period, int current) {
  if (current > 0 && period >= kImuRateKeepLow / current &&
      period <= kImuRateKeepHigh / current)
    return current;
  return period < 1.875e-3 ? 800 : period < 3.75e-3 ? 400 : 200;
}

// Dynamic IMU sample-count detection. Firmware 03/04/06 pack a variable number
// of samples and can leave stale values in unused slots; firmware 05 reserves
// 13 slots and explicitly zero-fills unused/startup slots. The genuine count
// is found by the v05 zero marker first, then by validating each slot against:
//   (a) timestamp continuity: within a window of the image timestamp, and a
//       small forward step from the previous accepted sample; and
//   (b) temperature plausibility: within the BMI088 range and only a small
//       change from the running temperature reference.
// The first slot that fails ends the genuine run (stale slots only trail).
static constexpr double kImuTsToImageWindowSec = 0.5;
static constexpr double kImuSampleStepMaxSec = 0.050;
static constexpr double kImuTempMinC = -45.0;
static constexpr double kImuTempMaxC = 130.0;
static constexpr double kImuTempStepC = 8.0;

struct CameraProfile {
  const char *name;
  int hardware_version;
  int software_version;
  int frame_width;
  int frame_height;
  int fps;
  int num_cameras;
  int cam_width;
  int meta_row;
  int imu_samples_per_frame;
  int gnss_base_col;
};

// SmartSens serial layout: S0xxxxx=quad, S5xxxxx=five, S6xxxxx=six,
// S1xxxxxx=mono color (C1 only), and S2xxxxxx=stereo.  All use 1280-pixel
// SC136HGS planes; the UVC
// transport is 2560 wide for four byte lanes (C1/C2/C4/C3) and 1280 wide
// for the two byte lanes (C1/C2).  S1 keeps that lane layout so metadata
// packed across C1/C2 stays readable; samples process only C1.
static constexpr CameraProfile kProfileSc133Quad{
    "SC133HGS(quad/06)", kSc133HardwareVersion, 7, kFx3FrameWidth,
    kSc133FrameHeight, 30, 4, kSmartSensCamWidth, kSc133FrameHeight - 1,
    kSmartSensLegacyImuSamplesPerFrame, 81};
static constexpr CameraProfile kProfileSc133Six{
    "SC133HGS(V1.6 six/07)", kSc133V16HardwareVersion, 7, kFx3FrameWidth,
    kSc133FrameHeight, 30, 4, kSmartSensCamWidth, kSc133FrameHeight - 1,
    kSmartSensLegacyImuSamplesPerFrame, 81};

static constexpr CameraProfile kProfileSmartSensQuad{
    "SC136HGS(quad/02)", 2, 3, kFx3FrameWidth, kFx3FrameHeight,
    kFx3FrameFps, 4, kSmartSensCamWidth, kFx3FrameHeight - 1,
    kSmartSensLegacyImuSamplesPerFrame, 72};

// S5/S6 packed SC136HGS: same 2560x1024 transport as the quad. num_cameras
// counts byte lanes; lanes 2/3 carry four half images. hardware_version is
// only the starting guess: column 0 (02 default board / 04 V1.6) is latched
// from the first frame, and the name is refined with it.
static constexpr CameraProfile kProfileSmartSensFive{
    "SC136HGS(five)", kSmartSensHardwareVersion, kSmartSensSoftwareVersion7,
    kFx3FrameWidth, kFx3FrameHeight, kFx3FrameFps, 4, kSmartSensCamWidth,
    kFx3FrameHeight - 1, kSmartSensLegacyImuSamplesPerFrame, 72};

static constexpr CameraProfile kProfileSmartSensSix{
    "SC136HGS(six)", kSmartSensHardwareVersion, kSmartSensSoftwareVersion7,
    kFx3FrameWidth, kFx3FrameHeight, kFx3FrameFps, 4, kSmartSensCamWidth,
    kFx3FrameHeight - 1, kSmartSensLegacyImuSamplesPerFrame, 72};

static constexpr CameraProfile kProfileSmartSensStereo{
    "SmartSens(SC136HGS-stereo/S2)", 2, 3, kFx3FrameWidthStereo,
    kFx3FrameHeight, kFx3FrameFps, 2, kSmartSensCamWidth,
    kFx3FrameHeight - 1, kSmartSensLegacyImuSamplesPerFrame, 72};

// Preserve the old name for code that treats an unspecified SmartSens unit as
// the legacy four-camera SKU.
static constexpr CameraProfile kProfileSmartSens = kProfileSmartSensQuad;

static constexpr CameraProfile kProfileAr0234Quad{
    "AR0234(quad/03)", kAr0234HardwareVersion, kAr0234SoftwareVersion7,
    kAr0234FrameWidth, kAr0234FrameHeight, kFx3FrameFps, 4, kAr0234CamWidth,
    kAr0234FrameHeight - 1, kSmartSensLegacyImuSamplesPerFrame, 72};

// A2 stereo AR0234: C1/C2 on the 16-bit GPIF path, YUY2 1920x1080 at 30 Hz.
static constexpr CameraProfile kProfileAr0234Stereo{
    "AR0234(stereo/A2)", kAr0234HardwareVersion, kAr0234SoftwareVersion7,
    kAr0234FrameWidthStereo, kAr0234FrameHeight, kFx3FrameFps, 2,
    kAr0234CamWidth, kAr0234FrameHeight - 1,
    kSmartSensLegacyImuSamplesPerFrame, 72};

// A3 triple AR0234: same YUY2 3840x1080 four-lane transport as the quad.
// num_cameras stays 4 so C1/C2/C4/C3 are all split out. Consumers show only
// C1/C2/C4. Column 0 (03 / 05) is latched from the first frame and does not
// change this lane layout.
static constexpr CameraProfile kProfileAr0234Triple{
    "AR0234(triple/A3)", kAr0234HardwareVersion, kAr0234SoftwareVersion7,
    kAr0234FrameWidth, kAr0234FrameHeight, kFx3FrameFps, 4, kAr0234CamWidth,
    kAr0234FrameHeight - 1, kSmartSensLegacyImuSamplesPerFrame, 72};

// A6 six-image AR0234: same 3840x1080 transport as the quad. Column 0
// (03 default board / 05 V1.6) is latched from the first frame.
static constexpr CameraProfile kProfileAr0234Six{
    "AR0234(six)", kAr0234HardwareVersion, kAr0234SoftwareVersion7,
    kAr0234FrameWidth, kAr0234FrameHeight, kFx3FrameFps, 4, kAr0234CamWidth,
    kAr0234FrameHeight - 1, kSmartSensLegacyImuSamplesPerFrame, 72};

static constexpr CameraProfile kProfileAr0234UxgaQuad{
    "AR0234(quad/03 1600x1200)", kAr0234HardwareVersion,
    kAr0234SoftwareVersion7, kAr0234UxgaFrameWidth, kAr0234UxgaFrameHeight,
    kFx3FrameFps, 4, kAr0234UxgaCamWidth, kAr0234UxgaFrameHeight - 1,
    kSmartSensLegacyImuSamplesPerFrame, 72};

static constexpr CameraProfile kProfileAr0234UxgaStereo{
    "AR0234(stereo/A2 1600x1200)", kAr0234HardwareVersion,
    kAr0234SoftwareVersion7, kAr0234UxgaFrameWidthStereo,
    kAr0234UxgaFrameHeight, kFx3FrameFps, 2, kAr0234UxgaCamWidth,
    kAr0234UxgaFrameHeight - 1, kSmartSensLegacyImuSamplesPerFrame, 72};

static constexpr CameraProfile kProfileAr0234UxgaTriple{
    "AR0234(triple/A3 1600x1200)", kAr0234HardwareVersion,
    kAr0234SoftwareVersion7, kAr0234UxgaFrameWidth, kAr0234UxgaFrameHeight,
    kFx3FrameFps, 4, kAr0234UxgaCamWidth, kAr0234UxgaFrameHeight - 1,
    kSmartSensLegacyImuSamplesPerFrame, 72};

static constexpr CameraProfile kProfileAr0234UxgaSix{
    "AR0234(six 1600x1200)", kAr0234HardwareVersion, kAr0234SoftwareVersion7,
    kAr0234UxgaFrameWidth, kAr0234UxgaFrameHeight, kFx3FrameFps, 4,
    kAr0234UxgaCamWidth, kAr0234UxgaFrameHeight - 1,
    kSmartSensLegacyImuSamplesPerFrame, 72};

inline bool IsAr0234UxgaProfile(const CameraProfile &profile) {
  return IsAr0234FamilyHardware(profile.hardware_version) &&
         profile.frame_height == kAr0234UxgaFrameHeight;
}

static constexpr CameraProfile kProfileM150{
    "MT9V034(M150)", 0, 2, kMt9FrameWidth, kMt9FrameHeight, kMt9FrameFps,
    2, kMt9FrameWidth, kMt9FrameHeight - 1, 4, 48};

static constexpr CameraProfile kProfileM60{
    "MT9V034(M60)", 1, 2, kMt9FrameWidth, kMt9FrameHeight, kMt9FrameFps,
    2, kMt9FrameWidth, kMt9FrameHeight - 1, 4, 48};

// True for every FX3 four-lane RAW Bayer unit (SC136HGS and AR0234); the
// MT9V034 family is the only other transport.
inline bool IsSmartSensProfile(const CameraProfile &profile) {
  return IsSmartSensFamilyHardware(profile.hardware_version);
}

// Trusted Cyperstereo USB serial prefixes: S=SmartSens SC136HGS,
// A=AR0234, C=MT9V034 M150, M=MT9V034 M60.
inline bool IsValidCyperstereoSerial(const std::string &serial_num) {
  if (serial_num.empty()) return false;
  const char c = static_cast<char>(
      std::toupper(static_cast<unsigned char>(serial_num[0])));
  return c == 'S' || c == 'A' || c == 'C' || c == 'M' || IsSc133Serial(serial_num);
}

inline const CameraProfile &SelectSmartSensBySerial(
    const std::string &serial_num, const uvc::device *device = nullptr) {
  const int override_count = CameraCountOverride();
  const int camera_count =
      override_count ? override_count : SmartSensCameraCountFromSerial(serial_num);
  if (IsSc133Serial(serial_num))
    return camera_count == 6 ? kProfileSc133Six : kProfileSc133Quad;
  // S5 and S6 use SC136HGS packing even if an old UVC descriptor also
  // advertises another size. S0 stays the quad. Column 0 (02 / 04) only
  // names the board; the serial decides the lane layout.
  if (camera_count == 5) return kProfileSmartSensFive;
  if (camera_count == 6) return kProfileSmartSensSix;
  // Older AR0234 units reuse the S-prefixed serials; only the advertised UVC
  // size tells them apart from SC136HGS.
  if (device &&
      uvc::has_frame_size(*device, kAr0234FrameWidth, kAr0234FrameHeight))
    return kProfileAr0234Quad;
  if (device && uvc::has_frame_size(*device, kAr0234UxgaFrameWidth,
                                    kAr0234UxgaFrameHeight))
    return kProfileAr0234UxgaQuad;
  if (camera_count == 2) return kProfileSmartSensStereo;
  if (camera_count == 4) return kProfileSmartSensQuad;

  // S1 (count==1) and unknown/legacy S serials keep the FX3 lane layout so
  // metadata packed across C1/C2 remains readable.  If a device is
  // available, an unambiguous advertised size is a safer fallback.
  if (device) {
    const bool has_stereo =
        uvc::has_frame_size(*device, kFx3FrameWidthStereo, kFx3FrameHeight);
    const bool has_quad =
        uvc::has_frame_size(*device, kFx3FrameWidth, kFx3FrameHeight);
    if (has_stereo && !has_quad) return kProfileSmartSensStereo;
  }
  return kProfileSmartSensQuad;
}

// A0 = quad, A2 = stereo, A3 = triple (quad 3840x1080 read, show C1/C2/C4),
// A6 = six-image; other A serials fall back to quad. Column 0 (03 / 05) only
// names the board; the serial decides how many images are shown. With a
// device, a 1600x1200 bitstream is picked when the FX3 advertises only the
// 1600x1200 transport (3200x1200, or 1600x1200 for A2).
inline const CameraProfile &SelectAr0234BySerial(
    const std::string &serial_num, const uvc::device *device = nullptr) {
  const int override_count = CameraCountOverride();
  const int camera_count =
      override_count ? override_count : Ar0234CameraCountFromSerial(serial_num);
  if (device) {
    const bool stereo = camera_count == 2;
    const bool has_1080 = uvc::has_frame_size(
        *device, stereo ? kAr0234FrameWidthStereo : kAr0234FrameWidth,
        kAr0234FrameHeight);
    const bool has_1200 = uvc::has_frame_size(
        *device, stereo ? kAr0234UxgaFrameWidthStereo : kAr0234UxgaFrameWidth,
        kAr0234UxgaFrameHeight);
    if (has_1200 && !has_1080) {
      if (camera_count == 6) return kProfileAr0234UxgaSix;
      if (camera_count == 3) return kProfileAr0234UxgaTriple;
      if (stereo) return kProfileAr0234UxgaStereo;
      return kProfileAr0234UxgaQuad;
    }
  }
  if (camera_count == 6) return kProfileAr0234Six;
  if (camera_count == 3) return kProfileAr0234Triple;
  if (camera_count == 2) return kProfileAr0234Stereo;
  return kProfileAr0234Quad;
}

inline const CameraProfile &SelectProfileBySerial(const std::string &serial_num) {
  if (IsValidCyperstereoSerial(serial_num)) {
    const char c = static_cast<char>(
        std::toupper(static_cast<unsigned char>(serial_num[0])));
    if (c == 'S' || c == 'H') return SelectSmartSensBySerial(serial_num);
    if (c == 'A') return SelectAr0234BySerial(serial_num);
    if (c == 'C') return kProfileM150;
    if (c == 'M') return kProfileM60;
  }
  // No (valid) SN burned into FX3: default to MT9V034(M60). Prefer
  // SelectProfile(serial, device) so SmartSens units without SN are still
  // detected via advertised UVC resolution. M150 vs M60 is refined from the
  // first metadata marker in SetStreamData.
  return kProfileM60;
}

// SN-first profile pick; when SN is missing/invalid, discriminate MT9V034
// (752x480) vs SmartSens (2560x1024) from the device's UVC frame sizes.
inline const CameraProfile &SelectProfile(const std::string &serial_num,
                                          const uvc::device &device) {
  if (IsValidCyperstereoSerial(serial_num)) {
    const char c = static_cast<char>(
        std::toupper(static_cast<unsigned char>(serial_num[0])));
    if (c == 'S' || c == 'H') return SelectSmartSensBySerial(serial_num, &device);
    if (c == 'A') return SelectAr0234BySerial(serial_num, &device);
    if (c == 'C') return kProfileM150;
    if (c == 'M') return kProfileM60;
  }

  if (uvc::has_frame_size(device, kFx3FrameWidth, kSc133FrameHeight))
    return CameraCountOverride() == 6 ? kProfileSc133Six : kProfileSc133Quad;
  const bool has_quad =
      uvc::has_frame_size(device, kFx3FrameWidth, kFx3FrameHeight);
  const bool has_stereo =
      uvc::has_frame_size(device, kFx3FrameWidthStereo, kFx3FrameHeight);
  const bool has_mt9 =
      uvc::has_frame_size(device, kMt9FrameWidth, kMt9FrameHeight);
  const bool has_ar0234 =
      uvc::has_frame_size(device, kAr0234FrameWidth, kAr0234FrameHeight);
  const bool has_ar0234_stereo = uvc::has_frame_size(
      device, kAr0234FrameWidthStereo, kAr0234FrameHeight);
  const bool has_ar0234_uxga = uvc::has_frame_size(
      device, kAr0234UxgaFrameWidth, kAr0234UxgaFrameHeight);
  const bool has_ar0234_uxga_stereo = uvc::has_frame_size(
      device, kAr0234UxgaFrameWidthStereo, kAr0234UxgaFrameHeight);

  if (has_ar0234) {
    std::cout << "[api] no USB serial; UVC size " << kAr0234FrameWidth << "x"
              << kAr0234FrameHeight << " -> " << kProfileAr0234Quad.name
              << std::endl;
    return kProfileAr0234Quad;
  }
  if (has_ar0234_stereo) {
    std::cout << "[api] no USB serial; UVC size "
              << kAr0234FrameWidthStereo << "x" << kAr0234FrameHeight << " -> "
              << kProfileAr0234Stereo.name << std::endl;
    return kProfileAr0234Stereo;
  }
  if (has_ar0234_uxga) {
    std::cout << "[api] no USB serial; UVC size " << kAr0234UxgaFrameWidth
              << "x" << kAr0234UxgaFrameHeight << " -> "
              << kProfileAr0234UxgaQuad.name << std::endl;
    return kProfileAr0234UxgaQuad;
  }
  if (has_ar0234_uxga_stereo) {
    std::cout << "[api] no USB serial; UVC size "
              << kAr0234UxgaFrameWidthStereo << "x" << kAr0234UxgaFrameHeight
              << " -> " << kProfileAr0234UxgaStereo.name << std::endl;
    return kProfileAr0234UxgaStereo;
  }
  if (has_stereo && !has_quad && !has_mt9) {
    std::cout << "[api] no USB serial; UVC size " << kFx3FrameWidthStereo
              << "x" << kFx3FrameHeight << " -> "
              << kProfileSmartSensStereo.name << std::endl;
    return kProfileSmartSensStereo;
  }
  if (has_quad && !has_mt9) {
    std::cout << "[api] no USB serial; UVC size " << kFx3FrameWidth << "x"
              << kFx3FrameHeight << " -> " << kProfileSmartSensQuad.name
              << std::endl;
    return kProfileSmartSensQuad;
  }
  if (has_mt9) {
    std::cout << "[api] no USB serial; UVC size " << kMt9FrameWidth << "x"
              << kMt9FrameHeight << " -> " << kProfileM60.name
              << " (M150/M60 refined from metadata)" << std::endl;
    return kProfileM60;
  }
  if (has_stereo && !has_quad) return kProfileSmartSensStereo;
  if (has_quad) {
    std::cout << "[api] no USB serial; UVC advertises both families, preferring "
              << kProfileSmartSensQuad.name << std::endl;
    return kProfileSmartSensQuad;
  }

  std::cout << "[api] no USB serial and no known UVC size; defaulting to "
            << kProfileM60.name << std::endl;
  return kProfileM60;
}

#define BMI088_ACCEL_24G_SEN 0.000732421875
#define BMI088_ACCEL_12G_SEN 0.0003662109375
#define BMI088_ACCEL_6G_SEN 0.00018310546875
#define BMI088_ACCEL_3G_SEN 0.000091552734375
#define BMI088_GYRO_2000_SEN 0.0010652644178602
#define BMI088_GYRO_1000_SEN 0.0005326322089301215
#define BMI088_GYRO_500_SEN 0.0002663161044650608
#define BMI088_GYRO_250_SEN 0.0001331580522325304
#define BMI088_GYRO_125_SEN 0.00006657902611626519
// Header-only SDK constants need internal linkage on C++14 builds.  Keeping
// writable definitions here creates duplicate symbols as soon as a Linux/ROS
// application includes this header from more than one translation unit.
static constexpr double BMI088_ACCEL_SEN = BMI088_ACCEL_6G_SEN;
static constexpr double BMI088_GYRO_SEN = BMI088_GYRO_2000_SEN;


struct IMUStreamData {
  double acc_x[kImuMaxSamplesPerFrame];
	double acc_y[kImuMaxSamplesPerFrame];
	double acc_z[kImuMaxSamplesPerFrame];
	double gyro_x[kImuMaxSamplesPerFrame];
	double gyro_y[kImuMaxSamplesPerFrame];
	double gyro_z[kImuMaxSamplesPerFrame];
  double temperature[kImuMaxSamplesPerFrame];
  double imu_timestamp[kImuMaxSamplesPerFrame];
  // pps_sensor_time of the sample in ns since 1970 (PpsTimeStreamData), 0 when
  // the bitstream does not send it or it is not confirmed yet.
  int64_t pps_time_ns[kImuMaxSamplesPerFrame];
  int imu_count;
};

// FPGA PPS_GPRMC_IN bitstreams (smartsens_metadata.h kPpsImageCol): the
// pps_sensor_time, a device clock disciplined by an external 1 Hz PPS and
// $xxRMC, captured at the image_timestamp instant and at every IMU sample.
// It is GNSS UTC once synced; before that it counts from 0 at power-up.
struct PpsTimeStreamData {
  bool valid{false};           // this frame carries a confirmed block
  bool has_image_time{false};  // image_time_ns / image_sec / image_sub set
  int status{0};               // kPpsStatus* bits
  bool synced{false};          // status & kPpsStatusSynced
  bool locked{false};          // status & kPpsStatusLocked
  int64_t image_time_ns{0};    // ns since 1970
  uint32_t image_sec{0};       // UTC seconds
  uint32_t image_sub{0};       // 0.1 us
  int phase_error_ns{0};       // at the last accepted PPS
  double rate_correction_ppm{0};
  int steps{0};                // time set / seconds moved (8-bit, wraps)
  int rmc_fixes{0};            // seconds corrected from RMC (8-bit, wraps)
  int imu_entries{0};          // IMU samples in this row that have a pps time
  bool imu_underrun{false};    // an IMU entry was missing since FPGA reset
};

struct GNSSStreamData {
  bool valid;
  double gnss_timestamp;
  std::string gnss_utc_time;
  double latitude;
  double longitude;
  double altitude;
  // 0 - 无效 1 - 单点定位 2 - 差分定位 4 - RTK 固定解 5 - RTK 浮点解 6 - 惯导定位 50 - UWB 定位
  int fix_type;
  int satellites_used;
  double gps_geoid_height;
  double velocity;
  double heading;
  double hdop;
  double vdop;
  double pdop;
};

struct FrameStreamData {
  cv::Mat left_image;
  cv::Mat right_image;
  cv::Mat left_front_image;
  cv::Mat right_front_image;
  IMUStreamData imu;
  GNSSStreamData gnss;
  PpsTimeStreamData pps;
  std::string serial_num;
  uint32_t hardware_version{0};
  uint32_t software_version{0};
  // Frame rate reported by the metadata (10/15/20/30, SC136HGS also 60), 0
  // when the bitstream does not report it.
  int frame_rate{0};
  // IMU sample rate (200, 400 or 800 Hz) told from the sample spacing, 0 until a
  // frame has carried at least three samples.
  int imu_rate_hz{0};
	double image_timestamp;   // exposure END, common to all sensors (seconds)

  Mt9Ae mt9_ae{};
  // Per-display-plane AE telemetry from the metadata row.
  // Index: 0=image1(left), 1=image2(right), 2=image3(left_front),
  // 3=image4(right_front). MT9V034 uses C2 left, C1 right. Legacy MT9 stays zero.
  // Each sensor runs its own AEC, so these generally differ between cameras.
  // MT9 fields use sensor status/manual readback when mt9_ae.present.
  uint16_t exposure_lines[4]{};          // target exposure, in rows
  double   exposure_time[4]{};           // seconds = exposure_lines * Tline
  double   camera_temperature[4]{};      // Celsius; AR0234 unavailable = NaN
  bool camera_temperature_valid[4]{};
  double camera_temperature_age_s[4]{};  // AR0234 ADC age (host monotonic time)
  uint16_t camera_temperature_adc[4]{}, camera_temperature_calibration[4]{};
  // Kept separately: targets remain available for diagnostics and API users.
  double isp_camera_gain[4]{};
  std::array<Sc136AecTelemetry, 4> aec_diagnostics{};
  RawTelemetrySnapshot raw_telemetry{};
  double   camera_gain[4]{};             // target real gain (x), code / 64
  // True when the FPGA already ran the fast-ISP BayerNR on this plane's RAW.
  // Pass it as raw_bayer_nr_done to the fast ISP so the filter is not doubled.
  bool     fpga_bayer_nr[4]{};
  // AR0234: the FPGA already reads every sensor out upright (metadata
  // column 125 = 0xF11F), so image1/image2 and the six-image halves must
  // not be rotated again.
  bool     ar0234_fpga_oriented{false};

  // Per-camera capture timestamp taken at the exposure MIDPOINT:
  //   image_midpoint_timestamp[i] = image_timestamp - exposure_time[i]/2.
  // All active cameras share the common exposure END (image_timestamp), but
  // each has its own exposure length, so each midpoint differs.
  double   image_midpoint_timestamp[4]{};

  // V1.6 six-image (S5/S6/A6 serial with 04/07 or 05/07): AE telemetry of the
  // two cameras that exist only as half images, index 0 = C5, 1 = C6
  // (metadata columns 132..138).
  // C3/C4 use the arrays above (display planes 3/2).  All zero otherwise.
  bool     c56_telemetry_valid{false};
  bool     c56_present[2]{};
  uint16_t c56_exposure_lines[2]{};
  double   c56_exposure_time[2]{};
  double   c56_camera_temperature[2]{};
  double   c56_camera_gain[2]{};
};

struct Frame {
  const void *data = nullptr;
  std::function<void()> continuation = nullptr;
  Frame() {
  }
  ~Frame() {
    data = nullptr;
    if (continuation) {
      continuation();
      continuation = nullptr;
    }
  }
};

// One frame's worth of raw metadata, kept in a small ring buffer so that when
// a timestamp anomaly fires we can replay the frames AROUND it.  Needed to
// tell apart (a) the FPGA counter really jumping (one +X step between two
// adjacent 5ms IMU samples inside one frame), (b) a stretch of STALE
// timestamps followed by recovery (previous frames' samples all old, then a
// snap forward), and (c) metadata corruption (raw fields inconsistent).
struct FrameDiagRec {
  uint64_t seq{0};
  double host_ms{0};      // host arrival gap vs previous frame
  int img_hour{0}, img_ms{0}, img_s{0};   // raw meta cols 2/3/4
  double image_ts{0};
  int imu_n{0};
  int imu_ms[kImuMaxSamplesPerFrame]{};   // raw per-sample subsecond field
  int imu_s[kImuMaxSamplesPerFrame]{};    // raw per-sample second field
};

struct FrameInfo {
  std::mutex mtx;
  std::condition_variable con;
  std::shared_ptr<Frame> frame{nullptr};
  CameraProfile profile{kProfileM60};
  FrameStreamData framestream{};
  std::array<Sc136GainAlignment, 4> sc136_gain_alignment{};
  Sc136AecTrace sc136_aec_trace;
  // Host-side (steady_clock) entry time of the previous SDK frame callback.
  // Backend frame rejection and callback scheduling affect this interval;
  // comparing it with embedded timestamps cannot establish a USB/device fault.
  std::chrono::steady_clock::time_point last_arrival{};
  double host_gap_ms{-1.0};
  double last_imu_timestamp{0};
  double last_image_timestamp{0};
  // Running IMU die-temperature reference for stale-slot rejection. The BMI088
  // temperature changes very slowly, so a genuine sample stays close to this;
  // a stale/held-over legacy metadata slot jumps away from it. Firmware 05
  // zero-filled slots are rejected explicitly. Sentinel < -900 means no ref.
  double last_imu_temperature{-1000.0};
  int reported_frame_rate{0};  // last metadata frame rate, for change logs
  int imu_rate_hz{0};          // see FrameStreamData::imu_rate_hz
  // Anomaly replay ring: last kDiagRingLen frames of raw metadata.
  static constexpr int kDiagRingLen = 10;
  FrameDiagRec diag_ring[kDiagRingLen]{};
  uint64_t frame_seq{0};
  std::array<uint16_t, 4> ar0234_read_sequence{};
  std::array<Ar0234TemperatureState, 4> ar0234_temperature{};
  std::array<Ar0234TemperatureState, 2> ar0234_c56_temperature{};
  uint16_t ar0234_experiment_phase{0xFFFC};
  // When an anomaly fires we dump the ring (past frames) and keep dumping
  // this many FUTURE frames to see whether the jump persists or reverts.
  int dump_frames_left{0};
  double last_imu_count_s{0};
  double last_imu_count_ms{0};
  double last_image_count_s{0};
  int image_drop_count{0};
  int imu_drop_count{0};
  // Frames rejected because the metadata marker (ver0/ver1) didn't match:
  // full-length transfers whose CONTENT is misaligned stream data (the FX3
  // framing-offset failure mode).  They are dropped before publication so
  // consumers never see image_timestamp=0 / garbage pixels.
  uint64_t meta_bad_count{0};
  // Snapshot of meta_bad_count at the previous PUBLISHED frame: if it moved,
  // the current image gap spans frames we discarded (framing storm), which
  // is real data loss even though host arrivals looked continuous.
  uint64_t meta_bad_at_last_good{0};
  uint64_t meta_bad_suppressed{0};
  int meta_bad_logged_in_window{0};
  std::chrono::steady_clock::time_point meta_bad_window_start{};

  // Plane sets retired while a consumer still referenced them; see
  // RecycleFramePlanes.
  std::vector<std::array<cv::Mat, 4>> plane_pool;

  // Set by EnableAsyncImu: the IMU source for framestream.imu.
  std::shared_ptr<AsyncImuFeed> async_imu;
  // Image timestamp of the first published frame; IMU samples up to it are
  // dropped (negative until that frame).
  double imu_start_timestamp{-1.0};
  // Consecutive frames whose pps_sensor_time block decoded (kPpsConfirmFrames),
  // and the latest image pps seconds (anchor for the IMU entries' sec[7:0]).
  int pps_confirm{0};
  bool pps_have_sec{false};
  // Resume frame aggregation only once XU has caught up to a fresh image.
  bool async_imu_rejoining{false};
  uint32_t pps_last_sec{0};

  void Init(const CameraProfile &p) {
    profile = p;
    framestream.left_image.create(p.frame_height, p.cam_width, CV_8U);
    framestream.right_image.create(p.frame_height, p.cam_width, CV_8U);
    if (p.num_cameras >= 3)
      framestream.left_front_image.create(p.frame_height, p.cam_width, CV_8U);
    else
      framestream.left_front_image.release();
    if (p.num_cameras >= 4)
      framestream.right_front_image.create(p.frame_height, p.cam_width, CV_8U);
    else
      framestream.right_front_image.release();
  }

  FrameInfo() { Init(kProfileM60); }
  explicit FrameInfo(const CameraProfile &p) { Init(p); }
};

// Black-level subtraction uses the measured sensor-profile baseline from
// isp_black_level.h. DATA_PEDESTAL alone is not a black-level calibration.

// Output tone pipeline, folded into the WB LUT so it costs nothing per
// pixel. Canonical ISP order (openISP, in-camera rendering tutorials):
// full BLC in linear -> WB gains -> ... -> encode curve -> photo-finishing
// tone curve. The sensor output is LINEAR; shown as-is on an sRGB display
// a 10%-luminance surface renders as ~26/255, which is why shadows looked
// crushed even though the data was there.
//
// Stage 1, encode curve: sRGB piece-wise (IEC 61966-2-1) by default, NOT a
// pure power gamma. The linear toe (slope 12.92 below 0.0031308) exists
// precisely to limit noise amplification at black; the pure 1/2.2 power
// curve tried first has infinite slope at 0 and lifted the read-noise
// floor into a gray haze (the "washed out" A/B result).
// Stage 2, photo-finishing: black point + gentle smoothstep S-curve, the
// standard fix for the flat look of encode-gamma-only output.
//
// Env knobs (all cached once):
//   CYPERSTEREO_GAMMA:      unset = sRGB encode (default); 1.0 = legacy
//                           fully-linear output; 1.0<g<=4.0 = pure power
//                           1/g encode (A/B experiments).
//   CYPERSTEREO_BLACKPOINT: encoded-domain black point, default 6,
//                           range 0..32. Higher = deeper blacks.
//   CYPERSTEREO_CONTRAST:   S-curve blend 0..1, default 0.3. 0 disables.
inline double IspGamma() {
  static const double g = [] {
    if (const char *e = std::getenv("CYPERSTEREO_GAMMA")) {
      const double v = std::atof(e);
      if (v == 1.0) return 1.0;
      if (v > 1.0 && v <= 4.0) return v;
    }
    return 0.0;  // 0 = sRGB piece-wise encode
  }();
  return g;
}

inline double IspBlackPoint() {
  static const double bp = [] {
    if (const char *e = std::getenv("CYPERSTEREO_BLACKPOINT")) {
      const double v = std::atof(e);
      if (v >= 0.0 && v <= 32.0) return v;
    }
    return 6.0;
  }();
  return bp;
}

inline double IspContrast() {
  static const double a = [] {
    if (const char *e = std::getenv("CYPERSTEREO_CONTRAST")) {
      const double v = std::atof(e);
      if (v >= 0.0 && v <= 1.0) return v;
    }
    return 0.3;
  }();
  return a;
}

// Global chroma saturation gain (the HSC block of a standard ISP). With
// the CCM stage below now doing the colorimetric work in the linear
// domain, this is only a YUV-domain fine-trim knob; default 1.0 (off).
// Env CYPERSTEREO_SATURATION: range 0.5..1.99 (Q7 limit).
inline double IspSaturation() {
  static const double s = [] {
    if (const char *e = std::getenv("CYPERSTEREO_SATURATION")) {
      const double v = std::atof(e);
      if (v >= 0.5 && v <= 1.99) return v;
    }
    return 1.0;
  }();
  return s;
}

// ---------------------------------------------------------------------------
// CCM: 3x3 color correction matrix, the canonical post-demosaic color stage
// (BLC -> WB -> demosaic -> CCM in LINEAR RGB -> encode/tone -> YUV). This
// is the module that actually restores saturation and hue: the sensor's
// color filters overlap spectrally (a "red" photosite also responds to
// green light), so raw colors are globally mixed toward gray until the
// matrix unmixes them. Rows sum to 1 so neutrals (and thus WB) survive.
//
// Env:
//   CYPERSTEREO_CCM      "off" = identity, or 9 R-major values
//                        "rr,rg,rb,gr,gg,gb,br,bg,bb" (rows applied to
//                        [R,G,B]); overrides CCM_SAT. Obtain calibrated
//                        values with tools/ccm_calibrate.py and a 24-patch
//                        ColorChecker capture.
//   CYPERSTEREO_CCM_SAT  legacy fallback (generic saturation matrix) when
//                        CYPERSTEREO_CCM is unset; ignored if the baked-in
//                        default below is used.
//
// Default: calibrated from ColorChecker capture 741.png (SC136HGS, linear
// Bayer->RGB, tools/ccm_calibrate.py). Override with CYPERSTEREO_CCM.
inline const cv::Matx33f &CcmMatrixBgr() {
  static const cv::Matx33f m = [] {
    double rgb[3][3];
    bool have = false;
    if (const char *e = std::getenv("CYPERSTEREO_CCM")) {
      double v[9];
      int n = 0;
      const char *p = e;
      char *end = nullptr;
      while (n < 9) {
        const double d = std::strtod(p, &end);
        if (end == p) break;
        v[n++] = d;
        p = end;
        while (*p == ',' || *p == ';' || *p == ' ') ++p;
      }
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          rgb[i][j] = (n == 9) ? v[3 * i + j] : (i == j ? 1.0 : 0.0);
      have = true;  // "off" or unparseable input -> identity
    }
    if (!have) {
      // R-major CCM from 741.png calibration (20/24 patches, fit err ~48 DN).
      static const double kDefaultCcm[9] = {
          1.7020, -0.6295, -0.0725, -0.4929, 1.7391, -0.2462,
          0.1409, -0.7787, 1.6378,
      };
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          rgb[i][j] = kDefaultCcm[3 * i + j];
    }
    // Frames are BGR: remap the R-major matrix to BGR in/out order.
    cv::Matx33f bgr;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        bgr(i, j) = static_cast<float>(rgb[2 - i][2 - j]);
    return bgr;
  }();
  return m;
}

inline bool CcmIsIdentity() {
  static const bool ident = [] {
    const cv::Matx33f &m = CcmMatrixBgr();
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (std::fabs(m(i, j) - (i == j ? 1.f : 0.f)) > 1e-4f) return false;
    return true;
  }();
  return ident;
}

// True when the whole post-demosaic color/tone stage is a no-op, i.e. the
// original fully-linear pipeline. The ARM fused Bayer->YCbCr demosaic can
// only run in that mode (it never materializes the BGR frame the CCM and
// tone curve apply to).
inline bool IspLegacyLinear() { return IspGamma() == 1.0 && CcmIsIdentity(); }

// CCM (linear domain) + tone curve, applied to the demosaiced BGR frame.
// cv::transform is OpenCV's SIMD per-pixel 3x3 multiply with u8 saturation;
// the tone curve is one shared 256-entry cv::LUT. ~1-2 ms per 1.3 MP frame.
inline double ToneEncode(double linear_val);

inline void ApplyCcmTone(cv::Mat &bgr) {
  if (!CcmIsIdentity()) cv::transform(bgr, bgr, CcmMatrixBgr());
  if (IspGamma() == 1.0) return;  // legacy linear output: no tone curve
  static const cv::Mat tone_lut = [] {
    cv::Mat lut(1, 256, CV_8U);
    for (int i = 0; i < 256; ++i)
      lut.at<uchar>(0, i) = cv::saturate_cast<uchar>(ToneEncode(i));
    return lut;
  }();
  cv::LUT(bgr, tone_lut, bgr);
}

// Maps a value from the legacy linear LUT-output domain ((i-16)*gain,
// full scale 255 minus the measured black level) to the output domain.
// Used both to build the WB LUT and to remap YUV-stage gate thresholds
// that were tuned on the linear pipeline.
inline double ToneEncode(double linear_val) {
  const double g = IspGamma();
  if (g == 1.0) return linear_val;  // bit-compatible legacy path
  if (linear_val <= 0.0) return 0.0;
  double n = linear_val / (255.0 - IspBlackLevel());
  if (n > 1.0) n = 1.0;
  double v;
  if (g == 0.0) {
    v = n <= 0.0031308 ? 12.92 * n : 1.055 * std::pow(n, 1.0 / 2.4) - 0.055;
  } else {
    v = std::pow(n, 1.0 / g);
  }
  // Photo-finishing: re-anchor the black point (the encode toe still lifts
  // residual flare/noise a little), then a gentle S for midtone contrast.
  const double bp = IspBlackPoint() / 255.0;
  double t = (v - bp) / (1.0 - bp);
  if (t < 0.0) t = 0.0;
  const double s = t * t * (3.0 - 2.0 * t);  // smoothstep
  const double a = IspContrast();
  return 255.0 * ((1.0 - a) * t + a * s);
}

// Fast-path display tone. Default: the gamma-2.0 / 1.85x-cap curve.
// CYPERSTEREO_FAST_TONE=filmic selects the filmic S-curve (deep toe, soft
// shoulder) tuned against an iPhone 16 capture of the same ColorChecker
// scene. CYPERSTEREO_FAST_TONE=legacy keeps the gamma curve and also disables
// the digital exposure and highlight handling below (bit-exact old output).
inline bool FastToneLegacy() {
  static const bool legacy = [] {
    const char *e = std::getenv("CYPERSTEREO_FAST_TONE");
    return e != nullptr && std::strcmp(e, "legacy") == 0;
  }();
  return legacy;
}

inline bool FastToneFilmic() {
  static const bool filmic = [] {
    const char *e = std::getenv("CYPERSTEREO_FAST_TONE");
    return e != nullptr && std::strcmp(e, "filmic") == 0;
  }();
  return filmic;
}

// Highlight handling, on unless CYPERSTEREO_FAST_HIGHLIGHT=off or the legacy
// tone is selected (both restore the previous output bit-exactly):
//  - R/B are clipped at green's ceiling in the WB LUT, so a saturated
//    photosite stays neutral instead of turning magenta;
//  - chroma fades to neutral as the local luma approaches the WB LUT's
//    full-scale white, where the colour of what is left is wrong.
inline bool FastHighlightEnabled() {
  static const bool enabled = [] {
    const char *e = std::getenv("CYPERSTEREO_FAST_HIGHLIGHT");
    return !FastToneLegacy() &&
           !(e != nullptr &&
             (std::strcmp(e, "off") == 0 || std::strcmp(e, "0") == 0));
  }();
  return enabled;
}

// Strong chroma NR on flat saturated surfaces and none on sharp colour detail
// (both keyed on the same local-vs-base test); CYPERSTEREO_FAST_FLAT_CHROMA=off
// restores the previous output bit-exactly.
inline bool FastFlatChromaEnabled() {
  static const bool enabled = [] {
    const char *e = std::getenv("CYPERSTEREO_FAST_FLAT_CHROMA");
    return !(e != nullptr &&
             (std::strcmp(e, "off") == 0 || std::strcmp(e, "0") == 0));
  }();
  return enabled;
}

// Tone used by the fast-balanced path, expressed as a shared luminance gain.
// Keeping one gain for B/G/R is essential: applying the same nonlinear LUT
// to each channel independently lifts the smaller green component of a dark
// red pixel much more than red and rotates the hue toward orange.
struct FastBalancedToneLuts {
  // Gains are capped at 32767 (< 8x) so the AArch64 table below is exact.
  // A pixel maps to (c * min(gain_q12[luma], clip_q12[max]) + 2048) >> 12.
  std::array<uint16_t, 256> gain_q12{};
  std::array<uint16_t, 256> clip_q12{};
  // AVX2 gathers operate on 32-bit elements. Keeping widened mirrors avoids
  // scalar lane gathers in the fused output kernel.
  std::array<int32_t, 256> gain_q12_i32{};
  std::array<int32_t, 256> clip_q12_i32{};
  // Grey-axis curve T(y) = (y * min(gain, clip) + 2048) >> 12 as 32 linear
  // segments for the approximate YCrCb-domain tone (CYPERSTEREO_FAST_TONE_YCC):
  // T(8i + f) ~= (8 * base[i] + delta[i] * f) / 8. Usable only when that is
  // within 1 DN of the table (true for the default curve, not for filmic).
  // The shared chroma gain uses the same kind of segments, in Q7:
  // gain_q12[y] (32 x 8) and the clip 255/max for max = 128 + 8i + f.
  std::array<uint8_t, 32> y_tone_base{};
  std::array<uint8_t, 32> y_tone_delta{};
  std::array<uint8_t, 32> y_gain_base{};
  std::array<int8_t, 32> y_gain_delta{};
  std::array<uint8_t, 16> clip_base{};
  std::array<uint8_t, 16> clip_delta{};
  bool y_tone_segments_ok = false;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
  // AArch64 NEON has no vector gather. Collapse the two lookups and the min
  // into one table indexed by [max_color:luma].
  std::array<int16_t, 65536> gain_min_q12{};
#endif
};

// Digital exposure for the BGR display path, folded into the WB LUT so the
// whole ISP (NR averaging included) runs on the brightened signal. Applying
// the same gain in the tone LUT instead exposes the 8-bit chroma
// quantization of dark regions as colour blotches. Auto mode meters the WB
// estimator's RAW samples: E = key / log-average luma, limited so at most
// `clip` of samples reach full scale, clamped to [1, max], smoothed in log
// space. The FPGA AE is exposure-priority (exposure, then analog gain), so
// the auto upper limit opens only as the reported analog gain approaches
// the FPGA's maximum: 1x below 90% of it, the full `max` at 100%, linear in
// between so a gain hovering at the boundary cannot toggle the frame
// brightness. The highlight limit is what usually binds indoors, so it, not
// the key, sets how bright the frame gets. A bright monitor or lamp filling
// a few percent of a dark room would hold E near 1x under a hard-clip
// budget, so above `knee` the WB LUT rolls the exposed signal off to reach
// 255 exactly at sensor full scale: nothing the gain lifts clips, and the
// budget can be large (it bounds how hard the highlights are compressed).
//   CYPERSTEREO_FAST_EXPOSURE            auto (default) | off | fixed 1..8
//   CYPERSTEREO_FAST_EXPOSURE_KEY        log-average target in RAW DN, default 20
//   CYPERSTEREO_FAST_EXPOSURE_MAX        auto upper limit, default 3
//   CYPERSTEREO_FAST_EXPOSURE_KNEE       roll-off start in output DN, default
//                                        128; 0 restores the hard clip
//   CYPERSTEREO_FAST_EXPOSURE_CLIP       percent pushed past the linear
//                                        range, default 10 (0.5 if KNEE=0)
//   CYPERSTEREO_FAST_EXPOSURE_ANALOG_MAX FPGA GAIN_MAX_CODE / 64, default 10
//                                        (AR0234 AGC5: 4.923, its analog cap);
//                                        0 disables the analog-gain gate
struct FastExposureConfig {
  bool enabled;
  bool automatic;
  double fixed;
  double key;
  double max;
  double clip_percent;
  double analog_max;
  double knee;
  bool analog_max_from_env;
  bool max_from_env;
  bool knee_from_env;
};

// Sensor analog-gain ceiling reported by the stream, 0 = use the config.
// Written by the metadata parser, read by the ISP workers.
inline std::atomic<double> &FastExposureSensorAnalogMax() {
  static std::atomic<double> value{0.0};
  return value;
}

// AR0234 fisheye module (7761 lens, EFL 1.85 mm, F/2.0, 650 nm IR cut) seen
// in the stream.  Set once by the metadata parser; the fast-balanced ISP
// then applies the AR0234 tuning below:
//   - isolated bright-defect suppression and radial lens shading disabled,
//   - digital-exposure metering over the central 2/3 x 3/4 of the frame,
//     combining the log mean and useful-signal p35 (32 DN target),
//   - the same gamma-2.0 / 1.85x-cap base tone curve as SC136,
//   - an optional green-channel scale (CYPERSTEREO_FAST_AR0234_GREEN,
//     default 1.0), applied in the WB LUT after AWB,
//   - digital exposure capped at 3x (including environment overrides),
//     highlight knee 112 unless CYPERSTEREO_FAST_EXPOSURE_KNEE overrides it.

inline bool FastAr0234LscEnabled() {
  // Disabled for this profile, including legacy environment settings.
  return false;
}

// Extra green-channel scale on top of AWB.  1.0 disables.  Gray-world AWB
// already makes neutrals R = G = B, so any other value tints neutrals, and
// the CCM (rows sum to 1, but large off-diagonals) amplifies the tint about
// 2x: 0.94 turned white walls blue-magenta (R 1.04, G 0.90, B 1.05).
// Only used while FastIspAr0234Profile is set.
inline double FastAr0234GreenGain() {
  static const double g = [] {
    if (const char *e = std::getenv("CYPERSTEREO_FAST_AR0234_GREEN")) {
      const double v = std::atof(e);
      if (v >= 0.70 && v <= 1.20) return v;
    }
    return 1.0;
  }();
  return FastIspAr0234Profile().load() ? g : 1.0;
}

constexpr double kFastAr0234ExposureMax = 3.0;
constexpr double kFastAr0234ExposureKnee = 112.0;

// AR0234-only lower-mid-tone target. Zero restores the former log-average
// metering for A/B diagnostics; no setting can bypass the 3x gain cap.
inline double FastAr0234ShadowKey() {
  static const double key = [] {
    if (const char *e = std::getenv("CYPERSTEREO_FAST_AR0234_SHADOW_KEY")) {
      const double v = std::atof(e);
      if (v == 0.0 || (v >= 4.0 && v <= 64.0)) return v;
    }
    return 32.0;
  }();
  return key;
}


inline const FastExposureConfig &GetFastExposureConfig() {
  static const FastExposureConfig cfg = [] {
    FastExposureConfig c{!FastToneLegacy(), true, 1.0, 20.0, 3.0, 10.0, 10.0,
                         128.0, false, false, false};
    if (const char *e = std::getenv("CYPERSTEREO_FAST_EXPOSURE_KNEE")) {
      const double v = std::atof(e);
      if (v == 0.0 || (v >= 64.0 && v <= 224.0)) {
        c.knee = v;
        c.knee_from_env = true;
      }
      if (c.knee == 0.0) c.clip_percent = 0.5;
    }
    if (const char *e = std::getenv("CYPERSTEREO_FAST_EXPOSURE")) {
      if (std::strcmp(e, "off") == 0 || std::strcmp(e, "0") == 0) {
        c.enabled = false;
      } else if (std::strcmp(e, "auto") == 0) {
        c.enabled = true;
      } else {
        const double v = std::atof(e);
        if (v >= 1.0 && v <= 8.0) {
          c.enabled = true;
          c.automatic = false;
          c.fixed = v;
        }
      }
    }
    if (const char *e = std::getenv("CYPERSTEREO_FAST_EXPOSURE_KEY")) {
      const double v = std::atof(e);
      if (v >= 1.0 && v <= 120.0) c.key = v;
    }
    if (const char *e = std::getenv("CYPERSTEREO_FAST_EXPOSURE_MAX")) {
      const double v = std::atof(e);
      if (v >= 1.0 && v <= 8.0) {
        c.max = v;
        c.max_from_env = true;
      }
    }
    if (const char *e = std::getenv("CYPERSTEREO_FAST_EXPOSURE_CLIP")) {
      const double v = std::atof(e);
      if (v >= 0.1 && v <= 50.0) c.clip_percent = v;
    }
    if (const char *e = std::getenv("CYPERSTEREO_FAST_EXPOSURE_ANALOG_MAX")) {
      const double v = std::atof(e);
      if (v == 0.0 || (v >= 1.0 && v <= 16.0)) {
        c.analog_max = v;
        c.analog_max_from_env = true;
      }
    }
    return c;
  }();
  return cfg;
}

// AR0234 exposure overrides may lower the limit, but cannot exceed its cap.
inline double FastExposureMaxEffective(const FastExposureConfig &cfg) {
  return FastIspAr0234Profile().load()
             ? (std::min)(cfg.max, kFastAr0234ExposureMax)
             : cfg.max;
}

inline double FastExposureKneeEffective(const FastExposureConfig &cfg) {
  return (!cfg.knee_from_env && cfg.knee > 0.0 &&
          FastIspAr0234Profile().load())
             ? kFastAr0234ExposureKnee
             : cfg.knee;
}

inline int FastLegacyToneOut(int y) {
  const double kLinearFullScale8 = 255.0 - IspBlackLevel();
  constexpr double kGamma = 2.00;
  constexpr double kMaxGain = 1.85;
  constexpr double kNoiseFloor8 = 4.0;
  constexpr double kRampEnd8 = 24.0;
  double n = y / kLinearFullScale8;
  if (n > 1.0) n = 1.0;
  double tone = n > 0.0 ? std::pow(n, 1.0 / kGamma) : 0.0;
  if (n > 0.0) tone = (std::min)(tone, n * kMaxGain);
  double ramp = (y - kNoiseFloor8) / (kRampEnd8 - kNoiseFloor8);
  ramp = (std::max)(0.0, (std::min)(ramp, 1.0));
  tone = n + ramp * (tone - n);
  return (std::max)(0, (std::min)(255, static_cast<int>(tone * 255.0 + 0.5)));
}

// Narkowicz's ACES fit, white-normalized at kFilmicScale, then the sRGB
// encode. kFilmicScale sets the shoulder strength; kBlackPoint8 is the
// linear level mapped to black. Peak gain is ~3.6x (near y=8), mid grey
// (18%, y=43) maps to 132.
inline int FastFilmicToneOut(int y) {
  const double kLinearFullScale8 = 255.0 - IspBlackLevel();
  constexpr double kFilmicScale = 0.75;
  constexpr double kBlackPoint8 = 4.0;
  const auto filmic = [](double t) {
    return t * (2.51 * t + 0.03) / (t * (2.43 * t + 0.59) + 0.14);
  };
  double n = (y - kBlackPoint8) / (kLinearFullScale8 - kBlackPoint8);
  n = (std::max)(0.0, (std::min)(n, 1.0));
  double d = filmic(kFilmicScale * n) / filmic(kFilmicScale);
  d = (std::max)(0.0, (std::min)(d, 1.0));
  const double v =
      d <= 0.0031308 ? 12.92 * d : 1.055 * std::pow(d, 1.0 / 2.4) - 0.055;
  return (std::max)(0, (std::min)(255, static_cast<int>(v * 255.0 + 0.5)));
}

// Use the same base tone curve as SC136 while retaining the AR0234 black
// level for full-scale normalization. No extra black point or S-curve.
inline int FastAr0234ToneOut(int y) {
  return FastLegacyToneOut(y);
}

inline FastBalancedToneLuts BuildFastBalancedToneLuts(int (*tone_out)(int));

inline const FastBalancedToneLuts &GetFastBalancedToneLuts() {
  static const FastBalancedToneLuts base = BuildFastBalancedToneLuts(
      FastToneFilmic() ? FastFilmicToneOut : FastLegacyToneOut);
  static const FastBalancedToneLuts ar0234 = BuildFastBalancedToneLuts(
      FastToneFilmic() ? FastFilmicToneOut : FastAr0234ToneOut);
  return FastIspAr0234Profile().load() ? ar0234 : base;
}

inline FastBalancedToneLuts BuildFastBalancedToneLuts(int (*tone_out)(int)) {
  FastBalancedToneLuts luts = [tone_out] {
    FastBalancedToneLuts v;
    for (int y = 0; y < 256; ++y) {
      const int out_y = tone_out(y);
      v.gain_q12[y] = static_cast<uint16_t>(
          y > 0 ? (std::min)(32767, (out_y * 4096 + y / 2) / y) : 0);
      v.clip_q12[y] = static_cast<uint16_t>(
          y > 0 ? (std::min)(65535, (255 * 4096) / y) : 65535);
      v.gain_q12_i32[y] = v.gain_q12[y];
      v.clip_q12_i32[y] = v.clip_q12[y];
    }
    {
      int curve[257];
      for (int y = 0; y < 256; ++y)
        curve[y] = (y * (std::min)(v.gain_q12[y], v.clip_q12[y]) + 2048) >> 12;
      curve[256] = (std::min)(255, 2 * curve[255] - curve[254]);
      bool ok = true;
      for (int i = 0; i < 32; ++i) {
        const int delta = curve[8 * i + 8] - curve[8 * i];
        ok = ok && delta >= 0 && delta <= 255;
        v.y_tone_base[i] = static_cast<uint8_t>(curve[8 * i]);
        v.y_tone_delta[i] = static_cast<uint8_t>(delta);
      }
      for (int y = 0; ok && y < 256; ++y) {
        const int t = (8 * v.y_tone_base[y >> 3] +
                       v.y_tone_delta[y >> 3] * (y & 7) + 4) >> 3;
        ok = std::abs(t - curve[y]) <= 1;
      }
      const auto gain_q7 = [&](int y) {
        return (std::min)(255, (v.gain_q12[(std::max)(1, (std::min)(y, 255))] +
                                16) >> 5);
      };
      for (int i = 0; i < 32; ++i) {
        const int delta = gain_q7(8 * i + 8) - gain_q7(8 * i);
        ok = ok && delta >= -128 && delta <= 127;
        v.y_gain_base[i] = static_cast<uint8_t>(gain_q7(8 * i));
        v.y_gain_delta[i] = static_cast<int8_t>(delta);
      }
      const auto clip_q7 = [](int m) {
        m = (std::min)(m, 255);
        return (std::min)(255, (255 * 128 + m / 2) / m);
      };
      for (int i = 0; i < 16; ++i) {
        v.clip_base[i] = static_cast<uint8_t>(clip_q7(128 + 8 * i));
        v.clip_delta[i] = static_cast<uint8_t>(clip_q7(128 + 8 * i) -
                                               clip_q7(136 + 8 * i));
      }
      v.y_tone_segments_ok = ok;
    }
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
    for (int max_color = 0; max_color < 256; ++max_color) {
      for (int luma = 0; luma < 256; ++luma) {
        v.gain_min_q12[(max_color << 8) | luma] = static_cast<int16_t>(
            (std::min)(v.gain_q12[luma], v.clip_q12[max_color]));
      }
    }
#endif
    return v;
  }();
  return luts;
}

// Apply the shared-luminance tone to one already-clipped BGR pixel. Keep
// this helper as the single source of truth for the reference full-frame
// pass and the fused output kernels below: reconstruction must clip first,
// then derive luma/max from those clipped values.
inline void ApplyFastBalancedTonePixel(
    uchar &blue, uchar &green, uchar &red,
    const FastBalancedToneLuts &luts) {
  const int b = blue, g = green, r = red;
  const int luma = (29 * b + 150 * g + 77 * r + 128) >> 8;
  const int max_color = (std::max)(b, (std::max)(g, r));
  const int gain_q12 = (std::min)(
      static_cast<int>(luts.gain_q12[luma]),
      static_cast<int>(luts.clip_q12[max_color]));
  blue = static_cast<uchar>((b * gain_q12 + 2048) >> 12);
  green = static_cast<uchar>((g * gain_q12 + 2048) >> 12);
  red = static_cast<uchar>((r * gain_q12 + 2048) >> 12);
}

#if CV_SIMD128
// Exact 16-pixel form of ApplyFastBalancedTonePixel. The final YCrCb->BGR
// kernel already has planar B/G/R vectors in registers, so applying the tone
// here avoids another full-frame interleaved read/deinterleave/write pass.
inline void ApplyFastBalancedTone16(
    cv::v_uint8x16 &blue, cv::v_uint8x16 &green, cv::v_uint8x16 &red,
    const FastBalancedToneLuts &luts) {
  cv::v_uint16x8 b_lo, b_hi, g_lo, g_hi, r_lo, r_hi;
  cv::v_expand(blue, b_lo, b_hi);
  cv::v_expand(green, g_lo, g_hi);
  cv::v_expand(red, r_lo, r_hi);
  const cv::v_uint16x8 k29 = cv::v_setall_u16(29);
  const cv::v_uint16x8 k150 = cv::v_setall_u16(150);
  const cv::v_uint16x8 k77 = cv::v_setall_u16(77);
  const cv::v_uint16x8 round128 = cv::v_setall_u16(128);
  const cv::v_uint16x8 y_lo =
      (b_lo * k29 + g_lo * k150 + r_lo * k77 + round128) >> 8;
  const cv::v_uint16x8 y_hi =
      (b_hi * k29 + g_hi * k150 + r_hi * k77 + round128) >> 8;
  const cv::v_uint16x8 max_lo = cv::v_max(b_lo, cv::v_max(g_lo, r_lo));
  const cv::v_uint16x8 max_hi = cv::v_max(b_hi, cv::v_max(g_hi, r_hi));

  uchar y_values[16], max_values[16];
  cv::v_store(y_values, cv::v_pack(y_lo, y_hi));
  cv::v_store(max_values, cv::v_pack(max_lo, max_hi));
  ushort gains[16];
  for (int lane = 0; lane < 16; ++lane) {
    gains[lane] = static_cast<ushort>((std::min)(
        static_cast<int>(luts.gain_q12[y_values[lane]]),
        static_cast<int>(luts.clip_q12[max_values[lane]])));
  }
  const cv::v_uint16x8 gain_lo = cv::v_load(gains);
  const cv::v_uint16x8 gain_hi = cv::v_load(gains + 8);
  const cv::v_uint32x4 round2048 = cv::v_setall_u32(2048);
  const auto tone8 = [&](const cv::v_uint16x8 &value,
                         const cv::v_uint16x8 &gain) {
    cv::v_uint32x4 product_lo, product_hi;
    cv::v_mul_expand(value, gain, product_lo, product_hi);
    return cv::v_pack((product_lo + round2048) >> 12,
                      (product_hi + round2048) >> 12);
  };
  blue = cv::v_pack(tone8(b_lo, gain_lo), tone8(b_hi, gain_hi));
  green = cv::v_pack(tone8(g_lo, gain_lo), tone8(g_hi, gain_hi));
  red = cv::v_pack(tone8(r_lo, gain_lo), tone8(r_hi, gain_hi));
}
#endif

#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
// Four 16-bit [max:luma] indices travel in one general register. Splitting
// and repacking them on the integer pipes keeps the lookup off the two
// ASIMD pipes, which per-lane UMOV/INS would otherwise saturate
// (A78AE: 3.96 -> 2.37 cycles/pixel for the whole tone step).
inline uint64_t FastToneGather4(const int16_t *table, uint64_t index) {
  const uint64_t d0 = static_cast<uint16_t>(table[index & 0xffff]);
  const uint64_t d1 = static_cast<uint16_t>(table[(index >> 16) & 0xffff]);
  const uint64_t d2 = static_cast<uint16_t>(table[(index >> 32) & 0xffff]);
  const uint64_t d3 = static_cast<uint16_t>(table[index >> 48]);
  return d0 | (d1 << 16) | (d2 << 32) | (d3 << 48);
}

inline int16x8_t FastToneGather8Neon(
    const int16_t *table, const uint16x8_t index) {
  const uint64x2_t packed = vreinterpretq_u64_u16(index);
  const uint64_t lo = FastToneGather4(table, vgetq_lane_u64(packed, 0));
  const uint64_t hi = FastToneGather4(table, vgetq_lane_u64(packed, 1));
  return vreinterpretq_s16_u64(
      vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)));
}

// SQRDMULH(value << 3, gain) for the low/high eight lanes, narrowed.
inline uint8x16_t FastToneScale16Neon(const uint8x16_t value,
                                      const int16x8_t gain_lo,
                                      const int16x8_t gain_hi) {
  const int16x8_t lo =
      vreinterpretq_s16_u16(vshll_n_u8(vget_low_u8(value), 3));
  const int16x8_t hi = vreinterpretq_s16_u16(vshll_high_n_u8(value, 3));
  const int16x8_t out_lo = vqrdmulhq_s16(lo, gain_lo);
  const int16x8_t out_hi = vqrdmulhq_s16(hi, gain_hi);
  return vqmovn_high_u16(vqmovn_u16(vreinterpretq_u16_s16(out_lo)),
                         vreinterpretq_u16_s16(out_hi));
}

// Exact AArch64 form of ApplyFastBalancedTonePixel. For value <= 255 and
// gain <= 32767:
//   SQRDMULH(8 * value, gain) = (16 * value * gain + 2^15) >> 16
//                             = (value * gain + 2048) >> 12
// and 2 * 2040 * 32767 < 2^31, so the doubling never saturates.
// Luma is formed with 8-bit widening MACs: 29+150+77 = 256 keeps the sum
// within 16 bits and RSHRN #8 is exactly (sum + 128) >> 8. Zipping luma
// (low byte) with max (high byte) yields the [max:luma] index directly.
inline void ApplyFastBalancedTone16Neon(
    uint8x16_t &blue, uint8x16_t &green, uint8x16_t &red,
    const FastBalancedToneLuts &luts) {
  uint16x8_t y_lo = vmull_u8(vget_low_u8(blue), vdup_n_u8(29));
  uint16x8_t y_hi = vmull_high_u8(blue, vdupq_n_u8(29));
  y_lo = vmlal_u8(y_lo, vget_low_u8(green), vdup_n_u8(150));
  y_hi = vmlal_high_u8(y_hi, green, vdupq_n_u8(150));
  y_lo = vmlal_u8(y_lo, vget_low_u8(red), vdup_n_u8(77));
  y_hi = vmlal_high_u8(y_hi, red, vdupq_n_u8(77));
  const uint8x16_t luma = vrshrn_high_n_u16(vrshrn_n_u16(y_lo, 8), y_hi, 8);
  const uint8x16_t max_color = vmaxq_u8(blue, vmaxq_u8(green, red));
  const uint16x8_t index_lo = vreinterpretq_u16_u8(vzip1q_u8(luma, max_color));
  const uint16x8_t index_hi = vreinterpretq_u16_u8(vzip2q_u8(luma, max_color));
  const int16_t *table = luts.gain_min_q12.data();
  const int16x8_t gain_lo = FastToneGather8Neon(table, index_lo);
  const int16x8_t gain_hi = FastToneGather8Neon(table, index_hi);
  blue = FastToneScale16Neon(blue, gain_lo, gain_hi);
  green = FastToneScale16Neon(green, gain_lo, gain_hi);
  red = FastToneScale16Neon(red, gain_lo, gain_hi);
}
#endif

inline void ApplyFastBalancedGamma(cv::Mat &bgr) {
  CV_Assert(bgr.type() == CV_8UC3);
  const FastBalancedToneLuts &luts = GetFastBalancedToneLuts();
  for (int y = 0; y < bgr.rows; ++y) {
    uchar *p = bgr.ptr<uchar>(y);
    for (int x = 0; x < bgr.cols; ++x, p += 3) {
      ApplyFastBalancedTonePixel(p[0], p[1], p[2], luts);
    }
  }
}

inline bool FastEnvTruthy(const char *name) {
  const char *value = std::getenv(name);
  return value &&
      (std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0 ||
       std::strcmp(value, "TRUE") == 0 || std::strcmp(value, "on") == 0 ||
       std::strcmp(value, "ON") == 0);
}

// On unless the variable is 0/false/off, or the legacy tone (bit-exact old
// output) is selected.
inline bool FastEnvDefaultOn(const char *name) {
  const char *value = std::getenv(name);
  const bool off =
      value &&
      (std::strcmp(value, "0") == 0 || std::strcmp(value, "false") == 0 ||
       std::strcmp(value, "FALSE") == 0 || std::strcmp(value, "off") == 0 ||
       std::strcmp(value, "OFF") == 0);
  return !off && !FastToneLegacy();
}

// Lighter filter options, default on; =0 restores the previous output:
//  CYPERSTEREO_FAST_LUMA_LITE   texture band-pass energy from the top two
//                               rows of each 4x4 cell instead of all four;
//  CYPERSTEREO_FAST_CHROMA_LITE half-res chroma NR with [1 2 1] x [1 2 1]
//                               instead of the 5x5 Gaussian.
inline bool FastLumaLiteEnabled() {
  static const bool enabled = FastEnvDefaultOn("CYPERSTEREO_FAST_LUMA_LITE");
  return enabled;
}

inline bool FastChromaLiteEnabled() {
  static const bool enabled = FastEnvDefaultOn("CYPERSTEREO_FAST_CHROMA_LITE");
  return enabled;
}

// Approximate, faster tone for the NEON and AVX2 output kernels (default on,
// CYPERSTEREO_FAST_TONE_YCC=0 restores ApplyFastBalancedTonePixel exactly).
// YCrCb->BGR is linear, so a shared B/G/R gain equals toning luma and scaling
// chroma by the same gain. Luma goes through the segmented grey-axis curve
// per pixel; chroma, already shared by each 2x2 block, is scaled once per
// block by min(T(Y)/Y, 255/max) at the block's mean luma and estimated max
// channel. Only block edges and colours near clipping differ from the
// per-pixel tone. Both kernels evaluate identical integer equations.
inline bool FastToneYccEnabled() {
  static const bool enabled = FastEnvDefaultOn("CYPERSTEREO_FAST_TONE_YCC");
  return enabled;
}

// Optional four-camera RK3588 big.LITTLE scheduler.  Each camera keeps its
// normal Cortex-A76 owner (CPU4..7) and gets one private Cortex-A55 helper
// (CPU0..3).  Private helpers are deliberately separate from
// FastIspStagePool: four camera lanes may enter the same stage concurrently,
// while the single-frame pool accepts only one shared job at a time.
//
// This remains opt-in until board measurements establish a stable split:
//   CYPERSTEREO_FAST_BIG_LITTLE=1
// applies to wb/front/gate/reconstruct/median/blend/output.  "all", one stage
// name, or a comma-separated subset of those names is also accepted.  The
// A76:A55 row ratio defaults to 2:1 and can be tuned in [1,8] with
// CYPERSTEREO_FAST_BIG_LITTLE_BIG_WEIGHT.
inline bool FastIspBigLittleCpuSetAvailable() {
#if defined(CYPERSTEREO_FAST_BIG_LITTLE_HOST_TEST)
  return true;
#elif (defined(CYPERSTEREO_RK3588) || defined(CYPERSTEREO_RK3576)) && defined(__aarch64__) && \
    defined(__linux__)
  // pthread_getaffinity alone only reports the caller's current mask, which
  // may be intentionally narrow even though its cpuset allows all RK3588
  // cores.  Probe each singleton once, then restore the exact original mask.
  // A singleton set fails when that CPU is outside the effective cpuset;
  // checking this before helper construction prevents a failed A55 pin from
  // silently falling back onto an A76 and oversubscribing a camera lane.
  static const bool available = [] {
    cpu_set_t saved;
    const int get_rc = pthread_getaffinity_np(
        pthread_self(), sizeof(saved), &saved);
    if (get_rc != 0) {
      std::cerr << "[isp] big.LITTLE disabled: cannot read caller affinity ("
                << std::strerror(get_rc) << ")" << std::endl;
      return false;
    }
    int failed_cpu = -1;
    int failed_rc = 0;
    for (int cpu = 0; cpu < 8; ++cpu) {
      cpu_set_t one;
      CPU_ZERO(&one);
      CPU_SET(cpu, &one);
      const int rc = pthread_setaffinity_np(
          pthread_self(), sizeof(one), &one);
      if (rc != 0) {
        failed_cpu = cpu;
        failed_rc = rc;
        break;
      }
    }
    const int restore_rc = pthread_setaffinity_np(
        pthread_self(), sizeof(saved), &saved);
    if (failed_cpu >= 0 || restore_rc != 0) {
      std::cerr << "[isp] big.LITTLE disabled: CPU0..7 affinity preflight "
                << "failed";
      if (failed_cpu >= 0)
        std::cerr << " at CPU" << failed_cpu << " ("
                  << std::strerror(failed_rc) << ")";
      if (restore_rc != 0)
        std::cerr << "; affinity restore failed ("
                  << std::strerror(restore_rc) << ")";
      std::cerr << std::endl;
      return false;
    }
    return true;
  }();
  return available;
#else
  return false;
#endif
}

// A six-camera RK3576 owner may opt into the measured row split without
// changing process-wide environment variables or unrelated ISP callers.
inline bool &FastIspBigLittleDefaultScope() {
  static thread_local bool enabled = false;
  return enabled;
}
class FastIspBigLittleDefaultGuard {
 public:
  explicit FastIspBigLittleDefaultGuard(bool enabled)
      : previous_(FastIspBigLittleDefaultScope()) {
    FastIspBigLittleDefaultScope() = enabled;
  }
  ~FastIspBigLittleDefaultGuard() { FastIspBigLittleDefaultScope() = previous_; }
  FastIspBigLittleDefaultGuard(const FastIspBigLittleDefaultGuard &) = delete;
  FastIspBigLittleDefaultGuard &operator=(const FastIspBigLittleDefaultGuard &) = delete;
 private:
  bool previous_;
};
inline const char *FastIspBigLittleMode() {
  const char *mode = std::getenv("CYPERSTEREO_FAST_BIG_LITTLE");
  if (mode) return mode;
  return FastIspBigLittleDefaultScope() ? "front,output" : nullptr;
}

inline bool FastIspBigLittleBatchEnabled() {
#if ((defined(CYPERSTEREO_RK3588) || defined(CYPERSTEREO_RK3576)) && defined(__aarch64__)) || \
    defined(CYPERSTEREO_FAST_BIG_LITTLE_HOST_TEST)
  const char *mode = FastIspBigLittleMode();
  return mode && std::strcmp(mode, "0") != 0 &&
         std::strcmp(mode, "off") != 0 &&
         std::strcmp(mode, "false") != 0 &&
         FastIspBigLittleCpuSetAvailable();
#else
  return false;
#endif
}

inline bool FastIspBigLittleKnownStage(const char *stage) {
  return std::strcmp(stage, "wb") == 0 ||
         std::strcmp(stage, "front") == 0 ||
         std::strcmp(stage, "gate") == 0 ||
         std::strcmp(stage, "reconstruct") == 0 ||
         std::strcmp(stage, "median") == 0 ||
         std::strcmp(stage, "blend") == 0 ||
         std::strcmp(stage, "output") == 0;
}

inline bool FastIspBigLittleStageEnabled(const char *stage) {
  if (!FastIspBigLittleBatchEnabled() ||
      !FastIspBigLittleKnownStage(stage))
    return false;
  const char *mode = FastIspBigLittleMode();
  if (std::strcmp(mode, "1") == 0 || std::strcmp(mode, "true") == 0 ||
      std::strcmp(mode, "TRUE") == 0 || std::strcmp(mode, "on") == 0 ||
      std::strcmp(mode, "ON") == 0 || std::strcmp(mode, "all") == 0)
    return true;

  const size_t wanted = std::strlen(stage);
  const char *token = mode;
  while (*token) {
    while (*token == ',' || std::isspace(
               static_cast<unsigned char>(*token)))
      ++token;
    const char *end = token;
    while (*end && *end != ',') ++end;
    const char *trimmed_end = end;
    while (trimmed_end > token && std::isspace(
               static_cast<unsigned char>(trimmed_end[-1])))
      --trimmed_end;
    if (static_cast<size_t>(trimmed_end - token) == wanted &&
        std::strncmp(token, stage, wanted) == 0)
      return true;
    token = end;
  }
  return false;
}

inline int FastIspBigLittleBigWeight() {
  static const int weight = [] {
    const char *value =
        std::getenv("CYPERSTEREO_FAST_BIG_LITTLE_BIG_WEIGHT");
    if (!value || !*value) return 2;
    char *end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (*end != '\0' || parsed < 1 || parsed > 8) return 2;
    return static_cast<int>(parsed);
  }();
  return weight;
}

inline int FastIspBigLittleWeightOverride(const char *name, int fallback) {
  const char *value = std::getenv(name);
  if (!value || !*value) return fallback;
  char *end = nullptr;
  const long parsed = std::strtol(value, &end, 10);
  if (*end != '\0' || parsed < 1 || parsed > 8) return fallback;
  return static_cast<int>(parsed);
}

// A55/A76 throughput ratios differ by kernel.  Per-stage overrides make the
// row split tunable without changing the global fallback or adding getenv to
// the per-frame hot path; configuration is fixed before process start.
inline int FastIspBigLittleStageWeight(const char *stage) {
  struct Weights {
    const int wb = FastIspBigLittleWeightOverride(
        "CYPERSTEREO_FAST_BIG_LITTLE_WEIGHT_WB",
        FastIspBigLittleBigWeight());
    const int front = FastIspBigLittleWeightOverride(
        "CYPERSTEREO_FAST_BIG_LITTLE_WEIGHT_FRONT",
        FastIspBigLittleBigWeight());
    const int gate = FastIspBigLittleWeightOverride(
        "CYPERSTEREO_FAST_BIG_LITTLE_WEIGHT_GATE",
        FastIspBigLittleBigWeight());
    const int reconstruct = FastIspBigLittleWeightOverride(
        "CYPERSTEREO_FAST_BIG_LITTLE_WEIGHT_RECONSTRUCT",
        FastIspBigLittleBigWeight());
    const int median = FastIspBigLittleWeightOverride(
        "CYPERSTEREO_FAST_BIG_LITTLE_WEIGHT_MEDIAN",
        FastIspBigLittleBigWeight());
    const int blend = FastIspBigLittleWeightOverride(
        "CYPERSTEREO_FAST_BIG_LITTLE_WEIGHT_BLEND",
        FastIspBigLittleBigWeight());
    const int output = FastIspBigLittleWeightOverride(
        "CYPERSTEREO_FAST_BIG_LITTLE_WEIGHT_OUTPUT",
        FastIspBigLittleBigWeight());
  };
  static const Weights weights;
  if (std::strcmp(stage, "wb") == 0) return weights.wb;
  if (std::strcmp(stage, "front") == 0) return weights.front;
  if (std::strcmp(stage, "gate") == 0) return weights.gate;
  if (std::strcmp(stage, "reconstruct") == 0)
    return weights.reconstruct;
  if (std::strcmp(stage, "median") == 0) return weights.median;
  if (std::strcmp(stage, "blend") == 0) return weights.blend;
  if (std::strcmp(stage, "output") == 0) return weights.output;
  return FastIspBigLittleBigWeight();
}

inline int &FastIspBigLittleLane() {
  static thread_local int lane = -1;
  return lane;
}

class FastIspBigLittleLaneGuard {
 public:
  explicit FastIspBigLittleLaneGuard(int lane)
      : previous_(FastIspBigLittleLane()) {
    FastIspBigLittleLane() =
        FastIspBigLittleBatchEnabled() && lane >= 0 && lane < 4 ? lane : -1;
  }
  ~FastIspBigLittleLaneGuard() { FastIspBigLittleLane() = previous_; }

  FastIspBigLittleLaneGuard(const FastIspBigLittleLaneGuard &) = delete;
  FastIspBigLittleLaneGuard &operator=(const FastIspBigLittleLaneGuard &) =
      delete;

 private:
  int previous_;
};

class FastIspLittleLaneHelper {
 public:
  explicit FastIspLittleLaneHelper(int cpu)
      : cpu_(cpu), worker_([this] { WorkerLoop(); }) {}
  ~FastIspLittleLaneHelper() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    go_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

  FastIspLittleLaneHelper(const FastIspLittleLaneHelper &) = delete;
  FastIspLittleLaneHelper &operator=(const FastIspLittleLaneHelper &) = delete;

  template <class Function>
  void Start(const Function &function) {
    std::unique_lock<std::mutex> lock(mutex_);
    idle_.wait(lock, [this] { return !has_job_; });
    error_ = nullptr;
    job_ = function;
    has_job_ = true;
    lock.unlock();
    go_.notify_one();
  }

  void Wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this] { return !has_job_; });
    const std::exception_ptr helper_error = error_;
    lock.unlock();
    if (helper_error) std::rethrow_exception(helper_error);
  }

  // Range jobs own their row-ring scratch on each executing thread. Halos
  // read from the complete source; split points are not image borders.
  template <class RangeBody>
  void RunRanges(int rows, int big_weight, const RangeBody &body) {
    // Different processor instances share the lane helper. Keep submission,
    // owner work and exception collection one transaction.
    std::lock_guard<std::mutex> owner(owner_mutex_);
    const int little_rows = rows / (big_weight + 1);
    if (little_rows <= 0) { body(0, rows); return; }
    Start([&body, little_rows] { body(0, little_rows); });
    std::exception_ptr owner_error, helper_error;
    try { body(little_rows, rows); } catch (...) { owner_error = std::current_exception(); }
    try { Wait(); } catch (...) { helper_error = std::current_exception(); }
    if (owner_error) std::rethrow_exception(owner_error);
    if (helper_error) std::rethrow_exception(helper_error);
  }

  template <class RowBody>
  void RunRows(int rows, int big_weight, const RowBody &body) {
    std::lock_guard<std::mutex> owner(owner_mutex_);
    // Floor keeps tiny stages on the A76 rather than paying a wake/wait cost.
    const int little_rows = rows / (big_weight + 1);
    if (little_rows <= 0) {
      for (int row = 0; row < rows; ++row) body(row);
      return;
    }
    Start([&body, little_rows] {
      for (int row = 0; row < little_rows; ++row) body(row);
    });

    std::exception_ptr caller_error;
    try {
      for (int row = little_rows; row < rows; ++row) body(row);
    } catch (...) {
      caller_error = std::current_exception();
    }

    std::exception_ptr helper_error;
    try {
      Wait();
    } catch (...) {
      helper_error = std::current_exception();
    }
    if (caller_error) std::rethrow_exception(caller_error);
    if (helper_error) std::rethrow_exception(helper_error);
  }

 private:
  void WorkerLoop() {
    // =0 keeps the helpers in SCHED_OTHER: as FIFO threads on the LITTLE
    // cores they preempt the CFS uvcvideo URB-copy kworkers sharing CPU0/1.
    static const bool realtime = [] {
      const char *v = std::getenv("CYPERSTEREO_FAST_LITTLE_LANE_RT");
      return !(v && std::strcmp(v, "0") == 0);
    }();
    if (realtime) {
      ApplyThreadPriority(ThreadRole::kWorker, "isp-little-lane");
    } else {
#if defined(__linux__)
      sched_param param{};
      pthread_setschedparam(pthread_self(), SCHED_OTHER, &param);
#endif
    }
#if (defined(CYPERSTEREO_RK3588) || defined(CYPERSTEREO_RK3576))
    PinThreadToCpu(cpu_);
#else
    (void)cpu_;
#endif
    for (;;) {
      std::function<void()> job;
      std::unique_lock<std::mutex> lock(mutex_);
      go_.wait(lock, [this] { return stop_ || has_job_; });
      if (stop_) return;
      // Moving a type-erased closure via swap is noexcept and allocation-free.
      // A copy here could allocate/throw outside the execution try/catch,
      // terminating the helper and leaving the A76 owner blocked in Wait().
      job.swap(job_);
      lock.unlock();
      std::exception_ptr error;
      try {
        job();
      } catch (...) {
        error = std::current_exception();
      }
      lock.lock();
      error_ = error;
      has_job_ = false;
      lock.unlock();
      done_.notify_one();
      idle_.notify_one();
    }
  }

  int cpu_;
  std::mutex owner_mutex_;
  std::mutex mutex_;
  std::condition_variable go_, done_, idle_;
  std::function<void()> job_;
  std::exception_ptr error_;
  bool has_job_ = false;
  bool stop_ = false;
  // Keep the thread last: C++ initializes members in declaration order, so
  // every synchronization object it may touch must already be constructed.
  std::thread worker_;
};

inline FastIspLittleLaneHelper &GetFastIspLittleLaneHelper(int lane) {
  CV_Assert(lane >= 0 && lane < 4);
  if (lane == 0) {
    static FastIspLittleLaneHelper helper(0);
    return helper;
  }
  if (lane == 1) {
    static FastIspLittleLaneHelper helper(1);
    return helper;
  }
  if (lane == 2) {
    static FastIspLittleLaneHelper helper(2);
    return helper;
  }
  static FastIspLittleLaneHelper helper(3);
  return helper;
}

// Optional single-frame latency mode for big ARM cores.  The normal capture
// path processes independent cameras in parallel, one ISP per core; enabling
// this switch instead splits one frame across the SDK's persistent four-shard
// pool.  The RK3588 pool pins its helpers to CPU4..6 and the submitting ISP
// thread to CPU7.  Other ARM topologies remain disabled rather than guessed.
inline bool FastIntraFrameParallelEnabled(const char *stage) {
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
  const char *mode = std::getenv("CYPERSTEREO_FAST_INTRA_FRAME");
  if (!mode) return false;
  return std::strcmp(mode, "1") == 0 || std::strcmp(mode, "all") == 0 ||
         std::strcmp(mode, stage) == 0;
#else
  (void)stage;
  return false;
#endif
}

template <class RowBody>
inline void FastParallelForRows(int rows, const char *stage,
                                const RowBody &body) {
  if (rows <= 0) return;
  const int big_little_lane = FastIspBigLittleLane();
  if (big_little_lane >= 0 && FastIspBigLittleStageEnabled(stage)) {
    GetFastIspLittleLaneHelper(big_little_lane).RunRows(
        rows, FastIspBigLittleStageWeight(stage), body);
    return;
  }
  if (!FastIspFrameParallelActive() ||
      !FastIntraFrameParallelEnabled(stage)) {
    for (int row = 0; row < rows; ++row) body(row);
    return;
  }
  GetFastIspStagePool().Run([&](int shard) {
    int begin, end;
    FastIspShardRange(rows, shard, begin, end);
    for (int row = begin; row < end; ++row) body(row);
  });
}

#if defined(__GNUC__) || defined(__clang__)
#define CYPERSTEREO_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define CYPERSTEREO_NOINLINE __declspec(noinline)
#else
#define CYPERSTEREO_NOINLINE
#endif

#if defined(__GNUC__) || defined(__clang__)
#define CYPERSTEREO_PREFETCH(address, locality) \
  __builtin_prefetch((address), 0, (locality))
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#define CYPERSTEREO_PREFETCH(address, locality)                         \
  _mm_prefetch(reinterpret_cast<const char *>(address),                \
               (locality) >= 3 ? _MM_HINT_T0 : _MM_HINT_T1)
#else
#define CYPERSTEREO_PREFETCH(address, locality) ((void)(address))
#endif

// Keep the short BayerNR SIMD tail in a separately compiled row function.
// Besides being cold (at most 15 pixels/row), this avoids a GCC 9
// outlined-lambda
// miscompile in which the first scalar pixel of the first row in a shard used
// stale vector-loop state.  That bug is invisible in a whole-frame loop but
// becomes data-dependent as soon as rows are split between two CPUs.
static CYPERSTEREO_NOINLINE void FastBayerNrScalarTail(
    const uchar *src, const uchar *up, const uchar *down, uchar *dst,
    int begin, int end, const uchar *even_lut, const uchar *odd_lut,
    int black_level, int threshold_base, int threshold_signal_q8,
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
    int strength_q8, bool high_precision = false) {
#else
    int strength_q8) {
#endif
  for (int x = begin; x < end; ++x) {
    const int center = src[x];
    const int signal = (std::max)(center - black_level, 0);
    const int threshold = threshold_base +
        ((signal * threshold_signal_q8 + 128) >> 8);
    int sum = 4 * center;
    const int samples[4] = {src[x - 2], src[x + 2], up[x], down[x]};
    for (int sample : samples)
      sum += std::abs(sample - center) <= threshold ? sample : center;
    const uchar *const lut = x & 1 ? odd_lut : even_lut;
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
    if (high_precision) {
      // Keep the signed residual in eighths until after the Q8 blend.
      // Rounding the average first loses weak corrections in dark areas.
      const int product = (sum - 8 * center) * strength_q8;
      const int correction = product >= 0 ? (product + 1024) >> 11
                                          : -((-product + 1024) >> 11);
      dst[x] = lut[center + correction];
      continue;
    }
#endif
    const int filtered = (sum + 4) >> 3;
    const int delta = (filtered - center) * strength_q8;
    const int value = center +
        (delta >= 0 ? (delta + 128) >> 8 : -((-delta + 128) >> 8));
    dst[x] = lut[static_cast<uchar>(
        (std::max)(0, (std::min)(value, 255)))];
  }
}

#undef CYPERSTEREO_NOINLINE

inline bool FastBalancedGammaEnabled() {
  static const bool enabled = [] {
    return !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_GAMMA");
  }();
  return enabled;
}

inline bool FastBalancedHueGuardEnabled() {
  static const bool enabled = [] {
    return !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_HUE_GUARD");
  }();
  return enabled;
}

inline bool FastBalancedBayerNrEnabled() {
  static const bool enabled = [] {
    return !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_BAYERNR");
  }();
  return enabled;
}

// Drops guided luma NR. The output uses identity coefficients, so walls keep
// more grain. The false-colour gate still sees a quarter-resolution luma.
inline bool FastSkipLumaNr() {
  static const bool enabled = [] {
    return FastEnvTruthy("CYPERSTEREO_FAST_SKIP_LUMA_NR");
  }();
  return enabled;
}

// The detected profile is shared by SDK streams. Also check the actual
// plane geometry so a concurrent SC136/SC133 stream stays on its own path.
inline bool UseAr0234Luma(const cv::Size &size) {
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
  static const bool enabled = FastEnvDefaultOn("CYPERSTEREO_AR0234_LUMA");
  if (!enabled || !FastIspAr0234Profile().load(std::memory_order_relaxed) ||
      FastSkipLumaNr()) return false;
  const auto matches = [&](int width, int height) {
    return (size.width == width && size.height == height) ||
           (size.width == width / 2 &&
            (size.height == height / 2 || size.height == height));
  };
  return matches(kAr0234CamWidth, kAr0234FrameHeight) ||
         matches(kAr0234UxgaCamWidth, kAr0234UxgaFrameHeight);
#else
  (void)size;
  return false;
#endif
}

// Factor on the guided luma-NR eps for linear (RAW) input. At 1.0 the woven
// carpet texture at gain 10 (2-3 DN on the quarter grid) fell under the
// threshold and was wiped; 0.25 recovers most of it while flat walls stay
// within ~0.15 DN RMS of the old output. Env CYPERSTEREO_FAST_LUMA_EPS_GAIN
// (0.05..4; 1 restores the previous output).
inline double FastLumaEpsGain() {
  static const double g = [] {
    if (const char *e = std::getenv("CYPERSTEREO_FAST_LUMA_EPS_GAIN")) {
      const double v = std::atof(e);
      if (v >= 0.05 && v <= 4.0) return v;
    }
    return 0.25;
  }();
  return g;
}

// Drops the half-resolution 3x3 chroma median. Isolated colour specks remain.
inline bool FastSkipChromaMedian() {
  static const bool enabled = [] {
    return FastEnvTruthy("CYPERSTEREO_FAST_SKIP_CHROMA_MEDIAN");
  }();
  return enabled;
}

// Keeps the demosaic chroma and stores every other pixel as the wide base.
// Colour noise that the gauss/box filter used to remove stays in the frame.
inline bool FastSkipChromaFilter() {
  static const bool enabled = [] {
    return FastEnvTruthy("CYPERSTEREO_FAST_SKIP_CHROMA_FILTER");
  }();
  return enabled;
}

inline bool FastBalancedFusedWbCopyEnabled() {
  static const bool enabled = [] {
    return !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_FUSED_WB_COPY");
  }();
  return enabled;
}

inline bool FastBalancedStreamedWbFrontEnabled() {
#if (defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)) || \
    defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  static const bool enabled = [] {
    return !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_STREAMED_WB_FRONT");
  }();
  return enabled;
#else
  return false;
#endif
}

inline const char *FastBalancedDemosaicName() { return "ea"; }

class WhiteBalance {
 public:
  void PrepareRawMetadata(const cv::Mat &raw, RawMetadataRegion region) {
    raw_rows_.Prepare(raw, region);
  }
  void RepairExistingRawCopy(const cv::Mat &raw, cv::Mat &copy) const {
    raw_rows_.RepairExistingCopy(raw, copy);
  }
  // RAW row `y` as the ISP sees it (metadata row repaired).
  const uchar *RawRow(const cv::Mat &raw, int y) const {
    return raw_rows_.Row(raw, y);
  }
  // Enables the display-path digital exposure for the following frames.
  // BGR and UYVY share this exposure; the quality path remains separate.
  // `analog_gain` is the sensor's current analog gain from the metadata row.
  void SetDisplayExposure(bool enabled, double analog_gain = 0.0) {
    display_exposure_ = enabled;
    analog_gain_ = analog_gain;
  }
  // Noise of this camera's RAW relative to an unbinned frame at the same
  // sensor gain (fast path only). Binned half images average several
  // same-colour samples, so NR keyed to the full-res noise over-smooths them.
  void SetNrGainScale(double scale) {
    nr_gain_scale_ = (scale > 0.0 && scale <= 1.0) ? scale : 1.0;
  }
  double NrGainScale() const { return nr_gain_scale_; }
  // Exposure applied by the current LUTs, quantized to Q7 (128 = 1x).
  double DisplayExposure() const { return lut_exposure_q7_ / 128.0; }

  // The linear WB LUT stage of the current frame as parameters for a
  // hardware ISP: output = roll(max(raw - black, 0) * gain * exposure).
  struct LinearStage {
    double black;
    double r_gain, g_gain, b_gain;  // white balance only, exposure excluded
    double exposure;
    double knee;                    // roll-off start in output DN, 0 = clip
  };
  // Same per-frame state transition as Apply()/ApplyTo() without touching
  // any pixels. Call PrepareRawMetadata() and SetDisplayExposure() first.
  LinearStage PrepareLinearStage(const cv::Mat &raw, BayerConversion bayer) {
    PrepareLutsForFrame(raw, bayer);
    LinearStage s;
    s.black = lut_black_;
    s.r_gain = lut_rg_;
    s.g_gain = lut_g_scale_;
    s.b_gain = lut_bg_;
    s.exposure = lut_exposure_q7_ / 128.0;
    s.knee = FastExposureKneeEffective(GetFastExposureConfig());
    return s;
  }

  void Apply(
      cv::Mat &raw,
      BayerConversion bayer = BayerConversion::kColorBayerRg2Bgr) {
    // Estimating on every 2nd frame halves the estimator cost; the gains
    // are EMA-smoothed (kSmooth=0.05, ~0.7s time constant) so the update
    // rate change is imperceptible.
    UpdateFrameStats(raw, bayer);

    double bg = b_gain_ > 0.0 ? b_gain_ : 1.0;
    double rg = r_gain_ > 0.0 ? r_gain_ : 1.0;
    BuildLuts(bg, rg);

#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
    if (UseNeonWbLut()) {
      ApplyLutsNeon(raw, bayer);
      return;
    }
#endif
    const int w = raw.cols;
    for (int y = 0; y < raw.rows; ++y) {
      uchar *p = raw.ptr<uchar>(y);
      const bool rggb = bayer == BayerConversion::kColorBayerBg2Bgr;
      const uchar *even_col =
          (y & 1) ? lut_g_ : (rggb ? lut_r_ : lut_b_);
      const uchar *odd_col =
          (y & 1) ? (rggb ? lut_b_ : lut_r_) : lut_g_;
      int x = 0;
      for (; x + 1 < w; x += 2) {
        p[x] = even_col[p[x]];
        p[x + 1] = odd_col[p[x + 1]];
      }
      if (x < w) p[x] = even_col[p[x]];
    }
  }

  // Out-of-place BLC/AWB for the low-gain fast path.  This is deliberately
  // bit-exact with raw.copyTo(dst) followed by Apply(dst): gain estimation
  // observes the same source samples and every output byte visits the same
  // channel LUT.  On AVX2, consecutive even/odd CFA values are split into
  // u16 pairs and gathered only from their own channel tables, fusing the
  // copy and LUT walks without changing any ISP arithmetic.
  void ApplyTo(
      const cv::Mat &raw, cv::Mat &dst,
      BayerConversion bayer = BayerConversion::kColorBayerRg2Bgr) {
    CV_Assert(raw.type() == CV_8UC1);
    CV_Assert(raw.data != dst.data);
    UpdateFrameStats(raw, bayer);

    const double bg = b_gain_ > 0.0 ? b_gain_ : 1.0;
    const double rg = r_gain_ > 0.0 ? r_gain_ : 1.0;
    BuildLuts(bg, rg);
    dst.create(raw.size(), CV_8UC1);

    const bool rggb = bayer == BayerConversion::kColorBayerBg2Bgr;
    const int width = raw.cols;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
    // Out-of-place counterpart of ApplyLutsNeon.  vld2/vst2 keeps the
    // alternating Bayer phases separate while the same 256-entry TBL/TBX
    // lookup maps every byte.  This is bit-exact with copyTo()+Apply(), but
    // writes the destination only once and never mutates the caller's RAW.
    const bool use_neon_lut = UseNeonWbLut();
    NeonLut256 neon_b, neon_g, neon_r;
    if (use_neon_lut) {
      neon_b.Load(lut_b_);
      neon_g.Load(lut_g_);
      neon_r.Load(lut_r_);
    }
#endif
    for (int y = 0; y < raw.rows; ++y) {
      const uchar *src = raw_rows_.Row(raw, y);
      uchar *out = dst.ptr<uchar>(y);
      int x = 0;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
      if (use_neon_lut) {
        const NeonLut256 &even_neon =
            (y & 1) ? neon_g : (rggb ? neon_r : neon_b);
        const NeonLut256 &odd_neon =
            (y & 1) ? (rggb ? neon_b : neon_r) : neon_g;
        for (; x + 32 <= width; x += 32) {
          uint8x16x2_t values = vld2q_u8(src + x);
          values.val[0] = even_neon.Apply(values.val[0]);
          values.val[1] = odd_neon.Apply(values.val[1]);
          vst2q_u8(out + x, values);
        }
      }
#endif
      LutRowTo(src, out, x, width, y, rggb);
    }
  }

  // Bayer row `y` through its two channel LUTs, columns [x, width).
  void LutRowTo(const uchar *src, uchar *out, int x, int width, int y,
                bool rggb) const {
    const uchar *even_col =
        (y & 1) ? lut_g_ : (rggb ? lut_r_ : lut_b_);
    const uchar *odd_col =
        (y & 1) ? (rggb ? lut_b_ : lut_r_) : lut_g_;
#if defined(__AVX2__) || defined(_M_AVX2)
    {
      const int32_t *even_col_i32 =
          (y & 1) ? lut_g_i32_ : (rggb ? lut_r_i32_ : lut_b_i32_);
      const int32_t *odd_col_i32 =
          (y & 1) ? (rggb ? lut_b_i32_ : lut_r_i32_) : lut_g_i32_;
      const __m256i mask_u16 = _mm256_set1_epi32(0xffff);
      const __m256i black32 =
          _mm256_set1_epi32(static_cast<int>(BlackLevel()));
      const bool even_is_green = (y & 1) != 0;
      const bool green_identity = lut_exposure_q7_ == 128 && !green_table_;
      const auto apply_luts16 = [&](const __m256i samples16) {
        const __m256i even_indices =
            _mm256_and_si256(samples16, mask_u16);
        const __m256i odd_indices = _mm256_srli_epi32(samples16, 16);
        // Half of a Bayer row is green and, without digital exposure, its
        // LUT is exactly max(sample-black, 0). Evaluate that half
        // arithmetically, leaving only the gain-bearing R/B half as a
        // gather (two rather than four gathers per 32 pixels).
        const __m256i even_values = even_is_green && green_identity
            ? _mm256_sub_epi32(_mm256_max_epi32(even_indices, black32),
                               black32)
            : _mm256_i32gather_epi32(even_col_i32, even_indices, 4);
        const __m256i odd_values = !even_is_green && green_identity
            ? _mm256_sub_epi32(_mm256_max_epi32(odd_indices, black32),
                               black32)
            : _mm256_i32gather_epi32(odd_col_i32, odd_indices, 4);
        return _mm256_packus_epi32(
            _mm256_unpacklo_epi32(even_values, odd_values),
            _mm256_unpackhi_epi32(even_values, odd_values));
      };
      for (; x + 32 <= width; x += 32) {
        const __m256i samples8 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + x));
        const __m256i values_lo = apply_luts16(_mm256_cvtepu8_epi16(
            _mm256_castsi256_si128(samples8)));
        const __m256i values_hi = apply_luts16(_mm256_cvtepu8_epi16(
            _mm256_extracti128_si256(samples8, 1)));
        const __m256i packed = _mm256_permute4x64_epi64(
            _mm256_packus_epi16(values_lo, values_hi), 0xd8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + x), packed);
      }
    }
#endif
    for (; x + 1 < width; x += 2) {
      out[x] = even_col[src[x]];
      out[x + 1] = odd_col[src[x + 1]];
    }
    if (x < width) out[x] = even_col[src[x]];
  }

  // Gain-adaptive Bayer same-colour NR fused with the BLC/AWB LUT write.
  // Reading from `raw` and writing a separate `raw_wb` avoids both an int32
  // RAW expansion and an additional full-frame copy.  The +/-2 neighbours
  // stay on the exact R/Gr/Gb/B sub-lattice, so no colour planes are mixed.
  void ApplyWithBayerNr(
      const cv::Mat &raw, cv::Mat &raw_wb, double sensor_gain,
      BayerConversion bayer = BayerConversion::kColorBayerRg2Bgr) {
    CV_Assert(raw.type() == CV_8UC1);
    PrepareLutsForFrame(raw, bayer);
    const BayerNrParams nr = MakeBayerNrParams(sensor_gain, raw);
    const int threshold_base = nr.threshold_base;
    const int threshold_signal_q8 = nr.threshold_signal_q8;
    const int strength_q8 = nr.strength_q8;

    raw_wb.create(raw.size(), CV_8UC1);
    const bool rggb = bayer == BayerConversion::kColorBayerBg2Bgr;
    const int width = raw.cols;
    const int height = raw.rows;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
    NeonWbRowPlan neon_plan;
    InitNeonWbRowPlan(rggb, true, nr, neon_plan);
#endif
    const auto process_row = [&](int y) {
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
      if (neon_plan.use_neon_lut) {
        ApplyPreparedRowNeon(raw, y, raw_wb.ptr<uchar>(y), neon_plan);
        return;
      }
#endif
      const uchar *src = raw_rows_.Row(raw, y);
      uchar *dst = raw_wb.ptr<uchar>(y);
      const uchar *even_col =
          (y & 1) ? lut_g_ : (rggb ? lut_r_ : lut_b_);
      const uchar *odd_col =
          (y & 1) ? (rggb ? lut_b_ : lut_r_) : lut_g_;
#if defined(__AVX2__)
      const int32_t *even_col_i32 =
          (y & 1) ? lut_g_i32_ : (rggb ? lut_r_i32_ : lut_b_i32_);
      const int32_t *odd_col_i32 =
          (y & 1) ? (rggb ? lut_b_i32_ : lut_r_i32_) : lut_g_i32_;
#endif
      if (y < 2 || y >= height - 2) {
        for (int x = 0; x < width; ++x)
          dst[x] = (x & 1 ? odd_col : even_col)[src[x]];
        return;
      }

      const uchar *up = raw_rows_.Row(raw, y - 2);
      const uchar *down = raw_rows_.Row(raw, y + 2);
      int x = 0;
      for (; x < (std::min)(2, width); ++x)
        dst[x] = (x & 1 ? odd_col : even_col)[src[x]];
#if defined(__AVX2__)
      // 32 Bayer samples per iteration. Filtering stays in u16 lanes; the
      // alternating WB LUT is applied with AVX2 gathers, eliminating the
      // scalar 16-lane table loop from the SSE fallback below.
      const __m256i black16 =
          _mm256_set1_epi16(static_cast<short>(BlackLevel()));
      const __m256i base16 = _mm256_set1_epi16(threshold_base);
      const __m256i slope16 = _mm256_set1_epi16(threshold_signal_q8);
      const __m256i four16 = _mm256_set1_epi16(4);
      const __m256i strength16 = _mm256_set1_epi16(strength_q8);
      const __m256i round127_16 = _mm256_set1_epi16(127);
      const __m256i round128_16 = _mm256_set1_epi16(128);
      const __m256i zero16 = _mm256_setzero_si256();
      const __m256i mask_u16 = _mm256_set1_epi32(0xffff);
      const __m256i black32 =
          _mm256_set1_epi32(static_cast<int>(BlackLevel()));
      const bool even_is_green = (y & 1) != 0;
      const auto filter16 = [&](const __m256i center, const __m256i left,
                                const __m256i right, const __m256i above,
                                const __m256i below) {
        const __m256i signal =
            _mm256_sub_epi16(_mm256_max_epu16(center, black16), black16);
        const __m256i threshold = _mm256_add_epi16(
            base16, _mm256_srli_epi16(
                        _mm256_add_epi16(_mm256_mullo_epi16(signal, slope16),
                                         round128_16),
                        8));
        const auto accepted = [&](const __m256i sample) {
          const __m256i difference = _mm256_sub_epi16(
              _mm256_max_epu16(sample, center),
              _mm256_min_epu16(sample, center));
          const __m256i reject = _mm256_cmpgt_epi16(difference, threshold);
          return _mm256_blendv_epi8(sample, center, reject);
        };
        __m256i sum = _mm256_mullo_epi16(center, four16);
        sum = _mm256_add_epi16(sum, accepted(left));
        sum = _mm256_add_epi16(sum, accepted(right));
        sum = _mm256_add_epi16(sum, accepted(above));
        sum = _mm256_add_epi16(sum, accepted(below));
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
        if (nr.high_precision) {
          const __m256i residual =
              _mm256_sub_epi16(sum, _mm256_slli_epi16(center, 3));
          const __m256i p = _mm256_mullo_epi16(residual, strength16);
          const __m256i bias = _mm256_add_epi16(
              _mm256_set1_epi16(1024), _mm256_srai_epi16(p, 15));
          return _mm256_add_epi16(
              center, _mm256_srai_epi16(_mm256_add_epi16(p, bias), 11));
        }
#endif
        const __m256i filtered =
            _mm256_srli_epi16(_mm256_add_epi16(sum, four16), 3);
        __m256i product = _mm256_mullo_epi16(
            _mm256_sub_epi16(filtered, center), strength16);
        const __m256i negative = _mm256_cmpgt_epi16(zero16, product);
        const __m256i rounding =
            _mm256_blendv_epi8(round128_16, round127_16, negative);
        product = _mm256_srai_epi16(_mm256_add_epi16(product, rounding), 8);
        return _mm256_add_epi16(center, product);
      };
      // Each dword contains one consecutive [even, odd] u16 Bayer pair.
      // Split the pair before lookup so each index visits only its own CFA
      // LUT: without digital exposure green is exactly max(sample-black, 0),
      // so evaluate that half in lanes and gather only the gain-bearing R/B
      // half. This reduces the mapping to two gathers per 32 pixels. The
      // pack order restores e0,o0,... exactly.
      const bool green_identity = lut_exposure_q7_ == 128 && !green_table_;
      const auto apply_luts16 = [&](const __m256i filtered16) {
        const __m256i even_indices =
            _mm256_and_si256(filtered16, mask_u16);
        const __m256i odd_indices = _mm256_srli_epi32(filtered16, 16);
        const __m256i even_values = even_is_green && green_identity
            ? _mm256_sub_epi32(
                  _mm256_max_epi32(even_indices, black32), black32)
            : _mm256_i32gather_epi32(even_col_i32, even_indices, 4);
        const __m256i odd_values = !even_is_green && green_identity
            ? _mm256_sub_epi32(
                  _mm256_max_epi32(odd_indices, black32), black32)
            : _mm256_i32gather_epi32(odd_col_i32, odd_indices, 4);
        return _mm256_packus_epi32(
            _mm256_unpacklo_epi32(even_values, odd_values),
            _mm256_unpackhi_epi32(even_values, odd_values));
      };
      for (; x + 32 <= width - 2; x += 32) {
        const __m256i center8 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + x));
        const __m256i left8 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(src + x - 2));
        const __m256i right8 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(src + x + 2));
        const __m256i above8 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(up + x));
        const __m256i below8 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(down + x));
        const __m256i center_lo = _mm256_cvtepu8_epi16(
            _mm256_castsi256_si128(center8));
        const __m256i center_hi = _mm256_cvtepu8_epi16(
            _mm256_extracti128_si256(center8, 1));
        const __m256i filtered_lo = filter16(
            center_lo,
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(left8)),
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(right8)),
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(above8)),
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(below8)));
        const __m256i filtered_hi = filter16(
            center_hi,
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(left8, 1)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(right8, 1)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(above8, 1)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(below8, 1)));

        const __m256i values_lo = apply_luts16(filtered_lo);
        const __m256i values_hi = apply_luts16(filtered_hi);
        const __m256i packed = _mm256_permute4x64_epi64(
            _mm256_packus_epi16(values_lo, values_hi), 0xd8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + x), packed);
      }
#endif
#if CV_SIMD128
      // Rejected neighbours are replaced by the centre. This keeps a fixed
      // denominator of eight (4*centre + four neighbours), eliminating the
      // original scalar variable divide while still making an independent
      // edge decision for every same-colour neighbour.
      const cv::v_uint16x8 black = cv::v_setall_u16(
          static_cast<unsigned short>(BlackLevel()));
      const cv::v_uint16x8 base_u =
          cv::v_setall_u16(static_cast<unsigned short>(threshold_base));
      const cv::v_uint16x8 slope_u = cv::v_setall_u16(
          static_cast<unsigned short>(threshold_signal_q8));
      const cv::v_uint16x8 round128_u = cv::v_setall_u16(128);
      const cv::v_uint16x8 four_u = cv::v_setall_u16(4);
      const cv::v_int16x8 strength =
          cv::v_setall_s16(static_cast<short>(strength_q8));
      const cv::v_int16x8 zero_s = cv::v_setzero_s16();
      const cv::v_int16x8 pos_round = cv::v_setall_s16(128);
      const cv::v_int16x8 neg_round = cv::v_setall_s16(127);
      const auto sum8 = [&](const cv::v_uint16x8 &center,
                            const cv::v_uint16x8 &left,
                            const cv::v_uint16x8 &right,
                            const cv::v_uint16x8 &above,
                            const cv::v_uint16x8 &below) {
        const cv::v_uint16x8 signal = cv::v_max(center, black) - black;
        const cv::v_uint16x8 threshold =
            base_u + ((signal * slope_u + round128_u) >> 8);
        const auto accepted = [&](const cv::v_uint16x8 &sample) {
          const cv::v_uint16x8 difference =
              cv::v_max(sample, center) - cv::v_min(sample, center);
          const cv::v_uint16x8 mask = ~(difference > threshold);
          return (mask & sample) | (~mask & center);
        };
        cv::v_uint16x8 sum = center * four_u;
        sum = sum + accepted(left) + accepted(right) + accepted(above) +
              accepted(below);
        return sum;
      };
      const auto filter_pixels16 = [&](int offset) {
        cv::v_uint16x8 c_lo, c_hi, l_lo, l_hi, r_lo, r_hi;
        cv::v_uint16x8 u_lo, u_hi, d_lo, d_hi;
        cv::v_expand(cv::v_load(src + offset), c_lo, c_hi);
        cv::v_expand(cv::v_load(src + offset - 2), l_lo, l_hi);
        cv::v_expand(cv::v_load(src + offset + 2), r_lo, r_hi);
        cv::v_expand(cv::v_load(up + offset), u_lo, u_hi);
        cv::v_expand(cv::v_load(down + offset), d_lo, d_hi);
        const cv::v_uint16x8 sum_lo = sum8(c_lo, l_lo, r_lo, u_lo, d_lo);
        const cv::v_uint16x8 sum_hi = sum8(c_hi, l_hi, r_hi, u_hi, d_hi);
        const cv::v_int16x8 c_s_lo = cv::v_reinterpret_as_s16(c_lo);
        const cv::v_int16x8 c_s_hi = cv::v_reinterpret_as_s16(c_hi);
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
        if (nr.high_precision) {
          const auto blend = [&](const cv::v_uint16x8 &sum,
                                 const cv::v_int16x8 &center) {
            const cv::v_int16x8 p =
                (cv::v_reinterpret_as_s16(sum) - (center << 3)) * strength;
            const cv::v_int16x8 bias = cv::v_setall_s16(1024) + (p >> 15);
            return center + ((p + bias) >> 11);
          };
          return cv::v_pack_u(blend(sum_lo, c_s_lo), blend(sum_hi, c_s_hi));
        }
#endif
        const cv::v_uint16x8 f_lo = (sum_lo + four_u) >> 3;
        const cv::v_uint16x8 f_hi = (sum_hi + four_u) >> 3;
        cv::v_int16x8 p_lo =
            (cv::v_reinterpret_as_s16(f_lo) - c_s_lo) * strength;
        cv::v_int16x8 p_hi =
            (cv::v_reinterpret_as_s16(f_hi) - c_s_hi) * strength;
        const cv::v_int16x8 neg_lo = p_lo < zero_s;
        const cv::v_int16x8 neg_hi = p_hi < zero_s;
        p_lo = (p_lo + ((neg_lo & neg_round) | (~neg_lo & pos_round))) >> 8;
        p_hi = (p_hi + ((neg_hi & neg_round) | (~neg_hi & pos_round))) >> 8;
        return cv::v_pack_u(c_s_lo + p_lo, c_s_hi + p_hi);
      };
      for (; x + 16 <= width - 2; x += 16) {
        const cv::v_uint8x16 filtered = filter_pixels16(x);
        uchar values[16];
        cv::v_store(values, filtered);
        for (int lane = 0; lane < 16; ++lane) {
          const int px = x + lane;
          dst[px] = (px & 1 ? odd_col : even_col)[values[lane]];
        }
      }
#endif
      FastBayerNrScalarTail(
          src, up, down, dst, x, width - 2, even_col, odd_col,
          static_cast<int>(BlackLevel()), threshold_base,
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
          threshold_signal_q8, strength_q8, nr.high_precision);
#else
          threshold_signal_q8, strength_q8);
#endif
      x = (std::max)(x, width - 2);
      for (; x < width; ++x) {
        dst[x] = (x & 1 ? odd_col : even_col)[src[x]];
      }
    };
    FastParallelForRows(height, "wb", process_row);
  }

#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
  // Four-A76 fast path: WB/BayerNR rows live only in a four-row ring and feed
  // the fused EA/front stage immediately. It is single-threaded by design;
  // the outer four-camera scheduler already assigns one A76 to each camera.
  // rows_done(ctx, n), when given, runs after y8 rows [0, n) are final; it is
  // skipped when the front is split across big.LITTLE helpers.
  void ApplyStreamedDemosaicFrontNeon(
      const cv::Mat &raw, cv::Mat &y8, cv::Mat &cr_h, cv::Mat &cb_h,
      double sensor_gain, bool use_bayer_nr,
      BayerConversion bayer = BayerConversion::kColorBayerRg2Bgr,
      void (*rows_done)(void *, int) = nullptr, void *rows_ctx = nullptr);
#endif
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  // WB rows live only in an eight-row ring and feed the fused AVX2 EA/front
  // immediately; bit-exact with ApplyTo() + FusedDemosaicFrontAvx2().
  void ApplyStreamedDemosaicFrontAvx2(
      const cv::Mat &raw, cv::Mat &y8, cv::Mat &cr_h, cv::Mat &cb_h,
      BayerConversion bayer = BayerConversion::kColorBayerRg2Bgr);
#endif

 private:
  // Robust gray-world: MEAN-based gray-world forces the frame AVERAGE to
  // neutral, so under warm indoor light (wood floor, skin, warm lamps
  // dominating the average) it over-corrects and pushes truly neutral
  // surfaces -- white walls -- toward blue. Using the MEDIAN of per-sample
  // g/b and g/r ratios instead makes the DOMINANT surface neutral (indoor
  // scenes are usually dominated by white/gray walls and desks), and a few
  // strongly colored patches (blue dusk window, orange cloth) cannot skew
  // it. Gains are also clamped to a plausible illuminant range.
  void EstimateGains(const cv::Mat &raw, BayerConversion bayer) {
    ratios_bg_.clear();
    ratios_rg_.clear();
    int n_total = 0;
    for (int y = 0; y + 1 < raw.rows; y += kEstStep)
      AccumulateGainRows(raw_rows_.Row(raw, y), raw_rows_.Row(raw, y + 1),
                         raw.cols, bayer, n_total);
    FinishGains(raw, bayer, n_total);
  }

  void AccumulateGainRows(const uchar *r0, const uchar *r1, int cols,
                          BayerConversion bayer, int &n_total) {
    const int lo = static_cast<int>(BlackLevel()) + 24;
    const int hi = 250;
    for (int x = 0; x + 1 < cols; x += kEstStep) {
      const bool rggb = bayer == BayerConversion::kColorBayerBg2Bgr;
      int b = rggb ? r1[x + 1] : r0[x];
      int g0 = r0[x + 1];
      int g1 = r1[x];
      int r = rggb ? r0[x] : r1[x + 1];
      int g = (g0 + g1) >> 1;
      ++n_total;
      // Reject samples where ANY channel is at/near sensor clipping: a
      // clipped channel flattens the ratio toward 1.0, and large bright
      // areas (a white desk under the lamp fills ~1/4 of the night frame)
      // would drag the median toward "no correction", leaving a blue cast
      // on the walls the estimator should have neutralized.
      if (b >= 250 || g0 >= 250 || g1 >= 250 || r >= 250) continue;
      int luma = (b + 2 * g + r) >> 2;
      if (luma < lo || luma > hi) continue;
      double bb = b - BlackLevel();
      double gg = g - BlackLevel();
      double rr = r - BlackLevel();
      // Reject samples where any channel is too close to the black level:
      // the ratio would be dominated by noise.
      if (bb < 4.0 || gg < 4.0 || rr < 4.0) continue;
      ratios_bg_.push_back(static_cast<float>(gg / bb));
      ratios_rg_.push_back(static_cast<float>(gg / rr));
    }
  }

  void FinishGains(const cv::Mat &raw, BayerConversion bayer, int n_total) {
    // Small or entirely clipped/dark inputs can have no accepted samples
    // while integer division makes the relative threshold zero. Never
    // take the median of an empty vector; retain the prior/unity gains.
    if (ratios_bg_.empty() ||
        static_cast<int>(ratios_bg_.size()) < n_total / 100) {
      // In very dim AR0234 frames the bright-sample estimator can have no
      // support. A newly started stream would then leave R/B at unity and
      // amplify the resulting green cast with digital exposure. Average
      // 16 samples per CFA colour before estimating low-light ratios;
      // lowering the single-pixel threshold would mostly select noise.
      if (!FastIspAr0234Profile().load() ||
          !EstimateLowLightRatios(raw, bayer)) return;
    }

    const auto median = [](std::vector<float> &v) {
      const size_t mid = v.size() / 2;
      std::nth_element(v.begin(), v.begin() + mid, v.end());
      return static_cast<double>(v[mid]);
    };
    double b_gain = std::min(kGainMax, std::max(kGainMin, median(ratios_bg_)));
    double r_gain = std::min(kGainMax, std::max(kGainMin, median(ratios_rg_)));
    if (b_gain_ <= 0.0) {
      b_gain_ = b_gain;
      r_gain_ = r_gain;
    } else {
      b_gain_ = (1.0 - kSmooth) * b_gain_ + kSmooth * b_gain;
      r_gain_ = (1.0 - kSmooth) * r_gain_ + kSmooth * r_gain;
    }
  }

  bool EstimateLowLightRatios(const cv::Mat &raw, BayerConversion bayer) {
    ratios_bg_.clear();
    ratios_rg_.clear();
    const bool rggb = bayer == BayerConversion::kColorBayerBg2Bgr;
    const int x0 = (raw.cols / 6) & ~1;
    const int y0 = (raw.rows / 8) & ~1;
    const int x1 = raw.cols - x0, y1 = raw.rows - y0;
    int tiles = 0;
    for (int y = y0; y + 7 < y1; y += 8) {
      for (int x = x0; x + 7 < x1; x += 8) {
        int sum_r = 0, sum_b = 0, sum_g = 0;
        bool clipped = false;
        ++tiles;
        for (int dy = 0; dy < 8; dy += 2) {
          const uchar *a = raw_rows_.Row(raw, y + dy);
          const uchar *b = raw_rows_.Row(raw, y + dy + 1);
          for (int dx = 0; dx < 8; dx += 2) {
            const int xx = x + dx;
            sum_r += rggb ? a[xx] : b[xx + 1];
            sum_b += rggb ? b[xx + 1] : a[xx];
            sum_g += a[xx + 1] + b[xx];
            clipped |= a[xx] >= 250 || a[xx + 1] >= 250 ||
                       b[xx] >= 250 || b[xx + 1] >= 250;
          }
        }
        const double rr = sum_r / 16.0 - BlackLevel();
        const double bb = sum_b / 16.0 - BlackLevel();
        const double gg = sum_g / 32.0 - BlackLevel();
        // Still require real signal in every channel. All-black frames
        // and clipped lights must not invent a white-balance estimate.
        if (clipped || (std::min)({rr, bb, gg}) < 1.5 ||
            (rr + 2.0 * gg + bb) / 4.0 < 4.0) continue;
        ratios_bg_.push_back(static_cast<float>(gg / bb));
        ratios_rg_.push_back(static_cast<float>(gg / rr));
      }
    }
    return static_cast<int>(ratios_bg_.size()) >= (std::max)(32, tiles / 100);
  }

  // RAW luma histogram over the white-balance sample grid.
  // AR0234 fisheye: meter the central 2/3 x 3/4 (1280x812 of 1920x1080),
  // the part inside the image circle with relative illumination above
  // ~0.6, like the sensor AE ROI.  The black corners otherwise pull the
  // log-average down and the dark face is metered against them.
  struct MeterRoi {
    int y0, y1, x0, x1;
  };
  static MeterRoi MeterRegion(const cv::Mat &raw) {
    const bool roi = FastIspAr0234Profile().load();
    const int y0 = roi ? (raw.rows / 8) & ~1 : 0;
    const int x0 = roi ? (raw.cols / 6) & ~1 : 0;
    return {y0, roi ? raw.rows - y0 : raw.rows, x0,
            roi ? raw.cols - x0 : raw.cols};
  }

  // `hist` holds four kMeterBins sub-histograms. Consecutive samples rotate
  // over them so that runs of equal bins do not serialize on the store ->
  // load of one counter.
  void AccumulateMeterRows(const uchar *r0, const uchar *r1,
                           const MeterRoi &roi, BayerConversion bayer,
                           uint32_t *hist, int &n_total) {
    const bool rggb = bayer == BayerConversion::kColorBayerBg2Bgr;
    const int black = static_cast<int>(BlackLevel());
    for (int x = roi.x0; x + 1 < roi.x1; x += kEstStep) {
      const int b = rggb ? r1[x + 1] : r0[x];
      const int r = rggb ? r0[x] : r1[x + 1];
      const int meter = ((b + r0[x + 1] + r1[x] + r + 2) >> 2) - black;
      ++hist[(n_total & 3) * kMeterBins +
             (std::max)(0, (std::min)(meter, kMeterBins - 1))];
      ++n_total;
    }
  }

  void FinishMeter(const uint32_t *hist, int n_total) {
    uint32_t sum[kMeterBins];
    for (int i = 0; i < kMeterBins; ++i)
      sum[i] = hist[i] + hist[kMeterBins + i] + hist[2 * kMeterBins + i] +
               hist[3 * kMeterBins + i];
    UpdateExposure(sum, n_total);
  }

  void MeterExposure(const cv::Mat &raw, BayerConversion bayer) {
    int n_total = 0;
    uint32_t hist[4 * kMeterBins] = {};
    const MeterRoi roi = MeterRegion(raw);
    for (int y = roi.y0; y + 1 < roi.y1; y += kEstStep)
      AccumulateMeterRows(raw_rows_.Row(raw, y), raw_rows_.Row(raw, y + 1),
                          roi, bayer, hist, n_total);
    FinishMeter(hist, n_total);
  }

  // EstimateGains and MeterExposure in one walk over the sampled row pairs
  // (the meter rows are a subset whenever its ROI starts on the sample
  // grid), prefetching the next pair: each pair is a fresh DRAM stream that
  // the hardware prefetcher only picks up after several misses.
  void FusedFrameStats(const cv::Mat &raw, BayerConversion bayer, bool gains,
                       bool meter) {
    const MeterRoi roi = MeterRegion(raw);
    if (meter && roi.y0 % kEstStep != 0) {
      if (gains) EstimateGains(raw, bayer);
      MeterExposure(raw, bayer);
      return;
    }
    if (gains) {
      ratios_bg_.clear();
      ratios_rg_.clear();
    }
    int gain_total = 0, meter_total = 0;
    uint32_t hist[4 * kMeterBins] = {};
    const int y_end = gains ? raw.rows : roi.y1;
    for (int y = gains ? 0 : roi.y0; y + 1 < y_end; y += kEstStep) {
      if (y + kEstStep + 1 < y_end) {
        for (int r = y + kEstStep; r < y + kEstStep + 2; ++r) {
          const uchar *ahead = raw.ptr<uchar>(r);
          for (int x = 0; x < raw.cols; x += 64)
            CYPERSTEREO_PREFETCH(ahead + x, 3);
        }
      }
      const uchar *r0 = raw_rows_.Row(raw, y);
      const uchar *r1 = raw_rows_.Row(raw, y + 1);
      if (gains) AccumulateGainRows(r0, r1, raw.cols, bayer, gain_total);
      if (meter && y >= roi.y0 && y + 1 < roi.y1)
        AccumulateMeterRows(r0, r1, roi, bayer, hist, meter_total);
    }
    if (gains) FinishGains(raw, bayer, gain_total);
    if (meter) FinishMeter(hist, meter_total);
  }

  void UpdateExposure(const uint32_t *hist, int n_total) {
    const FastExposureConfig &cfg = GetFastExposureConfig();
    if (!cfg.automatic) {
      exposure_ = FastIspAr0234Profile().load()
                      ? (std::min)(cfg.fixed, kFastAr0234ExposureMax)
                      : cfg.fixed;
      return;
    }
    if (n_total <= 0) return;
    double log_sum = 0.0;
    for (int i = 2; i < kMeterBins; ++i)
      if (hist[i]) log_sum += hist[i] * std::log(static_cast<double>(i));
    double target = std::log(cfg.key) - log_sum / n_total;
    if (FastIspAr0234Profile().load() && FastAr0234ShadowKey() > 0.0) {
      // Bright walls/desk surfaces can push the log mean above 20 DN even
      // while a substantial part of the ROI remains underexposed. Meter
      // useful lower midtones as well, then retain the existing highlight,
      // analog-gain and maximum-gain constraints below.
      const auto shadows = MeterAr0234Shadows(
          hist, kMeterBins, n_total, FastAr0234ShadowKey());
      target = shadows.valid
          ? (std::max)(target, std::log(shadows.requested_gain)) : 0.0;
    }
    const uint32_t allowed =
        static_cast<uint32_t>(n_total * cfg.clip_percent / 100.0);
    // Samples already at full scale in RAW (a window, a lamp) are clipped at
    // any exposure; counting them would spend the whole budget and pin E at
    // 1x, so only samples the gain would newly push to full scale count.
    uint32_t above = 0;
    for (int i = kMeterBins - 2; i > 0; --i) {
      above += hist[i];
      if (above > allowed) {
        target = (std::min)(target, std::log((kMeterBins - 1.0) / i));
        break;
      }
    }
    const double cfg_max = FastExposureMaxEffective(cfg);
    double limit = cfg_max;
    const double sensor_analog_max = FastExposureSensorAnalogMax().load();
    const double analog_max = (!cfg.analog_max_from_env &&
                               sensor_analog_max > 0.0)
                                  ? sensor_analog_max
                                  : cfg.analog_max;
    if (analog_max > 0.0) {
      const double t = (analog_gain_ / analog_max - 0.9) / 0.1;
      limit = 1.0 + (cfg_max - 1.0) * (std::max)(0.0, (std::min)(t, 1.0));
    }
    target = (std::max)(0.0, (std::min)(target, std::log(limit)));
    const bool sc136 = !FastIspAr0234Profile().load();
    if (sc136 && !(analog_gain_ >= 1.0)) {
      // Unconfirmed correspondence or FPGA fallback: no extra digital lift.
      exposure_log_ = 0.0; exposure_ = 1.0; exposure_init_ = true;
      return;
    }
    exposure_log_ = exposure_init_
        ? (sc136 ? Sc136LimitedLogExposure(exposure_log_, target)
                 : exposure_log_ + kExposureSmooth * (target - exposure_log_))
        : target;
    exposure_init_ = true;
    exposure_ = std::exp(exposure_log_);
  }

  struct BayerNrParams {
    int threshold_base;
    int threshold_signal_q8;
    int strength_q8;
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
    bool high_precision;
#endif
  };

  // White balance is estimated on every 2nd frame (see Apply); the digital
  // exposure is metered on every frame so it follows the AE without lag.
  // AR0234 7761 fisheye: the frame corners lie outside the image circle and
  // read the sensor black after its ABLC.  Flare only adds light, so the
  // darkest corner is used.  Patches stay clear of the edge rows, which can
  // carry metadata.  Readings above 12 DN (beyond DATA_PEDESTAL/4 = 10.5)
  // mean a lit corner and are ignored.  Each camera keeps its own value:
  // the darkest corners differ by ~1 DN between sensors, and a shared
  // average over-subtracts on some, crushing shadows and tinting them
  // yellow.  Published in 1/8 DN steps with 0.25 DN hysteresis so noise
  // does not rebuild the LUTs every frame.
  void MeasureAr0234Black(const cv::Mat &raw) {
    if (!FastIspAr0234Profile().load() || Ar0234BlackLevelOverride() >= 0.0)
      return;
    const int sz = (std::min)(32, (std::min)(raw.cols, raw.rows) / 16) & ~1;
    constexpr int kInset = 8;
    if (sz < 8 || raw.cols < 2 * (sz + kInset) || raw.rows < 2 * (sz + kInset))
      return;
    const int xs[2] = {kInset, (raw.cols - kInset - sz) & ~1};
    const int ys[2] = {kInset, (raw.rows - kInset - sz) & ~1};
    double darkest = 1e9;
    for (int yc : ys) {
      for (int xc : xs) {
        int sum = 0;
        for (int y = yc; y < yc + sz; ++y) {
          const uchar *row = raw_rows_.Row(raw, y);
          for (int x = xc; x < xc + sz; ++x) sum += row[x];
        }
        darkest = (std::min)(darkest, sum / static_cast<double>(sz * sz));
      }
    }
    if (!(darkest >= 1.0 && darkest <= 12.0)) return;
    black_avg_ = black_avg_ > 0.0
                     ? black_avg_ + 0.1 * (darkest - black_avg_)
                     : darkest;
    const double q = std::round(black_avg_ * 8.0) / 8.0;
    if (black_ <= 0.0 || std::fabs(q - black_) >= 0.25) black_ = q;
    Ar0234UpdateMeasuredBlackLevel(darkest);
  }

  void UpdateFrameStats(const cv::Mat &raw, BayerConversion bayer) {
    MeasureAr0234Black(raw);
    const bool gains = (frame_idx_++ & 1) == 0 || b_gain_ <= 0.0;
    const bool meter = display_exposure_ && GetFastExposureConfig().enabled;
    if (FastFusedFrameStatsEnabled()) {
      if (gains || meter) FusedFrameStats(raw, bayer, gains, meter);
      return;
    }
    if (gains) EstimateGains(raw, bayer);
    if (meter) MeterExposure(raw, bayer);
  }

  void PrepareLutsForFrame(const cv::Mat &raw, BayerConversion bayer) {
    // Keep the original state transition exactly once per camera frame.
    UpdateFrameStats(raw, bayer);
    const double bg = b_gain_ > 0.0 ? b_gain_ : 1.0;
    const double rg = r_gain_ > 0.0 ? r_gain_ : 1.0;
    BuildLuts(bg, rg);
  }

  static BayerNrParams MakeBayerNrParams(double sensor_gain, const cv::Mat &raw) {
    if (!(sensor_gain >= 1.0)) sensor_gain = 1.0;
    sensor_gain = (std::min)(sensor_gain, 8.0);
    const int t_q8 = static_cast<int>(
        (sensor_gain - 1.0) * (256.0 / 7.0) + 0.5);
    BayerNrParams out;
    out.threshold_base = 2 + ((4 - 2) * t_q8 + 128) / 256;
    out.threshold_signal_q8 =
        2 + ((3 - 2) * t_q8 + 128) / 256;
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
    out.high_precision = UseAr0234Luma(raw.size());
    if (out.high_precision) {
      // At 4.92x admit up to 5 DN in shadows. The largest accepted
      // residual is 4 * (7 + 3), so its Q8 product fits signed 16 bits.
      out.threshold_base = 3 + (4 * t_q8 + 128) / 256;
      out.strength_q8 = 144 + (36 * t_q8 + 128) / 256;
      return out;
    }
#else
    (void)raw;
#endif
    // OpenCV EA is slightly more sensitive to prefiltering than the HDR
    // colour-difference demosaic. Keep the blend conservative while retaining
    // enough high-gain strength to remove random RAW noise.
    out.strength_q8 = 96 + ((144 - 96) * t_q8 + 128) / 256;
    return out;
  }

  // Green LUT entry for signal s = max(raw - black, 0). The SIMD fronts
  // evaluate green arithmetically instead of through the table, so it is an
  // integer formula (identity at e_q7 == 128).
  static int ExposeGreen(int s, int e_q7) {
    return (std::min)(255, (s * e_q7 + 64) >> 7);
  }

  // A colour LUT without highlight roll-off is min(white, round(s * gain))
  // with s = max(raw - black, 0). The NEON fronts then evaluate it as
  //   min(white, sat(s * gi + sqrdmulh(s, m)))   (gain = gi + m / 32768)
  // instead of four 64-byte TBL/TBX lookups, which cost ~14 cycles each on
  // Cortex-A72. SQRDMULH rounds once, (s * m + 16384) >> 15, so a Q15 gain
  // reproduces cvRound for ~98% of WB gains; `ok` is set only when all 256
  // entries match, which keeps the arithmetic path byte-identical.
  struct WbLinearColor {
    bool ok = false;
    uint8_t black = 0;
    uint8_t white = 255;
    uint8_t gi = 0;
    int16_t m = 0;
  };
  static int EvalWbLinearColor(int i, const WbLinearColor &c) {
    const int s = (std::max)(0, i - static_cast<int>(c.black));
    const int q = s * c.gi + ((s * c.m + 16384) >> 15);
    return (std::min)(static_cast<int>(c.white), (std::min)(255, q));
  }
  static WbLinearColor FitWbLinearColor(const uchar *lut, double gain,
                                        double black) {
    WbLinearColor fit;
    if (!(gain > 0.0) || gain > 64.0 || !(black >= 0.0) || black > 254.0)
      return fit;
    fit.white = lut[255];
    const int m0 = static_cast<int>(std::lround(gain * 32768.0));
    const int b0 = static_cast<int>(std::floor(black));
    for (int b = b0; b <= b0 + 1; ++b) {
      fit.black = static_cast<uint8_t>(b);
      for (int d = 0; d <= 16; ++d) {
        const int m = m0 + ((d & 1) ? (d + 1) / 2 : -(d / 2));
        if (m <= 0) continue;
        fit.gi = static_cast<uint8_t>(m >> 15);
        fit.m = static_cast<int16_t>(m & 32767);
        int i = 0;
        while (i < 256 && EvalWbLinearColor(i, fit) == lut[i]) ++i;
        if (i == 256) {
          fit.ok = true;
          return fit;
        }
      }
    }
    fit.ok = false;
    return fit;
  }
  static bool FastWbLinearColorEnabled() {
    static const bool enabled =
        !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_WB_LINEAR");
    return enabled;
  }
  static bool FastFusedFrameStatsEnabled() {
    static const bool enabled =
        !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_FUSED_STATS");
    return enabled;
  }

  void BuildLuts(double bg, double rg) {
    const int e_q7 = display_exposure_
        ? (std::max)(128, (std::min)(1024, static_cast<int>(
              std::lround(exposure_ * 128.0))))
        : 128;
    const double g_scale = FastAr0234GreenGain();
    const double black = BlackLevel();
    if (built_ && bg == lut_bg_ && rg == lut_rg_ && e_q7 == lut_exposure_q7_ &&
        g_scale == lut_g_scale_ && black == lut_black_)
      return;
    built_ = true;
    lut_bg_ = bg;
    lut_rg_ = rg;
    lut_exposure_q7_ = e_q7;
    lut_g_scale_ = g_scale;
    lut_black_ = black;
    const double e = e_q7 / 128.0;
    const double e_g = e * g_scale;
    const int e_g_q7 = (std::max)(
        1, (std::min)(1024, static_cast<int>(std::lround(e_q7 * g_scale))));
    // Green reaches only (255 - black) * E at sensor full scale while R/B
    // with WB gains above 1 would still reach 255.
    const int white = FastHighlightEnabled()
        ? ExposeGreen(255 - static_cast<int>(BlackLevel()), e_q7)
        : 255;
    // Highlight roll-off: identity up to the knee, then the rational curve
    //   y = k + (255 - k) * s t / (1 + (s - 1) t),  t = (x - k) / (xm - k)
    // with s = (xm - k) / (255 - k), which leaves the knee with slope 1 and
    // maps green's sensor full scale xm to 255. R/B past xm are clipped
    // there, as `white` does without the roll-off.
    const double knee = FastExposureKneeEffective(GetFastExposureConfig());
    const double xm = (255.0 - BlackLevel()) * e;
    const bool roll_off = knee > 0.0 && xm > 255.0;
    const double roll_s = roll_off ? (xm - knee) / (255.0 - knee) : 1.0;
    const auto roll = [&](double x, int linear) {
      if (!roll_off || x <= knee) return linear;
      const double t = (std::min)(1.0, (x - knee) / (xm - knee));
      return static_cast<int>(
          knee + (255.0 - knee) * t * roll_s / (1.0 + (roll_s - 1.0) * t) +
          0.5);
    };
    green_table_ = roll_off || black != std::floor(black) || g_scale != 1.0 ||
                   black_ > 0.0;
    // The WB LUT stays LINEAR (pedestal subtraction + WB gain + digital
    // exposure only): the canonical pipeline needs linear data for demosaic
    // and the CCM, so the encode/tone curve now runs post-CCM in
    // ApplyCcmTone(). (The NEON TBL path reads these same tables.)
    for (int i = 0; i < 256; ++i) {
      const double signal = i - BlackLevel();
      lut_b_[i] = static_cast<uchar>(roll(signal * bg * e, (std::min)(
          white, static_cast<int>(
                     cv::saturate_cast<uchar>(signal * bg * e)))));
      lut_g_[i] = static_cast<uchar>(roll(signal * e_g,
          green_table_ ? static_cast<int>(cv::saturate_cast<uchar>(signal * e_g))
                       : ExposeGreen((std::max)(0, i - static_cast<int>(black)), e_g_q7)));
      lut_r_[i] = static_cast<uchar>(roll(signal * rg * e, (std::min)(
          white, static_cast<int>(
                     cv::saturate_cast<uchar>(signal * rg * e)))));
      lut_b_i32_[i] = lut_b_[i];
      lut_g_i32_[i] = lut_g_[i];
      lut_r_i32_[i] = lut_r_[i];
    }
    lin_b_ = FitWbLinearColor(lut_b_, bg * e, black);
    lin_r_ = FitWbLinearColor(lut_r_, rg * e, black);
  }

#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
  static bool UseNeonWbLut() {
    // Cached A/B switch, same convention as the output-kernel switches.
    static const bool enabled =
        std::getenv("CYPERSTEREO_DISABLE_NEON_WB") == nullptr;
    return enabled;
  }

  // 256-entry LUT as four 64-byte TBL/TBX lookups per vector (A64-only
  // instructions). TBX leaves lanes whose adjusted index is out of [0,63]
  // untouched, so the four stages each translate exactly their quarter of
  // the value range; bit-exact vs the scalar loop. RK3588 A76: 1.08 ->
  // 0.98 ms for a 1280x1024 frame.
  struct NeonLut256 {
    uint8x16x4_t t0, t1, t2, t3;
    void Load(const uchar *lut) {
      t0 = vld1q_u8_x4(lut);
      t1 = vld1q_u8_x4(lut + 64);
      t2 = vld1q_u8_x4(lut + 128);
      t3 = vld1q_u8_x4(lut + 192);
    }
    // Four instantiations of the row kernel exceed GCC's inline budget; an
    // out-of-line call here reloads all 16 table registers per vector.
    __attribute__((always_inline)) inline uint8x16_t Apply(
        uint8x16_t idx) const {
      uint8x16_t r = vqtbl4q_u8(t0, idx);
      r = vqtbx4q_u8(r, t1, vsubq_u8(idx, vdupq_n_u8(64)));
      r = vqtbx4q_u8(r, t2, vsubq_u8(idx, vdupq_n_u8(128)));
      r = vqtbx4q_u8(r, t3, vsubq_u8(idx, vdupq_n_u8(192)));
      return r;
    }
  };

  struct NeonWbRowPlan {
    bool rggb;
    bool use_bayer_nr;
    bool use_neon_lut;
    BayerNrParams nr;
    NeonLut256 neon_b;
    NeonLut256 neon_r;
    // ExposeGreen() in lanes. Signals at or above green_clamp already map
    // to 255, and clamping them keeps s * green_q7 within u16.
    uint16_t green_q7;
    uint8_t green_clamp;
    // The highlight roll-off is not a multiply: green goes through its
    // table too (loaded only then).
    bool green_table;
    NeonLut256 neon_g;
    WbLinearColor lin_b;
    WbLinearColor lin_r;
    // BayerNR correction c + round_away((f - c) * strength / 256) as a
    // 16-entry table indexed by (f - c) & 15, valid when |f - c| <= 7.
    bool nr_table;
    uint8_t nr_delta[16];
  };

  static bool FastBayerNrTableEnabled() {
    static const bool enabled =
        !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_BAYER_NR_TABLE");
    return enabled;
  }

  void InitNeonWbRowPlan(bool rggb, bool use_bayer_nr,
                         const BayerNrParams &nr,
                         NeonWbRowPlan &plan) const {
    plan.rggb = rggb;
    plan.use_bayer_nr = use_bayer_nr;
    plan.use_neon_lut = UseNeonWbLut();
    plan.nr = nr;
    // Accepted neighbours differ from the centre by at most the threshold
    // T = base + (2 or 3), so f - c lies in [floor((4 - 4T) / 8),
    // floor((4T + 4) / 8)], within [-7, 7] for T <= 14. A strength <= 256
    // keeps c + delta between c and f, so the sum needs no saturation.
    plan.nr_table =
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
                    !nr.high_precision &&  // Table indexes rounded averages.
#endif
                    FastBayerNrTableEnabled() && nr.threshold_base >= 0 &&
                    nr.threshold_base + 3 <= 14 && nr.strength_q8 >= 0 &&
                    nr.strength_q8 <= 256 &&
                    (nr.threshold_signal_q8 == 2 ||
                     nr.threshold_signal_q8 == 3);
    for (int i = 0; i < 16; ++i) {
      const int product = (i < 8 ? i : i - 16) * nr.strength_q8;
      plan.nr_delta[i] = static_cast<uint8_t>(
          (product + (product < 0 ? 127 : 128)) >> 8);
    }
    plan.green_q7 = static_cast<uint16_t>(lut_exposure_q7_);
    plan.green_clamp = static_cast<uint8_t>((std::min)(
        255, (32576 + lut_exposure_q7_ - 1) / lut_exposure_q7_));
    plan.green_table = green_table_;
    const bool linear = FastWbLinearColorEnabled();
    plan.lin_b = linear ? lin_b_ : WbLinearColor();
    plan.lin_r = linear ? lin_r_ : WbLinearColor();
    if (plan.use_neon_lut) {
      plan.neon_b.Load(lut_b_);
      plan.neon_r.Load(lut_r_);
      if (plan.green_table) plan.neon_g.Load(lut_g_);
    }
  }

  // Shared arithmetic for interleaved Bayer output and the planar streaming
  // ring.  The template flag is resolved at compile time: both forms execute
  // the same BayerNR and LUT operations, but planar output stores the two CFA
  // phases directly instead of zipping them only for EA to LD2 them again.
  static bool UseNeonWbAsm() {
    static const bool enabled =
        !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_NEON_WB_ASM");
    return enabled;
  }

  // Unfiltered planar rows with the 256-entry LUT resident in v16-v31.
  // Through the row lambdas GCC reloads all sixteen table registers for
  // every 32 pixels; here a table is loaded once per row. kGreen 0 maps
  // green in the same pass; kGreen 2 runs a second pass with the green
  // table. Same TBL/TBX sequence as NeonLut256::Apply: byte-identical.
#define CYPERSTEREO_WB_LUT_TABLES                                        \
  "ld1 {v16.16b, v17.16b, v18.16b, v19.16b}, [%[lut]], #64\n\t"          \
  "ld1 {v20.16b, v21.16b, v22.16b, v23.16b}, [%[lut]], #64\n\t"          \
  "ld1 {v24.16b, v25.16b, v26.16b, v27.16b}, [%[lut]], #64\n\t"          \
  "ld1 {v28.16b, v29.16b, v30.16b, v31.16b}, [%[lut]]\n\t"               \
  "movi v4.16b, #64\n\t"
#define CYPERSTEREO_WB_LUT_APPLY(V)                                      \
  "tbl v2.16b, {v16.16b, v17.16b, v18.16b, v19.16b}, " V ".16b\n\t"      \
  "sub v3.16b, " V ".16b, v4.16b\n\t"                                    \
  "tbx v2.16b, {v20.16b, v21.16b, v22.16b, v23.16b}, v3.16b\n\t"         \
  "sub v3.16b, v3.16b, v4.16b\n\t"                                       \
  "tbx v2.16b, {v24.16b, v25.16b, v26.16b, v27.16b}, v3.16b\n\t"         \
  "sub v3.16b, v3.16b, v4.16b\n\t"                                       \
  "tbx v2.16b, {v28.16b, v29.16b, v30.16b, v31.16b}, v3.16b\n\t"
#define CYPERSTEREO_WB_CLOBBERS                                          \
  "v0", "v1", "v2", "v3", "v4", "v5", "v16", "v17", "v18", "v19", "v20",  \
      "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",      \
      "v30", "v31", "cc", "memory"
// Colour through the table, green = sat(raw - black), one pass.
#define CYPERSTEREO_WB_PASS_IDENTITY(C, G, GQ)                           \
  __asm__ volatile(                                                      \
      CYPERSTEREO_WB_LUT_TABLES                                          \
      "dup v5.16b, %w[black]\n\t"                                        \
      "1:\n\t"                                                           \
      "ld2 {v0.16b, v1.16b}, [%[src]], #32\n\t"                          \
      CYPERSTEREO_WB_LUT_APPLY(C)                                        \
      "uqsub " G ".16b, " G ".16b, v5.16b\n\t"                           \
      "str q2, [%[dst_a]], #16\n\t"                                      \
      "str " GQ ", [%[dst_b]], #16\n\t"                                  \
      "subs %[n], %[n], #1\n\t"                                          \
      "b.ne 1b\n\t"                                                      \
      : [src] "+r"(s), [n] "+r"(n), [dst_a] "+r"(da), [dst_b] "+r"(db),  \
        [lut] "+r"(lut)                                                  \
      : [black] "r"(black)                                               \
      : CYPERSTEREO_WB_CLOBBERS)
// One CFA phase through the resident table.
#define CYPERSTEREO_WB_PASS_TABLE(V)                                     \
  __asm__ volatile(                                                      \
      CYPERSTEREO_WB_LUT_TABLES                                          \
      "1:\n\t"                                                           \
      "ld2 {v0.16b, v1.16b}, [%[src]], #32\n\t"                          \
      CYPERSTEREO_WB_LUT_APPLY(V)                                        \
      "str q2, [%[dst_a]], #16\n\t"                                      \
      "subs %[n], %[n], #1\n\t"                                          \
      "b.ne 1b\n\t"                                                      \
      : [src] "+r"(s), [n] "+r"(n), [dst_a] "+r"(da), [lut] "+r"(lut)    \
      :                                                                  \
      : CYPERSTEREO_WB_CLOBBERS)
  static __attribute__((noinline)) void WbPlanarRowAsm(
      const uchar *src, int64_t blocks, uchar *dst_color, uchar *dst_green,
      const uint8_t *color_lut, const uint8_t *green_lut, bool color_odd) {
    // Only the identity green path reads the black; AR0234 (per-camera
    // black) always runs with a green table.
    const uint32_t black = static_cast<uint32_t>(IspBlackLevel());
    if (!green_lut) {
      const uchar *s = src;
      int64_t n = blocks;
      uchar *da = dst_color, *db = dst_green;
      const uint8_t *lut = color_lut;
      if (color_odd)
        CYPERSTEREO_WB_PASS_IDENTITY("v1", "v0", "q0");
      else
        CYPERSTEREO_WB_PASS_IDENTITY("v0", "v1", "q1");
      return;
    }
    {
      const uchar *s = src;
      int64_t n = blocks;
      uchar *da = dst_color;
      const uint8_t *lut = color_lut;
      if (color_odd)
        CYPERSTEREO_WB_PASS_TABLE("v1");
      else
        CYPERSTEREO_WB_PASS_TABLE("v0");
    }
    {
      const uchar *s = src;
      int64_t n = blocks;
      uchar *da = dst_green;
      const uint8_t *lut = green_lut;
      if (color_odd)
        CYPERSTEREO_WB_PASS_TABLE("v0");
      else
        CYPERSTEREO_WB_PASS_TABLE("v1");
    }
  }
#undef CYPERSTEREO_WB_PASS_TABLE
#undef CYPERSTEREO_WB_PASS_IDENTITY
#undef CYPERSTEREO_WB_CLOBBERS
#undef CYPERSTEREO_WB_LUT_APPLY
#undef CYPERSTEREO_WB_LUT_TABLES

  // Kept out of line: GCC otherwise partially inlines it into the streamed
  // front, which runs slower (A78AE front 2.07 -> 2.14 ms). The unfiltered
  // row lambdas are force-inlined: out of line in the exposed-green form,
  // every byte store forces a reload of all loop state through the closure.
  // Inlining the BayerNR lambdas as well slows the unfiltered path.
  // kGreen: 0 identity, 1 ExposeGreen() multiply, 2 green table.
  template <bool kPlanar, int kGreen>
  __attribute__((noinline)) void ApplyPreparedRowNeonImpl(
      const cv::Mat &raw, int y, uchar *dst_even, uchar *dst_odd,
      const NeonWbRowPlan &plan) const {
    const int width = raw.cols;
    const int height = raw.rows;
    const uchar *src = raw_rows_.Row(raw, y);
    const uchar *even_col =
        (y & 1) ? lut_g_ : (plan.rggb ? lut_r_ : lut_b_);
    const uchar *odd_col =
        (y & 1) ? (plan.rggb ? lut_b_ : lut_r_) : lut_g_;
    const bool even_is_green = (y & 1) != 0;
    const bool use_neon_lut = plan.use_neon_lut;
    const NeonLut256 &color_neon =
        (y & 1) ? (plan.rggb ? plan.neon_b : plan.neon_r)
                : (plan.rggb ? plan.neon_r : plan.neon_b);
    const WbLinearColor &color_lin =
        (y & 1) ? (plan.rggb ? plan.lin_b : plan.lin_r)
                : (plan.rggb ? plan.lin_r : plan.lin_b);
    const bool color_linear = use_neon_lut && color_lin.ok;
    const uint8x16_t lin_black8 = vdupq_n_u8(color_lin.black);
    const uint8x16_t lin_white8 = vdupq_n_u8(color_lin.white);
    const int16x8_t lin_m = vdupq_n_s16(color_lin.m);
    const uint16x8_t lin_gi = vdupq_n_u16(color_lin.gi);
    const auto map_color = [&](uint8x16_t values)
        __attribute__((always_inline)) {
      if (!color_linear) return color_neon.Apply(values);
      const uint8x16_t s = vqsubq_u8(values, lin_black8);
      const uint16x8_t s_lo = vmovl_u8(vget_low_u8(s));
      const uint16x8_t s_hi = vmovl_high_u8(s);
      const uint16x8_t lo = vmlaq_u16(
          vreinterpretq_u16_s16(
              vqrdmulhq_s16(vreinterpretq_s16_u16(s_lo), lin_m)),
          s_lo, lin_gi);
      const uint16x8_t hi = vmlaq_u16(
          vreinterpretq_u16_s16(
              vqrdmulhq_s16(vreinterpretq_s16_u16(s_hi), lin_m)),
          s_hi, lin_gi);
      return vminq_u8(vqmovn_high_u16(vqmovn_u16(lo), hi), lin_white8);
    };
    const uint8x16_t black8 =
        vdupq_n_u8(static_cast<unsigned char>(BlackLevel()));
    const uint16x8_t green_q7 = vdupq_n_u16(plan.green_q7);
    const uint8x16_t green_clamp8 = vdupq_n_u8(plan.green_clamp);
    const auto map_green = [&](uint8x16_t values)
        __attribute__((always_inline)) {
      if (kGreen == 2) return plan.neon_g.Apply(values);
      const uint8x16_t signal = vqsubq_u8(values, black8);
      if (kGreen == 0) return signal;
      const uint8x16_t clamped = vminq_u8(signal, green_clamp8);
      const uint16x8_t lo =
          vmulq_u16(vmovl_u8(vget_low_u8(clamped)), green_q7);
      const uint16x8_t hi = vmulq_u16(vmovl_high_u8(clamped), green_q7);
      return vqrshrn_high_n_u16(vqrshrn_n_u16(lo, 7), hi, 7);
    };
    const auto store_scalar = [&](int x, uchar value) {
      if (kPlanar)
        (x & 1 ? dst_odd : dst_even)[x >> 1] = value;
      else
        dst_even[x] = value;
    };
    const auto store_vector = [&](int x, uint8x16_t even_values,
                                  uint8x16_t odd_values)
        __attribute__((always_inline)) {
      if (kPlanar) {
        vst1q_u8(dst_even + (x >> 1), even_values);
        vst1q_u8(dst_odd + (x >> 1), odd_values);
      } else {
        vst1q_u8(dst_even + x, vzip1q_u8(even_values, odd_values));
        vst1q_u8(dst_even + x + 16,
                 vzip2q_u8(even_values, odd_values));
      }
    };
    const auto map_unfiltered = [&](int begin, int end)
        __attribute__((always_inline)) {
      int x = begin;
      if (use_neon_lut && (begin & 1) == 0) {
        if (color_linear) {
          for (; x + 32 <= end; x += 32) {
            uint8x16x2_t values = vld2q_u8(src + x);
            values.val[0] = even_is_green ? map_green(values.val[0])
                                          : map_color(values.val[0]);
            values.val[1] = even_is_green ? map_color(values.val[1])
                                          : map_green(values.val[1]);
            if (kPlanar)
              store_vector(x, values.val[0], values.val[1]);
            else
              vst2q_u8(dst_even + x, values);
          }
        } else if (kPlanar && kGreen != 1 && UseNeonWbAsm()) {
          const int64_t blocks = (end - x) >> 5;
          if (blocks > 0) {
            const bool color_odd = even_is_green;
            WbPlanarRowAsm(
                src + x, blocks, (color_odd ? dst_odd : dst_even) + (x >> 1),
                (color_odd ? dst_even : dst_odd) + (x >> 1),
                reinterpret_cast<const uint8_t *>(&color_neon),
                kGreen == 2 ? reinterpret_cast<const uint8_t *>(&plan.neon_g)
                            : nullptr,
                color_odd);
            x += static_cast<int>(blocks << 5);
          }
        }
        for (; x + 32 <= end; x += 32) {
          uint8x16x2_t values = vld2q_u8(src + x);
          values.val[0] = even_is_green
              ? map_green(values.val[0])
              : color_neon.Apply(values.val[0]);
          values.val[1] = even_is_green
              ? color_neon.Apply(values.val[1])
              : map_green(values.val[1]);
          if (kPlanar)
            store_vector(x, values.val[0], values.val[1]);
          else
            vst2q_u8(dst_even + x, values);
        }
      }
      for (; x < end; ++x)
        store_scalar(x, (x & 1 ? odd_col : even_col)[src[x]]);
    };

    if (!plan.use_bayer_nr || y < 2 || y >= height - 2) {
      map_unfiltered(0, width);
      return;
    }

    const uchar *up = raw_rows_.Row(raw, y - 2);
    const uchar *down = raw_rows_.Row(raw, y + 2);
    map_unfiltered(0, (std::min)(2, width));
    int x = 2;
    if (use_neon_lut) {
      const uint8x16_t threshold_base8 = vdupq_n_u8(
          static_cast<unsigned char>(plan.nr.threshold_base));
      const bool two_threshold_steps = plan.nr.threshold_signal_q8 == 2;
      const uint16x8_t round4_u16 = vdupq_n_u16(4);
      const int16x8_t strength_s16 =
          vdupq_n_s16(static_cast<short>(plan.nr.strength_q8));
      const int16x8_t zero_s16 = vdupq_n_s16(0);
      const int16x8_t pos_round_s16 = vdupq_n_s16(128);
      const int16x8_t neg_round_s16 = vdupq_n_s16(127);
      const bool nr_table = plan.nr_table;
      const uint8x16_t nr_delta = vld1q_u8(plan.nr_delta);
      const uint8x16_t four8 = vdupq_n_u8(4);
      const uint8x16_t mask15 = vdupq_n_u8(15);
      // Native u8 filter. The rounded threshold changes at exactly the same
      // signal values as ((signal*slope+128)>>8), avoiding a u16 widen.
      const auto filter16 = [&](int offset)
        __attribute__((always_inline)) {
        const uint8x16_t center = vld1q_u8(src + offset);
        const uint8x16_t signal = vqsubq_u8(center, black8);
        uint8x16_t threshold_extra;
        if (two_threshold_steps) {
          threshold_extra = vaddq_u8(
              vshrq_n_u8(vcgeq_u8(signal, vdupq_n_u8(64)), 7),
              vshrq_n_u8(vcgeq_u8(signal, vdupq_n_u8(192)), 7));
        } else {
          threshold_extra = vaddq_u8(
              vaddq_u8(
                  vshrq_n_u8(vcgeq_u8(signal, vdupq_n_u8(43)), 7),
                  vshrq_n_u8(vcgeq_u8(signal, vdupq_n_u8(128)), 7)),
              vshrq_n_u8(vcgeq_u8(signal, vdupq_n_u8(214)), 7));
        }
        const uint8x16_t threshold =
            vaddq_u8(threshold_base8, threshold_extra);
        const auto accepted = [&](uint8x16_t sample) {
          return vbslq_u8(vcleq_u8(vabdq_u8(sample, center), threshold),
                          sample, center);
        };
        const uint8x16_t left = accepted(vld1q_u8(src + offset - 2));
        const uint8x16_t right = accepted(vld1q_u8(src + offset + 2));
        const uint8x16_t above = accepted(vld1q_u8(up + offset));
        const uint8x16_t below = accepted(vld1q_u8(down + offset));
        if (nr_table) {
          // (4c + l + r + a + b + 4) >> 3 by a rounding narrow, then the
          // strength blend through the per-frame delta table.
          const uint16x8_t sum_lo = vmlal_u8(
              vaddq_u16(vaddl_u8(vget_low_u8(left), vget_low_u8(right)),
                        vaddl_u8(vget_low_u8(above), vget_low_u8(below))),
              vget_low_u8(center), vget_low_u8(four8));
          const uint16x8_t sum_hi = vmlal_high_u8(
              vaddq_u16(vaddl_high_u8(left, right),
                        vaddl_high_u8(above, below)),
              center, four8);
          const uint8x16_t filtered =
              vrshrn_high_n_u16(vrshrn_n_u16(sum_lo, 3), sum_hi, 3);
          return vaddq_u8(
              center,
              vqtbl1q_u8(nr_delta,
                         vandq_u8(vsubq_u8(filtered, center), mask15)));
        }
        const uint16x8_t center_lo = vmovl_u8(vget_low_u8(center));
        const uint16x8_t center_hi = vmovl_high_u8(center);
        uint16x8_t sum_lo = vshlq_n_u16(center_lo, 2);
        uint16x8_t sum_hi = vshlq_n_u16(center_hi, 2);
        sum_lo = vaddw_u8(sum_lo, vget_low_u8(left));
        sum_hi = vaddw_high_u8(sum_hi, left);
        sum_lo = vaddw_u8(sum_lo, vget_low_u8(right));
        sum_hi = vaddw_high_u8(sum_hi, right);
        sum_lo = vaddw_u8(sum_lo, vget_low_u8(above));
        sum_hi = vaddw_high_u8(sum_hi, above);
        sum_lo = vaddw_u8(sum_lo, vget_low_u8(below));
        sum_hi = vaddw_high_u8(sum_hi, below);
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
        if (plan.nr.high_precision) {
          const auto blend = [&](uint16x8_t sum, uint16x8_t c) {
            const int16x8_t residual =
                vreinterpretq_s16_u16(vsubq_u16(sum, vshlq_n_u16(c, 3)));
            const int16x8_t p = vmulq_s16(residual, strength_s16);
            // vrshr adds 1024. Subtract one for negative ties.
            const int16x8_t correction =
                vrshrq_n_s16(vaddq_s16(p, vshrq_n_s16(p, 15)), 11);
            return vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(c), correction));
          };
          return vcombine_u8(blend(sum_lo, center_lo), blend(sum_hi, center_hi));
        }
#endif
        const uint16x8_t filtered_lo =
            vshrq_n_u16(vaddq_u16(sum_lo, round4_u16), 3);
        const uint16x8_t filtered_hi =
            vshrq_n_u16(vaddq_u16(sum_hi, round4_u16), 3);
        int16x8_t product_lo = vmulq_s16(
            vreinterpretq_s16_u16(vsubq_u16(filtered_lo, center_lo)),
            strength_s16);
        int16x8_t product_hi = vmulq_s16(
            vreinterpretq_s16_u16(vsubq_u16(filtered_hi, center_hi)),
            strength_s16);
        const uint16x8_t negative_lo = vcltq_s16(product_lo, zero_s16);
        const uint16x8_t negative_hi = vcltq_s16(product_hi, zero_s16);
        product_lo = vshrq_n_s16(
            vaddq_s16(product_lo,
                      vbslq_s16(negative_lo, neg_round_s16,
                                pos_round_s16)),
            8);
        product_hi = vshrq_n_s16(
            vaddq_s16(product_hi,
                      vbslq_s16(negative_hi, neg_round_s16,
                                pos_round_s16)),
            8);
        return vcombine_u8(
            vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(center_lo),
                                   product_lo)),
            vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(center_hi),
                                   product_hi)));
      };
      const auto filter_and_store32 = [&](int offset)
        __attribute__((always_inline)) {
        const uint8x16_t filtered0 = filter16(offset);
        const uint8x16_t filtered1 = filter16(offset + 16);
        const uint8x16_t even_idx = vuzp1q_u8(filtered0, filtered1);
        const uint8x16_t odd_idx = vuzp2q_u8(filtered0, filtered1);
        const uint8x16_t even_values = even_is_green
            ? map_green(even_idx)
            : map_color(even_idx);
        const uint8x16_t odd_values = even_is_green
            ? map_color(odd_idx)
            : map_green(odd_idx);
        store_vector(offset, even_values, odd_values);
      };
      for (; x + 32 <= width - 2; x += 32) {
        filter_and_store32(x);
      }
      // The 1280-wide sensor mode otherwise leaves 28 BayerNR pixels per
      // row in the scalar tail.  Reprocess the final overlapping 32-pixel
      // block with identical vector arithmetic; the overlap writes the same
      // bytes and turns that hot scalar tail into one NEON iteration.
      if ((width & 1) == 0 && width >= 36 && x < width - 2) {
        filter_and_store32(width - 34);
        x = width - 2;
      }
    }
    if (!kPlanar) {
      FastBayerNrScalarTail(
          src, up, down, dst_even, x, width - 2, even_col, odd_col,
          static_cast<int>(BlackLevel()), plan.nr.threshold_base,
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
          plan.nr.threshold_signal_q8, plan.nr.strength_q8, plan.nr.high_precision);
#else
          plan.nr.threshold_signal_q8, plan.nr.strength_q8);
#endif
    }
    // Planar streaming is entered only for even W>=36 with the NEON LUT,
    // where the overlapping block above consumes the entire interior.
    CV_DbgAssert(!kPlanar || x >= width - 2);
    x = (std::max)(x, width - 2);
    for (; x < width; ++x)
      store_scalar(x, (x & 1 ? odd_col : even_col)[src[x]]);
  }

  // Materialized fallback: preserve the existing interleaved Bayer layout.
  void ApplyPreparedRowNeon(const cv::Mat &raw, int y, uchar *dst,
                            const NeonWbRowPlan &plan) const {
    if (plan.green_table && plan.use_neon_lut)
      ApplyPreparedRowNeonImpl<false, 2>(raw, y, dst, nullptr, plan);
    else if (plan.green_q7 == 128)
      ApplyPreparedRowNeonImpl<false, 0>(raw, y, dst, nullptr, plan);
    else
      ApplyPreparedRowNeonImpl<false, 1>(raw, y, dst, nullptr, plan);
  }

  // Streaming high-gain path: one half-width plane per CFA column phase.
  void ApplyPreparedRowPlanarNeon(const cv::Mat &raw, int y,
                                  uchar *dst_even, uchar *dst_odd,
                                  const NeonWbRowPlan &plan) const {
    CV_DbgAssert((raw.cols & 1) == 0 && raw.cols >= 36 &&
                 plan.use_neon_lut);
    if (plan.green_table)
      ApplyPreparedRowNeonImpl<true, 2>(raw, y, dst_even, dst_odd, plan);
    else if (plan.green_q7 == 128)
      ApplyPreparedRowNeonImpl<true, 0>(raw, y, dst_even, dst_odd, plan);
    else
      ApplyPreparedRowNeonImpl<true, 1>(raw, y, dst_even, dst_odd, plan);
  }

  void ApplyLutsNeon(cv::Mat &raw, BayerConversion bayer) {
    NeonLut256 lb, lg, lr;
    lb.Load(lut_b_);
    lg.Load(lut_g_);
    lr.Load(lut_r_);
    const int w = raw.cols;
    for (int y = 0; y < raw.rows; ++y) {
      uchar *p = raw.ptr<uchar>(y);
      const bool rggb = bayer == BayerConversion::kColorBayerBg2Bgr;
      const NeonLut256 &even_col = (y & 1) ? lg : (rggb ? lr : lb);
      const NeonLut256 &odd_col = (y & 1) ? (rggb ? lb : lr) : lg;
      const uchar *lut_even =
          (y & 1) ? lut_g_ : (rggb ? lut_r_ : lut_b_);
      const uchar *lut_odd =
          (y & 1) ? (rggb ? lut_b_ : lut_r_) : lut_g_;
      int x = 0;
      for (; x + 32 <= w; x += 32) {
        uint8x16x2_t v = vld2q_u8(p + x);
        v.val[0] = even_col.Apply(v.val[0]);
        v.val[1] = odd_col.Apply(v.val[1]);
        vst2q_u8(p + x, v);
      }
      for (; x + 1 < w; x += 2) {
        p[x] = lut_even[p[x]];
        p[x + 1] = lut_odd[p[x + 1]];
      }
      if (x < w) p[x] = lut_even[p[x]];
    }
  }
#endif

  // Subtract the same measured baseline in the WB estimator, pixel LUTs,
  // noise signal model, exposure meter and output normalization.
  double BlackLevel() const { return black_ > 0.0 ? black_ : IspBlackLevel(); }
  double black_ = 0.0;      // this camera's AR0234 corner black, 0 = none
  double black_avg_ = 0.0;
  static constexpr double kSmooth = 0.05;
  static constexpr int kEstStep = 8;
  static constexpr double kGainMin = 0.6;
  static constexpr double kGainMax = 2.6;
  static constexpr int kMeterBins = 240;  // RAW luma above the pedestal
  // Per-frame step toward the metered target: 90% settled in ~3 frames.
  static constexpr double kExposureSmooth = 0.5;
  uint32_t frame_idx_ = 0;
  double b_gain_ = -1.0;
  double r_gain_ = -1.0;
  double lut_bg_ = -1.0;
  double lut_rg_ = -1.0;
  int lut_exposure_q7_ = 128;
  double lut_g_scale_ = 1.0;
  double lut_black_ = -1.0;
  IspRawRows raw_rows_;
  bool green_table_ = false;  // lut_g_ is not ExposeGreen() (roll-off)
  bool display_exposure_ = false;
  double analog_gain_ = 0.0;
  double nr_gain_scale_ = 1.0;
  bool exposure_init_ = false;
  double exposure_ = 1.0;
  double exposure_log_ = 0.0;
  bool built_ = false;
  uchar lut_b_[256], lut_g_[256], lut_r_[256];
  WbLinearColor lin_b_, lin_r_;
  int32_t lut_b_i32_[256], lut_g_i32_[256], lut_r_i32_[256];
  std::vector<float> ratios_bg_, ratios_rg_;
};

// False color suppression (the standard ISP YUV-domain block; we have no
// optical low-pass filter, so detail near the CFA Nyquist limit aliases
// into chroma during demosaic and can only be detected + desaturated, never
// truly recovered). Two complementary mechanisms, each validated against a
// failure mode the other cannot handle:
//
// 1. Texture-gated residual suppression, for color moire on dense fine texture
//    (fan grilles, distant building windows). The artifact appears as
//    LOW-frequency red/blue bands (beat between texture period and pixel
//    grid). A wide stable chroma base is kept, while only the high-frequency
//    residual around it is attenuated. Band-pass luma texture energy gates the
//    correction; coherent local/wide colour protects genuine fabric and skin.
//
// 2. Shadow residual suppression, for chroma blotches on near-black regions
//    (motion-blurred fan blades at night: texture energy ~0.5, so gate 1
//    never fires there). At those signal levels chroma is demosaic/noise
//    artifact amplified asymmetrically by WB gains. The noisy residual fades
//    with luma, but the stable base colour remains intact.
//
// A final 3x3 chroma median mops up isolated speckle (hot pixels, demosaic
// outliers) in flat regions where neither gate fires. (Removal was tested:
// residual chroma HF energy rises 15-24% on every validation scene and
// isolated-speckle p99.9 jumps 3 -> 12 DN on the night scenes, so its
// ~0.5 ms stays.)
//
// 3. Luma + chroma noise reduction complements the gain-adaptive BayerNR
//    upstream. Both planes go
//    through a fast self-guided filter (He et al., box filters on a
//    subsampled stats grid, O(N)): smooths variation whose local variance
//    is well below eps and preserves higher-contrast structure. Luma gets
//    a light touch (grain halves on walls, edges kept); chroma tolerates a
//    stronger setting since real chroma varies slowly. Residual low-frequency
//    mottling under very high gain still requires temporal NR to remove safely.
//
// Performance: the requirement is <= 15 ms/frame on x86 with FOUR cameras
// processed in parallel threads. History on i7-7700HQ, 1280x1024, single
// thread: naive full-res implementation ~105 ms; restructured (half-res
// chroma, preallocated buffers) ~23 ms. On i7-7700HQ the latest live,
// same-binary A/B is post 9.54 ms (SSE) -> 9.00 ms (AVX2), with total ISP
// ~10.7-11.3 ms in the AVX2 run; 29.98 fps and zero image/IMU drops.
// Desktop load and missing SCHED_FIFO capability can add ~1 ms tail jitter,
// so compare 300-frame averages rather than individual frames. RK3588 uses
// the bit-exact NEON backend and, when configured with
// -DTARGET_BOARD=rk3588, pins the four workers to A76 cores CPU4-7.
// What changed relative to the 23 ms version, with quality re-validated on
// the same captures each step:
//
//  a. The full-res YCrCb round-trip is gone (was ~5 ms of cvtColor/split/
//     merge and 27 MB of traffic). Luma comes from BGR2GRAY (same BT.601
//     weights as YCrCb's Y), chroma from ONE half-res BGR->YCrCb.
//  b. Luma guided NR keeps the same math (self-guided, eps=20, ~12px
//     support) but runs its stats on a 1/4 grid and emits the per-pixel
//     linear coefficients a,b quantized to 12-bit fixed point on the
//     half grid; the final y' = a*y + b runs inside the fused output
//     loop. 12-bit keeps quantization error < 0.1 DN (8-bit coeffs showed
//     ~1 DN blocky error on flat walls).
//  c. Chroma NR switched from guided filter to gauss5 + median3 at half
//     res: chroma is heavily low-passed anyway and the measured output
//     difference vs the guided version was below the gate quantization
//     step, at ~1/4 the cost.
//  d. All gate arithmetic collapsed into one u8 fixed-point loop at
//     quarter res; the texture band-pass itself stays FULL resolution
//     (half/quarter-res band-pass reads ~45% lower energy and separates
//     grille from skin much worse); only the energy MAP is downsampled.
//  e. One fused SIMD output loop does luma MAC + chroma NN-upsample +
//     YCrCb->BGR and writes final BGR directly, replacing luma convertTo +
//     2x chroma resize + merge + full-res cvtColor. It dispatches to AVX2
//     on capable x86 (output kernel 2.738 -> 2.270 ms), explicit NEON on
//     ARM/RK3588, and the original universal-intrinsics fallback elsewhere.
//     Random full-frame verification: AVX2 and emulated A76/NEON each
//     differ from the scalar integer reference at 0 of 3,932,160 channels.
//  f. Three memory-traffic merges, each bit-identical or below the gate
//     quantization step: AbsDiffPool4 fuses the band-pass absdiff with its
//     4x4 pooling (0.75 -> 0.25 ms, no full-res hf plane); the guided
//     var/a/b arithmetic runs as one loop instead of six whole-plane cv::
//     ops (1.0 -> 0.55 ms); the chroma keep gate is read NN off the
//     quarter grid inside the SIMD loop, dropping its bilinear upsample.
//     Tested-and-REJECTED removals: the 3x3 chroma median (speckle p99.9
//     jumps 3 -> 12 DN on night scenes) and the gauss3 on the texture map
//     (no measurable speed gain; keeps the gate spatially stable).
//  g. ARM/RK3588 front-end: FusedFrontYCbCr420 produces y8 + raw half-res
//     Cr/Cb in one BGR pass, replacing BGR2GRAY + resize + BGR2YCrCb +
//     split, which are disproportionately slow in OpenCV 4.5.4's aarch64
//     kernels (5.67 -> 2.30 ms on an A76; x86 keeps the OpenCV path,
//     which is faster there). The WB LUT also gains a TBL/TBX NEON path
//     (1.08 -> 0.98 ms), bit-exact vs the scalar LUT loop.
//
// Metrics on the validation frames (night fan / dusk skin / day balcony),
// current SDK -> this version: fan-grille false color and dark-region
// blotches both remain fully suppressed (residual chroma energy 2.83 ->
// 2.92, still far below the 4.19 unsuppressed level); flat-wall noise
// sigma 0.409 -> 0.415 (unfiltered: 0.731); edge sharpness 247.5 -> 246.8
// (unfiltered: 257.5); skin tone preserved (chroma 5.58 -> 5.81 vs 6.65
// unfiltered -- slightly MORE color kept than before).

// One-pass |a-b| with 4x4 average pooling to the quarter grid. Replaces
// cv::absdiff (full-res write) + cv::resize INTER_AREA (full-res re-read):
// same output within rounding, one read of each input, no full-res
// intermediate (measured 0.75 -> 0.25 ms).
inline void AbsDiffPool4(const cv::Mat &y8, const cv::Mat &y_bl,
                         cv::Mat &out_q, cv::Mat &colsum) {
  const int W = y8.cols, qW = W / 4, qH = y8.rows / 4;
  out_q.create(qH, qW, CV_8U);
  colsum.create(1, W, CV_16U);
  ushort *cs = colsum.ptr<ushort>(0);
  for (int yq = 0; yq < qH; ++yq) {
    std::memset(cs, 0, W * sizeof(ushort));
    for (int r = 0; r < 4; ++r) {
      const uchar *pa = y8.ptr<uchar>(4 * yq + r);
      const uchar *pb = y_bl.ptr<uchar>(4 * yq + r);
      int x = 0;
#if CV_SIMD128
      for (; x + 16 <= W; x += 16) {
        cv::v_uint8x16 d =
            cv::v_absdiff(cv::v_load(pa + x), cv::v_load(pb + x));
        cv::v_uint16x8 d_lo, d_hi;
        cv::v_expand(d, d_lo, d_hi);
        cv::v_store(cs + x, cv::v_load(cs + x) + d_lo);
        cv::v_store(cs + x + 8, cv::v_load(cs + x + 8) + d_hi);
      }
#endif
      for (; x < W; ++x)
        cs[x] = static_cast<ushort>(cs[x] + std::abs(pa[x] - pb[x]));
    }
    uchar *po = out_q.ptr<uchar>(yq);
    for (int xq = 0; xq < qW; ++xq) {
      const int s =
          cs[4 * xq] + cs[4 * xq + 1] + cs[4 * xq + 2] + cs[4 * xq + 3];
      po[xq] = static_cast<uchar>((s + 8) >> 4);
    }
  }
}

// Fused front-end: ONE pass over the demosaiced BGR produces the full-res
// luma plane AND the half-res Cr/Cb planes (4:2:0, 2x2 box like INTER_AREA,
// chroma evaluated in the 2x2-SUM domain so there is no intermediate
// rounding). Replaces cvtColor(BGR2GRAY) + resize(INTER_AREA) +
// cvtColor(BGR2YCrCb) + split, i.e. four whole-plane walks of the 3.9 MB
// BGR image collapse into one.
//
// Same BT.601 arithmetic as OpenCV within +-1 DN (Q8 luma weights
// 77/150/29 vs OpenCV's Q14; chroma 183/1024 and 144/1024 in the 4x sum
// domain equal 0.7148/0.5625 vs 0.713/0.564); verified on real frames.
// Dispatch is per-architecture and runtime-switchable:
//  - ARM/RK3588: ON by default. OpenCV 4.5.4's aarch64 kernels for this
//    front measured 5.67 ms on an A76 (gray 2.20 + prep 3.34) vs 2.30 ms
//    fused -- a 3.4 ms/frame saving. Opt out: CYPERSTEREO_DISABLE_FUSED_FRONT.
//  - x86 AVX2: ON by default. The explicit BGR24 pshufb + Q14 AVX2 body is
//    bit-exact against OpenCV's gray + half-area + YCrCb chain and measured
//    1.71 -> 0.80 ms at 1280x1024 on the deployed i7-7700HQ. The older
//    universal-intrinsics body remains the non-AVX2 fallback. Opt out with
//    CYPERSTEREO_DISABLE_FUSED_FRONT for same-binary A/B.
inline bool UseFusedFront() {
#if defined(CYPERSTEREO_HAVE_NEON)
  static const bool enabled =
      std::getenv("CYPERSTEREO_DISABLE_FUSED_FRONT") == nullptr;
#elif defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  static const bool enabled = [] {
    if (std::getenv("CYPERSTEREO_DISABLE_FUSED_FRONT") != nullptr)
      return false;
#if defined(__GNUC__) || defined(__clang__)
    return !!__builtin_cpu_supports("avx2");
#else
    // MSVC consumers compile this header with /arch:AVX2 for Release.
    return true;
#endif
  }();
#else
  static const bool enabled =
      std::getenv("CYPERSTEREO_ENABLE_FUSED_FRONT") != nullptr;
#endif
  return enabled;
}

#if defined(CYPERSTEREO_HAVE_NEON)
// Explicit-NEON body of the fused front-end. Bit-exact vs the universal-
// intrinsics loop below (verified full-frame on the board: 0 differing
// pixels in Y/Cr/Cb), but 2.23 -> 1.44 ms on an A76: vmlal_u8 does the
// 8-bit luma MAC without the u8->u16 expand step, and vpaddlq_u8 does the
// horizontal 2x2-sum halves in one instruction.
inline void FusedFrontYCbCr420Neon(const cv::Mat &color, cv::Mat &y8,
                                   cv::Mat &cr_h, cv::Mat &cb_h) {
  const int width = color.cols;
  const int height = color.rows;
  const int half_width = width / 2;
  const int half_height = height / 2;
  y8.create(height, width, CV_8U);
  cr_h.create(half_height, half_width, CV_8U);
  cb_h.create(half_height, half_width, CV_8U);
  const uint8x8_t k29 = vdup_n_u8(29), k150 = vdup_n_u8(150),
                  k77 = vdup_n_u8(77);
  const uint16x8_t r128 = vdupq_n_u16(128);
  for (int yh = 0; yh < half_height; ++yh) {
    const uchar *row0 = color.ptr<uchar>(2 * yh);
    const uchar *row1 = color.ptr<uchar>(2 * yh + 1);
    uchar *yrow0 = y8.ptr<uchar>(2 * yh);
    uchar *yrow1 = y8.ptr<uchar>(2 * yh + 1);
    uchar *pcr = cr_h.ptr<uchar>(yh);
    uchar *pcb = cb_h.ptr<uchar>(yh);
    int xh = 0;
    for (; xh + 8 <= half_width; xh += 8) {
      const int x0 = xh << 1;
      const uint8x16x3_t v0 = vld3q_u8(row0 + 3 * x0);
      const uint8x16x3_t v1 = vld3q_u8(row1 + 3 * x0);
      const auto gray16 = [&](const uint8x16x3_t &v) {
        const uint16x8_t lo = vmlal_u8(
            vmlal_u8(vmlal_u8(r128, vget_low_u8(v.val[0]), k29),
                     vget_low_u8(v.val[1]), k150),
            vget_low_u8(v.val[2]), k77);
        const uint16x8_t hi = vmlal_u8(
            vmlal_u8(vmlal_u8(r128, vget_high_u8(v.val[0]), k29),
                     vget_high_u8(v.val[1]), k150),
            vget_high_u8(v.val[2]), k77);
        return vcombine_u8(vshrn_n_u16(lo, 8), vshrn_n_u16(hi, 8));
      };
      vst1q_u8(yrow0 + x0, gray16(v0));
      vst1q_u8(yrow1 + x0, gray16(v1));

      const uint16x8_t bsum =
          vaddq_u16(vpaddlq_u8(v0.val[0]), vpaddlq_u8(v1.val[0]));
      const uint16x8_t gsum =
          vaddq_u16(vpaddlq_u8(v0.val[1]), vpaddlq_u8(v1.val[1]));
      const uint16x8_t rsum =
          vaddq_u16(vpaddlq_u8(v0.val[2]), vpaddlq_u8(v1.val[2]));
      const auto ymac = [&](const uint16x4_t b, const uint16x4_t g,
                            const uint16x4_t r) {
        uint32x4_t s = vmull_n_u16(b, 29);
        s = vmlal_n_u16(s, g, 150);
        s = vmlal_n_u16(s, r, 77);
        return vshrq_n_u32(vaddq_u32(s, vdupq_n_u32(128)), 8);
      };
      const uint32x4_t ysum_lo =
          ymac(vget_low_u16(bsum), vget_low_u16(gsum), vget_low_u16(rsum));
      const uint32x4_t ysum_hi = ymac(vget_high_u16(bsum),
                                      vget_high_u16(gsum),
                                      vget_high_u16(rsum));
      const int32x4_t dcr_lo = vsubq_s32(
          vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(rsum))),
          vreinterpretq_s32_u32(ysum_lo));
      const int32x4_t dcr_hi = vsubq_s32(
          vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(rsum))),
          vreinterpretq_s32_u32(ysum_hi));
      const int32x4_t dcb_lo = vsubq_s32(
          vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(bsum))),
          vreinterpretq_s32_u32(ysum_lo));
      const int32x4_t dcb_hi = vsubq_s32(
          vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(bsum))),
          vreinterpretq_s32_u32(ysum_hi));
      const int32x4_t c128 = vdupq_n_s32(128);
      const int32x4_t rnd = vdupq_n_s32(512);
      const auto chroma = [&](const int32x4_t lo, const int32x4_t hi,
                              int coefficient) {
        const int32x4_t clo = vaddq_s32(
            c128,
            vshrq_n_s32(vaddq_s32(vmulq_n_s32(lo, coefficient), rnd), 10));
        const int32x4_t chi = vaddq_s32(
            c128,
            vshrq_n_s32(vaddq_s32(vmulq_n_s32(hi, coefficient), rnd), 10));
        return vqmovun_s16(vcombine_s16(vqmovn_s32(clo), vqmovn_s32(chi)));
      };
      vst1_u8(pcr + xh, chroma(dcr_lo, dcr_hi, 183));
      vst1_u8(pcb + xh, chroma(dcb_lo, dcb_hi, 144));
    }
    for (; xh < half_width; ++xh) {
      const int x0 = xh << 1;
      int bsum = 0, gsum = 0, rsum = 0;
      for (int row = 0; row < 2; ++row) {
        const uchar *src = row ? row1 : row0;
        uchar *ydst = row ? yrow1 : yrow0;
        for (int dx = 0; dx < 2; ++dx) {
          const int x = x0 + dx;
          const int b = src[3 * x];
          const int g = src[3 * x + 1];
          const int r = src[3 * x + 2];
          ydst[x] =
              static_cast<uchar>((29 * b + 150 * g + 77 * r + 128) >> 8);
          bsum += b;
          gsum += g;
          rsum += r;
        }
      }
      const int ysum = (29 * bsum + 150 * gsum + 77 * rsum + 128) >> 8;
      pcr[xh] = cv::saturate_cast<uchar>(
          128 + (((rsum - ysum) * 183 + 512) >> 10));
      pcb[xh] = cv::saturate_cast<uchar>(
          128 + (((bsum - ysum) * 144 + 512) >> 10));
    }
  }
}
#endif

#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
struct FastReconstructCoefficients16Neon {
  int16x8_t base[2];
  int16x8_t keep[2];
  int32x4_t base_delta[4];
};

// Prepare the quarter-grid coefficients once for the two half-grid rows that
// share them.  Keeping the base term in i32 avoids repeating four widening
// multiplies for the second row.
inline void FastPrepareReconstruct16Neon(
    const uchar *base_q, const uchar *keep_q, const int base_q7,
    FastReconstructCoefficients16Neon &coefficient) {
  const uint8x8_t base_q8 = vld1_u8(base_q);
  const uint8x8_t keep_q8 = vld1_u8(keep_q);
  const uint8x8x2_t base_repeated = vzip_u8(base_q8, base_q8);
  const uint8x8x2_t keep_repeated = vzip_u8(keep_q8, keep_q8);
  const uint8x16_t base8 =
      vcombine_u8(base_repeated.val[0], base_repeated.val[1]);
  const uint8x16_t keep8 =
      vcombine_u8(keep_repeated.val[0], keep_repeated.val[1]);
  coefficient.base[0] =
      vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(base8)));
  coefficient.base[1] =
      vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(base8)));
  coefficient.keep[0] =
      vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(keep8)));
  coefficient.keep[1] =
      vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(keep8)));
  const int16x8_t center = vdupq_n_s16(128);
  const int16x8_t centered0 = vsubq_s16(coefficient.base[0], center);
  const int16x8_t centered1 = vsubq_s16(coefficient.base[1], center);
  coefficient.base_delta[0] =
      vmull_n_s16(vget_low_s16(centered0), base_q7);
  coefficient.base_delta[1] =
      vmull_n_s16(vget_high_s16(centered0), base_q7);
  coefficient.base_delta[2] =
      vmull_n_s16(vget_low_s16(centered1), base_q7);
  coefficient.base_delta[3] =
      vmull_n_s16(vget_high_s16(centered1), base_q7);
}

inline int16x4_t FastRoundReconstruct4Neon(const int32x4_t value) {
  // vrshrn adds 64 before shifting.  Subtract one from negative lanes first
  // so ties round away from zero exactly like the scalar +/-64 expression.
  return vrshrn_n_s32(vaddq_s32(value, vshrq_n_s32(value, 31)), 7);
}

inline uint8x16_t FastReconstructChroma16Neon(
    const uchar *value, const FastReconstructCoefficients16Neon &coefficient) {
  const uint8x16_t value8 = vld1q_u8(value);
  const int16x8_t value0 =
      vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(value8)));
  const int16x8_t value1 =
      vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(value8)));
  const int16x8_t residual0 = vsubq_s16(value0, coefficient.base[0]);
  const int16x8_t residual1 = vsubq_s16(value1, coefficient.base[1]);
  const int32x4_t delta0 = vmlal_s16(
      coefficient.base_delta[0], vget_low_s16(residual0),
      vget_low_s16(coefficient.keep[0]));
  const int32x4_t delta1 = vmlal_s16(
      coefficient.base_delta[1], vget_high_s16(residual0),
      vget_high_s16(coefficient.keep[0]));
  const int32x4_t delta2 = vmlal_s16(
      coefficient.base_delta[2], vget_low_s16(residual1),
      vget_low_s16(coefficient.keep[1]));
  const int32x4_t delta3 = vmlal_s16(
      coefficient.base_delta[3], vget_high_s16(residual1),
      vget_high_s16(coefficient.keep[1]));
  const int16x8_t rounded0 = vcombine_s16(
      FastRoundReconstruct4Neon(delta0),
      FastRoundReconstruct4Neon(delta1));
  const int16x8_t rounded1 = vcombine_s16(
      FastRoundReconstruct4Neon(delta2),
      FastRoundReconstruct4Neon(delta3));
  const int16x8_t center = vdupq_n_s16(128);
  return vcombine_u8(vqmovun_s16(vaddq_s16(rounded0, center)),
                     vqmovun_s16(vaddq_s16(rounded1, center)));
}

inline void FastSort2U8Neon(uint8x16_t &lo, uint8x16_t &hi) {
  const uint8x16_t old_lo = lo;
  lo = vminq_u8(old_lo, hi);
  hi = vmaxq_u8(old_lo, hi);
}

inline uint8x16_t FastMedian9U8Neon(
    uint8x16_t a0, uint8x16_t a1, uint8x16_t a2,
    uint8x16_t b0, uint8x16_t b1, uint8x16_t b2,
    uint8x16_t c0, uint8x16_t c1, uint8x16_t c2) {
  FastSort2U8Neon(a0, a1);
  FastSort2U8Neon(a1, a2);
  FastSort2U8Neon(a0, a1);
  FastSort2U8Neon(b0, b1);
  FastSort2U8Neon(b1, b2);
  FastSort2U8Neon(b0, b1);
  FastSort2U8Neon(c0, c1);
  FastSort2U8Neon(c1, c2);
  FastSort2U8Neon(c0, c1);
  uint8x16_t low = vmaxq_u8(vmaxq_u8(a0, b0), c0);
  FastSort2U8Neon(a1, b1);
  FastSort2U8Neon(b1, c1);
  FastSort2U8Neon(a1, b1);
  uint8x16_t high = vminq_u8(vminq_u8(a2, b2), c2);
  FastSort2U8Neon(low, b1);
  FastSort2U8Neon(b1, high);
  FastSort2U8Neon(low, b1);
  return b1;
}

inline uchar FastMedian9U8Scalar(
    uchar a0, uchar a1, uchar a2, uchar b0, uchar b1, uchar b2,
    uchar c0, uchar c1, uchar c2) {
  const auto sort2 = [](uchar &lo, uchar &hi) {
    if (lo > hi) std::swap(lo, hi);
  };
  sort2(a0, a1); sort2(a1, a2); sort2(a0, a1);
  sort2(b0, b1); sort2(b1, b2); sort2(b0, b1);
  sort2(c0, c1); sort2(c1, c2); sort2(c0, c1);
  uchar low = (std::max)((std::max)(a0, b0), c0);
  sort2(a1, b1); sort2(b1, c1); sort2(a1, b1);
  uchar high = (std::min)((std::min)(a2, b2), c2);
  sort2(low, b1); sort2(b1, high); sort2(low, b1);
  return b1;
}

// Bit-exact median3 for one u8 plane.  OpenCV's documented replicate border
// is reproduced explicitly; the overlapping final vector only rewrites
// already-correct interior pixels and avoids a scalar right tail.
inline void FastMedian3U8Neon(const cv::Mat &source, cv::Mat &destination) {
  destination.create(source.size(), CV_8U);
  const int width = source.cols;
  const int height = source.rows;
  if (width < 18) {
    cv::medianBlur(source, destination, 3);
    return;
  }
  // source/destination can refer to caller-thread TLS Mats.  Resolve them
  // once and pass ordinary pointers into persistent worker threads so the
  // helpers never perform a TLS name lookup of their own.
  const cv::Mat *const median_source = &source;
  cv::Mat *const median_destination = &destination;
  FastParallelForRows(height, "median", [&](int y) {
    const uchar *row0 =
        median_source->ptr<uchar>((std::max)(y - 1, 0));
    const uchar *row1 = median_source->ptr<uchar>(y);
    const uchar *row2 =
        median_source->ptr<uchar>((std::min)(y + 1, height - 1));
    uchar *output = median_destination->ptr<uchar>(y);
    output[0] = FastMedian9U8Scalar(
        row0[0], row0[0], row0[1], row1[0], row1[0], row1[1],
        row2[0], row2[0], row2[1]);
    int x = 1;
    for (; x + 16 <= width - 1; x += 16) {
      vst1q_u8(output + x, FastMedian9U8Neon(
          vld1q_u8(row0 + x - 1), vld1q_u8(row0 + x),
          vld1q_u8(row0 + x + 1), vld1q_u8(row1 + x - 1),
          vld1q_u8(row1 + x), vld1q_u8(row1 + x + 1),
          vld1q_u8(row2 + x - 1), vld1q_u8(row2 + x),
          vld1q_u8(row2 + x + 1)));
    }
    if (x < width - 1) {
      x = width - 17;
      vst1q_u8(output + x, FastMedian9U8Neon(
          vld1q_u8(row0 + x - 1), vld1q_u8(row0 + x),
          vld1q_u8(row0 + x + 1), vld1q_u8(row1 + x - 1),
          vld1q_u8(row1 + x), vld1q_u8(row1 + x + 1),
          vld1q_u8(row2 + x - 1), vld1q_u8(row2 + x),
          vld1q_u8(row2 + x + 1)));
    }
    const int right = width - 1;
    output[right] = FastMedian9U8Scalar(
        row0[right - 1], row0[right], row0[right],
        row1[right - 1], row1[right], row1[right],
        row2[right - 1], row2[right], row2[right]);
  });
}
#endif

#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
// Exact x86 fused front-end. OpenCV's three operations use Q14 BT.601 and,
// for an exact 2x reduction, INTER_AREA is (sum4 + 2) >> 2 per B/G/R channel.
// Keeping those two rounding points makes all three output planes bit-exact;
// unlike the older Q8 universal body, this can therefore be enabled without
// any colour-quality delta.
struct FastFrontBgr16 {
  __m128i b, g, r;
};

CYPERSTEREO_AVX2_TARGET inline FastFrontBgr16 FastFrontLoadBgr16(
    const uchar *p) {
  const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
  const __m128i b =
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 16));
  const __m128i c =
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 32));
  const char z = static_cast<char>(-1);
  const __m128i mb0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, z, z, z, z, z, z,
                                     z, z, z, z);
  const __m128i mb1 = _mm_setr_epi8(z, z, z, z, z, z, 2, 5, 8, 11, 14, z,
                                     z, z, z, z);
  const __m128i mb2 = _mm_setr_epi8(z, z, z, z, z, z, z, z, z, z, z, 1, 4,
                                     7, 10, 13);
  const __m128i mg0 = _mm_setr_epi8(1, 4, 7, 10, 13, z, z, z, z, z, z, z, z,
                                     z, z, z);
  const __m128i mg1 = _mm_setr_epi8(z, z, z, z, z, 0, 3, 6, 9, 12, 15, z, z,
                                     z, z, z);
  const __m128i mg2 = _mm_setr_epi8(z, z, z, z, z, z, z, z, z, z, z, 2, 5,
                                     8, 11, 14);
  const __m128i mr0 = _mm_setr_epi8(2, 5, 8, 11, 14, z, z, z, z, z, z, z, z,
                                     z, z, z);
  const __m128i mr1 = _mm_setr_epi8(z, z, z, z, z, 1, 4, 7, 10, 13, z, z, z,
                                     z, z, z);
  const __m128i mr2 = _mm_setr_epi8(z, z, z, z, z, z, z, z, z, z, 0, 3, 6,
                                     9, 12, 15);
  FastFrontBgr16 out;
  out.b = _mm_or_si128(_mm_shuffle_epi8(a, mb0),
                       _mm_or_si128(_mm_shuffle_epi8(b, mb1),
                                    _mm_shuffle_epi8(c, mb2)));
  out.g = _mm_or_si128(_mm_shuffle_epi8(a, mg0),
                       _mm_or_si128(_mm_shuffle_epi8(b, mg1),
                                    _mm_shuffle_epi8(c, mg2)));
  out.r = _mm_or_si128(_mm_shuffle_epi8(a, mr0),
                       _mm_or_si128(_mm_shuffle_epi8(b, mr1),
                                    _mm_shuffle_epi8(c, mr2)));
  return out;
}

CYPERSTEREO_AVX2_TARGET inline void FastFrontGrayQ14(
    const FastFrontBgr16 &v, __m256i &y_lo, __m256i &y_hi) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i b = _mm256_cvtepu8_epi16(v.b);
  const __m256i g = _mm256_cvtepu8_epi16(v.g);
  const __m256i r = _mm256_cvtepu8_epi16(v.r);
  const __m256i kbg = _mm256_set1_epi32((9617 << 16) | 1868);
  const __m256i kr = _mm256_set1_epi32(4899);
  const __m256i round = _mm256_set1_epi32(8192);
  y_lo = _mm256_srai_epi32(
      _mm256_add_epi32(
          round,
          _mm256_add_epi32(
              _mm256_madd_epi16(_mm256_unpacklo_epi16(b, g), kbg),
              _mm256_madd_epi16(_mm256_unpacklo_epi16(r, zero), kr))),
      14);
  y_hi = _mm256_srai_epi32(
      _mm256_add_epi32(
          round,
          _mm256_add_epi32(
              _mm256_madd_epi16(_mm256_unpackhi_epi16(b, g), kbg),
              _mm256_madd_epi16(_mm256_unpackhi_epi16(r, zero), kr))),
      14);
}

CYPERSTEREO_AVX2_TARGET inline __m128i FastFrontPack16(
    const __m256i lo, const __m256i hi) {
  const __m256i p16 = _mm256_packs_epi32(lo, hi);
  return _mm_packus_epi16(_mm256_castsi256_si128(p16),
                          _mm256_extracti128_si256(p16, 1));
}

CYPERSTEREO_AVX2_TARGET inline __m128i FastFrontAverage2x2(
    const __m128i row0, const __m128i row1) {
  const __m128i ones = _mm_set1_epi16(0x0101);
  __m128i s = _mm_add_epi16(_mm_maddubs_epi16(row0, ones),
                            _mm_maddubs_epi16(row1, ones));
  s = _mm_srli_epi16(_mm_add_epi16(s, _mm_set1_epi16(2)), 2);
  return _mm_packus_epi16(s, _mm_setzero_si128());
}

CYPERSTEREO_AVX2_TARGET inline void FastFrontChromaQ14(
    const FastFrontBgr16 &v, __m128i &cr8, __m128i &cb8) {
  __m256i ylo, yhi;
  FastFrontGrayQ14(v, ylo, yhi);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i r = _mm256_cvtepu8_epi16(v.r);
  const __m256i b = _mm256_cvtepu8_epi16(v.b);
  const __m256i one = _mm256_set1_epi32(1);
  const __m256i rlo =
      _mm256_madd_epi16(_mm256_unpacklo_epi16(r, zero), one);
  const __m256i rhi =
      _mm256_madd_epi16(_mm256_unpackhi_epi16(r, zero), one);
  const __m256i blo =
      _mm256_madd_epi16(_mm256_unpacklo_epi16(b, zero), one);
  const __m256i bhi =
      _mm256_madd_epi16(_mm256_unpackhi_epi16(b, zero), one);
  const __m256i delta = _mm256_set1_epi32((128 << 14) + 8192);
  const __m256i crlo = _mm256_srai_epi32(
      _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(rlo, ylo),
                                          _mm256_set1_epi32(11682)),
                       delta),
      14);
  const __m256i crhi = _mm256_srai_epi32(
      _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(rhi, yhi),
                                          _mm256_set1_epi32(11682)),
                       delta),
      14);
  const __m256i cblo = _mm256_srai_epi32(
      _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(blo, ylo),
                                          _mm256_set1_epi32(9241)),
                       delta),
      14);
  const __m256i cbhi = _mm256_srai_epi32(
      _mm256_add_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(bhi, yhi),
                                          _mm256_set1_epi32(9241)),
                       delta),
      14);
  cr8 = FastFrontPack16(crlo, crhi);
  cb8 = FastFrontPack16(cblo, cbhi);
}

CYPERSTEREO_AVX2_TARGET inline void FusedFrontYCbCr420Avx2(
    const cv::Mat &color, cv::Mat &y8, cv::Mat &cr_h, cv::Mat &cb_h) {
  const int width = color.cols;
  const int height = color.rows;
  const int half_width = width / 2;
  const int half_height = height / 2;
  y8.create(height, width, CV_8U);
  cr_h.create(half_height, half_width, CV_8U);
  cb_h.create(half_height, half_width, CV_8U);
  for (int yh = 0; yh < half_height; ++yh) {
    const uchar *row0 = color.ptr<uchar>(2 * yh);
    const uchar *row1 = color.ptr<uchar>(2 * yh + 1);
    uchar *yrow0 = y8.ptr<uchar>(2 * yh);
    uchar *yrow1 = y8.ptr<uchar>(2 * yh + 1);
    uchar *pcr = cr_h.ptr<uchar>(yh);
    uchar *pcb = cb_h.ptr<uchar>(yh);
    int x = 0;
    for (; x + 32 <= width; x += 32) {
      const FastFrontBgr16 a0 = FastFrontLoadBgr16(row0 + 3 * x);
      const FastFrontBgr16 a1 = FastFrontLoadBgr16(row0 + 3 * (x + 16));
      const FastFrontBgr16 b0 = FastFrontLoadBgr16(row1 + 3 * x);
      const FastFrontBgr16 b1 = FastFrontLoadBgr16(row1 + 3 * (x + 16));
      __m256i ya0l, ya0h, ya1l, ya1h, yb0l, yb0h, yb1l, yb1h;
      FastFrontGrayQ14(a0, ya0l, ya0h);
      FastFrontGrayQ14(a1, ya1l, ya1h);
      FastFrontGrayQ14(b0, yb0l, yb0h);
      FastFrontGrayQ14(b1, yb1l, yb1h);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(yrow0 + x),
                       FastFrontPack16(ya0l, ya0h));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(yrow0 + x + 16),
                       FastFrontPack16(ya1l, ya1h));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(yrow1 + x),
                       FastFrontPack16(yb0l, yb0h));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(yrow1 + x + 16),
                       FastFrontPack16(yb1l, yb1h));
      FastFrontBgr16 half;
      half.b = _mm_unpacklo_epi64(FastFrontAverage2x2(a0.b, b0.b),
                                  FastFrontAverage2x2(a1.b, b1.b));
      half.g = _mm_unpacklo_epi64(FastFrontAverage2x2(a0.g, b0.g),
                                  FastFrontAverage2x2(a1.g, b1.g));
      half.r = _mm_unpacklo_epi64(FastFrontAverage2x2(a0.r, b0.r),
                                  FastFrontAverage2x2(a1.r, b1.r));
      __m128i cr, cb;
      FastFrontChromaQ14(half, cr, cb);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(pcr + x / 2), cr);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(pcb + x / 2), cb);
    }
    // 752-wide MT9 modes end with exactly this 16-pixel vector tail.
    if (x + 16 <= width) {
      const FastFrontBgr16 a = FastFrontLoadBgr16(row0 + 3 * x);
      const FastFrontBgr16 b = FastFrontLoadBgr16(row1 + 3 * x);
      __m256i yal, yah, ybl, ybh;
      FastFrontGrayQ14(a, yal, yah);
      FastFrontGrayQ14(b, ybl, ybh);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(yrow0 + x),
                       FastFrontPack16(yal, yah));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(yrow1 + x),
                       FastFrontPack16(ybl, ybh));
      FastFrontBgr16 half;
      half.b = FastFrontAverage2x2(a.b, b.b);
      half.g = FastFrontAverage2x2(a.g, b.g);
      half.r = FastFrontAverage2x2(a.r, b.r);
      __m128i cr, cb;
      FastFrontChromaQ14(half, cr, cb);
      _mm_storel_epi64(reinterpret_cast<__m128i *>(pcr + x / 2), cr);
      _mm_storel_epi64(reinterpret_cast<__m128i *>(pcb + x / 2), cb);
      x += 16;
    }
    // Generic even-width safety tail. Fast ISP pads normal camera modes to
    // a multiple of four, so this is only for unusual external callers.
    for (; x < width; x += 2) {
      int bs = 0, gs = 0, rs = 0;
      for (int row = 0; row < 2; ++row) {
        const uchar *src = row ? row1 : row0;
        uchar *dst = row ? yrow1 : yrow0;
        for (int dx = 0; dx < 2; ++dx) {
          const int xx = x + dx;
          const int bb = src[3 * xx];
          const int gg = src[3 * xx + 1];
          const int rr = src[3 * xx + 2];
          dst[xx] = static_cast<uchar>(
              (1868 * bb + 9617 * gg + 4899 * rr + 8192) >> 14);
          bs += bb;
          gs += gg;
          rs += rr;
        }
      }
      const int bb = (bs + 2) >> 2;
      const int gg = (gs + 2) >> 2;
      const int rr = (rs + 2) >> 2;
      const int yy = (1868 * bb + 9617 * gg + 4899 * rr + 8192) >> 14;
      pcr[x / 2] = cv::saturate_cast<uchar>(
          ((rr - yy) * 11682 + (128 << 14) + 8192) >> 14);
      pcb[x / 2] = cv::saturate_cast<uchar>(
          ((bb - yy) * 9241 + (128 << 14) + 8192) >> 14);
    }
  }
}

// Fast-only fused EA demosaic + Y/Cr/Cb front-end for the primary BGGR
// sensor phase (COLOR_BayerRG2BGR_EA).  The demosaiced BGR image has no
// other consumer on this path: the final output kernel reconstructs BGR
// after luma/chroma NR and shared-luminance gamma.  Keeping the three EA
// planes in registers avoids a 3.9 MB BGR write/read at 1280x1024.
//
// Unlike the older ARM Q8 front-end below, Windows OpenCV 3.4.16 uses Q14
// BT.601 and rounds the 2x2 BGR area average before YCrCb conversion.  Those
// two rounding points are preserved here.  Random full-range comparisons at
// 1280x1024, 1280x996, 752x480 and small boundary-heavy frames therefore
// produce zero differing Y/Cr/Cb samples against cvtColor(EA)+FusedFront.
struct FastEaPlanar32 {
  __m256i b, g, r;
};

CYPERSTEREO_AVX2_TARGET inline __m256i FastEaAbsDiffU8(__m256i a,
                                                       __m256i b) {
  return _mm256_sub_epi8(_mm256_max_epu8(a, b), _mm256_min_epu8(a, b));
}

CYPERSTEREO_AVX2_TARGET inline __m256i FastEaCmpGtU8(__m256i a,
                                                     __m256i b) {
  const __m256i bias = _mm256_set1_epi8(static_cast<char>(0x80));
  return _mm256_cmpgt_epi8(_mm256_xor_si256(a, bias),
                           _mm256_xor_si256(b, bias));
}

CYPERSTEREO_AVX2_TARGET inline __m256i FastEaPackU16x32(__m256i lo,
                                                        __m256i hi) {
  // packus is lane-local: [lo0..7,hi0..7 | lo8..15,hi8..15].
  // Reorder 64-bit groups back to the original 0..31 pixel order.
  return _mm256_permute4x64_epi64(_mm256_packus_epi16(lo, hi), 0xd8);
}

CYPERSTEREO_AVX2_TARGET inline __m256i FastEaAverage4U8(
    __m256i a, __m256i b, __m256i c, __m256i d) {
  const __m128i al = _mm256_castsi256_si128(a);
  const __m128i ah = _mm256_extracti128_si256(a, 1);
  const __m128i bl = _mm256_castsi256_si128(b);
  const __m128i bh = _mm256_extracti128_si256(b, 1);
  const __m128i cl = _mm256_castsi256_si128(c);
  const __m128i ch = _mm256_extracti128_si256(c, 1);
  const __m128i dl = _mm256_castsi256_si128(d);
  const __m128i dh = _mm256_extracti128_si256(d, 1);
  __m256i lo = _mm256_add_epi16(_mm256_cvtepu8_epi16(al),
                                 _mm256_cvtepu8_epi16(bl));
  lo = _mm256_add_epi16(lo, _mm256_cvtepu8_epi16(cl));
  lo = _mm256_add_epi16(lo, _mm256_cvtepu8_epi16(dl));
  __m256i hi = _mm256_add_epi16(_mm256_cvtepu8_epi16(ah),
                                 _mm256_cvtepu8_epi16(bh));
  hi = _mm256_add_epi16(hi, _mm256_cvtepu8_epi16(ch));
  hi = _mm256_add_epi16(hi, _mm256_cvtepu8_epi16(dh));
  const __m256i two = _mm256_set1_epi16(2);
  lo = _mm256_srli_epi16(_mm256_add_epi16(lo, two), 2);
  hi = _mm256_srli_epi16(_mm256_add_epi16(hi, two), 2);
  return FastEaPackU16x32(lo, hi);
}

// x0 is even and covers 32 interior output columns.  Primary BGGR means
// even rows are B G and odd rows are G R.
CYPERSTEREO_AVX2_TARGET inline FastEaPlanar32 FastEaDemosaicRow32(
    const uchar *up, const uchar *cc, const uchar *dn, bool odd_row,
    int x0) {
  const __m256i center = _mm256_loadu_si256(
      reinterpret_cast<const __m256i *>(cc + x0));
  const __m256i left = _mm256_loadu_si256(
      reinterpret_cast<const __m256i *>(cc + x0 - 1));
  const __m256i right = _mm256_loadu_si256(
      reinterpret_cast<const __m256i *>(cc + x0 + 1));
  const __m256i above = _mm256_loadu_si256(
      reinterpret_cast<const __m256i *>(up + x0));
  const __m256i below = _mm256_loadu_si256(
      reinterpret_cast<const __m256i *>(dn + x0));
  const __m256i above_left = _mm256_loadu_si256(
      reinterpret_cast<const __m256i *>(up + x0 - 1));
  const __m256i above_right = _mm256_loadu_si256(
      reinterpret_cast<const __m256i *>(up + x0 + 1));
  const __m256i below_left = _mm256_loadu_si256(
      reinterpret_cast<const __m256i *>(dn + x0 - 1));
  const __m256i below_right = _mm256_loadu_si256(
      reinterpret_cast<const __m256i *>(dn + x0 + 1));
  const __m256i horizontal = _mm256_avg_epu8(left, right);
  const __m256i vertical = _mm256_avg_epu8(above, below);
  const __m256i green = _mm256_blendv_epi8(
      horizontal, vertical,
      FastEaCmpGtU8(FastEaAbsDiffU8(left, right),
                    FastEaAbsDiffU8(above, below)));
  const __m256i diagonal = FastEaAverage4U8(
      above_left, above_right, below_left, below_right);
  const __m256i odd = _mm256_set1_epi16(static_cast<short>(0xff00));
  FastEaPlanar32 out;
  if (!odd_row) {  // B G row
    out.b = _mm256_blendv_epi8(center, horizontal, odd);
    out.g = _mm256_blendv_epi8(green, center, odd);
    out.r = _mm256_blendv_epi8(diagonal, vertical, odd);
  } else {             // G R row
    out.b = _mm256_blendv_epi8(vertical, diagonal, odd);
    out.g = _mm256_blendv_epi8(center, green, odd);
    out.r = _mm256_blendv_epi8(horizontal, center, odd);
  }
  return out;
}

CYPERSTEREO_AVX2_TARGET inline __m256i FastEaGray32(
    const FastEaPlanar32 &p) {
  FastFrontBgr16 lo, hi;
  lo.b = _mm256_castsi256_si128(p.b);
  lo.g = _mm256_castsi256_si128(p.g);
  lo.r = _mm256_castsi256_si128(p.r);
  hi.b = _mm256_extracti128_si256(p.b, 1);
  hi.g = _mm256_extracti128_si256(p.g, 1);
  hi.r = _mm256_extracti128_si256(p.r, 1);
  __m256i y0l, y0h, y1l, y1h;
  FastFrontGrayQ14(lo, y0l, y0h);
  FastFrontGrayQ14(hi, y1l, y1h);
  return _mm256_inserti128_si256(
      _mm256_castsi128_si256(FastFrontPack16(y0l, y0h)),
      FastFrontPack16(y1l, y1h), 1);
}

CYPERSTEREO_AVX2_TARGET inline __m128i FastEaAverage2x2(
    __m256i row0, __m256i row1) {
  const __m256i ones = _mm256_set1_epi16(0x0101);
  __m256i sum = _mm256_add_epi16(
      _mm256_maddubs_epi16(row0, ones),
      _mm256_maddubs_epi16(row1, ones));
  sum = _mm256_srli_epi16(
      _mm256_add_epi16(sum, _mm256_set1_epi16(2)), 2);
  return _mm_packus_epi16(_mm256_castsi256_si128(sum),
                          _mm256_extracti128_si256(sum, 1));
}

CYPERSTEREO_AVX2_TARGET inline void FastEaDemosaicPixel(
    const uchar *up, const uchar *cc, const uchar *dn, int y, int x,
    int &B, int &G, int &R) {
  const auto ea_green = [&] {
    const int horizontal =
        std::abs(static_cast<int>(cc[x - 1]) - cc[x + 1]);
    const int vertical =
        std::abs(static_cast<int>(dn[x]) - up[x]);
    return (horizontal > vertical ? dn[x] + up[x] + 1
                                  : cc[x - 1] + cc[x + 1] + 1) >> 1;
  };
  if ((y & 1) == 0) {
    if ((x & 1) == 0) {
      B = cc[x];
      G = ea_green();
      R = (up[x - 1] + up[x + 1] + dn[x - 1] + dn[x + 1] + 2) >> 2;
    } else {
      G = cc[x];
      B = (cc[x - 1] + cc[x + 1] + 1) >> 1;
      R = (up[x] + dn[x] + 1) >> 1;
    }
  } else {
    if ((x & 1) == 0) {
      G = cc[x];
      R = (cc[x - 1] + cc[x + 1] + 1) >> 1;
      B = (up[x] + dn[x] + 1) >> 1;
    } else {
      R = cc[x];
      G = ea_green();
      B = (up[x - 1] + up[x + 1] + dn[x - 1] + dn[x + 1] + 2) >> 2;
    }
  }
}

// `ensure(r)` must make rows [0, r] available before `row(r)` is read; rows
// are consumed top to bottom and never more than three rows behind r.
template <class EnsureRows, class RowPtr>
CYPERSTEREO_AVX2_TARGET inline void FusedDemosaicFrontAvx2Rows(
    int width, int height, bool swap_red_blue, EnsureRows ensure,
    RowPtr row, cv::Mat &y8, cv::Mat &cr_h, cv::Mat &cb_h) {
  const int half_width = width / 2;
  const int half_height = height / 2;
  y8.create(height, width, CV_8U);
  cr_h.create(half_height, half_width, CV_8U);
  cb_h.create(half_height, half_width, CV_8U);

  const auto pixel = [&](int y, int x, int &B, int &G, int &R) {
    y = (std::max)(1, (std::min)(y, height - 2));
    x = (std::max)(1, (std::min)(x, width - 2));
    FastEaDemosaicPixel(row(y - 1), row(y), row(y + 1), y, x, B, G, R);
    if (swap_red_blue) std::swap(B, R);
  };
  const auto scalar_block = [&](int yh, int xh) {
    int bsum = 0, gsum = 0, rsum = 0;
    for (int dy = 0; dy < 2; ++dy) {
      const int y = 2 * yh + dy;
      uchar *ydst = y8.ptr<uchar>(y);
      for (int dx = 0; dx < 2; ++dx) {
        const int x = 2 * xh + dx;
        int B, G, R;
        pixel(y, x, B, G, R);
        ydst[x] = static_cast<uchar>(
            (1868 * B + 9617 * G + 4899 * R + 8192) >> 14);
        bsum += B;
        gsum += G;
        rsum += R;
      }
    }
    const int B = (bsum + 2) >> 2;
    const int G = (gsum + 2) >> 2;
    const int R = (rsum + 2) >> 2;
    const int Y = (1868 * B + 9617 * G + 4899 * R + 8192) >> 14;
    cr_h.ptr<uchar>(yh)[xh] = cv::saturate_cast<uchar>(
        ((R - Y) * 11682 + (128 << 14) + 8192) >> 14);
    cb_h.ptr<uchar>(yh)[xh] = cv::saturate_cast<uchar>(
        ((B - Y) * 9241 + (128 << 14) + 8192) >> 14);
  };

  const int last_vector_x = width - 34;
  for (int yh = 0; yh < half_height; ++yh) {
    const int y0 = 2 * yh;
    const int y1 = y0 + 1;
    ensure((std::min)(y1 + 1, height - 1));
    uchar *yrow0 = y8.ptr<uchar>(y0);
    uchar *yrow1 = y8.ptr<uchar>(y1);
    uchar *pcr = cr_h.ptr<uchar>(yh);
    uchar *pcb = cb_h.ptr<uchar>(yh);
    if (width >= 36) {
      const bool top = y0 == 0;
      const bool bottom = y1 == height - 1;
      const uchar *r_up = top ? nullptr : row(y0 - 1);
      const uchar *r0 = row(y0);
      const uchar *r1 = row(y1);
      const uchar *r_dn = bottom ? nullptr : row(y1 + 1);
      int x = 2;
      for (;;) {
        FastEaPlanar32 p0, p1;
        if (top) {
          p1 = FastEaDemosaicRow32(r0, r1, r_dn, true, x);
          p0 = p1;  // OpenCV demosaiced row0 := row1.
        } else if (bottom) {
          p0 = FastEaDemosaicRow32(r_up, r0, r1, false, x);
          p1 = p0;  // OpenCV demosaiced last row := preceding row.
        } else {
          p0 = FastEaDemosaicRow32(r_up, r0, r1, false, x);
          p1 = FastEaDemosaicRow32(r0, r1, r_dn, true, x);
        }
        if (swap_red_blue) {
          std::swap(p0.b, p0.r);
          std::swap(p1.b, p1.r);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(yrow0 + x),
                            FastEaGray32(p0));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(yrow1 + x),
                            FastEaGray32(p1));
        FastFrontBgr16 half;
        half.b = FastEaAverage2x2(p0.b, p1.b);
        half.g = FastEaAverage2x2(p0.g, p1.g);
        half.r = FastEaAverage2x2(p0.r, p1.r);
        __m128i cr, cb;
        FastFrontChromaQ14(half, cr, cb);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(pcr + x / 2), cr);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(pcb + x / 2), cb);
        if (x == last_vector_x) break;
        x += 32;
        if (x > last_vector_x) x = last_vector_x;
      }
      // The vector body covers columns 2..width-3.  Reproduce OpenCV's
      // demosaiced column replication in the first and last 2x2 blocks.
      scalar_block(yh, 0);
      scalar_block(yh, half_width - 1);
    } else {
      // Safety path for tiny external test images.  Camera modes never use
      // this branch, but it keeps every neighbour load in bounds.
      for (int xh = 0; xh < half_width; ++xh) scalar_block(yh, xh);
    }
  }
}

CYPERSTEREO_AVX2_TARGET inline void FusedDemosaicFrontAvx2(
    const cv::Mat &raw, cv::Mat &y8, cv::Mat &cr_h, cv::Mat &cb_h,
    BayerConversion bayer = BayerConversion::kColorBayerRg2Bgr) {
  CV_Assert(raw.type() == CV_8U && (raw.cols & 1) == 0 &&
            (raw.rows & 1) == 0 && raw.cols >= 4 && raw.rows >= 4);
  // EA interpolation is symmetric in red/blue, so the opposite CFA phase is
  // the B-G/G-R reconstruction with its red and blue planes exchanged.
  FusedDemosaicFrontAvx2Rows(
      raw.cols, raw.rows, bayer == BayerConversion::kColorBayerBg2Bgr,
      [](int) {}, [&raw](int r) { return raw.ptr<uchar>(r); },
      y8, cr_h, cb_h);
}

inline void WhiteBalance::ApplyStreamedDemosaicFrontAvx2(
    const cv::Mat &raw, cv::Mat &y8, cv::Mat &cr_h, cv::Mat &cb_h,
    BayerConversion bayer) {
  CV_Assert(raw.type() == CV_8UC1 && (raw.cols & 1) == 0 &&
            (raw.rows & 1) == 0 && raw.cols >= 4 && raw.rows >= 4);
  PrepareLutsForFrame(raw, bayer);
  const bool rggb = bayer == BayerConversion::kColorBayerBg2Bgr;
  const int width = raw.cols;
  constexpr int kRingRows = 8;
  static thread_local cv::Mat ring;
  ring.create(kRingRows, (width + 63) & ~63, CV_8UC1);
  int produced = 0;
  FusedDemosaicFrontAvx2Rows(
      width, raw.rows, rggb,
      [&](int last) {
        for (; produced <= last; ++produced)
          LutRowTo(raw_rows_.Row(raw, produced),
                   ring.ptr<uchar>(produced & (kRingRows - 1)), 0, width,
                   produced, rggb);
      },
      [&](int r) {
        return static_cast<const uchar *>(
            ring.ptr<uchar>(r & (kRingRows - 1)));
      },
      y8, cr_h, cb_h);
}
#endif

inline void FusedFrontYCbCr420(const cv::Mat &color, cv::Mat &y8,
                               cv::Mat &cr_h, cv::Mat &cb_h) {
#if defined(CYPERSTEREO_HAVE_NEON)
  // ARM always takes the explicit kernel (bit-exact, 2.23 -> 1.44 ms).
  FusedFrontYCbCr420Neon(color, y8, cr_h, cb_h);
#else
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  FusedFrontYCbCr420Avx2(color, y8, cr_h, cb_h);
  return;
#endif
  const int width = color.cols;
  const int height = color.rows;
  const int half_width = width / 2;
  const int half_height = height / 2;
  y8.create(height, width, CV_8U);
  cr_h.create(half_height, half_width, CV_8U);
  cb_h.create(half_height, half_width, CV_8U);

  for (int yh = 0; yh < half_height; ++yh) {
    const uchar *row0 = color.ptr<uchar>(2 * yh);
    const uchar *row1 = color.ptr<uchar>(2 * yh + 1);
    uchar *yrow0 = y8.ptr<uchar>(2 * yh);
    uchar *yrow1 = y8.ptr<uchar>(2 * yh + 1);
    uchar *pcr = cr_h.ptr<uchar>(yh);
    uchar *pcb = cb_h.ptr<uchar>(yh);
    int xh = 0;
#if CV_SIMD128
    const cv::v_uint16x8 k29 = cv::v_setall_u16(29);
    const cv::v_uint16x8 k150 = cv::v_setall_u16(150);
    const cv::v_uint16x8 k77 = cv::v_setall_u16(77);
    const cv::v_uint16x8 round128 = cv::v_setall_u16(128);
    const cv::v_uint32x4 mask16 = cv::v_setall_u32(0xffff);
    for (; xh + 8 <= half_width; xh += 8) {
      const int x0 = xh << 1;
      cv::v_uint8x16 b0, g0, r0, b1, g1, r1;
      cv::v_load_deinterleave(row0 + 3 * x0, b0, g0, r0);
      cv::v_load_deinterleave(row1 + 3 * x0, b1, g1, r1);
      cv::v_uint16x8 b0l, b0h, g0l, g0h, r0l, r0h;
      cv::v_uint16x8 b1l, b1h, g1l, g1h, r1l, r1h;
      cv::v_expand(b0, b0l, b0h);
      cv::v_expand(g0, g0l, g0h);
      cv::v_expand(r0, r0l, r0h);
      cv::v_expand(b1, b1l, b1h);
      cv::v_expand(g1, g1l, g1h);
      cv::v_expand(r1, r1l, r1h);

      // Full-res luma for both rows. Weights sum to 256 so u16 never
      // overflows: max 255*256 + 128 < 65536.
      const auto gray8 = [&](const cv::v_uint16x8 &bb,
                             const cv::v_uint16x8 &gg,
                             const cv::v_uint16x8 &rr) {
        return (bb * k29 + gg * k150 + rr * k77 + round128) >> 8;
      };
      cv::v_store(yrow0 + x0,
                  cv::v_pack(gray8(b0l, g0l, r0l), gray8(b0h, g0h, r0h)));
      cv::v_store(yrow1 + x0,
                  cv::v_pack(gray8(b1l, g1l, r1l), gray8(b1h, g1h, r1h)));

      // 2x2 sums per channel: vertical add (u16, max 510), then horizontal
      // pair-add through a u32 view (max 1020).
      const auto horizontal_pairs = [&](const cv::v_uint16x8 &v) {
        const cv::v_uint32x4 words = cv::v_reinterpret_as_u32(v);
        return (words & mask16) + (words >> 16);
      };
      const cv::v_uint32x4 bsum0 = horizontal_pairs(b0l + b1l);
      const cv::v_uint32x4 bsum1 = horizontal_pairs(b0h + b1h);
      const cv::v_uint32x4 gsum0 = horizontal_pairs(g0l + g1l);
      const cv::v_uint32x4 gsum1 = horizontal_pairs(g0h + g1h);
      const cv::v_uint32x4 rsum0 = horizontal_pairs(r0l + r1l);
      const cv::v_uint32x4 rsum1 = horizontal_pairs(r0h + r1h);
      const cv::v_uint32x4 ysum0 =
          (bsum0 * cv::v_setall_u32(29) + gsum0 * cv::v_setall_u32(150) +
           rsum0 * cv::v_setall_u32(77) + cv::v_setall_u32(128)) >> 8;
      const cv::v_uint32x4 ysum1 =
          (bsum1 * cv::v_setall_u32(29) + gsum1 * cv::v_setall_u32(150) +
           rsum1 * cv::v_setall_u32(77) + cv::v_setall_u32(128)) >> 8;
      const cv::v_int32x4 dcr0 =
          cv::v_reinterpret_as_s32(rsum0) - cv::v_reinterpret_as_s32(ysum0);
      const cv::v_int32x4 dcr1 =
          cv::v_reinterpret_as_s32(rsum1) - cv::v_reinterpret_as_s32(ysum1);
      const cv::v_int32x4 dcb0 =
          cv::v_reinterpret_as_s32(bsum0) - cv::v_reinterpret_as_s32(ysum0);
      const cv::v_int32x4 dcb1 =
          cv::v_reinterpret_as_s32(bsum1) - cv::v_reinterpret_as_s32(ysum1);
      const cv::v_int32x4 center = cv::v_setall_s32(128);
      const cv::v_int32x4 round = cv::v_setall_s32(512);
      const cv::v_int16x8 cr16 = cv::v_pack(
          center + ((dcr0 * cv::v_setall_s32(183) + round) >> 10),
          center + ((dcr1 * cv::v_setall_s32(183) + round) >> 10));
      const cv::v_int16x8 cb16 = cv::v_pack(
          center + ((dcb0 * cv::v_setall_s32(144) + round) >> 10),
          center + ((dcb1 * cv::v_setall_s32(144) + round) >> 10));
      cv::v_pack_u_store(pcr + xh, cr16);
      cv::v_pack_u_store(pcb + xh, cb16);
    }
#endif
    for (; xh < half_width; ++xh) {
      const int x0 = xh << 1;
      int bsum = 0, gsum = 0, rsum = 0;
      for (int row = 0; row < 2; ++row) {
        const uchar *src = row ? row1 : row0;
        uchar *ydst = row ? yrow1 : yrow0;
        for (int dx = 0; dx < 2; ++dx) {
          const int x = x0 + dx;
          const int b = src[3 * x];
          const int g = src[3 * x + 1];
          const int r = src[3 * x + 2];
          ydst[x] =
              static_cast<uchar>((29 * b + 150 * g + 77 * r + 128) >> 8);
          bsum += b;
          gsum += g;
          rsum += r;
        }
      }
      const int ysum = (29 * bsum + 150 * gsum + 77 * rsum + 128) >> 8;
      pcr[xh] = cv::saturate_cast<uchar>(
          128 + (((rsum - ysum) * 183 + 512) >> 10));
      pcb[xh] = cv::saturate_cast<uchar>(
          128 + (((bsum - ysum) * 144 + 512) >> 10));
    }
  }
#endif  // !CYPERSTEREO_HAVE_NEON
}

// ---------------------------------------------------------------------------
// Fused EA demosaic + front-end (ARM). The interleaved BGR frame produced by
// cv::cvtColor(COLOR_BayerRG2BGR_EA) has exactly ONE consumer -- the fused
// front above (the output kernel rebuilds BGR from processed Y/Cr/Cb). This
// kernel replicates OpenCV's edge-aware interpolation bit-exactly (verified
// full-frame: 0 differing pixels in Y/Cr/Cb vs cvtColor+front), keeps B/G/R
// planar in registers, and emits y8 + half-res Cr/Cb straight from the
// white-balanced Bayer plane. Board: 2.29 (cv EA) + 1.44 (front) -> 1.67 ms.
//
// EA formulas (OpenCV demosaicing.cpp, Bayer2RGB_EdgeAware_T_Invoker; our
// BayerRG order = even rows B G, odd rows G R):
//   G at R/B sites : |left-right| > |down-up| ? avg2(up,down) : avg2(l,r)
//   R/B at G sites : avg2 of the two same-color axis neighbours
//   R at B / B at R: avg4 of the four diagonal neighbours
//   avg2 = (a+b+1)>>1, avg4 = (sum+2)>>2
// Borders: interior is rows/cols 1..N-2, then OpenCV replicates the
// demosaiced col1 -> col0, colW-2 -> colW-1, row1 -> row0, rowH-2 -> rowH-1;
// the scalar edge handling below folds that replication in directly.
inline bool UseFusedDemosaic() {
#if !defined(CYPERSTEREO_HAVE_NEON)
  return false;
#else
  static const bool enabled = [] {
    const char *disable = std::getenv("CYPERSTEREO_DISABLE_FUSED_DEMOSAIC");
    return !(disable && disable[0] == '1');
  }();
  // The fused kernel goes white-balanced Bayer -> Y/CbCr directly, so
  // there is nowhere to apply the post-demosaic CCM + tone stage; it is
  // only valid on the legacy fully-linear pipeline.
  return enabled && IspLegacyLinear();
#endif
}

// The x86 kernel is deliberately fast-path-only.  The quality ISP applies
// its own post-demosaic CCM/tone operations to the BGR image and must keep
// materialising that image.  Fast-balanced instead applies shared-luminance
// gamma in its final reconstruction, so its intermediate BGR is disposable.
inline bool FastFusedBgEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("CYPERSTEREO_FAST_FUSED_BG");
    return !(value && value[0] == '0');
  }();
  return enabled;
}

inline bool UseFastFusedDemosaic() {
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  static const bool enabled = [] {
    if (std::getenv("CYPERSTEREO_DISABLE_FUSED_DEMOSAIC") != nullptr)
      return false;
#if defined(__GNUC__) || defined(__clang__)
    return !!__builtin_cpu_supports("avx2");
#else
    // Windows Release consumers are compiled with /arch:AVX2.
    return true;
#endif
  }();
  return enabled;
#elif defined(CYPERSTEREO_HAVE_NEON)
  // Fast-balanced never applies the quality path's post-demosaic CCM: its
  // shared-luminance tone is deliberately performed in the final output
  // kernel.  The NEON Bayer->Y/Cr/Cb kernel is therefore valid here even when
  // the global quality configuration is not legacy-linear.  Keep the quality
  // path's stricter UseFusedDemosaic()/IspLegacyLinear() contract untouched.
  static const bool enabled =
      !FastEnvTruthy("CYPERSTEREO_DISABLE_FUSED_DEMOSAIC");
  return enabled;
#else
  return false;
#endif
}

#if defined(CYPERSTEREO_HAVE_NEON)
// Scalar EA demosaic of one interior pixel (column 1..N-2). Pointer form lets
// the full-frame and four-row-ring front ends share identical border math.
inline void EaDemosaicPixelRows(const uchar *rm, const uchar *rc,
                                const uchar *rp, bool row_gr, int x,
                                int &B, int &G, int &R) {
  const bool odd = (x & 1) != 0;
  const auto ea_green = [&]() {
    const int h = std::abs(rc[x - 1] - rc[x + 1]);
    const int v = std::abs(rp[x] - rm[x]);
    return (h > v ? rp[x] + rm[x] + 1 : rc[x - 1] + rc[x + 1] + 1) >> 1;
  };
  if (row_gr) {
    if (odd) {  // R site
      R = rc[x];
      G = ea_green();
      B = (rm[x - 1] + rm[x + 1] + rp[x - 1] + rp[x + 1] + 2) >> 2;
    } else {  // G site on an R row: R horizontal, B vertical
      G = rc[x];
      R = (rc[x - 1] + rc[x + 1] + 1) >> 1;
      B = (rm[x] + rp[x] + 1) >> 1;
    }
  } else {
    if (!odd) {  // B site
      B = rc[x];
      G = ea_green();
      R = (rm[x - 1] + rm[x + 1] + rp[x - 1] + rp[x + 1] + 2) >> 2;
    } else {  // G site on a B row: B horizontal, R vertical
      G = rc[x];
      B = (rc[x - 1] + rc[x + 1] + 1) >> 1;
      R = (rm[x] + rp[x] + 1) >> 1;
    }
  }
}

inline void EaDemosaicPixel(const cv::Mat &raw, int r, int x, int &B, int &G,
                            int &R) {
  EaDemosaicPixelRows(raw.ptr<uchar>(r - 1), raw.ptr<uchar>(r),
                      raw.ptr<uchar>(r + 1), (r & 1) != 0, x, B, G, R);
}

// Planar demosaiced row pair for 32 columns starting at even column x0:
// lane j of *e covers column x0+2j, lane j of *o covers x0+2j+1.
struct EaPlanar {
  uint8x16_t Be, Bo, Ge, Go, Re, Ro;
};

inline void EaSwapRedBlue(EaPlanar &pixels) {
  const uint8x16_t even = pixels.Be;
  const uint8x16_t odd = pixels.Bo;
  pixels.Be = pixels.Re;
  pixels.Bo = pixels.Ro;
  pixels.Re = even;
  pixels.Ro = odd;
}

inline uint8x16_t EaGreenNeon(uint8x16_t hl, uint8x16_t hr, uint8x16_t vu,
                              uint8x16_t vd) {
  const uint8x16_t gh = vabdq_u8(hl, hr);
  const uint8x16_t gv = vabdq_u8(vd, vu);
  const uint8x16_t havg = vrhaddq_u8(hl, hr);
  const uint8x16_t vavg = vrhaddq_u8(vu, vd);
  return vbslq_u8(vcgtq_u8(gh, gv), vavg, havg);
}

inline uint8x16_t EaDiag4Neon(uint8x16_t a, uint8x16_t b, uint8x16_t c,
                              uint8x16_t d) {
  const uint16x8_t lo = vaddq_u16(vaddl_u8(vget_low_u8(a), vget_low_u8(b)),
                                  vaddl_u8(vget_low_u8(c), vget_low_u8(d)));
  const uint16x8_t hi =
      vaddq_u16(vaddl_u8(vget_high_u8(a), vget_high_u8(b)),
                vaddl_u8(vget_high_u8(c), vget_high_u8(d)));
  return vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2));
}

// Even ("B G") row: B at even cols. rm/rp are the G-R rows above/below.
inline EaPlanar EaRowBG(const uchar *rm, const uchar *rc, const uchar *rp,
                        int x0) {
  const uint8x16x2_t cL = vld2q_u8(rc + x0 - 2);
  const uint8x16x2_t cC = vld2q_u8(rc + x0);
  const uint8x16x2_t cR = vld2q_u8(rc + x0 + 2);
  const uint8x16x2_t mL = vld2q_u8(rm + x0 - 2);
  const uint8x16x2_t mC = vld2q_u8(rm + x0);
  const uint8x16x2_t pL = vld2q_u8(rp + x0 - 2);
  const uint8x16x2_t pC = vld2q_u8(rp + x0);
  EaPlanar o;
  o.Be = cC.val[0];
  o.Ge = EaGreenNeon(cL.val[1], cC.val[1], mC.val[0], pC.val[0]);
  o.Re = EaDiag4Neon(mL.val[1], mC.val[1], pL.val[1], pC.val[1]);
  o.Go = cC.val[1];
  o.Bo = vrhaddq_u8(cC.val[0], cR.val[0]);
  o.Ro = vrhaddq_u8(mC.val[1], pC.val[1]);
  return o;
}

// Odd ("G R") row: R at odd cols. rm/rp are the B-G rows above/below.
inline EaPlanar EaRowGR(const uchar *rm, const uchar *rc, const uchar *rp,
                        int x0) {
  const uint8x16x2_t cL = vld2q_u8(rc + x0 - 2);
  const uint8x16x2_t cC = vld2q_u8(rc + x0);
  const uint8x16x2_t cR = vld2q_u8(rc + x0 + 2);
  const uint8x16x2_t mC = vld2q_u8(rm + x0);
  const uint8x16x2_t mR = vld2q_u8(rm + x0 + 2);
  const uint8x16x2_t pC = vld2q_u8(rp + x0);
  const uint8x16x2_t pR = vld2q_u8(rp + x0 + 2);
  EaPlanar o;
  o.Ro = cC.val[1];
  o.Go = EaGreenNeon(cC.val[0], cR.val[0], mC.val[1], pC.val[1]);
  o.Bo = EaDiag4Neon(mC.val[0], mR.val[0], pC.val[0], pR.val[0]);
  o.Ge = cC.val[0];
  o.Re = vrhaddq_u8(cL.val[1], cC.val[1]);
  o.Be = vrhaddq_u8(mC.val[0], pC.val[0]);
  return o;
}

// A WB Bayer row stored as separate even/odd column phases.  The four-row
// ring still occupies only 4*W bytes, but EA can now load each useful phase
// once with LD1 instead of repeatedly loading/deinterleaving both phases via
// LD2.  For one 32-column block, the old pair kernel reads 448 bytes from the
// ring; this representation needs 8 central vectors plus six halo bytes.
struct EaPlanarBayerRow {
  const uchar *even;
  const uchar *odd;
};

struct EaPlanarRowVectors {
  uint8x16_t even;
  uint8x16_t odd;
  uint8x16_t even_right;
  uint8x16_t odd_left;
};

inline EaPlanarRowVectors LoadEaPlanarRowVectors(
    const EaPlanarBayerRow &row, int pair) {
  EaPlanarRowVectors out;
  out.even = vld1q_u8(row.even + pair);
  out.odd = vld1q_u8(row.odd + pair);
  out.even_right = vextq_u8(
      out.even, vdupq_n_u8(row.even[pair + 16]), 1);
  out.odd_left = vextq_u8(
      vdupq_n_u8(row.odd[pair - 1]), out.odd, 15);
  return out;
}

inline EaPlanar EaRowBGPlanar(const EaPlanarRowVectors &rm,
                              const EaPlanarRowVectors &rc,
                              const EaPlanarRowVectors &rp) {
  EaPlanar out;
  out.Be = rc.even;
  out.Ge = EaGreenNeon(rc.odd_left, rc.odd, rm.even, rp.even);
  out.Re = EaDiag4Neon(rm.odd_left, rm.odd,
                       rp.odd_left, rp.odd);
  out.Go = rc.odd;
  out.Bo = vrhaddq_u8(rc.even, rc.even_right);
  out.Ro = vrhaddq_u8(rm.odd, rp.odd);
  return out;
}

inline EaPlanar EaRowGRPlanar(const EaPlanarRowVectors &rm,
                              const EaPlanarRowVectors &rc,
                              const EaPlanarRowVectors &rp) {
  EaPlanar out;
  out.Ro = rc.odd;
  out.Go = EaGreenNeon(rc.even, rc.even_right, rm.odd, rp.odd);
  out.Bo = EaDiag4Neon(rm.even, rm.even_right,
                       rp.even, rp.even_right);
  out.Ge = rc.even;
  out.Re = vrhaddq_u8(rc.odd_left, rc.odd);
  out.Be = vrhaddq_u8(rm.even, rp.even);
  return out;
}

inline int EaPlanarBayerAt(const EaPlanarBayerRow &row, int x) {
  return (x & 1 ? row.odd : row.even)[x >> 1];
}

inline void EaDemosaicPixelPlanarRows(
    const EaPlanarBayerRow &rm, const EaPlanarBayerRow &rc,
    const EaPlanarBayerRow &rp, bool row_gr, int x,
    int &B, int &G, int &R) {
  const bool odd = (x & 1) != 0;
  const auto at = [](const EaPlanarBayerRow &row, int col) {
    return EaPlanarBayerAt(row, col);
  };
  const auto ea_green = [&]() {
    const int h = std::abs(at(rc, x - 1) - at(rc, x + 1));
    const int v = std::abs(at(rp, x) - at(rm, x));
    return (h > v ? at(rp, x) + at(rm, x) + 1
                  : at(rc, x - 1) + at(rc, x + 1) + 1) >> 1;
  };
  if (row_gr) {
    if (odd) {
      R = at(rc, x);
      G = ea_green();
      B = (at(rm, x - 1) + at(rm, x + 1) +
           at(rp, x - 1) + at(rp, x + 1) + 2) >> 2;
    } else {
      G = at(rc, x);
      R = (at(rc, x - 1) + at(rc, x + 1) + 1) >> 1;
      B = (at(rm, x) + at(rp, x) + 1) >> 1;
    }
  } else {
    if (!odd) {
      B = at(rc, x);
      G = ea_green();
      R = (at(rm, x - 1) + at(rm, x + 1) +
           at(rp, x - 1) + at(rp, x + 1) + 2) >> 2;
    } else {
      G = at(rc, x);
      B = (at(rc, x - 1) + at(rc, x + 1) + 1) >> 1;
      R = (at(rm, x) + at(rp, x) + 1) >> 1;
    }
  }
}

inline uint8x16_t EaGrayNeon(const uint8x16_t b, const uint8x16_t g,
                             const uint8x16_t r) {
  const uint8x8_t k29 = vdup_n_u8(29), k150 = vdup_n_u8(150),
                  k77 = vdup_n_u8(77);
  uint16x8_t lo = vmull_u8(vget_low_u8(b), k29);
  uint16x8_t hi = vmull_u8(vget_high_u8(b), k29);
  lo = vmlal_u8(lo, vget_low_u8(g), k150);
  hi = vmlal_u8(hi, vget_high_u8(g), k150);
  lo = vmlal_u8(lo, vget_low_u8(r), k77);
  hi = vmlal_u8(hi, vget_high_u8(r), k77);
  // RSHRN folds the exact Q8 +128 rounding into the narrowing instruction;
  // starting with the first product also avoids copying a live 128 vector
  // into both accumulators.
  return vcombine_u8(vrshrn_n_u16(lo, 8), vrshrn_n_u16(hi, 8));
}

// 2x2 block sums of one plane over a row pair (u16, lo/hi halves).
inline void EaSum4(const uint8x16_t e0, const uint8x16_t o0,
                   const uint8x16_t e1, const uint8x16_t o1, uint16x8_t &lo,
                   uint16x8_t &hi) {
  lo = vaddq_u16(vaddl_u8(vget_low_u8(e0), vget_low_u8(o0)),
                 vaddl_u8(vget_low_u8(e1), vget_low_u8(o1)));
  hi = vaddq_u16(vaddl_u8(vget_high_u8(e0), vget_high_u8(o0)),
                 vaddl_u8(vget_high_u8(e1), vget_high_u8(o1)));
}

inline uint16x4_t EaYMac16(const uint16x4_t b, const uint16x4_t g,
                           const uint16x4_t r) {
  uint32x4_t s = vmull_n_u16(b, 29);
  s = vmlal_n_u16(s, g, 150);
  s = vmlal_n_u16(s, r, 77);
  // The largest four-pixel result is 1020, so the rounded Q8 sum is lossless
  // in u16. RSHRN removes the add/shift pair and shortens the chroma chain.
  return vrshrn_n_u32(s, 8);
}

// Chroma from 2x2 sums -- identical math to FusedFrontYCbCr420Neon.
inline uint8x8_t EaChroma8(const uint16x8_t csum,
                           const uint16x8_t ysum, int coefficient) {
  // Both sums are in [0,1020]. A wrapping u16 subtraction followed by a
  // signed reinterpretation is therefore their exact mathematical
  // difference, with no u16->u32 widening needed.
  const int16x8_t difference =
      vreinterpretq_s16_u16(vsubq_u16(csum, ysum));
  const int32x4_t product_lo =
      vmull_n_s16(vget_low_s16(difference), coefficient);
  const int32x4_t product_hi =
      vmull_n_s16(vget_high_s16(difference), coefficient);
  // A64 RSHRN shifts the 32-bit two's-complement bit pattern and keeps the
  // low 16 bits. For a negative product this is congruent modulo 2^16 to
  // arithmetic (product + 512) >> 10; the quotient is bounded by +/-183,
  // so interpreting the narrowed lane as s16 recovers that exact value.
  // SQXTUN retains the original final [0,255] saturation after adding 128.
  const int16x8_t scaled = vcombine_s16(
      vrshrn_n_s32(product_lo, 10), vrshrn_n_s32(product_hi, 10));
  return vqmovun_s16(vaddq_s16(scaled, vdupq_n_s16(128)));
}

// Consume one logical even/odd output pair. `before/even/odd/after` are four
// consecutive WB rows for an interior pair. At the top/bottom only the three
// rows selected by the replication flag are read. Keeping raw pointers in
// this helper lets materialized raw_wb and the four-row ring share the exact
// same NEON and scalar-border implementation without a callback in the loop.
inline void FusedDemosaicFrontPairNeon(
    const uchar *before, const uchar *even, const uchar *odd,
    const uchar *after, int width, bool replicate_top,
    bool replicate_bottom, bool swap_red_blue, uchar *yrow0,
    uchar *yrow1, uchar *pcr, uchar *pcb) {
  CV_DbgAssert(!(replicate_top && replicate_bottom));
  const int half_width = width / 2;
  const auto pixel = [&](int dy, int x, int &B, int &G, int &R) {
    const int xx = x < 1 ? 1 : (x > width - 2 ? width - 2 : x);
    if (replicate_top) {
      EaDemosaicPixelRows(even, odd, after, true, xx, B, G, R);
    } else if (replicate_bottom) {
      EaDemosaicPixelRows(before, even, odd, false, xx, B, G, R);
    } else if (dy == 0) {
      EaDemosaicPixelRows(before, even, odd, false, xx, B, G, R);
    } else {
      EaDemosaicPixelRows(even, odd, after, true, xx, B, G, R);
    }
    if (swap_red_blue) std::swap(B, R);
  };
  const auto scalar_cols = [&](int xh_lo, int xh_hi) {
    for (int xh = xh_lo; xh < xh_hi; ++xh) {
      int bsum = 0, gsum = 0, rsum = 0;
      for (int dy = 0; dy < 2; ++dy) {
        uchar *yd = dy ? yrow1 : yrow0;
        for (int dx = 0; dx < 2; ++dx) {
          const int x = 2 * xh + dx;
          int B, G, R;
          pixel(dy, x, B, G, R);
          yd[x] = static_cast<uchar>((29 * B + 150 * G + 77 * R + 128) >> 8);
          bsum += B;
          gsum += G;
          rsum += R;
        }
      }
      const int ysum = (29 * bsum + 150 * gsum + 77 * rsum + 128) >> 8;
      pcr[xh] = cv::saturate_cast<uchar>(
          128 + (((rsum - ysum) * 183 + 512) >> 10));
      pcb[xh] = cv::saturate_cast<uchar>(
          128 + (((bsum - ysum) * 144 + 512) >> 10));
    }
  };

  const int x0_last = width - 34;
  int x0 = 2;
  while (true) {
    EaPlanar p0, p1;
    if (replicate_top) {
      p1 = EaRowGR(even, odd, after, x0);
      p0 = p1;
    } else if (replicate_bottom) {
      p0 = EaRowBG(before, even, odd, x0);
      p1 = p0;
    } else {
      p0 = EaRowBG(before, even, odd, x0);
      p1 = EaRowGR(even, odd, after, x0);
    }
    if (swap_red_blue) {
      EaSwapRedBlue(p0);
      EaSwapRedBlue(p1);
    }
    uint8x16x2_t yst;
    yst.val[0] = EaGrayNeon(p0.Be, p0.Ge, p0.Re);
    yst.val[1] = EaGrayNeon(p0.Bo, p0.Go, p0.Ro);
    vst2q_u8(yrow0 + x0, yst);
    yst.val[0] = EaGrayNeon(p1.Be, p1.Ge, p1.Re);
    yst.val[1] = EaGrayNeon(p1.Bo, p1.Go, p1.Ro);
    vst2q_u8(yrow1 + x0, yst);

    uint16x8_t bs_lo, bs_hi, gs_lo, gs_hi, rs_lo, rs_hi;
    EaSum4(p0.Be, p0.Bo, p1.Be, p1.Bo, bs_lo, bs_hi);
    EaSum4(p0.Ge, p0.Go, p1.Ge, p1.Go, gs_lo, gs_hi);
    EaSum4(p0.Re, p0.Ro, p1.Re, p1.Ro, rs_lo, rs_hi);
    const uint16x8_t ys_lo = vcombine_u16(
        EaYMac16(vget_low_u16(bs_lo), vget_low_u16(gs_lo),
                 vget_low_u16(rs_lo)),
        EaYMac16(vget_high_u16(bs_lo), vget_high_u16(gs_lo),
                 vget_high_u16(rs_lo)));
    const uint16x8_t ys_hi = vcombine_u16(
        EaYMac16(vget_low_u16(bs_hi), vget_low_u16(gs_hi),
                 vget_low_u16(rs_hi)),
        EaYMac16(vget_high_u16(bs_hi), vget_high_u16(gs_hi),
                 vget_high_u16(rs_hi)));
    const int xh = x0 >> 1;
    vst1q_u8(pcr + xh, vcombine_u8(EaChroma8(rs_lo, ys_lo, 183),
                                   EaChroma8(rs_hi, ys_hi, 183)));
    vst1q_u8(pcb + xh, vcombine_u8(EaChroma8(bs_lo, ys_lo, 144),
                                   EaChroma8(bs_hi, ys_hi, 144)));
    if (x0 == x0_last) break;
    x0 += 32;
    if (x0 > x0_last) x0 = x0_last;
  }
  scalar_cols(0, 1);
  scalar_cols((width - 2) / 2, half_width);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
inline void EmitEaFrontBlockNeon(
    EaPlanar p0, EaPlanar p1, bool swap_red_blue, int x0,
    uchar *yrow0, uchar *yrow1, uchar *pcr, uchar *pcb) {
  if (swap_red_blue) {
    EaSwapRedBlue(p0);
    EaSwapRedBlue(p1);
  }
  uint8x16x2_t yst;
  yst.val[0] = EaGrayNeon(p0.Be, p0.Ge, p0.Re);
  yst.val[1] = EaGrayNeon(p0.Bo, p0.Go, p0.Ro);
  vst2q_u8(yrow0 + x0, yst);
  yst.val[0] = EaGrayNeon(p1.Be, p1.Ge, p1.Re);
  yst.val[1] = EaGrayNeon(p1.Bo, p1.Go, p1.Ro);
  vst2q_u8(yrow1 + x0, yst);

  uint16x8_t bs_lo, bs_hi, gs_lo, gs_hi, rs_lo, rs_hi;
  EaSum4(p0.Be, p0.Bo, p1.Be, p1.Bo, bs_lo, bs_hi);
  EaSum4(p0.Ge, p0.Go, p1.Ge, p1.Go, gs_lo, gs_hi);
  EaSum4(p0.Re, p0.Ro, p1.Re, p1.Ro, rs_lo, rs_hi);
  const uint16x8_t ys_lo = vcombine_u16(
      EaYMac16(vget_low_u16(bs_lo), vget_low_u16(gs_lo),
               vget_low_u16(rs_lo)),
      EaYMac16(vget_high_u16(bs_lo), vget_high_u16(gs_lo),
               vget_high_u16(rs_lo)));
  const uint16x8_t ys_hi = vcombine_u16(
      EaYMac16(vget_low_u16(bs_hi), vget_low_u16(gs_hi),
               vget_low_u16(rs_hi)),
      EaYMac16(vget_high_u16(bs_hi), vget_high_u16(gs_hi),
               vget_high_u16(rs_hi)));
  const int xh = x0 >> 1;
  vst1q_u8(pcr + xh, vcombine_u8(EaChroma8(rs_lo, ys_lo, 183),
                                 EaChroma8(rs_hi, ys_hi, 183)));
  vst1q_u8(pcb + xh, vcombine_u8(EaChroma8(bs_lo, ys_lo, 144),
                                 EaChroma8(bs_hi, ys_hi, 144)));
}

#if defined(__aarch64__)
// Standalone EA front kernel for interior row pairs (default on; =1 restores
// the EaRowBGPlanar / EaRowGRPlanar block loop below, which is byte-identical).
inline bool FastNeonFrontRowsEnabled() {
  static const bool enabled =
      !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_NEON_FRONT_ROWS");
  return enabled;
}

// The SIMD block loop of FusedDemosaicFrontPairPlanarNeon for a row pair
// without border replication. In CFA terms `before`/`odd` are G-Q rows and
// `even`/`after` P-G rows, P = B and Q = R unless swap_red_blue. Exact
// identities for 8-bit input:
//  * pixel luma is rshrn8(W), W = kP*P + 150*G + kQ*Q <= 65280, so the 2x2
//    luma of the chroma path is rshrn8 of the u32 sum of the four W;
//  * ((d * k + 512) >> 10) == sqrdmulh(d, 32 * k) for |d| <= 1020;
//  * sat_u8(128 + v) == sqxtn(v) ^ 0x80.
// The block body is one asm statement because GCC 9 routes the ST2 pairs
// through the stack and splits every widening op with d-register moves.
static __attribute__((noinline)) void FastEaFrontRowPairNeon(
    const EaPlanarBayerRow &before, const EaPlanarBayerRow &even,
    const EaPlanarBayerRow &odd, const EaPlanarBayerRow &after, int width,
    bool swap_red_blue, uchar *yrow0, uchar *yrow1, uchar *pcr,
    uchar *pcb) {
  const uint8x16_t kp = vdupq_n_u8(swap_red_blue ? 77 : 29);
  const uint8x16_t kq = vdupq_n_u8(swap_red_blue ? 29 : 77);
  const uint8x16_t kg = vdupq_n_u8(150);
  const uint8x16_t k80 = vdupq_n_u8(0x80);
  int16x8_t kc = vdupq_n_s16(0);
  kc = vsetq_lane_s16(swap_red_blue ? 183 * 32 : 144 * 32, kc, 0);
  kc = vsetq_lane_s16(swap_red_blue ? 144 * 32 : 183 * 32, kc, 1);
  uchar *const dp = swap_red_blue ? pcr : pcb;
  uchar *const dq = swap_red_blue ? pcb : pcr;
  const uchar *const bE = before.even, *const bO = before.odd;
  const uchar *const eE = even.even, *const eO = even.odd;
  const uchar *const oE = odd.even, *const oO = odd.odd;
  const uchar *const aE = after.even, *const aO = after.odd;
  const uchar *const bOl = bO - 1, *const eOl = eO - 1, *const oOl = oO - 1;
  const uchar *const eEr = eE + 1, *const oEr = oE + 1, *const aEr = aE + 1;
  const int x0_last = width - 34;
  int x0 = 2;
  while (true) {
    const long pair = x0 >> 1;
    __asm__ volatile(
        "ldr q0, [%[bE], %[p]]\n\t"
        "ldr q1, [%[bO], %[p]]\n\t"
        "ldr q2, [%[bOl], %[p]]\n\t"
        "ldr q3, [%[eE], %[p]]\n\t"
        "ldr q4, [%[eEr], %[p]]\n\t"
        "ldr q5, [%[eO], %[p]]\n\t"
        "ldr q6, [%[eOl], %[p]]\n\t"
        "ldr q7, [%[oE], %[p]]\n\t"
        "ldr q8, [%[oEr], %[p]]\n\t"
        "ldr q9, [%[oO], %[p]]\n\t"
        "ldr q10, [%[oOl], %[p]]\n\t"
        "ldr q11, [%[aE], %[p]]\n\t"
        "ldr q12, [%[aEr], %[p]]\n\t"
        "ldr q13, [%[aO], %[p]]\n\t"
        // Row 0: P0e = v3, G0o = v5.
        "urhadd v14.16b, v3.16b, v4.16b\n\t"   // P0o
        "urhadd v16.16b, v1.16b, v9.16b\n\t"   // Q0o
        "uabd v17.16b, v6.16b, v5.16b\n\t"
        "uabd v18.16b, v7.16b, v0.16b\n\t"
        "cmhi v17.16b, v17.16b, v18.16b\n\t"
        "urhadd v18.16b, v6.16b, v5.16b\n\t"
        "urhadd v19.16b, v0.16b, v7.16b\n\t"
        "bsl v17.16b, v19.16b, v18.16b\n\t"    // G0e
        "uaddl v18.8h, v2.8b, v10.8b\n\t"
        "uaddl2 v19.8h, v2.16b, v10.16b\n\t"
        "uaddl v20.8h, v1.8b, v9.8b\n\t"
        "uaddl2 v21.8h, v1.16b, v9.16b\n\t"
        "add v18.8h, v18.8h, v20.8h\n\t"
        "add v19.8h, v19.8h, v21.8h\n\t"
        "rshrn v18.8b, v18.8h, #2\n\t"
        "rshrn2 v18.16b, v19.8h, #2\n\t"       // Q0e
        // Row 1: G1e = v7, Q1o = v9.
        "urhadd v19.16b, v10.16b, v9.16b\n\t"  // Q1e
        "urhadd v20.16b, v3.16b, v11.16b\n\t"  // P1e
        "uabd v21.16b, v7.16b, v8.16b\n\t"
        "uabd v22.16b, v13.16b, v5.16b\n\t"
        "cmhi v21.16b, v21.16b, v22.16b\n\t"
        "urhadd v22.16b, v7.16b, v8.16b\n\t"
        "urhadd v23.16b, v5.16b, v13.16b\n\t"
        "bsl v21.16b, v23.16b, v22.16b\n\t"    // G1o
        "uaddl v22.8h, v3.8b, v4.8b\n\t"
        "uaddl2 v23.8h, v3.16b, v4.16b\n\t"
        "uaddl v24.8h, v11.8b, v12.8b\n\t"
        "uaddl2 v25.8h, v11.16b, v12.16b\n\t"
        "add v22.8h, v22.8h, v24.8h\n\t"
        "add v23.8h, v23.8h, v25.8h\n\t"
        "rshrn v22.8b, v22.8h, #2\n\t"
        "rshrn2 v22.16b, v23.8h, #2\n\t"       // P1o
        // W = kP*P + 150*G + kQ*Q, lo/hi: 0e v0/v1, 0o v2/v4, 1e v6/v8,
        // 1o v10/v11.
        "umull v0.8h, v3.8b, %[kp].8b\n\t"
        "umull2 v1.8h, v3.16b, %[kp].16b\n\t"
        "umlal v0.8h, v17.8b, %[kg].8b\n\t"
        "umlal2 v1.8h, v17.16b, %[kg].16b\n\t"
        "umlal v0.8h, v18.8b, %[kq].8b\n\t"
        "umlal2 v1.8h, v18.16b, %[kq].16b\n\t"
        "umull v2.8h, v14.8b, %[kp].8b\n\t"
        "umull2 v4.8h, v14.16b, %[kp].16b\n\t"
        "umlal v2.8h, v5.8b, %[kg].8b\n\t"
        "umlal2 v4.8h, v5.16b, %[kg].16b\n\t"
        "umlal v2.8h, v16.8b, %[kq].8b\n\t"
        "umlal2 v4.8h, v16.16b, %[kq].16b\n\t"
        "umull v6.8h, v20.8b, %[kp].8b\n\t"
        "umull2 v8.8h, v20.16b, %[kp].16b\n\t"
        "umlal v6.8h, v7.8b, %[kg].8b\n\t"
        "umlal2 v8.8h, v7.16b, %[kg].16b\n\t"
        "umlal v6.8h, v19.8b, %[kq].8b\n\t"
        "umlal2 v8.8h, v19.16b, %[kq].16b\n\t"
        "umull v10.8h, v22.8b, %[kp].8b\n\t"
        "umull2 v11.8h, v22.16b, %[kp].16b\n\t"
        "umlal v10.8h, v21.8b, %[kg].8b\n\t"
        "umlal2 v11.8h, v21.16b, %[kg].16b\n\t"
        "umlal v10.8h, v9.8b, %[kq].8b\n\t"
        "umlal2 v11.8h, v9.16b, %[kq].16b\n\t"
        // 2x2 sums of P (v12/v13) and Q (v23/v24).
        "uaddl v12.8h, v3.8b, v14.8b\n\t"
        "uaddl2 v13.8h, v3.16b, v14.16b\n\t"
        "uaddw v12.8h, v12.8h, v20.8b\n\t"
        "uaddw2 v13.8h, v13.8h, v20.16b\n\t"
        "uaddw v12.8h, v12.8h, v22.8b\n\t"
        "uaddw2 v13.8h, v13.8h, v22.16b\n\t"
        "uaddl v23.8h, v18.8b, v16.8b\n\t"
        "uaddl2 v24.8h, v18.16b, v16.16b\n\t"
        "uaddw v23.8h, v23.8h, v19.8b\n\t"
        "uaddw2 v24.8h, v24.8h, v19.16b\n\t"
        "uaddw v23.8h, v23.8h, v9.8b\n\t"
        "uaddw2 v24.8h, v24.8h, v9.16b\n\t"
        // Pixel luma.
        "rshrn v16.8b, v0.8h, #8\n\t"
        "rshrn2 v16.16b, v1.8h, #8\n\t"
        "rshrn v17.8b, v2.8h, #8\n\t"
        "rshrn2 v17.16b, v4.8h, #8\n\t"
        "st2 {v16.16b, v17.16b}, [%[y0]]\n\t"
        "rshrn v18.8b, v6.8h, #8\n\t"
        "rshrn2 v18.16b, v8.8h, #8\n\t"
        "rshrn v19.8b, v10.8h, #8\n\t"
        "rshrn2 v19.16b, v11.8h, #8\n\t"
        "st2 {v18.16b, v19.16b}, [%[y1]]\n\t"
        // 2x2 luma: lanes 0..7 -> v20, 8..15 -> v21.
        "uaddl v20.4s, v0.4h, v2.4h\n\t"
        "uaddl2 v21.4s, v0.8h, v2.8h\n\t"
        "uaddw v20.4s, v20.4s, v6.4h\n\t"
        "uaddw2 v21.4s, v21.4s, v6.8h\n\t"
        "uaddw v20.4s, v20.4s, v10.4h\n\t"
        "uaddw2 v21.4s, v21.4s, v10.8h\n\t"
        "rshrn v20.4h, v20.4s, #8\n\t"
        "rshrn2 v20.8h, v21.4s, #8\n\t"
        "uaddl v21.4s, v1.4h, v4.4h\n\t"
        "uaddl2 v22.4s, v1.8h, v4.8h\n\t"
        "uaddw v21.4s, v21.4s, v8.4h\n\t"
        "uaddw2 v22.4s, v22.4s, v8.8h\n\t"
        "uaddw v21.4s, v21.4s, v11.4h\n\t"
        "uaddw2 v22.4s, v22.4s, v11.8h\n\t"
        "rshrn v21.4h, v21.4s, #8\n\t"
        "rshrn2 v21.8h, v22.4s, #8\n\t"
        // Chroma.
        "sub v12.8h, v12.8h, v20.8h\n\t"
        "sub v13.8h, v13.8h, v21.8h\n\t"
        "sub v23.8h, v23.8h, v20.8h\n\t"
        "sub v24.8h, v24.8h, v21.8h\n\t"
        "sqrdmulh v12.8h, v12.8h, %[kc].h[0]\n\t"
        "sqrdmulh v13.8h, v13.8h, %[kc].h[0]\n\t"
        "sqrdmulh v23.8h, v23.8h, %[kc].h[1]\n\t"
        "sqrdmulh v24.8h, v24.8h, %[kc].h[1]\n\t"
        "sqxtn v12.8b, v12.8h\n\t"
        "sqxtn2 v12.16b, v13.8h\n\t"
        "sqxtn v23.8b, v23.8h\n\t"
        "sqxtn2 v23.16b, v24.8h\n\t"
        "eor v12.16b, v12.16b, %[k80].16b\n\t"
        "eor v23.16b, v23.16b, %[k80].16b\n\t"
        "str q12, [%[dp]]\n\t"
        "str q23, [%[dq]]"
        :
        : [bE] "r"(bE), [bO] "r"(bO), [bOl] "r"(bOl), [eE] "r"(eE),
          [eEr] "r"(eEr), [eO] "r"(eO), [eOl] "r"(eOl), [oE] "r"(oE),
          [oEr] "r"(oEr), [oO] "r"(oO), [oOl] "r"(oOl), [aE] "r"(aE),
          [aEr] "r"(aEr), [aO] "r"(aO), [p] "r"(pair),
          [y0] "r"(yrow0 + x0), [y1] "r"(yrow1 + x0), [dp] "r"(dp + pair),
          [dq] "r"(dq + pair), [kp] "w"(kp), [kg] "w"(kg), [kq] "w"(kq),
          [k80] "w"(k80), [kc] "x"(kc)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v16", "v17", "v18", "v19", "v20",
          "v21", "v22", "v23", "v24", "v25", "memory");
    if (x0 == x0_last) break;
    x0 += 32;
    if (x0 > x0_last) x0 = x0_last;
  }
}
#endif

// Planar-ring counterpart of FusedDemosaicFrontPairNeon.  Every equation,
// rounding point, overwrite-style SIMD tail and OpenCV EA border replication
// is intentionally identical; only the way Bayer phases are loaded differs.
inline void FusedDemosaicFrontPairPlanarNeon(
    const EaPlanarBayerRow &before, const EaPlanarBayerRow &even,
    const EaPlanarBayerRow &odd, const EaPlanarBayerRow &after,
    int width, bool replicate_top, bool replicate_bottom,
    bool swap_red_blue, uchar *yrow0, uchar *yrow1,
    uchar *pcr, uchar *pcb, bool fast_rows = false) {
  CV_DbgAssert(!(replicate_top && replicate_bottom));
  const int half_width = width / 2;
  const auto pixel = [&](int dy, int x, int &B, int &G, int &R) {
    const int xx = x < 1 ? 1 : (x > width - 2 ? width - 2 : x);
    if (replicate_top) {
      EaDemosaicPixelPlanarRows(even, odd, after, true, xx, B, G, R);
    } else if (replicate_bottom) {
      EaDemosaicPixelPlanarRows(before, even, odd, false, xx, B, G, R);
    } else if (dy == 0) {
      EaDemosaicPixelPlanarRows(before, even, odd, false, xx, B, G, R);
    } else {
      EaDemosaicPixelPlanarRows(even, odd, after, true, xx, B, G, R);
    }
    if (swap_red_blue) std::swap(B, R);
  };
  const auto scalar_cols = [&](int xh_lo, int xh_hi) {
    for (int xh = xh_lo; xh < xh_hi; ++xh) {
      int bsum = 0, gsum = 0, rsum = 0;
      for (int dy = 0; dy < 2; ++dy) {
        uchar *yd = dy ? yrow1 : yrow0;
        for (int dx = 0; dx < 2; ++dx) {
          const int x = 2 * xh + dx;
          int B, G, R;
          pixel(dy, x, B, G, R);
          yd[x] = static_cast<uchar>(
              (29 * B + 150 * G + 77 * R + 128) >> 8);
          bsum += B;
          gsum += G;
          rsum += R;
        }
      }
      const int ysum =
          (29 * bsum + 150 * gsum + 77 * rsum + 128) >> 8;
      pcr[xh] = cv::saturate_cast<uchar>(
          128 + (((rsum - ysum) * 183 + 512) >> 10));
      pcb[xh] = cv::saturate_cast<uchar>(
          128 + (((bsum - ysum) * 144 + 512) >> 10));
    }
  };

  const int x0_last = width - 34;
  int x0 = 2;
  bool blocks_done = false;
#if defined(__aarch64__)
  if (fast_rows && !replicate_top && !replicate_bottom) {
    FastEaFrontRowPairNeon(before, even, odd, after, width, swap_red_blue,
                           yrow0, yrow1, pcr, pcb);
    blocks_done = true;
  }
#else
  (void)fast_rows;
#endif
  while (!blocks_done) {
    const int pair = x0 >> 1;
    const EaPlanarRowVectors before_v =
        LoadEaPlanarRowVectors(before, pair);
    const EaPlanarRowVectors even_v =
        LoadEaPlanarRowVectors(even, pair);
    const EaPlanarRowVectors odd_v =
        LoadEaPlanarRowVectors(odd, pair);
    const EaPlanarRowVectors after_v =
        LoadEaPlanarRowVectors(after, pair);
    EaPlanar p0, p1;
    if (replicate_top) {
      p1 = EaRowGRPlanar(even_v, odd_v, after_v);
      p0 = p1;
    } else if (replicate_bottom) {
      p0 = EaRowBGPlanar(before_v, even_v, odd_v);
      p1 = p0;
    } else {
      p0 = EaRowBGPlanar(before_v, even_v, odd_v);
      p1 = EaRowGRPlanar(even_v, odd_v, after_v);
    }
    EmitEaFrontBlockNeon(p0, p1, swap_red_blue, x0,
                         yrow0, yrow1, pcr, pcb);
    if (x0 == x0_last) break;
    x0 += 32;
    if (x0 > x0_last) x0 = x0_last;
  }
  scalar_cols(0, 1);
  scalar_cols((width - 2) / 2, half_width);
}

inline void FusedDemosaicFrontNeon(
    const cv::Mat &raw, cv::Mat &y8, cv::Mat &cr_h, cv::Mat &cb_h,
    BayerConversion bayer = BayerConversion::kColorBayerRg2Bgr) {
  const int width = raw.cols;
  const int height = raw.rows;
  const int half_height = height / 2;
  const bool swap_red_blue =
      bayer == BayerConversion::kColorBayerBg2Bgr;
  y8.create(height, width, CV_8U);
  cr_h.create(half_height, width / 2, CV_8U);
  cb_h.create(half_height, width / 2, CV_8U);

  FastParallelForRows(half_height, "front", [&](int yh) {
    const int r0 = 2 * yh;
    const int r1 = r0 + 1;
    const bool replicate_top = r0 == 0;
    const bool replicate_bottom = r1 == height - 1;
    const uchar *before = raw.ptr<uchar>(replicate_top ? r0 : r0 - 1);
    const uchar *after = raw.ptr<uchar>(replicate_bottom ? r1 : r1 + 1);
    FusedDemosaicFrontPairNeon(
        before, raw.ptr<uchar>(r0), raw.ptr<uchar>(r1), after, width,
        replicate_top, replicate_bottom, swap_red_blue,
        y8.ptr<uchar>(r0), y8.ptr<uchar>(r1), cr_h.ptr<uchar>(yh),
        cb_h.ptr<uchar>(yh));
  });
}

#if defined(__aarch64__)
inline void WhiteBalance::ApplyStreamedDemosaicFrontNeon(
    const cv::Mat &raw, cv::Mat &y8, cv::Mat &cr_h, cv::Mat &cb_h,
    double sensor_gain, bool use_bayer_nr, BayerConversion bayer,
    void (*rows_done)(void *, int), void *rows_ctx) {
  CV_Assert(raw.type() == CV_8UC1);
  const int width = raw.cols;
  const int height = raw.rows;
  CV_Assert(width >= 36 && height >= 4 &&
            (width & 3) == 0 && (height & 3) == 0);

  PrepareLutsForFrame(raw, bayer);
  const BayerNrParams nr = MakeBayerNrParams(sensor_gain, raw);
  NeonWbRowPlan plan;
  const bool swap_red_blue =
      bayer == BayerConversion::kColorBayerBg2Bgr;
  InitNeonWbRowPlan(swap_red_blue, use_bayer_nr, nr, plan);

  const int half_height = height / 2;
  y8.create(height, width, CV_8U);
  cr_h.create(half_height, width / 2, CV_8U);
  cb_h.create(half_height, width / 2, CV_8U);

  // The interleaved ring is the fallback for the diagnostic switch that
  // disables the A64 LUT backend. Frames without host BayerNR (low gain, or
  // BayerNR already applied by the camera FPGA) also take the planar ring:
  // A78AE front 2.17 -> 2.07 ms, bit-exact. CYPERSTEREO_FAST_DISABLE_PLANAR_
  // FRONT_NO_NR restores the interleaved path for those frames.
  static const bool planar_without_nr =
      std::getenv("CYPERSTEREO_FAST_DISABLE_PLANAR_FRONT_NO_NR") == nullptr;
  if ((!use_bayer_nr && !planar_without_nr) || !plan.use_neon_lut) {
    static thread_local cv::Mat wb_interleaved_ring;
    wb_interleaved_ring.create(4, width, CV_8UC1);
    int row_tag[4] = {-1, -1, -1, -1};
    const auto ensure_row = [&](int y) {
      const int slot = y & 3;
      if (row_tag[slot] == y) return;
      ApplyPreparedRowNeon(
          raw, y, wb_interleaved_ring.ptr<uchar>(slot), plan);
      row_tag[slot] = y;
    };
    const auto ring_row = [&](int y) -> const uchar * {
      CV_DbgAssert(row_tag[y & 3] == y);
      return wb_interleaved_ring.ptr<uchar>(y & 3);
    };
    for (int yh = 0; yh < half_height; ++yh) {
      const int r0 = 2 * yh;
      const int r1 = r0 + 1;
      const bool replicate_top = r0 == 0;
      const bool replicate_bottom = r1 == height - 1;
      if (replicate_top) {
        ensure_row(0); ensure_row(1); ensure_row(2);
      } else if (replicate_bottom) {
        ensure_row(height - 3); ensure_row(height - 2);
        ensure_row(height - 1);
      } else {
        ensure_row(r0 - 1); ensure_row(r0);
        ensure_row(r1); ensure_row(r1 + 1);
      }
      const int before_y = replicate_top ? r0 : r0 - 1;
      const int after_y = replicate_bottom ? r1 : r1 + 1;
      FusedDemosaicFrontPairNeon(
          ring_row(before_y), ring_row(r0), ring_row(r1),
          ring_row(after_y), width, replicate_top, replicate_bottom,
          swap_red_blue, y8.ptr<uchar>(r0), y8.ptr<uchar>(r1),
          cr_h.ptr<uchar>(yh), cb_h.ptr<uchar>(yh));
      if (rows_done) rows_done(rows_ctx, r1 + 1);
    }
    return;
  }

  // Planar production path. Four rows still occupy exactly 4*W bytes;
  // each row's first W/2 bytes hold even CFA columns and its second half odd
  // columns. Advancing an output pair retains two rows and replaces two.
  bool notify_rows = false;
  const auto process_range = [&](int begin_pair, int end_pair) {
  static thread_local cv::Mat wb_planar_ring;
  wb_planar_ring.create(4, width, CV_8UC1);
  int row_tag[4] = {-1, -1, -1, -1};
  const auto ensure_planar_row = [&](int y) {
    const int slot = y & 3;
    if (row_tag[slot] == y) return;
    uchar *const row = wb_planar_ring.ptr<uchar>(slot);
    ApplyPreparedRowPlanarNeon(
        raw, y, row, row + width / 2, plan);
    row_tag[slot] = y;
  };
  const auto planar_row = [&](int y) -> EaPlanarBayerRow {
    CV_DbgAssert(row_tag[y & 3] == y);
    const uchar *const row = wb_planar_ring.ptr<uchar>(y & 3);
    return EaPlanarBayerRow{row, row + width / 2};
  };

  // Each shard has its own scratch and real image-border checks.
  const bool front_rows = FastNeonFrontRowsEnabled();
  for (int yh = begin_pair; yh < end_pair; ++yh) {
    const int r0 = 2 * yh;
    const int r1 = r0 + 1;
    const bool replicate_top = r0 == 0;
    const bool replicate_bottom = r1 == height - 1;
    if (replicate_top) {
      ensure_planar_row(0);
      ensure_planar_row(1);
      ensure_planar_row(2);
    } else if (replicate_bottom) {
      ensure_planar_row(height - 3);
      ensure_planar_row(height - 2);
      ensure_planar_row(height - 1);
    } else {
      ensure_planar_row(r0 - 1);
      ensure_planar_row(r0);
      ensure_planar_row(r1);
      ensure_planar_row(r1 + 1);
    }
    const int before_y = replicate_top ? r0 : r0 - 1;
    const int after_y = replicate_bottom ? r1 : r1 + 1;
    FusedDemosaicFrontPairPlanarNeon(
        planar_row(before_y), planar_row(r0), planar_row(r1),
        planar_row(after_y), width, replicate_top, replicate_bottom,
        swap_red_blue, y8.ptr<uchar>(r0), y8.ptr<uchar>(r1),
        cr_h.ptr<uchar>(yh), cb_h.ptr<uchar>(yh), front_rows);
    if (notify_rows) rows_done(rows_ctx, r1 + 1);
  }
  };
  const int lane = FastIspBigLittleLane();
  if (lane >= 0 && FastIspBigLittleStageEnabled("front")) {
    GetFastIspLittleLaneHelper(lane).RunRanges(
        half_height, FastIspBigLittleStageWeight("front"), process_range);
  } else {
    notify_rows = rows_done != nullptr;
    process_range(0, half_height);
  }
}
#endif  // __aarch64__
#endif  // CYPERSTEREO_HAVE_NEON

#if defined(CYPERSTEREO_HAVE_NEON)
inline bool UseNeonGauss5() {
  // Cached A/B switch, same convention as the other NEON kernels.
  static const bool enabled =
      std::getenv("CYPERSTEREO_DISABLE_NEON_GAUSS5") == nullptr;
  return enabled;
}

#if defined(__aarch64__)
inline bool UseChromaFullStreamNeon() {
  // Independent opt-out keeps production A/B possible without changing the
  // established global Gaussian switch or any downstream gate selection.
  static const bool enabled =
      std::getenv("CYPERSTEREO_DISABLE_CHROMA_FULLSTREAM") == nullptr;
  return enabled;
}
#endif

// Separable [1 4 6 4 1]/16 Gaussian, u8 -> u8, BORDER_REFLECT_101 --
// exactly cv::GaussianBlur(src, dst, Size(5,5), 0) for CV_8U (OpenCV's
// bit-exact fixed-point path; verified maxdiff 0 on the board). OpenCV
// 4.5.4's aarch64 row filter leaves ~30% on the table: measured on an A76
// 1.66 -> 1.17 ms full res, 0.84 -> 0.59 ms for the two half-res chroma
// planes. Horizontal pass emits u16 sums (max 255*16 = 4080), vertical
// pass accumulates u16*[1 4 6 4 1] in u32 and rounds once: (v + 128) >> 8.
// Horizontal pass for one row: u8 src -> u16 [1 4 6 4 1] sums with
// REFLECT_101 ends.
#if defined(__aarch64__)
inline bool FastNeonGauss5HAsmEnabled() {
  static const bool enabled =
      !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_NEON_GAUSS5H_ASM");
  return enabled;
}

// Interior of Gauss5HRowNeon: 16 outputs per step from s[-2..17]. GCC 9
// splits each vget_low/vget_high operand with a d-register move (10 of the
// 28 loop instructions); UADDL2/UMLAL2 read the high halves directly.
static __attribute__((noinline)) void Gauss5HBlocksAsm(const uchar *s,
                                                       ushort *t,
                                                       int64_t blocks) {
  __asm__ volatile(
      "movi v6.8h, #4\n\t"
      "movi v7.16b, #6\n\t"
      "1:\n\t"
      "ldr q0, [%[s]]\n\t"
      "ldur q1, [%[s], #1]\n\t"
      "ldur q2, [%[s], #2]\n\t"
      "ldur q3, [%[s], #3]\n\t"
      "ldur q4, [%[s], #4]\n\t"
      "add %[s], %[s], #16\n\t"
      "uaddl v16.8h, v0.8b, v4.8b\n\t"
      "uaddl2 v17.8h, v0.16b, v4.16b\n\t"
      "uaddl v18.8h, v1.8b, v3.8b\n\t"
      "uaddl2 v19.8h, v1.16b, v3.16b\n\t"
      "mla v16.8h, v18.8h, v6.8h\n\t"
      "mla v17.8h, v19.8h, v6.8h\n\t"
      "umlal v16.8h, v2.8b, v7.8b\n\t"
      "umlal2 v17.8h, v2.16b, v7.16b\n\t"
      "stp q16, q17, [%[t]], #32\n\t"
      "subs %[n], %[n], #1\n\t"
      "b.ne 1b\n\t"
      : [s] "+r"(s), [t] "+r"(t), [n] "+r"(blocks)
      :
      : "v0", "v1", "v2", "v3", "v4", "v6", "v7", "v16", "v17", "v18",
        "v19", "cc", "memory");
}
#endif

inline void Gauss5HRowNeon(const uchar *s, ushort *t, int W) {
  const auto at = [&](int x) {
    x = x < 0 ? -x : (x >= W ? 2 * W - 2 - x : x);  // reflect101
    return static_cast<int>(s[x]);
  };
  for (int x = 0; x < 2; ++x)
    t[x] = static_cast<ushort>(at(x - 2) + 4 * at(x - 1) + 6 * at(x) +
                               4 * at(x + 1) + at(x + 2));
  int x = 2;
#if defined(__aarch64__)
  if (W >= 20 && FastNeonGauss5HAsmEnabled()) {
    const int64_t blocks = (W - 4) / 16;
    Gauss5HBlocksAsm(s, t + 2, blocks);
    x += static_cast<int>(blocks * 16);
  }
#endif
  for (; x + 16 + 2 <= W; x += 16) {
    const uint8x16_t m2 = vld1q_u8(s + x - 2);
    const uint8x16_t m1 = vld1q_u8(s + x - 1);
    const uint8x16_t c0 = vld1q_u8(s + x);
    const uint8x16_t p1 = vld1q_u8(s + x + 1);
    const uint8x16_t p2 = vld1q_u8(s + x + 2);
    uint16x8_t lo = vaddl_u8(vget_low_u8(m2), vget_low_u8(p2));
    uint16x8_t hi = vaddl_u8(vget_high_u8(m2), vget_high_u8(p2));
    const uint16x8_t s1lo = vaddl_u8(vget_low_u8(m1), vget_low_u8(p1));
    const uint16x8_t s1hi = vaddl_u8(vget_high_u8(m1), vget_high_u8(p1));
    lo = vmlaq_n_u16(lo, s1lo, 4);
    hi = vmlaq_n_u16(hi, s1hi, 4);
    const uint8x8_t six = vdup_n_u8(6);
    lo = vmlal_u8(lo, vget_low_u8(c0), six);
    hi = vmlal_u8(hi, vget_high_u8(c0), six);
    vst1q_u16(t + x, lo);
    vst1q_u16(t + x + 8, hi);
  }
  for (; x < W - 2; ++x)
    t[x] = static_cast<ushort>(s[x - 2] + 4 * s[x - 1] + 6 * s[x] +
                               4 * s[x + 1] + s[x + 2]);
  for (int xb = std::max(2, W - 2); xb < W; ++xb)
    t[xb] = static_cast<ushort>(at(xb - 2) + 4 * at(xb - 1) + 6 * at(xb) +
                                4 * at(xb + 1) + at(xb + 2));
}

// Vertical pass for one output row from five h-sum rows.
inline void Gauss5VRowNeon(const ushort *r0, const ushort *r1,
                           const ushort *r2, const ushort *r3,
                           const ushort *r4, uchar *d, int W) {
  int x = 0;
  for (; x + 8 <= W; x += 8) {
    const uint16x8_t a0 = vld1q_u16(r0 + x);
    const uint16x8_t a1 = vld1q_u16(r1 + x);
    const uint16x8_t a2 = vld1q_u16(r2 + x);
    const uint16x8_t a3 = vld1q_u16(r3 + x);
    const uint16x8_t a4 = vld1q_u16(r4 + x);
    // Horizontal sums are <=4080, so the complete vertical numerator is
    // <=65280 and remains exact in u16 (including +128: 65408).
    uint16x8_t sum = vaddq_u16(a0, a4);
    sum = vmlaq_n_u16(sum, vaddq_u16(a1, a3), 4);
    sum = vmlaq_n_u16(sum, a2, 6);
    sum = vaddq_u16(sum, vdupq_n_u16(128));
    vst1_u8(d + x, vmovn_u16(vshrq_n_u16(sum, 8)));
  }
  for (; x < W; ++x) {
    const int v = r0[x] + 4 * r1[x] + 6 * r2[x] + 4 * r3[x] + r4[x];
    d[x] = static_cast<uchar>((v + 128) >> 8);
  }
}

inline void Gauss5NeonU8(const cv::Mat &src, cv::Mat &dst, cv::Mat &tmp16) {
  const int W = src.cols, H = src.rows;
  dst.create(H, W, CV_8U);
  tmp16.create(H, W, CV_16U);
  for (int y = 0; y < H; ++y)
    Gauss5HRowNeon(src.ptr<uchar>(y), tmp16.ptr<ushort>(y), W);
  for (int y = 0; y < H; ++y) {
    const int ym2 = y - 2 < 0 ? 2 - y : y - 2;
    const int ym1 = y - 1 < 0 ? 1 - y : y - 1;
    const int yp1 = y + 1 >= H ? 2 * H - 2 - (y + 1) : y + 1;
    const int yp2 = y + 2 >= H ? 2 * H - 2 - (y + 2) : y + 2;
    Gauss5VRowNeon(tmp16.ptr<ushort>(ym2), tmp16.ptr<ushort>(ym1),
                   tmp16.ptr<ushort>(y), tmp16.ptr<ushort>(yp1),
                   tmp16.ptr<ushort>(yp2), dst.ptr<uchar>(y), W);
  }
}

#if defined(__aarch64__)
// Exact vertical Gaussian for two adjacent rows.  The two 5-tap windows
// share four horizontal-sum rows, so six vector loads replace ten.  Each
// accumulator follows Gauss5VRowNeon's operation and rounding order.
inline void Gauss5VPair8Neon(
    const ushort *r0, const ushort *r1, const ushort *r2,
    const ushort *r3, const ushort *r4, const ushort *r5, int x,
    uint8x8_t &top, uint8x8_t &bottom) {
  const uint16x8_t a0 = vld1q_u16(r0 + x);
  const uint16x8_t a1 = vld1q_u16(r1 + x);
  const uint16x8_t a2 = vld1q_u16(r2 + x);
  const uint16x8_t a3 = vld1q_u16(r3 + x);
  const uint16x8_t a4 = vld1q_u16(r4 + x);
  const uint16x8_t a5 = vld1q_u16(r5 + x);
  uint16x8_t sum_top = vaddq_u16(a0, a4);
  sum_top = vmlaq_n_u16(sum_top, vaddq_u16(a1, a3), 4);
  sum_top = vmlaq_n_u16(sum_top, a2, 6);
  uint16x8_t sum_bottom = vaddq_u16(a1, a5);
  sum_bottom = vmlaq_n_u16(sum_bottom, vaddq_u16(a2, a4), 4);
  sum_bottom = vmlaq_n_u16(sum_bottom, a3, 6);
  top = vrshrn_n_u16(sum_top, 8);
  bottom = vrshrn_n_u16(sum_bottom, 8);
}

// Exact (c0+c1+c2+c3+8)>>4 pooling.  LD4 gathers eight groups of
// consecutive four columns, and RSHRN performs the established +8/shift/
// narrow in one instruction.  All sums are <=4080, so u16 is lossless.
inline void PoolLumaAbs4Neon(const ushort *colsum, uchar *output,
                             int quarter_width, bool two_rows = false) {
  int xq = 0;
  for (; xq + 8 <= quarter_width; xq += 8) {
    const uint16x8x4_t columns = vld4q_u16(colsum + 4 * xq);
    const uint16x8_t sum = vaddq_u16(
        vaddq_u16(columns.val[0], columns.val[1]),
        vaddq_u16(columns.val[2], columns.val[3]));
    vst1_u8(output + xq,
            two_rows ? vrshrn_n_u16(sum, 3) : vrshrn_n_u16(sum, 4));
  }
  for (; xq < quarter_width; ++xq) {
    const int x = xq << 2;
    const int sum = colsum[x] + colsum[x + 1] +
                    colsum[x + 2] + colsum[x + 3];
    output[xq] = static_cast<uchar>(two_rows ? (sum + 4) >> 3
                                             : (sum + 8) >> 4);
  }
}
#endif

#if defined(__aarch64__)
// Fully-fused luma chain (gauss5 + |y8-blur| 4x4 pooling + guided-stats
// decimation) built on the paired row kernel above. The blurred plane and
// single-row temporary are never materialized: only the 8-row u16 ring is
// retained. Outputs use the exact equations and rounding of the established
// path; paired adjacent rows share four horizontal-sum loads.
// two_rows (CYPERSTEREO_FAST_LUMA_LITE) pools the band-pass energy over the
// top 4x2 of each cell only; yq8/sq16 are unchanged.
//
// The stream form lets the front feed rows as it writes them: Advance(n)
// emits every quarter row whose source rows all lie below row n, so the y8
// rows are consumed while still cached instead of re-read from DRAM.
class FusedLumaChainStreamNeon {
 public:
  void Begin(const cv::Mat &y8, cv::Mat &hf_q8, cv::Mat &colsum,
             cv::Mat &yq8, cv::Mat &sq16, cv::Mat &ring, bool two_rows) {
    y8_ = &y8;
    hf_q8_ = &hf_q8;
    yq8_ = &yq8;
    sq16_ = &sq16;
    W_ = y8.cols;
    H_ = y8.rows;
    qW_ = W_ / 4;
    qH_ = H_ / 4;
    two_rows_ = two_rows;
    hf_q8.create(qH_, qW_, CV_8U);
    colsum.create(1, W_, CV_16U);
    yq8.create(qH_, qW_, CV_8U);
    sq16.create(qH_, qW_, CV_16U);
    ring.create(8, W_, CV_16U);
    for (int i = 0; i < 8; ++i) rr_[i] = ring.ptr<ushort>(i);
    cs_ = colsum.ptr<ushort>(0);
    next_h_ = 0;
    next_yq_ = 0;
  }

  void Advance(int rows_ready) {
    while (next_yq_ < qH_) {
      const int need =
          (std::min)(4 * next_yq_ + (two_rows_ ? 3 : 5), H_ - 1);
      if (need >= rows_ready) return;
      EmitQuarterRow(next_yq_++);
    }
  }

  int QuarterRowsDone() const { return next_yq_; }

 private:
  void EmitQuarterRow(int yq);

  const cv::Mat *y8_ = nullptr;
  cv::Mat *hf_q8_ = nullptr, *yq8_ = nullptr, *sq16_ = nullptr;
  ushort *rr_[8] = {};
  ushort *cs_ = nullptr;
  int W_ = 0, H_ = 0, qW_ = 0, qH_ = 0;
  int next_h_ = 0, next_yq_ = 0;
  bool two_rows_ = false;
};

inline void FusedLumaChainStreamNeon::EmitQuarterRow(int yq) {
  const cv::Mat &y8 = *y8_;
  const int W = W_, H = H_, qW = qW_;
  const bool two_rows = two_rows_;
  ushort *const *rr = rr_;
  ushort *cs = cs_;
  const auto fill_h = [&](int upto) {
    for (; next_h_ <= upto && next_h_ < H; ++next_h_)
      Gauss5HRowNeon(y8.ptr<uchar>(next_h_), rr[next_h_ & 7], W);
  };
  {
    std::memset(cs, 0, W * sizeof(ushort));
    {
      // TBL returns zero for the out-of-range lanes; only the low four
      // selected bytes are stored. This extracts blur[x+0,4,8,12] without
      // materialising and then reloading a full blurred row.
      static const uint8_t kEveryFourthBytes[16] = {
          0, 4, 8, 12, 255, 255, 255, 255,
          255, 255, 255, 255, 255, 255, 255, 255};
      const uint8x16_t every_fourth = vld1q_u8(kEveryFourthBytes);
      uchar *quarter_luma = yq8_->ptr<uchar>(yq);
      ushort *quarter_square = sq16_->ptr<ushort>(yq);
      const auto reflect_y = [&](int y) {
        return y < 0 ? -y : (y >= H ? 2 * H - 2 - y : y);
      };
      for (int pair = 0; pair < (two_rows ? 1 : 2); ++pair) {
        const int y0 = 4 * yq + 2 * pair;
        const int y1 = y0 + 1;
        fill_h(y1 + 2);
        const ushort *rows[6];
        for (int k = -2; k <= 3; ++k)
          rows[k + 2] = rr[reflect_y(y0 + k) & 7];
        const uchar *source0 = y8.ptr<uchar>(y0);
        const uchar *source1 = y8.ptr<uchar>(y1);
        int x = 0;
        for (; x + 16 <= W; x += 16) {
          uint8x8_t top_lo, bottom_lo, top_hi, bottom_hi;
          Gauss5VPair8Neon(rows[0], rows[1], rows[2], rows[3],
                            rows[4], rows[5], x, top_lo, bottom_lo);
          Gauss5VPair8Neon(rows[0], rows[1], rows[2], rows[3],
                            rows[4], rows[5], x + 8, top_hi, bottom_hi);
          const uint8x16_t top = vcombine_u8(top_lo, top_hi);
          const uint8x16_t bottom = vcombine_u8(bottom_lo, bottom_hi);
          const uint8x16_t delta0 =
              vabdq_u8(vld1q_u8(source0 + x), top);
          const uint8x16_t delta1 =
              vabdq_u8(vld1q_u8(source1 + x), bottom);
          uint16x8_t sum_lo = vld1q_u16(cs + x);
          uint16x8_t sum_hi = vld1q_u16(cs + x + 8);
          sum_lo = vaddw_u8(sum_lo, vget_low_u8(delta0));
          sum_lo = vaddw_u8(sum_lo, vget_low_u8(delta1));
          sum_hi = vaddw_u8(sum_hi, vget_high_u8(delta0));
          sum_hi = vaddw_u8(sum_hi, vget_high_u8(delta1));
          vst1q_u16(cs + x, sum_lo);
          vst1q_u16(cs + x + 8, sum_hi);
          if (pair == 0) {
            const uint8x8_t samples =
                vget_low_u8(vqtbl1q_u8(top, every_fourth));
            // Use memcpy for the four-byte scalar store: cv::Mat guarantees
            // byte access here, but casting that address to uint32_t * would
            // impose an unnecessary alignment/effective-type requirement.
            const uint32_t packed =
                vget_lane_u32(vreinterpret_u32_u8(samples), 0);
            std::memcpy(quarter_luma + (x >> 2), &packed, sizeof(packed));
            const uint16x8_t squares = vmull_u8(samples, samples);
            vst1_u16(quarter_square + (x >> 2),
                     vget_low_u16(squares));
          }
        }
        for (; x < W; ++x) {
          const int top_sum = rows[0][x] + 4 * rows[1][x] +
                              6 * rows[2][x] + 4 * rows[3][x] + rows[4][x];
          const int bottom_sum = rows[1][x] + 4 * rows[2][x] +
                                 6 * rows[3][x] + 4 * rows[4][x] + rows[5][x];
          const uchar top = static_cast<uchar>((top_sum + 128) >> 8);
          const uchar bottom = static_cast<uchar>((bottom_sum + 128) >> 8);
          cs[x] = static_cast<ushort>(
              cs[x] + std::abs(source0[x] - top) +
              std::abs(source1[x] - bottom));
          // qW intentionally floors W/4, matching the established path.
          // Do not emit a partial group when W is not divisible by four.
          if (pair == 0 && (x & 3) == 0 && x < 4 * qW) {
            const int xq = x >> 2;
            quarter_luma[xq] = top;
            quarter_square[xq] = static_cast<ushort>(top * top);
          }
        }
      }
    }
    uchar *po = hf_q8_->ptr<uchar>(yq);
    PoolLumaAbs4Neon(cs, po, qW, two_rows);
  }
}

// Feed the luma chain from the streamed front (default on).
inline bool FastFrontLumaStreamEnabled() {
  static const bool enabled =
      std::getenv("CYPERSTEREO_FAST_DISABLE_FRONT_LUMA_STREAM") == nullptr;
  return enabled;
}

// Front row pairs produced between luma chain updates. A72: 1 -> 8 pairs
// lowers the four-camera stage sum 12.94 -> 12.78 ms.
inline int FastFrontStreamBatchPairs() {
  static const int pairs = [] {
    const char *value = std::getenv("CYPERSTEREO_FAST_FRONT_STREAM_BATCH");
    const int parsed = value ? std::atoi(value) : 8;
    return parsed < 1 ? 1 : (parsed > 256 ? 256 : parsed);
  }();
  return pairs;
}

inline void FusedLumaChainNeon(const cv::Mat &y8, cv::Mat &hf_q8,
                               cv::Mat &colsum, cv::Mat &yq8, cv::Mat &sq16,
                               cv::Mat &ring, bool two_rows = false) {
  FusedLumaChainStreamNeon stream;
  stream.Begin(y8, hf_q8, colsum, yq8, sq16, ring, two_rows);
  stream.Advance(y8.rows);
}
#endif  // defined(__aarch64__)
#endif

#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
inline bool UseChromaFullStreamAvx2() {
  static const bool enabled =
      std::getenv("CYPERSTEREO_DISABLE_CHROMA_FULLSTREAM") == nullptr;
  return enabled;
}
#endif

// gauss5 dispatch: NEON kernel on ARM, cv::GaussianBlur elsewhere.
inline void Gauss5U8(const cv::Mat &src, cv::Mat &dst, cv::Mat &tmp16) {
#if defined(CYPERSTEREO_HAVE_NEON)
  if (UseNeonGauss5()) {
    Gauss5NeonU8(src, dst, tmp16);
    return;
  }
#endif
  (void)tmp16;
  cv::GaussianBlur(src, dst, cv::Size(5, 5), 0);
}

#if defined(CYPERSTEREO_HAVE_NEON)
inline bool UseNeonGuided() {
  static const bool enabled =
      std::getenv("CYPERSTEREO_DISABLE_NEON_GUIDED") == nullptr;
  return enabled;
}

inline bool UseFusedLumaChain() {
  static const bool enabled =
      std::getenv("CYPERSTEREO_DISABLE_FUSED_LUMA") == nullptr;
  return enabled;
}

inline bool UseStreamedGuidedStatsNeon() {
  static const bool enabled =
      std::getenv("CYPERSTEREO_DISABLE_STREAMED_GUIDED") == nullptr;
  return enabled;
}

// Integer rewrite of the guided-filter stats block for ARM. Replaces
// resize(INTER_NEAREST) + two f32 boxFilters + cv::multiply + the scalar
// a/b loop + two u16 boxFilters (six OpenCV dispatches on an 82K-px grid)
// with three fused passes over integer sliding sums. Box3 with
// BORDER_REFLECT == index clamping for a 3-tap kernel, so borders match
// cv::boxFilter exactly. The variance is computed EXACTLY as integers
// (num = 9*sum(x^2) - sum(x)^2 <= 5.3M, f32-24bit-exact) and
// a = num/(num+9^2*eps) equals var/(var+eps) algebraically; only the f32
// evaluation ORDER differs from the reference, measured a/b maxdiff 1 LSB
// (of 4096) on 0.1%/0.05% of cells -- less than the coefficient
// quantization step. mean_i (f32, used by the shadow gate) matches the
// reference within f32 rounding (measured maxdiff 0.0000). A76: 1.24 ->
// 0.51 ms.
// Stats core taking the already-decimated quarter grid (yq8 = NN sites of
// the blurred plane, sq16 = their squares). Split out so the fused luma
// chain (which produces yq8/sq16 as a by-product) can call it directly.
inline void GuidedStatsFromDecimNeon(const cv::Mat &yq8, const cv::Mat &sq16,
                                     cv::Mat &a_q16, cv::Mat &b_q16,
                                     cv::Mat &mean_i, float eps = 20.0f) {
  const float eps81 = 81.0f * eps;
  static thread_local cv::Mat vs16, vs32, a_q, b_q, hs_a, hs_b;
  const int qW = yq8.cols, qH = yq8.rows;
  const cv::Size quarter(qW, qH);
  vs16.create(quarter, CV_16U);
  vs32.create(quarter, CV_32S);
  a_q.create(quarter, CV_16U);
  b_q.create(quarter, CV_16U);
  mean_i.create(quarter, CV_32F);

  // Pass 2: vertical 3-row sums (rows clamped == BORDER_REFLECT for r=1).
  for (int y = 0; y < qH; ++y) {
    const uchar *r0 = yq8.ptr<uchar>(y > 0 ? y - 1 : 0);
    const uchar *r1 = yq8.ptr<uchar>(y);
    const uchar *r2 = yq8.ptr<uchar>(y < qH - 1 ? y + 1 : qH - 1);
    const ushort *q0 = sq16.ptr<ushort>(y > 0 ? y - 1 : 0);
    const ushort *q1 = sq16.ptr<ushort>(y);
    const ushort *q2 = sq16.ptr<ushort>(y < qH - 1 ? y + 1 : qH - 1);
    ushort *v16 = vs16.ptr<ushort>(y);
    int *v32 = vs32.ptr<int>(y);
    int x = 0;
    for (; x + 8 <= qW; x += 8) {
      const uint8x8_t a = vld1_u8(r0 + x), b = vld1_u8(r1 + x),
                      c = vld1_u8(r2 + x);
      vst1q_u16(v16 + x, vaddw_u8(vaddl_u8(a, b), c));
      const uint16x8_t s0 = vld1q_u16(q0 + x);
      const uint16x8_t s1 = vld1q_u16(q1 + x);
      const uint16x8_t s2 = vld1q_u16(q2 + x);
      uint32x4_t lo = vaddl_u16(vget_low_u16(s0), vget_low_u16(s1));
      uint32x4_t hi = vaddl_u16(vget_high_u16(s0), vget_high_u16(s1));
      lo = vaddw_u16(lo, vget_low_u16(s2));
      hi = vaddw_u16(hi, vget_high_u16(s2));
      vst1q_s32(v32 + x, vreinterpretq_s32_u32(lo));
      vst1q_s32(v32 + x + 4, vreinterpretq_s32_u32(hi));
    }
    for (; x < qW; ++x) {
      v16[x] = static_cast<ushort>(r0[x] + r1[x] + r2[x]);
      v32[x] = q0[x] + q1[x] + q2[x];
    }
  }

  // Pass 3: horizontal 3-sums + a/b/mean arithmetic in one walk.
  for (int y = 0; y < qH; ++y) {
    const ushort *v16 = vs16.ptr<ushort>(y);
    const int *v32 = vs32.ptr<int>(y);
    ushort *pa = a_q.ptr<ushort>(y);
    ushort *pb = b_q.ptr<ushort>(y);
    float *pm = mean_i.ptr<float>(y);
    const auto scalar_px = [&](int x) {
      const int xl = x > 0 ? x - 1 : 0, xr = x < qW - 1 ? x + 1 : qW - 1;
      const int m9 = v16[xl] + v16[x] + v16[xr];
      const int s9 = v32[xl] + v32[x] + v32[xr];
      int num = 9 * s9 - m9 * m9;
      if (num < 0) num = 0;
      const float af =
          static_cast<float>(num) / (static_cast<float>(num) + eps81);
      const float m = static_cast<float>(m9) * (1.0f / 9.0f);
      pa[x] = static_cast<ushort>(af * 4096.0f + 0.5f);
      pb[x] = static_cast<ushort>((m - af * m) * 16.0f + 0.5f);
      pm[x] = m;
    };
    scalar_px(0);
    int x = 1;
    const float32x4_t k1620 = vdupq_n_f32(eps81);
    const float32x4_t k4096 = vdupq_n_f32(4096.0f);
    const float32x4_t kinv9x16 = vdupq_n_f32(16.0f / 9.0f);
    const float32x4_t kinv9 = vdupq_n_f32(1.0f / 9.0f);
    const float32x4_t khalf = vdupq_n_f32(0.5f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; x + 8 <= qW - 1; x += 8) {
      const uint16x8_t l = vld1q_u16(v16 + x - 1);
      const uint16x8_t c = vld1q_u16(v16 + x);
      const uint16x8_t r = vld1q_u16(v16 + x + 1);
      const uint16x8_t m9v = vaddq_u16(vaddq_u16(l, c), r);
      const int32x4_t s9lo = vaddq_s32(
          vaddq_s32(vld1q_s32(v32 + x - 1), vld1q_s32(v32 + x)),
          vld1q_s32(v32 + x + 1));
      const int32x4_t s9hi = vaddq_s32(
          vaddq_s32(vld1q_s32(v32 + x + 3), vld1q_s32(v32 + x + 4)),
          vld1q_s32(v32 + x + 5));
      const uint32x4_t m9lo = vmovl_u16(vget_low_u16(m9v));
      const uint32x4_t m9hi = vmovl_u16(vget_high_u16(m9v));
      const int32x4_t numlo = vmaxq_s32(
          vsubq_s32(vmulq_n_s32(s9lo, 9),
                    vreinterpretq_s32_u32(vmulq_u32(m9lo, m9lo))),
          vdupq_n_s32(0));
      const int32x4_t numhi = vmaxq_s32(
          vsubq_s32(vmulq_n_s32(s9hi, 9),
                    vreinterpretq_s32_u32(vmulq_u32(m9hi, m9hi))),
          vdupq_n_s32(0));
      const float32x4_t nlo = vcvtq_f32_s32(numlo);
      const float32x4_t nhi = vcvtq_f32_s32(numhi);
      const float32x4_t alo = vdivq_f32(nlo, vaddq_f32(nlo, k1620));
      const float32x4_t ahi = vdivq_f32(nhi, vaddq_f32(nhi, k1620));
      const float32x4_t mlo = vcvtq_f32_u32(m9lo);
      const float32x4_t mhi = vcvtq_f32_u32(m9hi);
      const uint32x4_t palo = vcvtq_u32_f32(vmlaq_f32(khalf, alo, k4096));
      const uint32x4_t pahi = vcvtq_u32_f32(vmlaq_f32(khalf, ahi, k4096));
      const uint32x4_t pblo = vcvtq_u32_f32(
          vmlaq_f32(khalf, vmulq_f32(mlo, kinv9x16), vsubq_f32(one, alo)));
      const uint32x4_t pbhi = vcvtq_u32_f32(
          vmlaq_f32(khalf, vmulq_f32(mhi, kinv9x16), vsubq_f32(one, ahi)));
      vst1q_u16(pa + x, vcombine_u16(vmovn_u32(palo), vmovn_u32(pahi)));
      vst1q_u16(pb + x, vcombine_u16(vmovn_u32(pblo), vmovn_u32(pbhi)));
      vst1q_f32(pm + x, vmulq_f32(mlo, kinv9));
      vst1q_f32(pm + x + 4, vmulq_f32(mhi, kinv9));
    }
    for (; x < qW - 1; ++x) scalar_px(x);
    scalar_px(qW - 1);
  }

  // Pass 4: box3 smoothing of a/b as integer sliding sums; the exact
  // round(sum/9) matches cv::boxFilter's normalized u16 output (sum <=
  // 9*4096 is f32-exact, and sum/9 never lands on a .5 tie).
  hs_a.create(quarter, CV_32S);
  hs_b.create(quarter, CV_32S);
  for (int y = 0; y < qH; ++y) {
    const ushort *sa = a_q.ptr<ushort>(y);
    const ushort *sb = b_q.ptr<ushort>(y);
    int *ha = hs_a.ptr<int>(y);
    int *hb = hs_b.ptr<int>(y);
    ha[0] = 2 * sa[0] + sa[1];
    hb[0] = 2 * sb[0] + sb[1];
    for (int x = 1; x < qW - 1; ++x) {
      ha[x] = sa[x - 1] + sa[x] + sa[x + 1];
      hb[x] = sb[x - 1] + sb[x] + sb[x + 1];
    }
    ha[qW - 1] = sa[qW - 2] + 2 * sa[qW - 1];
    hb[qW - 1] = sb[qW - 2] + 2 * sb[qW - 1];
  }
  a_q16.create(quarter, CV_16U);
  b_q16.create(quarter, CV_16U);
  const float32x4_t inv9 = vdupq_n_f32(1.0f / 9.0f);
  const float32x4_t half = vdupq_n_f32(0.5f);
  for (int y = 0; y < qH; ++y) {
    const int *a0 = hs_a.ptr<int>(y > 0 ? y - 1 : 0);
    const int *a1 = hs_a.ptr<int>(y);
    const int *a2 = hs_a.ptr<int>(y < qH - 1 ? y + 1 : qH - 1);
    const int *b0 = hs_b.ptr<int>(y > 0 ? y - 1 : 0);
    const int *b1 = hs_b.ptr<int>(y);
    const int *b2 = hs_b.ptr<int>(y < qH - 1 ? y + 1 : qH - 1);
    ushort *da = a_q16.ptr<ushort>(y);
    ushort *db = b_q16.ptr<ushort>(y);
    int x = 0;
    for (; x + 4 <= qW; x += 4) {
      const int32x4_t s9a = vaddq_s32(
          vaddq_s32(vld1q_s32(a0 + x), vld1q_s32(a1 + x)),
          vld1q_s32(a2 + x));
      const int32x4_t s9b = vaddq_s32(
          vaddq_s32(vld1q_s32(b0 + x), vld1q_s32(b1 + x)),
          vld1q_s32(b2 + x));
      const uint32x4_t ra =
          vcvtq_u32_f32(vmlaq_f32(half, vcvtq_f32_s32(s9a), inv9));
      const uint32x4_t rb =
          vcvtq_u32_f32(vmlaq_f32(half, vcvtq_f32_s32(s9b), inv9));
      vst1_u16(da + x, vmovn_u32(ra));
      vst1_u16(db + x, vmovn_u32(rb));
    }
    for (; x < qW; ++x) {
      da[x] = static_cast<ushort>((a0[x] + a1[x] + a2[x]) / 9.0f + 0.5f);
      db[x] = static_cast<ushort>((b0[x] + b1[x] + b2[x]) / 9.0f + 0.5f);
    }
  }
}

// Row-streamed equivalent of GuidedStatsFromDecimNeon plus the subsequent
// gain-strength pass.  Only mean_i and the final a_q16/b_q16 planes survive:
// vertical source sums, raw coefficients and horizontal coefficient sums all
// use one row / three-row rings.  This removes six quarter-frame temporaries
// (about 1.5 MB per 1280x1024 camera) and applies strength while the rounded
// coefficients are still in registers.
//
// Every floating-point expression deliberately matches the existing NEON
// path.  In particular, raw a/b quantisation keeps vdiv/vmla and the same
// constants/order; the smoothed coefficient still rounds float(sum)/9 before
// the integer strength equation.  The u16 horizontal ring is lossless:
// 3*max(a)=12288 and 3*max(b)<=12240.
//
// Advance(n) consumes the quarter rows [0, n) of yq8/sq16 that are final, so
// the strip pipeline can interleave it with the luma chain.
class GuidedStatsStreamNeon {
 public:
  void Begin(const cv::Mat &yq8, const cv::Mat &sq16, cv::Mat &a_q16,
             cv::Mat &b_q16, cv::Mat &mean_i, int strength_q8,
             float eps = 20.0f) {
    static thread_local cv::Mat v16_row, v32_row, a_row, b_row;
    static thread_local cv::Mat hs_a_ring, hs_b_ring;
    const int qW = yq8.cols, qH = yq8.rows;
    CV_Assert(qW >= 2 && qH >= 2);
    CV_Assert(strength_q8 >= 0 && strength_q8 <= 256);
    const cv::Size quarter(qW, qH);
    v16_row.create(1, qW, CV_16U);
    v32_row.create(1, qW, CV_32S);
    a_row.create(1, qW, CV_16U);
    b_row.create(1, qW, CV_16U);
    hs_a_ring.create(3, qW, CV_16U);
    hs_b_ring.create(3, qW, CV_16U);
    a_q16.create(quarter, CV_16U);
    b_q16.create(quarter, CV_16U);
    mean_i.create(quarter, CV_32F);
    yq8_ = &yq8;
    sq16_ = &sq16;
    a_q16_ = &a_q16;
    b_q16_ = &b_q16;
    mean_i_ = &mean_i;
    v16_row_ = &v16_row;
    v32_row_ = &v32_row;
    a_row_ = &a_row;
    b_row_ = &b_row;
    hs_a_ring_ = &hs_a_ring;
    hs_b_ring_ = &hs_b_ring;
    qW_ = qW;
    qH_ = qH;
    strength_q8_ = strength_q8;
    eps81_ = 81.0f * eps;
    next_y_ = 0;
    finished_ = false;
  }

  void Advance(int rows_ready);

  int MeanRowsDone() const { return next_y_; }
  int CoeffRowsDone() const {
    return finished_ ? qH_ : (next_y_ > 0 ? next_y_ - 1 : 0);
  }

 private:
  const cv::Mat *yq8_ = nullptr, *sq16_ = nullptr;
  cv::Mat *a_q16_ = nullptr, *b_q16_ = nullptr, *mean_i_ = nullptr;
  cv::Mat *v16_row_ = nullptr, *v32_row_ = nullptr;
  cv::Mat *a_row_ = nullptr, *b_row_ = nullptr;
  cv::Mat *hs_a_ring_ = nullptr, *hs_b_ring_ = nullptr;
  int qW_ = 0, qH_ = 0, strength_q8_ = 0;
  float eps81_ = 0.0f;
  int next_y_ = 0;
  bool finished_ = false;
};

inline void GuidedStatsStreamNeon::Advance(int rows_ready) {
  if (finished_) return;
  const cv::Mat &yq8 = *yq8_;
  const cv::Mat &sq16 = *sq16_;
  cv::Mat &a_q16 = *a_q16_;
  cv::Mat &b_q16 = *b_q16_;
  cv::Mat &mean_i = *mean_i_;
  cv::Mat &v16_row = *v16_row_;
  cv::Mat &v32_row = *v32_row_;
  cv::Mat &a_row = *a_row_;
  cv::Mat &b_row = *b_row_;
  cv::Mat &hs_a_ring = *hs_a_ring_;
  cv::Mat &hs_b_ring = *hs_b_ring_;
  const int qW = qW_, qH = qH_;
  const int strength_q8 = strength_q8_;
  const float eps81 = eps81_;

  const float32x4_t k1620 = vdupq_n_f32(eps81);
  const float32x4_t k4096f = vdupq_n_f32(4096.0f);
  const float32x4_t kinv9x16 = vdupq_n_f32(16.0f / 9.0f);
  const float32x4_t kinv9 = vdupq_n_f32(1.0f / 9.0f);
  const float32x4_t khalf = vdupq_n_f32(0.5f);
  const float32x4_t one = vdupq_n_f32(1.0f);

  const auto emit_smoothed = [&](int out, const ushort *a0,
                                 const ushort *a1, const ushort *a2,
                                 const ushort *b0, const ushort *b1,
                                 const ushort *b2) {
    ushort *da = a_q16.ptr<ushort>(out);
    ushort *db = b_q16.ptr<ushort>(out);
    const uint32x4_t c4096 = vdupq_n_u32(4096);
    const uint32x4_t strength =
        vdupq_n_u32(static_cast<unsigned>(strength_q8));
    const uint32x4_t round128 = vdupq_n_u32(128);
    int x = 0;
    for (; x + 8 <= qW; x += 8) {
      const uint16x8_t s9a16 = vaddq_u16(
          vaddq_u16(vld1q_u16(a0 + x), vld1q_u16(a1 + x)),
          vld1q_u16(a2 + x));
      const uint16x8_t s9b16 = vaddq_u16(
          vaddq_u16(vld1q_u16(b0 + x), vld1q_u16(b1 + x)),
          vld1q_u16(b2 + x));
      const uint32x4_t s9alo = vmovl_u16(vget_low_u16(s9a16));
      const uint32x4_t s9ahi = vmovl_u16(vget_high_u16(s9a16));
      const uint32x4_t s9blo = vmovl_u16(vget_low_u16(s9b16));
      const uint32x4_t s9bhi = vmovl_u16(vget_high_u16(s9b16));
      uint32x4_t ra_lo = vcvtq_u32_f32(
          vmlaq_f32(khalf, vcvtq_f32_u32(s9alo), kinv9));
      uint32x4_t ra_hi = vcvtq_u32_f32(
          vmlaq_f32(khalf, vcvtq_f32_u32(s9ahi), kinv9));
      uint32x4_t rb_lo = vcvtq_u32_f32(
          vmlaq_f32(khalf, vcvtq_f32_u32(s9blo), kinv9));
      uint32x4_t rb_hi = vcvtq_u32_f32(
          vmlaq_f32(khalf, vcvtq_f32_u32(s9bhi), kinv9));
      ra_lo = vsubq_u32(
          c4096,
          vshrq_n_u32(vaddq_u32(
              vmulq_u32(vsubq_u32(c4096, ra_lo), strength), round128),
                       8));
      ra_hi = vsubq_u32(
          c4096,
          vshrq_n_u32(vaddq_u32(
              vmulq_u32(vsubq_u32(c4096, ra_hi), strength), round128),
                       8));
      rb_lo = vshrq_n_u32(
          vaddq_u32(vmulq_u32(rb_lo, strength), round128), 8);
      rb_hi = vshrq_n_u32(
          vaddq_u32(vmulq_u32(rb_hi, strength), round128), 8);
      vst1q_u16(da + x,
                vcombine_u16(vmovn_u32(ra_lo), vmovn_u32(ra_hi)));
      vst1q_u16(db + x,
                vcombine_u16(vmovn_u32(rb_lo), vmovn_u32(rb_hi)));
    }
    for (; x < qW; ++x) {
      const ushort raw_a = static_cast<ushort>(
          (static_cast<int>(a0[x]) + a1[x] + a2[x]) / 9.0f + 0.5f);
      const ushort raw_b = static_cast<ushort>(
          (static_cast<int>(b0[x]) + b1[x] + b2[x]) / 9.0f + 0.5f);
      const int one_minus_a = 4096 - raw_a;
      da[x] = static_cast<ushort>(
          4096 - ((one_minus_a * strength_q8 + 128) >> 8));
      db[x] = static_cast<ushort>(
          (static_cast<int>(raw_b) * strength_q8 + 128) >> 8);
    }
  };

  while (next_y_ < qH) {
    const int y = next_y_;
    if ((y < qH - 1 ? y + 1 : qH - 1) >= rows_ready) return;
    ++next_y_;
    const uchar *r0 = yq8.ptr<uchar>(y > 0 ? y - 1 : 0);
    const uchar *r1 = yq8.ptr<uchar>(y);
    const uchar *r2 = yq8.ptr<uchar>(y < qH - 1 ? y + 1 : qH - 1);
    const ushort *q0 = sq16.ptr<ushort>(y > 0 ? y - 1 : 0);
    const ushort *q1 = sq16.ptr<ushort>(y);
    const ushort *q2 = sq16.ptr<ushort>(y < qH - 1 ? y + 1 : qH - 1);
    ushort *v16 = v16_row.ptr<ushort>(0);
    int *v32 = v32_row.ptr<int>(0);
    int x = 0;
    for (; x + 8 <= qW; x += 8) {
      const uint8x8_t va = vld1_u8(r0 + x), vb = vld1_u8(r1 + x),
                      vc = vld1_u8(r2 + x);
      vst1q_u16(v16 + x, vaddw_u8(vaddl_u8(va, vb), vc));
      const uint16x8_t s0 = vld1q_u16(q0 + x);
      const uint16x8_t s1 = vld1q_u16(q1 + x);
      const uint16x8_t s2 = vld1q_u16(q2 + x);
      uint32x4_t lo = vaddl_u16(vget_low_u16(s0), vget_low_u16(s1));
      uint32x4_t hi = vaddl_u16(vget_high_u16(s0), vget_high_u16(s1));
      lo = vaddw_u16(lo, vget_low_u16(s2));
      hi = vaddw_u16(hi, vget_high_u16(s2));
      vst1q_s32(v32 + x, vreinterpretq_s32_u32(lo));
      vst1q_s32(v32 + x + 4, vreinterpretq_s32_u32(hi));
    }
    for (; x < qW; ++x) {
      v16[x] = static_cast<ushort>(r0[x] + r1[x] + r2[x]);
      v32[x] = q0[x] + q1[x] + q2[x];
    }

    ushort *pa = a_row.ptr<ushort>(0);
    ushort *pb = b_row.ptr<ushort>(0);
    float *pm = mean_i.ptr<float>(y);
    const auto scalar_px = [&](int px) {
      const int xl = px > 0 ? px - 1 : 0;
      const int xr = px < qW - 1 ? px + 1 : qW - 1;
      const int m9 = v16[xl] + v16[px] + v16[xr];
      const int s9 = v32[xl] + v32[px] + v32[xr];
      int num = 9 * s9 - m9 * m9;
      if (num < 0) num = 0;
      const float af =
          static_cast<float>(num) / (static_cast<float>(num) + eps81);
      const float m = static_cast<float>(m9) * (1.0f / 9.0f);
      pa[px] = static_cast<ushort>(af * 4096.0f + 0.5f);
      pb[px] = static_cast<ushort>((m - af * m) * 16.0f + 0.5f);
      pm[px] = m;
    };
    scalar_px(0);
    x = 1;
    for (; x + 8 <= qW - 1; x += 8) {
      const uint16x8_t l = vld1q_u16(v16 + x - 1);
      const uint16x8_t c = vld1q_u16(v16 + x);
      const uint16x8_t r = vld1q_u16(v16 + x + 1);
      const uint16x8_t m9v = vaddq_u16(vaddq_u16(l, c), r);
      const int32x4_t s9lo = vaddq_s32(
          vaddq_s32(vld1q_s32(v32 + x - 1), vld1q_s32(v32 + x)),
          vld1q_s32(v32 + x + 1));
      const int32x4_t s9hi = vaddq_s32(
          vaddq_s32(vld1q_s32(v32 + x + 3), vld1q_s32(v32 + x + 4)),
          vld1q_s32(v32 + x + 5));
      const uint32x4_t m9lo = vmovl_u16(vget_low_u16(m9v));
      const uint32x4_t m9hi = vmovl_u16(vget_high_u16(m9v));
      const int32x4_t numlo = vmaxq_s32(
          vsubq_s32(vmulq_n_s32(s9lo, 9),
                    vreinterpretq_s32_u32(vmulq_u32(m9lo, m9lo))),
          vdupq_n_s32(0));
      const int32x4_t numhi = vmaxq_s32(
          vsubq_s32(vmulq_n_s32(s9hi, 9),
                    vreinterpretq_s32_u32(vmulq_u32(m9hi, m9hi))),
          vdupq_n_s32(0));
      const float32x4_t nlo = vcvtq_f32_s32(numlo);
      const float32x4_t nhi = vcvtq_f32_s32(numhi);
      const float32x4_t alo = vdivq_f32(nlo, vaddq_f32(nlo, k1620));
      const float32x4_t ahi = vdivq_f32(nhi, vaddq_f32(nhi, k1620));
      const float32x4_t mlo = vcvtq_f32_u32(m9lo);
      const float32x4_t mhi = vcvtq_f32_u32(m9hi);
      const uint32x4_t palo =
          vcvtq_u32_f32(vmlaq_f32(khalf, alo, k4096f));
      const uint32x4_t pahi =
          vcvtq_u32_f32(vmlaq_f32(khalf, ahi, k4096f));
      const uint32x4_t pblo = vcvtq_u32_f32(vmlaq_f32(
          khalf, vmulq_f32(mlo, kinv9x16), vsubq_f32(one, alo)));
      const uint32x4_t pbhi = vcvtq_u32_f32(vmlaq_f32(
          khalf, vmulq_f32(mhi, kinv9x16), vsubq_f32(one, ahi)));
      vst1q_u16(pa + x,
                vcombine_u16(vmovn_u32(palo), vmovn_u32(pahi)));
      vst1q_u16(pb + x,
                vcombine_u16(vmovn_u32(pblo), vmovn_u32(pbhi)));
      vst1q_f32(pm + x, vmulq_f32(mlo, kinv9));
      vst1q_f32(pm + x + 4, vmulq_f32(mhi, kinv9));
    }
    for (; x < qW - 1; ++x) scalar_px(x);
    scalar_px(qW - 1);

    ushort *ha = hs_a_ring.ptr<ushort>(y % 3);
    ushort *hb = hs_b_ring.ptr<ushort>(y % 3);
    ha[0] = static_cast<ushort>(2 * pa[0] + pa[1]);
    hb[0] = static_cast<ushort>(2 * pb[0] + pb[1]);
    x = 1;
    for (; x + 8 <= qW - 1; x += 8) {
      vst1q_u16(ha + x,
                vaddq_u16(vaddq_u16(vld1q_u16(pa + x - 1),
                                    vld1q_u16(pa + x)),
                           vld1q_u16(pa + x + 1)));
      vst1q_u16(hb + x,
                vaddq_u16(vaddq_u16(vld1q_u16(pb + x - 1),
                                    vld1q_u16(pb + x)),
                           vld1q_u16(pb + x + 1)));
    }
    for (; x < qW - 1; ++x) {
      ha[x] = static_cast<ushort>(pa[x - 1] + pa[x] + pa[x + 1]);
      hb[x] = static_cast<ushort>(pb[x - 1] + pb[x] + pb[x + 1]);
    }
    ha[qW - 1] = static_cast<ushort>(pa[qW - 2] + 2 * pa[qW - 1]);
    hb[qW - 1] = static_cast<ushort>(pb[qW - 2] + 2 * pb[qW - 1]);

    if (y >= 1) {
      const int out = y - 1;
      const int top_row = out == 0 ? 0 : out - 1;
      emit_smoothed(out, hs_a_ring.ptr<ushort>(top_row % 3),
                    hs_a_ring.ptr<ushort>(out % 3),
                    hs_a_ring.ptr<ushort>((out + 1) % 3),
                    hs_b_ring.ptr<ushort>(top_row % 3),
                    hs_b_ring.ptr<ushort>(out % 3),
                    hs_b_ring.ptr<ushort>((out + 1) % 3));
    }
  }
  emit_smoothed(qH - 1, hs_a_ring.ptr<ushort>((qH - 2) % 3),
                hs_a_ring.ptr<ushort>((qH - 1) % 3),
                hs_a_ring.ptr<ushort>((qH - 1) % 3),
                hs_b_ring.ptr<ushort>((qH - 2) % 3),
                hs_b_ring.ptr<ushort>((qH - 1) % 3),
                hs_b_ring.ptr<ushort>((qH - 1) % 3));
  finished_ = true;
}

inline void GuidedStatsStreamedNeon(const cv::Mat &yq8,
                                    const cv::Mat &sq16,
                                    cv::Mat &a_q16, cv::Mat &b_q16,
                                    cv::Mat &mean_i, int strength_q8,
                                    float eps = 20.0f) {
  GuidedStatsStreamNeon stream;
  stream.Begin(yq8, sq16, a_q16, b_q16, mean_i, strength_q8, eps);
  stream.Advance(yq8.rows);
}

inline void GuidedStatsIntNeon(const cv::Mat &y_bl, cv::Mat &a_q16,
                               cv::Mat &b_q16, cv::Mat &mean_i,
                               float eps = 20.0f) {
  static thread_local cv::Mat yq8, sq16;
  const int qW = y_bl.cols / 4, qH = y_bl.rows / 4;
  const cv::Size quarter(qW, qH);
  yq8.create(quarter, CV_8U);
  sq16.create(quarter, CV_16U);

  // Pass 1: NN decimation (same sites as cv::resize INTER_NEAREST) plus
  // squares.
  for (int y = 0; y < qH; ++y) {
    const uchar *s = y_bl.ptr<uchar>(4 * y);
    uchar *d = yq8.ptr<uchar>(y);
    ushort *sq = sq16.ptr<ushort>(y);
    int x = 0;
    for (; x + 16 <= qW; x += 16) {
      const uint8x16x4_t v4 = vld4q_u8(s + 4 * x);
      const uint8x16_t v = v4.val[0];
      vst1q_u8(d + x, v);
      vst1q_u16(sq + x, vmull_u8(vget_low_u8(v), vget_low_u8(v)));
      vst1q_u16(sq + x + 8, vmull_u8(vget_high_u8(v), vget_high_u8(v)));
    }
    for (; x < qW; ++x) {
      const uchar v = s[4 * x];
      d[x] = v;
      sq[x] = static_cast<ushort>(v * v);
    }
  }
  GuidedStatsFromDecimNeon(yq8, sq16, a_q16, b_q16, mean_i, eps);
}
#endif

#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
inline bool CpuHasAvx2Output() {
#if defined(__GNUC__) || defined(__clang__)
  // The opt-out is intentionally cached: it provides a zero-overhead way to
  // run whole-pipeline A/B tests on the same binary, including any AVX2
  // frequency effect under four-camera load.
  static const bool has_avx2 =
      __builtin_cpu_supports("avx2") &&
      std::getenv("CYPERSTEREO_DISABLE_AVX2_OUTPUT") == nullptr;
  return has_avx2;
#else
  return true;
#endif
}

inline bool UseFusedQuarterTextureAvx2() {
  static const bool enabled =
      std::getenv("CYPERSTEREO_DISABLE_FUSED_QUARTER_TEXTURE") == nullptr;
  return enabled;
}

inline bool UseStreamedLumaAvx2() {
  // Deliberately dynamic so a single process can alternate the exact legacy
  // and streamed implementations without changing any other AVX2 dispatch.
  return std::getenv("CYPERSTEREO_DISABLE_STREAMED_AVX2_LUMA") == nullptr;
}

// Horizontal half of OpenCV's integer Gaussian5 ([1 4 6 4 1]/16), retaining
// the unnormalized u16 result for the streamed vertical pass. The caller only
// dispatches this path for independent, continuous Mats; ROI/submatrix border
// semantics remain on OpenCV's established fallback.
CYPERSTEREO_AVX2_TARGET inline void FastLumaGauss5HRowAvx2(
    const uchar *src, ushort *dst, int width) {
  const auto at = [&](int x) {
    x = x < 0 ? -x : (x >= width ? 2 * width - 2 - x : x);
    return static_cast<int>(src[x]);
  };
  for (int x = 0; x < 2; ++x)
    dst[x] = static_cast<ushort>(at(x - 2) + 4 * at(x - 1) + 6 * at(x) +
                                4 * at(x + 1) + at(x + 2));
  int x = 2;
  for (; x + 34 <= width; x += 32) {
    const __m256i m2 = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(src + x - 2));
    const __m256i m1 = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(src + x - 1));
    const __m256i cc = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(src + x));
    const __m256i p1 = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(src + x + 1));
    const __m256i p2 = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(src + x + 2));
    const auto half = [&](bool high) CYPERSTEREO_AVX2_TARGET {
      const auto widen = [&](const __m256i value) CYPERSTEREO_AVX2_TARGET {
        return _mm256_cvtepu8_epi16(
            high ? _mm256_extracti128_si256(value, 1)
                 : _mm256_castsi256_si128(value));
      };
      __m256i sum = _mm256_add_epi16(widen(m2), widen(p2));
      sum = _mm256_add_epi16(
          sum, _mm256_slli_epi16(_mm256_add_epi16(widen(m1), widen(p1)), 2));
      const __m256i center = widen(cc);
      return _mm256_add_epi16(
          sum, _mm256_add_epi16(_mm256_slli_epi16(center, 2),
                                _mm256_slli_epi16(center, 1)));
    };
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + x), half(false));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + x + 16),
                        half(true));
  }
  for (; x < width - 2; ++x)
    dst[x] = static_cast<ushort>(src[x - 2] + 4 * src[x - 1] +
                                6 * src[x] + 4 * src[x + 1] + src[x + 2]);
  for (int xb = std::max(2, width - 2); xb < width; ++xb)
    dst[xb] = static_cast<ushort>(at(xb - 2) + 4 * at(xb - 1) + 6 * at(xb) +
                                 4 * at(xb + 1) + at(xb + 2));
}

CYPERSTEREO_AVX2_TARGET inline void FastLumaGauss5VRowAvx2(
    const ushort *r0, const ushort *r1, const ushort *r2,
    const ushort *r3, const ushort *r4, uchar *dst, int width) {
  const __m256i round128 = _mm256_set1_epi16(128);
  int x = 0;
  for (; x + 16 <= width; x += 16) {
    __m256i sum = _mm256_add_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(r0 + x)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(r4 + x)));
    const __m256i side = _mm256_add_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(r1 + x)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(r3 + x)));
    const __m256i center =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(r2 + x));
    sum = _mm256_add_epi16(sum, _mm256_slli_epi16(side, 2));
    sum = _mm256_add_epi16(
        sum, _mm256_add_epi16(_mm256_slli_epi16(center, 2),
                              _mm256_slli_epi16(center, 1)));
    sum = _mm256_srli_epi16(_mm256_add_epi16(sum, round128), 8);
    _mm_storeu_si128(
        reinterpret_cast<__m128i *>(dst + x),
        _mm_packus_epi16(_mm256_castsi256_si128(sum),
                         _mm256_extracti128_si256(sum, 1)));
  }
  for (; x < width; ++x) {
    const int value = r0[x] + 4 * r1[x] + 6 * r2[x] + 4 * r3[x] + r4[x];
    dst[x] = static_cast<uchar>((value + 128) >> 8);
  }
}

// Bit-exact replacement for Gaussian5(y8) followed by the existing fused
// quarter texture/decimation stage. Gaussian rows live in an eight-row u16
// ring, and each blurred row is consumed immediately; no full y_bl plane or
// full Gaussian horizontal temporary is written. The quarter hf plane stays
// materialized so its OpenCV Gaussian3 keeps the established exact result.
// two_rows (CYPERSTEREO_FAST_LUMA_LITE) pools the band-pass energy over the
// top 4x2 of each cell only, as FusedLumaChainNeon does; yq8/sq16 are
// unchanged.
CYPERSTEREO_AVX2_TARGET inline void FusedLumaChainAvx2Exact(
    const cv::Mat &y8, cv::Mat &tex_q, cv::Mat &yq8, cv::Mat &sq16,
    bool two_rows = false) {
  CV_Assert(y8.type() == CV_8U && y8.isContinuous() && !y8.isSubmatrix() &&
            y8.cols >= 8 && y8.rows >= 8);
  const int width = y8.cols, height = y8.rows;
  const int qW = width / 4, qH = height / 4;
  static thread_local cv::Mat gauss_ring, blur_row, colsum, hf_q;
  gauss_ring.create(8, width, CV_16U);
  blur_row.create(1, width, CV_8U);
  colsum.create(1, width, CV_16U);
  hf_q.create(qH, qW, CV_8U);
  yq8.create(qH, qW, CV_8U);
  sq16.create(qH, qW, CV_16U);
  ushort *ring[8];
  for (int i = 0; i < 8; ++i) ring[i] = gauss_ring.ptr<ushort>(i);
  uchar *blur = blur_row.ptr<uchar>();
  ushort *vertical_abs = colsum.ptr<ushort>();
  int next_horizontal = 0;
  const auto fill_horizontal = [&](int upto) {
    for (; next_horizontal <= upto && next_horizontal < height;
         ++next_horizontal)
      FastLumaGauss5HRowAvx2(y8.ptr<uchar>(next_horizontal),
                             ring[next_horizontal & 7], width);
  };
  const __m256i zero = _mm256_setzero_si256();
  for (int yq = 0; yq < qH; ++yq) {
    int clear_x = 0;
    for (; clear_x + 16 <= width; clear_x += 16)
      _mm256_storeu_si256(
          reinterpret_cast<__m256i *>(vertical_abs + clear_x), zero);
    for (; clear_x < width; ++clear_x) vertical_abs[clear_x] = 0;
    for (int row = 0; row < (two_rows ? 2 : 4); ++row) {
      const int y = 4 * yq + row;
      fill_horizontal(y + 2);
      const int ym2 = y < 2 ? 2 - y : y - 2;
      const int ym1 = y < 1 ? 1 - y : y - 1;
      const int yp1 = y + 1 >= height ? 2 * height - 3 - y : y + 1;
      const int yp2 = y + 2 >= height ? 2 * height - 4 - y : y + 2;
      FastLumaGauss5VRowAvx2(
          ring[ym2 & 7], ring[ym1 & 7], ring[y & 7], ring[yp1 & 7],
          ring[yp2 & 7], blur, width);
      const uchar *src = y8.ptr<uchar>(y);
      int x = 0;
      for (; x + 32 <= width; x += 32) {
        const __m256i a = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(src + x));
        const __m256i b = _mm256_loadu_si256(
            reinterpret_cast<const __m256i *>(blur + x));
        const __m256i d = _mm256_sub_epi8(_mm256_max_epu8(a, b),
                                           _mm256_min_epu8(a, b));
        const __m128i lo = _mm256_castsi256_si128(d);
        const __m128i hi = _mm256_extracti128_si256(d, 1);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i *>(vertical_abs + x),
            _mm256_add_epi16(
                _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(vertical_abs + x)),
                _mm256_cvtepu8_epi16(lo)));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i *>(vertical_abs + x + 16),
            _mm256_add_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(
                    vertical_abs + x + 16)),
                _mm256_cvtepu8_epi16(hi)));
      }
      for (; x < width; ++x)
        vertical_abs[x] = static_cast<ushort>(
            vertical_abs[x] + std::abs(static_cast<int>(src[x]) - blur[x]));
      if (row == 0) {
        uchar *yd = yq8.ptr<uchar>(yq);
        ushort *sd = sq16.ptr<ushort>(yq);
        int xq = 0;
        const __m256i pick4 = _mm256_setr_epi8(
            0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, 0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
            -1, -1);
        for (; xq + 8 <= qW; xq += 8) {
          const __m256i value = _mm256_loadu_si256(
              reinterpret_cast<const __m256i *>(blur + 4 * xq));
          const __m256i picked = _mm256_shuffle_epi8(value, pick4);
          const __m128i packed = _mm_unpacklo_epi32(
              _mm256_castsi256_si128(picked),
              _mm256_extracti128_si256(picked, 1));
          _mm_storel_epi64(reinterpret_cast<__m128i *>(yd + xq), packed);
          const __m128i values16 = _mm_cvtepu8_epi16(packed);
          _mm_storeu_si128(reinterpret_cast<__m128i *>(sd + xq),
                           _mm_mullo_epi16(values16, values16));
        }
        for (; xq < qW; ++xq) {
          const uchar value = blur[4 * xq];
          yd[xq] = value;
          sd[xq] = static_cast<ushort>(value * value);
        }
      }
    }
    uchar *hf = hf_q.ptr<uchar>(yq);
    for (int xq = 0; xq < qW; ++xq) {
      const int x = 4 * xq;
      const int sum = vertical_abs[x] + vertical_abs[x + 1] +
                      vertical_abs[x + 2] + vertical_abs[x + 3];
      hf[xq] = static_cast<uchar>(two_rows ? (sum + 4) >> 3
                                           : (sum + 8) >> 4);
    }
  }
  cv::GaussianBlur(hf_q, tex_q, cv::Size(3, 3), 0);
}

// Windows/x86 luma preparation. The guided filter needs NN samples and their
// squares from y_bl, while the false-colour gate needs a Gaussian3-smoothed
// 4x4 average of |y8-y_bl|. Produce all three in one 4x4-tile walk. The raw
// high-frequency map is streamed through three rows, so neither the old
// full-width colsum nor a full quarter-resolution hf plane is materialized.
// Integer equations, BORDER_REFLECT_101 handling and rounding are bit-exact
// with resize(INTER_NEAREST) + multiply + AbsDiffPool4 + GaussianBlur(3x3).
CYPERSTEREO_AVX2_TARGET inline void FusedQuarterPoolDecimRowAvx2(
    const cv::Mat &y8, const cv::Mat &y_bl, int yq, uchar *hf,
    uchar *yq_row, ushort *sq_row) {
  const int qW = y8.cols / 4;
  const __m256i ones8 = _mm256_set1_epi8(1);
  const __m256i ones16 = _mm256_set1_epi16(1);
  const __m256i round8 = _mm256_set1_epi32(8);
  const __m256i pick4 = _mm256_setr_epi8(
      0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
  int xq = 0;
  for (; xq + 8 <= qW; xq += 8) {
    const int x = 4 * xq;
    __m256i sums = _mm256_setzero_si256();
    for (int r = 0; r < 4; ++r) {
      const uchar *pa = y8.ptr<uchar>(4 * yq + r) + x;
      const uchar *pb = y_bl.ptr<uchar>(4 * yq + r) + x;
      const __m256i a = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(pa));
      const __m256i b = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(pb));
      const __m256i d = _mm256_sub_epi8(_mm256_max_epu8(a, b),
                                         _mm256_min_epu8(a, b));
      sums = _mm256_add_epi32(
          sums, _mm256_madd_epi16(_mm256_maddubs_epi16(d, ones8), ones16));
      if (r == 0) {
        const __m256i picked = _mm256_shuffle_epi8(b, pick4);
        const __m128i packed8 = _mm_unpacklo_epi32(
            _mm256_castsi256_si128(picked),
            _mm256_extracti128_si256(picked, 1));
        _mm_storel_epi64(reinterpret_cast<__m128i *>(yq_row + xq), packed8);
        const __m128i values16 = _mm_cvtepu8_epi16(packed8);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(sq_row + xq),
                         _mm_mullo_epi16(values16, values16));
      }
    }
    sums = _mm256_srli_epi32(_mm256_add_epi32(sums, round8), 4);
    const __m128i values16 = _mm_packus_epi32(
        _mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(hf + xq),
                     _mm_packus_epi16(values16, _mm_setzero_si128()));
  }
  for (; xq < qW; ++xq) {
    const int x = 4 * xq;
    int sum = 0;
    for (int r = 0; r < 4; ++r) {
      const uchar *pa = y8.ptr<uchar>(4 * yq + r);
      const uchar *pb = y_bl.ptr<uchar>(4 * yq + r);
      for (int k = 0; k < 4; ++k)
        sum += std::abs(static_cast<int>(pa[x + k]) -
                        static_cast<int>(pb[x + k]));
    }
    const uchar value = y_bl.ptr<uchar>(4 * yq)[x];
    yq_row[xq] = value;
    sq_row[xq] = static_cast<ushort>(value * value);
    hf[xq] = static_cast<uchar>((sum + 8) >> 4);
  }
}

CYPERSTEREO_AVX2_TARGET inline void FusedQuarterGauss3HRowAvx2(
    const uchar *src, ushort *dst, int width) {
  dst[0] = static_cast<ushort>(2 * src[0] + 2 * src[1]);
  int x = 1;
  for (; x + 16 <= width - 1; x += 16) {
    const __m256i left = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        reinterpret_cast<const __m128i *>(src + x - 1)));
    const __m256i center = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        reinterpret_cast<const __m128i *>(src + x)));
    const __m256i right = _mm256_cvtepu8_epi16(_mm_loadu_si128(
        reinterpret_cast<const __m128i *>(src + x + 1)));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i *>(dst + x),
        _mm256_add_epi16(_mm256_add_epi16(left, right),
                         _mm256_slli_epi16(center, 1)));
  }
  for (; x < width - 1; ++x)
    dst[x] = static_cast<ushort>(src[x - 1] + 2 * src[x] + src[x + 1]);
  dst[width - 1] =
      static_cast<ushort>(2 * src[width - 2] + 2 * src[width - 1]);
}

CYPERSTEREO_AVX2_TARGET inline void FusedQuarterGauss3VRowAvx2(
    const ushort *top, const ushort *center, const ushort *bottom,
    uchar *dst, int width) {
  const __m256i round = _mm256_set1_epi16(8);
  int x = 0;
  for (; x + 16 <= width; x += 16) {
    __m256i value = _mm256_add_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(top + x)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bottom + x)));
    value = _mm256_add_epi16(
        value, _mm256_slli_epi16(_mm256_loadu_si256(
                                      reinterpret_cast<const __m256i *>(
                                          center + x)),
                                  1));
    value = _mm256_srli_epi16(_mm256_add_epi16(value, round), 4);
    _mm_storeu_si128(
        reinterpret_cast<__m128i *>(dst + x),
        _mm_packus_epi16(_mm256_castsi256_si128(value),
                         _mm256_extracti128_si256(value, 1)));
  }
  for (; x < width; ++x)
    dst[x] = static_cast<uchar>(
        (top[x] + 2 * center[x] + bottom[x] + 8) >> 4);
}

CYPERSTEREO_AVX2_TARGET inline void FusedQuarterTextureAvx2(
    const cv::Mat &y8, const cv::Mat &y_bl, cv::Mat &tex_q, cv::Mat &yq8,
    cv::Mat &sq16, cv::Mat &hf_ring, cv::Mat &hs_ring) {
  const int qW = y8.cols / 4, qH = y8.rows / 4;
  CV_Assert(qW >= 2 && qH >= 2);
  tex_q.create(qH, qW, CV_8U);
  yq8.create(qH, qW, CV_8U);
  sq16.create(qH, qW, CV_16U);
  hf_ring.create(3, qW, CV_8U);
  hs_ring.create(3, qW, CV_16U);
  const auto fill = [&](int y) {
    uchar *hf = hf_ring.ptr<uchar>(y % 3);
    FusedQuarterPoolDecimRowAvx2(y8, y_bl, y, hf, yq8.ptr<uchar>(y),
                                 sq16.ptr<ushort>(y));
    FusedQuarterGauss3HRowAvx2(hf, hs_ring.ptr<ushort>(y % 3), qW);
  };
  fill(0);
  fill(1);
  FusedQuarterGauss3VRowAvx2(
      hs_ring.ptr<ushort>(1), hs_ring.ptr<ushort>(0),
      hs_ring.ptr<ushort>(1), tex_q.ptr<uchar>(0), qW);
  for (int y = 1; y < qH - 1; ++y) {
    fill(y + 1);
    FusedQuarterGauss3VRowAvx2(
        hs_ring.ptr<ushort>((y - 1) % 3), hs_ring.ptr<ushort>(y % 3),
        hs_ring.ptr<ushort>((y + 1) % 3), tex_q.ptr<uchar>(y), qW);
  }
  FusedQuarterGauss3VRowAvx2(
      hs_ring.ptr<ushort>((qH - 2) % 3),
      hs_ring.ptr<ushort>((qH - 1) % 3),
      hs_ring.ptr<ushort>((qH - 2) % 3), tex_q.ptr<uchar>(qH - 1), qW);
}

// Bit-exact AVX2 implementation of the quarter-grid guided-filter
// coefficient quantization. Keep the subtraction in b = (m - a*m): the
// algebraically equivalent m*(1-a) changes a few Q4 coefficients by one LSB.
CYPERSTEREO_AVX2_TARGET inline void FastGuidedRawCoeffAvx2(
    const cv::Mat &mean_i, const cv::Mat &mean_ii, float eps,
    cv::Mat &a_q, cv::Mat &b_q) {
  a_q.create(mean_i.size(), CV_16U);
  b_q.create(mean_i.size(), CV_16U);
  const __m256 veps = _mm256_set1_ps(eps);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256 q12 = _mm256_set1_ps(4096.0f);
  const __m256 q4 = _mm256_set1_ps(16.0f);
  for (int y = 0; y < mean_i.rows; ++y) {
    const float *pi = mean_i.ptr<float>(y);
    const float *pii = mean_ii.ptr<float>(y);
    ushort *pa = a_q.ptr<ushort>(y);
    ushort *pb = b_q.ptr<ushort>(y);
    int x = 0;
    for (; x + 8 <= mean_i.cols; x += 8) {
      const __m256 m = _mm256_loadu_ps(pi + x);
      __m256 v = _mm256_sub_ps(_mm256_loadu_ps(pii + x),
                               _mm256_mul_ps(m, m));
      v = _mm256_max_ps(v, zero);
      const __m256 a = _mm256_div_ps(v, _mm256_add_ps(v, veps));
      const __m256i ai = _mm256_cvttps_epi32(
          _mm256_add_ps(_mm256_mul_ps(a, q12), half));
      const __m256i bi = _mm256_cvttps_epi32(_mm256_add_ps(
          _mm256_mul_ps(_mm256_sub_ps(m, _mm256_mul_ps(a, m)), q4), half));
      const __m128i a16 = _mm_packus_epi32(
          _mm256_castsi256_si128(ai), _mm256_extracti128_si256(ai, 1));
      const __m128i b16 = _mm_packus_epi32(
          _mm256_castsi256_si128(bi), _mm256_extracti128_si256(bi, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(pa + x), a16);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(pb + x), b16);
    }
    for (; x < mean_i.cols; ++x) {
      const float m = pi[x];
      float v = pii[x] - m * m;
      if (v < 0.f) v = 0.f;
      const float a = v / (v + eps);
      pa[x] = static_cast<ushort>(a * 4096.0f + 0.5f);
      pb[x] = static_cast<ushort>((m - a * m) * 16.0f + 0.5f);
    }
  }
}

// Apply the gain-adaptive guided-filter strength to 16 Q12/Q4 coefficient
// pairs at a time. All intermediates fit in unsigned 20 bits.
CYPERSTEREO_AVX2_TARGET inline void FastGuidedStrengthAvx2(
    cv::Mat &a_q16, cv::Mat &b_q16, int strength_q8) {
  const __m256i strength = _mm256_set1_epi32(strength_q8);
  const __m256i round = _mm256_set1_epi32(128);
  const __m256i one = _mm256_set1_epi32(4096);
  for (int y = 0; y < a_q16.rows; ++y) {
    ushort *pa = a_q16.ptr<ushort>(y);
    ushort *pb = b_q16.ptr<ushort>(y);
    int x = 0;
    for (; x + 16 <= a_q16.cols; x += 16) {
      const __m256i av16 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(pa + x));
      const __m256i bv16 = _mm256_loadu_si256(
          reinterpret_cast<const __m256i *>(pb + x));
      __m256i alo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(av16));
      __m256i ahi =
          _mm256_cvtepu16_epi32(_mm256_extracti128_si256(av16, 1));
      __m256i blo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(bv16));
      __m256i bhi =
          _mm256_cvtepu16_epi32(_mm256_extracti128_si256(bv16, 1));
      alo = _mm256_sub_epi32(
          one, _mm256_srli_epi32(
                   _mm256_add_epi32(
                       _mm256_mullo_epi32(_mm256_sub_epi32(one, alo),
                                          strength),
                       round),
                   8));
      ahi = _mm256_sub_epi32(
          one, _mm256_srli_epi32(
                   _mm256_add_epi32(
                       _mm256_mullo_epi32(_mm256_sub_epi32(one, ahi),
                                          strength),
                       round),
                   8));
      blo = _mm256_srli_epi32(
          _mm256_add_epi32(_mm256_mullo_epi32(blo, strength), round), 8);
      bhi = _mm256_srli_epi32(
          _mm256_add_epi32(_mm256_mullo_epi32(bhi, strength), round), 8);
      const __m128i ao0 = _mm_packus_epi32(
          _mm256_castsi256_si128(alo), _mm256_extracti128_si256(alo, 1));
      const __m128i ao1 = _mm_packus_epi32(
          _mm256_castsi256_si128(ahi), _mm256_extracti128_si256(ahi, 1));
      const __m128i bo0 = _mm_packus_epi32(
          _mm256_castsi256_si128(blo), _mm256_extracti128_si256(blo, 1));
      const __m128i bo1 = _mm_packus_epi32(
          _mm256_castsi256_si128(bhi), _mm256_extracti128_si256(bhi, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(pa + x), ao0);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(pa + x + 8), ao1);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(pb + x), bo0);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(pb + x + 8), bo1);
    }
    for (; x < a_q16.cols; ++x) {
      const int one_minus_a = 4096 - pa[x];
      pa[x] = static_cast<ushort>(
          4096 - ((one_minus_a * strength_q8 + 128) >> 8));
      pb[x] = static_cast<ushort>(
          (static_cast<int>(pb[x]) * strength_q8 + 128) >> 8);
    }
  }
}

inline bool UseStreamedGuidedCoeffAvx2() {
  // Deliberately not cached: whole-pipeline same-binary byte-exact tests can
  // alternate this final coefficient sub-chain without disabling other AVX2
  // stages or perturbing their dispatch.
  return std::getenv("CYPERSTEREO_DISABLE_STREAMED_AVX2_GUIDED") == nullptr;
}

// Exact row body of FastGuidedRawCoeffAvx2. Keeping m-a*m (rather than the
// algebraically equivalent m*(1-a)) and the same AVX div/mul/add sequence is
// required for byte identity with the established x86/OpenCV path.
CYPERSTEREO_AVX2_TARGET inline void FastGuidedRawCoeffRowAvx2(
    const float *mean, const float *mean_sq, int width, float eps,
    ushort *raw_a, ushort *raw_b) {
  const __m256 veps = _mm256_set1_ps(eps);
  const __m256 zero = _mm256_setzero_ps();
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256 q12 = _mm256_set1_ps(4096.0f);
  const __m256 q4 = _mm256_set1_ps(16.0f);
  int x = 0;
  for (; x + 8 <= width; x += 8) {
    const __m256 m = _mm256_loadu_ps(mean + x);
    __m256 v = _mm256_sub_ps(_mm256_loadu_ps(mean_sq + x),
                             _mm256_mul_ps(m, m));
    v = _mm256_max_ps(v, zero);
    const __m256 a = _mm256_div_ps(v, _mm256_add_ps(v, veps));
    const __m256i ai = _mm256_cvttps_epi32(
        _mm256_add_ps(_mm256_mul_ps(a, q12), half));
    const __m256i bi = _mm256_cvttps_epi32(_mm256_add_ps(
        _mm256_mul_ps(_mm256_sub_ps(m, _mm256_mul_ps(a, m)), q4), half));
    const __m128i a16 = _mm_packus_epi32(
        _mm256_castsi256_si128(ai), _mm256_extracti128_si256(ai, 1));
    const __m128i b16 = _mm_packus_epi32(
        _mm256_castsi256_si128(bi), _mm256_extracti128_si256(bi, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(raw_a + x), a16);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(raw_b + x), b16);
  }
  for (; x < width; ++x) {
    const float m = mean[x];
    float v = mean_sq[x] - m * m;
    if (v < 0.f) v = 0.f;
    const float a = v / (v + eps);
    raw_a[x] = static_cast<ushort>(a * 4096.0f + 0.5f);
    raw_b[x] = static_cast<ushort>((m - a * m) * 16.0f + 0.5f);
  }
}

CYPERSTEREO_AVX2_TARGET inline void FastGuidedHorizontal3Avx2(
    const ushort *src, ushort *dst, int width) {
  dst[0] = static_cast<ushort>(2 * src[0] + src[1]);
  int x = 1;
  for (; x + 16 <= width - 1; x += 16) {
    const __m256i left = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(src + x - 1));
    const __m256i center = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(src + x));
    const __m256i right = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(src + x + 1));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + x),
                        _mm256_add_epi16(_mm256_add_epi16(left, center),
                                         right));
  }
  for (; x < width - 1; ++x)
    dst[x] = static_cast<ushort>(src[x - 1] + src[x] + src[x + 1]);
  dst[width - 1] =
      static_cast<ushort>(src[width - 2] + 2 * src[width - 1]);
}

// Finish the vertical half of normalized box3 and apply strength before the
// final stores. float(sum)/9+0.5 exactly matches OpenCV's CV_16U boxFilter:
// sums are small exact integers and a ninth can never land on a .5 tie.
CYPERSTEREO_AVX2_TARGET inline void FastGuidedSmoothStrengthRowAvx2(
    const ushort *a0, const ushort *a1, const ushort *a2,
    const ushort *b0, const ushort *b1, const ushort *b2, int width,
    int strength_q8, ushort *dst_a, ushort *dst_b) {
  const __m256 inv9 = _mm256_set1_ps(1.0f / 9.0f);
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256i strength = _mm256_set1_epi32(strength_q8);
  const __m256i round128 = _mm256_set1_epi32(128);
  const __m256i one = _mm256_set1_epi32(4096);
  int x = 0;
  for (; x + 16 <= width; x += 16) {
    const __m256i sa16 = _mm256_add_epi16(
        _mm256_add_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a0 + x)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a1 + x))),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a2 + x)));
    const __m256i sb16 = _mm256_add_epi16(
        _mm256_add_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0 + x)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b1 + x))),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b2 + x)));
    __m256i alo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(sa16));
    __m256i ahi =
        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(sa16, 1));
    __m256i blo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(sb16));
    __m256i bhi =
        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(sb16, 1));
    const auto rounded_div9 = [&](const __m256i value) CYPERSTEREO_AVX2_TARGET {
      return _mm256_cvttps_epi32(_mm256_add_ps(
          _mm256_mul_ps(_mm256_cvtepi32_ps(value), inv9), half));
    };
    alo = rounded_div9(alo);
    ahi = rounded_div9(ahi);
    blo = rounded_div9(blo);
    bhi = rounded_div9(bhi);
    const auto strength_a = [&](const __m256i value)
        CYPERSTEREO_AVX2_TARGET {
      return _mm256_sub_epi32(
          one, _mm256_srli_epi32(
                   _mm256_add_epi32(
                       _mm256_mullo_epi32(_mm256_sub_epi32(one, value),
                                          strength),
                       round128),
                   8));
    };
    const auto strength_b = [&](const __m256i value)
        CYPERSTEREO_AVX2_TARGET {
      return _mm256_srli_epi32(
          _mm256_add_epi32(_mm256_mullo_epi32(value, strength), round128), 8);
    };
    alo = strength_a(alo);
    ahi = strength_a(ahi);
    blo = strength_b(blo);
    bhi = strength_b(bhi);
    const __m128i ao0 = _mm_packus_epi32(
        _mm256_castsi256_si128(alo), _mm256_extracti128_si256(alo, 1));
    const __m128i ao1 = _mm_packus_epi32(
        _mm256_castsi256_si128(ahi), _mm256_extracti128_si256(ahi, 1));
    const __m128i bo0 = _mm_packus_epi32(
        _mm256_castsi256_si128(blo), _mm256_extracti128_si256(blo, 1));
    const __m128i bo1 = _mm_packus_epi32(
        _mm256_castsi256_si128(bhi), _mm256_extracti128_si256(bhi, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_a + x), ao0);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_a + x + 8), ao1);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_b + x), bo0);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_b + x + 8), bo1);
  }
  for (; x < width; ++x) {
    const ushort raw_a = static_cast<ushort>(
        (static_cast<int>(a0[x]) + a1[x] + a2[x]) / 9.0f + 0.5f);
    const ushort raw_b = static_cast<ushort>(
        (static_cast<int>(b0[x]) + b1[x] + b2[x]) / 9.0f + 0.5f);
    dst_a[x] = static_cast<ushort>(
        4096 - ((static_cast<int>(4096 - raw_a) * strength_q8 + 128) >> 8));
    dst_b[x] = static_cast<ushort>(
        (static_cast<int>(raw_b) * strength_q8 + 128) >> 8);
  }
}

// Stream raw coefficient quantization through a three-row horizontal-sum
// ring, then fuse vertical box3 normalization with strength. mean/mean_sq and
// final a/b remain materialized because later ISP stages consume them; the
// two raw coefficient frames and the read/modify/write strength pass vanish.
CYPERSTEREO_AVX2_TARGET inline void FastGuidedCoeffStrengthStreamedAvx2(
    const cv::Mat &mean_i, const cv::Mat &mean_ii, float eps,
    int strength_q8, cv::Mat &a_q16, cv::Mat &b_q16) {
  CV_Assert(mean_i.type() == CV_32F && mean_ii.type() == CV_32F &&
            mean_i.size() == mean_ii.size() && mean_i.cols >= 2 &&
            mean_i.rows >= 2 && strength_q8 >= 0 && strength_q8 <= 256);
  static thread_local cv::Mat raw_a, raw_b, hs_a, hs_b;
  const int width = mean_i.cols;
  const int height = mean_i.rows;
  raw_a.create(1, width, CV_16U);
  raw_b.create(1, width, CV_16U);
  hs_a.create(3, width, CV_16U);
  hs_b.create(3, width, CV_16U);
  a_q16.create(mean_i.size(), CV_16U);
  b_q16.create(mean_i.size(), CV_16U);
  const auto fill = [&](int y) {
    ushort *pa = raw_a.ptr<ushort>();
    ushort *pb = raw_b.ptr<ushort>();
    FastGuidedRawCoeffRowAvx2(mean_i.ptr<float>(y), mean_ii.ptr<float>(y),
                              width, eps, pa, pb);
    FastGuidedHorizontal3Avx2(pa, hs_a.ptr<ushort>(y % 3), width);
    FastGuidedHorizontal3Avx2(pb, hs_b.ptr<ushort>(y % 3), width);
  };
  const auto emit = [&](int y, int top, int center, int bottom) {
    FastGuidedSmoothStrengthRowAvx2(
        hs_a.ptr<ushort>(top % 3), hs_a.ptr<ushort>(center % 3),
        hs_a.ptr<ushort>(bottom % 3), hs_b.ptr<ushort>(top % 3),
        hs_b.ptr<ushort>(center % 3), hs_b.ptr<ushort>(bottom % 3), width,
        strength_q8, a_q16.ptr<ushort>(y), b_q16.ptr<ushort>(y));
  };
  fill(0);
  fill(1);
  emit(0, 0, 0, 1);
  for (int y = 1; y < height - 1; ++y) {
    fill(y + 1);
    emit(y, y - 1, y, y + 1);
  }
  emit(height - 1, height - 2, height - 1, height - 1);
}

// Fused guided statistics below (default on; =1 restores the two OpenCV
// CV_32F box3 passes, which are byte-identical).
inline bool FastFusedGuidedStatsEnabled() {
  static const bool enabled =
      !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_FUSED_GUIDED_STATS");
  return enabled;
}

// Reflect-border horizontal box3 sums of a u8 row (u16) and a u16 row (u32).
CYPERSTEREO_AVX2_TARGET inline void FastGuidedStatsHorizontalAvx2(
    const uchar *src, const ushort *sq, int width, ushort *dst,
    int32_t *dst_sq) {
  dst[0] = static_cast<ushort>(2 * src[0] + src[1]);
  dst_sq[0] = 2 * static_cast<int32_t>(sq[0]) + sq[1];
  int x = 1;
  for (; x + 16 <= width - 1; x += 16) {
    const __m256i l = _mm256_cvtepu8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x - 1)));
    const __m256i c = _mm256_cvtepu8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x)));
    const __m256i r = _mm256_cvtepu8_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x + 1)));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + x),
                        _mm256_add_epi16(_mm256_add_epi16(l, c), r));
    for (int h = 0; h < 16; h += 8) {
      const __m256i ql = _mm256_cvtepu16_epi32(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(sq + x + h - 1)));
      const __m256i qc = _mm256_cvtepu16_epi32(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(sq + x + h)));
      const __m256i qr = _mm256_cvtepu16_epi32(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(sq + x + h + 1)));
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_sq + x + h),
                          _mm256_add_epi32(_mm256_add_epi32(ql, qc), qr));
    }
  }
  for (; x < width - 1; ++x) {
    dst[x] = static_cast<ushort>(src[x - 1] + src[x] + src[x + 1]);
    dst_sq[x] = static_cast<int32_t>(sq[x - 1]) + sq[x] + sq[x + 1];
  }
  dst[width - 1] = static_cast<ushort>(src[width - 2] + 2 * src[width - 1]);
  dst_sq[width - 1] =
      static_cast<int32_t>(sq[width - 2]) + 2 * static_cast<int32_t>(sq[width - 1]);
}

// Vertical half of the box3 means. OpenCV's vectorized ColumnSum<int,float>
// scales by float(1/9) while its scalar tail scales in double, which rounds
// differently for some sums; callers therefore require width % 8 == 0 so
// the float product below matches every column.
CYPERSTEREO_AVX2_TARGET inline void FastGuidedStatsVerticalAvx2(
    const ushort *s0, const ushort *s1, const ushort *s2, const int32_t *q0,
    const int32_t *q1, const int32_t *q2, int width, float *mean,
    float *mean_sq) {
  const float inv9 = 1.0f / 9.0f;
  const __m256 vinv9 = _mm256_set1_ps(inv9);
  int x = 0;
  for (; x + 8 <= width; x += 8) {
    const __m256i s = _mm256_cvtepu16_epi32(_mm_add_epi16(
        _mm_add_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(s0 + x)),
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(s1 + x))),
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(s2 + x))));
    const __m256i q = _mm256_add_epi32(
        _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q0 + x)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q1 + x))),
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q2 + x)));
    _mm256_storeu_ps(mean + x, _mm256_mul_ps(_mm256_cvtepi32_ps(s), vinv9));
    _mm256_storeu_ps(mean_sq + x,
                     _mm256_mul_ps(_mm256_cvtepi32_ps(q), vinv9));
  }
  for (; x < width; ++x) {
    mean[x] = static_cast<float>(s0[x] + s1[x] + s2[x]) * inv9;
    mean_sq[x] = static_cast<float>(q0[x] + q1[x] + q2[x]) * inv9;
  }
}

// Streams yq8/sq16 -> box3 means -> raw a/b -> box3 + strength in one pass.
// Byte-identical to the two OpenCV CV_32F boxFilter calls followed by
// FastGuidedCoeffStrengthStreamedAvx2. mean_i is still materialized for the
// chroma gate; mean_ii only ever lives in one row.
CYPERSTEREO_AVX2_TARGET inline void FastGuidedStatsCoeffStreamedAvx2(
    const cv::Mat &yq8, const cv::Mat &sq16, float eps, int strength_q8,
    cv::Mat &mean_i, cv::Mat &a_q16, cv::Mat &b_q16) {
  CV_Assert(yq8.type() == CV_8U && sq16.type() == CV_16U &&
            yq8.size() == sq16.size() && yq8.cols >= 8 &&
            (yq8.cols & 7) == 0 && yq8.rows >= 2 && strength_q8 >= 0 &&
            strength_q8 <= 256);
  static thread_local cv::Mat hs_i, hs_ii, mean_sq_row, raw_a, raw_b, hs_a,
      hs_b;
  const int width = yq8.cols;
  const int height = yq8.rows;
  hs_i.create(3, width, CV_16U);
  hs_ii.create(3, width, CV_32S);
  mean_sq_row.create(1, width, CV_32F);
  raw_a.create(1, width, CV_16U);
  raw_b.create(1, width, CV_16U);
  hs_a.create(3, width, CV_16U);
  hs_b.create(3, width, CV_16U);
  mean_i.create(yq8.size(), CV_32F);
  a_q16.create(yq8.size(), CV_16U);
  b_q16.create(yq8.size(), CV_16U);
  const auto hsum = [&](int y) {
    FastGuidedStatsHorizontalAvx2(yq8.ptr<uchar>(y), sq16.ptr<ushort>(y),
                                  width, hs_i.ptr<ushort>(y % 3),
                                  hs_ii.ptr<int32_t>(y % 3));
  };
  const auto stats = [&](int y) {
    const int top = (y > 0 ? y - 1 : 0) % 3;
    const int bottom = (y + 1 < height ? y + 1 : height - 1) % 3;
    const int center = y % 3;
    float *mean = mean_i.ptr<float>(y);
    float *mean_sq = mean_sq_row.ptr<float>();
    FastGuidedStatsVerticalAvx2(
        hs_i.ptr<ushort>(top), hs_i.ptr<ushort>(center),
        hs_i.ptr<ushort>(bottom), hs_ii.ptr<int32_t>(top),
        hs_ii.ptr<int32_t>(center), hs_ii.ptr<int32_t>(bottom), width, mean,
        mean_sq);
    ushort *pa = raw_a.ptr<ushort>();
    ushort *pb = raw_b.ptr<ushort>();
    FastGuidedRawCoeffRowAvx2(mean, mean_sq, width, eps, pa, pb);
    FastGuidedHorizontal3Avx2(pa, hs_a.ptr<ushort>(y % 3), width);
    FastGuidedHorizontal3Avx2(pb, hs_b.ptr<ushort>(y % 3), width);
  };
  const auto emit = [&](int y, int top, int center, int bottom) {
    FastGuidedSmoothStrengthRowAvx2(
        hs_a.ptr<ushort>(top % 3), hs_a.ptr<ushort>(center % 3),
        hs_a.ptr<ushort>(bottom % 3), hs_b.ptr<ushort>(top % 3),
        hs_b.ptr<ushort>(center % 3), hs_b.ptr<ushort>(bottom % 3), width,
        strength_q8, a_q16.ptr<ushort>(y), b_q16.ptr<ushort>(y));
  };
  hsum(0);
  hsum(1);
  stats(0);
  for (int y = 1; y < height; ++y) {
    if (y + 1 < height) hsum(y + 1);
    stats(y);
    emit(y - 1, y > 1 ? y - 2 : 0, y - 1, y);
  }
  emit(height - 1, height - 2, height - 1, height - 1);
}

CYPERSTEREO_AVX2_TARGET inline __m256i PackAndRepeat2Avx2(__m256i v) {
  const __m128i v8 = _mm_packs_epi32(
      _mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  return _mm256_set_m128i(_mm_unpackhi_epi16(v8, v8),
                          _mm_unpacklo_epi16(v8, v8));
}

// OpenCV 4.2 expands v_store_interleave into a long unpack/shift/or chain.
// Fixed byte shuffles write the same 16 BGR pixels with fewer instructions.
CYPERSTEREO_AVX2_TARGET inline void FastOutputStoreBgr16Avx2(
    uchar *dst, __m128i blue, __m128i green, __m128i red) {
  constexpr char Z = static_cast<char>(-128);
  const __m128i b0 =
      _mm_setr_epi8(0, Z, Z, 1, Z, Z, 2, Z, Z, 3, Z, Z, 4, Z, Z, 5);
  const __m128i g0 =
      _mm_setr_epi8(Z, 0, Z, Z, 1, Z, Z, 2, Z, Z, 3, Z, Z, 4, Z, Z);
  const __m128i r0 =
      _mm_setr_epi8(Z, Z, 0, Z, Z, 1, Z, Z, 2, Z, Z, 3, Z, Z, 4, Z);

  const __m128i b1 =
      _mm_setr_epi8(Z, Z, 6, Z, Z, 7, Z, Z, 8, Z, Z, 9, Z, Z, 10, Z);
  const __m128i g1 =
      _mm_setr_epi8(5, Z, Z, 6, Z, Z, 7, Z, Z, 8, Z, Z, 9, Z, Z, 10);
  const __m128i r1 =
      _mm_setr_epi8(Z, 5, Z, Z, 6, Z, Z, 7, Z, Z, 8, Z, Z, 9, Z, Z);

  const __m128i b2 =
      _mm_setr_epi8(Z, 11, Z, Z, 12, Z, Z, 13, Z, Z, 14, Z, Z, 15, Z, Z);
  const __m128i g2 =
      _mm_setr_epi8(Z, Z, 11, Z, Z, 12, Z, Z, 13, Z, Z, 14, Z, Z, 15, Z);
  const __m128i r2 =
      _mm_setr_epi8(10, Z, Z, 11, Z, Z, 12, Z, Z, 13, Z, Z, 14, Z, Z, 15);

  const __m128i o0 = _mm_or_si128(
      _mm_or_si128(_mm_shuffle_epi8(blue, b0),
                   _mm_shuffle_epi8(green, g0)),
      _mm_shuffle_epi8(red, r0));
  const __m128i o1 = _mm_or_si128(
      _mm_or_si128(_mm_shuffle_epi8(blue, b1),
                   _mm_shuffle_epi8(green, g1)),
      _mm_shuffle_epi8(red, r1));
  const __m128i o2 = _mm_or_si128(
      _mm_or_si128(_mm_shuffle_epi8(blue, b2),
                   _mm_shuffle_epi8(green, g2)),
      _mm_shuffle_epi8(red, r2));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), o0);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 16), o1);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 32), o2);
}

// AVX2 backend for the final luma-MAC + 4:2:0 chroma upsample +
// YCrCb-to-BGR stage. It evaluates 16 full-resolution pixels per dependency
// chain using 256-bit arithmetic, then uses OpenCV's proven 3-channel SSE
// store. The integer equations and rounding are exactly the same as the
// portable backend below.
CYPERSTEREO_AVX2_TARGET inline void FusedOutputAvx2(
    const cv::Mat &y8, const cv::Mat &a_q16, const cv::Mat &b_q16,
    const cv::Mat &cr_h, const cv::Mat &cb_h, cv::Mat &color,
    const FastBalancedToneLuts *tone_luts = nullptr) {
  const int full_width = color.cols;
  const int full_height = color.rows;
  const int half_width = cr_h.cols;
  const int half_height = cr_h.rows;
  const int quarter_height = a_q16.rows;
  const __m256i round_y = _mm256_set1_epi32(2048);
  const __m256i c128_32 = _mm256_set1_epi32(128);
  const __m256i k454 = _mm256_set1_epi32(454);
  const __m256i k183 = _mm256_set1_epi32(183);
  const __m256i k88 = _mm256_set1_epi32(88);
  const __m256i k359 = _mm256_set1_epi32(359);

  for (int y = 0; y < full_height; ++y) {
    const int yh = std::min(y >> 1, half_height - 1);
    const int yq = std::min(y >> 2, quarter_height - 1);
    const uchar *py = y8.ptr<uchar>(y);
    const ushort *pa = a_q16.ptr<ushort>(yq);
    const ushort *pb = b_q16.ptr<ushort>(yq);
    const uchar *pcr = cr_h.ptr<uchar>(yh);
    const uchar *pcb = cb_h.ptr<uchar>(yh);
    uchar *pc = color.ptr<uchar>(y);
    int xh = 0;

    for (; xh + 8 <= half_width; xh += 8) {
      const int x0 = xh << 1;
      const int xq = xh >> 1;

      // Four quarter-grid values -> sixteen u16 lanes (each repeated 4x).
      const __m128i a4 =
          _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pa + xq));
      const __m128i b4 =
          _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pb + xq));
      const __m128i a8 = _mm_unpacklo_epi16(a4, a4);
      const __m128i b8 = _mm_unpacklo_epi16(b4, b4);
      const __m256i a16 = _mm256_set_m128i(
          _mm_unpackhi_epi16(a8, a8), _mm_unpacklo_epi16(a8, a8));
      const __m256i b16 = _mm256_set_m128i(
          _mm_unpackhi_epi16(b8, b8), _mm_unpacklo_epi16(b8, b8));
      const __m256i y16 = _mm256_cvtepu8_epi16(
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(py + x0)));

      const __m256i y32_lo =
          _mm256_cvtepu16_epi32(_mm256_castsi256_si128(y16));
      const __m256i y32_hi =
          _mm256_cvtepu16_epi32(_mm256_extracti128_si256(y16, 1));
      const __m256i a32_lo =
          _mm256_cvtepu16_epi32(_mm256_castsi256_si128(a16));
      const __m256i a32_hi =
          _mm256_cvtepu16_epi32(_mm256_extracti128_si256(a16, 1));
      const __m256i b32_lo =
          _mm256_cvtepu16_epi32(_mm256_castsi256_si128(b16));
      const __m256i b32_hi =
          _mm256_cvtepu16_epi32(_mm256_extracti128_si256(b16, 1));

      const __m256i yn32_lo = _mm256_srli_epi32(
          _mm256_add_epi32(
              _mm256_mullo_epi32(a32_lo, y32_lo),
              _mm256_add_epi32(_mm256_slli_epi32(b32_lo, 8), round_y)),
          12);
      const __m256i yn32_hi = _mm256_srli_epi32(
          _mm256_add_epi32(
              _mm256_mullo_epi32(a32_hi, y32_hi),
              _mm256_add_epi32(_mm256_slli_epi32(b32_hi, 8), round_y)),
          12);
      // vpackusdw is lane-local; reorder 64-bit chunks back to pixel order.
      const __m256i yn16 = _mm256_permute4x64_epi64(
          _mm256_packus_epi32(yn32_lo, yn32_hi), 0xd8);

      const __m256i dcr = _mm256_sub_epi32(
          _mm256_cvtepu8_epi32(
              _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pcr + xh))),
          c128_32);
      const __m256i dcb = _mm256_sub_epi32(
          _mm256_cvtepu8_epi32(
              _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pcb + xh))),
          c128_32);
      const __m256i tb32 =
          _mm256_srai_epi32(_mm256_mullo_epi32(dcb, k454), 8);
      const __m256i tg32 = _mm256_srai_epi32(
          _mm256_add_epi32(_mm256_mullo_epi32(dcr, k183),
                           _mm256_mullo_epi32(dcb, k88)),
          8);
      const __m256i tr32 =
          _mm256_srai_epi32(_mm256_mullo_epi32(dcr, k359), 8);

      const __m256i tb16 = PackAndRepeat2Avx2(tb32);
      const __m256i tg16 = PackAndRepeat2Avx2(tg32);
      const __m256i tr16 = PackAndRepeat2Avx2(tr32);

      const __m256i outb16 = _mm256_add_epi16(yn16, tb16);
      const __m256i outg16 = _mm256_sub_epi16(yn16, tg16);
      const __m256i outr16 = _mm256_add_epi16(yn16, tr16);
      __m128i outb, outg, outr;
      if (tone_luts) {
        const __m256i zero16 = _mm256_setzero_si256();
        const __m256i max255_16 = _mm256_set1_epi16(255);
        const auto clip16 = [&](const __m256i value) CYPERSTEREO_AVX2_TARGET {
          return _mm256_min_epi16(max255_16,
                                  _mm256_max_epi16(zero16, value));
        };
        const __m256i b16 = clip16(outb16);
        const __m256i g16 = clip16(outg16);
        const __m256i r16 = clip16(outr16);
        const __m256i b32_lo =
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(b16));
        const __m256i b32_hi =
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(b16, 1));
        const __m256i g32_lo =
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(g16));
        const __m256i g32_hi =
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(g16, 1));
        const __m256i r32_lo =
            _mm256_cvtepu16_epi32(_mm256_castsi256_si128(r16));
        const __m256i r32_hi =
            _mm256_cvtepu16_epi32(_mm256_extracti128_si256(r16, 1));
        const __m256i k29_32 = _mm256_set1_epi32(29);
        const __m256i k150_32 = _mm256_set1_epi32(150);
        const __m256i k77_32 = _mm256_set1_epi32(77);
        const __m256i round128_32 = _mm256_set1_epi32(128);
        const auto luma8 = [&](const __m256i bb, const __m256i gg,
                               const __m256i rr) CYPERSTEREO_AVX2_TARGET {
          return _mm256_srli_epi32(
              _mm256_add_epi32(
                  _mm256_add_epi32(_mm256_mullo_epi32(bb, k29_32),
                                   _mm256_mullo_epi32(gg, k150_32)),
                  _mm256_add_epi32(_mm256_mullo_epi32(rr, k77_32),
                                   round128_32)),
              8);
        };
        const __m256i y32_lo = luma8(b32_lo, g32_lo, r32_lo);
        const __m256i y32_hi = luma8(b32_hi, g32_hi, r32_hi);
        const __m256i max32_lo =
            _mm256_max_epi32(b32_lo, _mm256_max_epi32(g32_lo, r32_lo));
        const __m256i max32_hi =
            _mm256_max_epi32(b32_hi, _mm256_max_epi32(g32_hi, r32_hi));
        const int *gain_table = tone_luts->gain_q12_i32.data();
        const int *clip_table = tone_luts->clip_q12_i32.data();
        const __m256i gain_lo = _mm256_min_epi32(
            _mm256_i32gather_epi32(gain_table, y32_lo, 4),
            _mm256_i32gather_epi32(clip_table, max32_lo, 4));
        const __m256i gain_hi = _mm256_min_epi32(
            _mm256_i32gather_epi32(gain_table, y32_hi, 4),
            _mm256_i32gather_epi32(clip_table, max32_hi, 4));
        const __m256i round2048_32 = _mm256_set1_epi32(2048);
        const auto tone_channel = [&](const __m256i lo,
                                      const __m256i hi)
            CYPERSTEREO_AVX2_TARGET {
          const __m256i toned_lo = _mm256_srli_epi32(
              _mm256_add_epi32(_mm256_mullo_epi32(lo, gain_lo),
                               round2048_32),
              12);
          const __m256i toned_hi = _mm256_srli_epi32(
              _mm256_add_epi32(_mm256_mullo_epi32(hi, gain_hi),
                               round2048_32),
              12);
          return _mm256_permute4x64_epi64(
              _mm256_packus_epi32(toned_lo, toned_hi), 0xd8);
        };
        const __m256i toned_b16 = tone_channel(b32_lo, b32_hi);
        const __m256i toned_g16 = tone_channel(g32_lo, g32_hi);
        const __m256i toned_r16 = tone_channel(r32_lo, r32_hi);
        outb = _mm_packus_epi16(_mm256_castsi256_si128(toned_b16),
                                _mm256_extracti128_si256(toned_b16, 1));
        outg = _mm_packus_epi16(_mm256_castsi256_si128(toned_g16),
                                _mm256_extracti128_si256(toned_g16, 1));
        outr = _mm_packus_epi16(_mm256_castsi256_si128(toned_r16),
                                _mm256_extracti128_si256(toned_r16, 1));
      } else {
        outb = _mm_packus_epi16(_mm256_castsi256_si128(outb16),
                                _mm256_extracti128_si256(outb16, 1));
        outg = _mm_packus_epi16(_mm256_castsi256_si128(outg16),
                                _mm256_extracti128_si256(outg16, 1));
        outr = _mm_packus_epi16(_mm256_castsi256_si128(outr16),
                                _mm256_extracti128_si256(outr16, 1));
      }
      cv::v_uint8x16 outb8(outb), outg8(outg), outr8(outr);
      cv::v_store_interleave(pc + 3 * x0, outb8, outg8, outr8);
    }

    // Generic odd-size tail. The camera's 1280-wide frames have no tail.
    for (; xh < half_width; ++xh) {
      const int a = pa[xh >> 1];
      const int b256 = pb[xh >> 1] << 8;
      const int dcr = static_cast<int>(pcr[xh]) - 128;
      const int dcb = static_cast<int>(pcb[xh]) - 128;
      const int tb = (454 * dcb) >> 8;
      const int tg = (183 * dcr + 88 * dcb) >> 8;
      const int tr = (359 * dcr) >> 8;
      const int x0 = xh << 1;
      for (int k = 0; k < 2 && x0 + k < full_width; ++k) {
        const int yn = (a * py[x0 + k] + b256 + 2048) >> 12;
        uchar *o = pc + 3 * (x0 + k);
        o[0] = cv::saturate_cast<uchar>(yn + tb);
        o[1] = cv::saturate_cast<uchar>(yn - tg);
        o[2] = cv::saturate_cast<uchar>(yn + tr);
        if (tone_luts)
          ApplyFastBalancedTonePixel(o[0], o[1], o[2], *tone_luts);
      }
    }
  }
}

// The 32-pixel YCC-tone output below (default on; =1 restores the 8-block
// FusedOutputAvx2Paired loop, which is byte-identical).
inline bool FastOutputYcc32Enabled() {
  static const bool enabled =
      !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_OUTPUT_YCC32");
  return enabled;
}

// YCC-tone output for 32 pixels x 2 rows per step, evaluating the same
// integer equations as the ycc_tone branch of FusedOutputAvx2Paired.
// Per-pixel vectors stay in unpack order ([0..7|16..23], [8..15|24..31])
// from the y8 unpack to the final packus, which restores natural order, so
// the loop needs no cross-lane permutes; the sixteen blocks of a step are in
// natural order, one any_clip group per 128-bit lane.  tb/tr use i16 mulhi:
// ((d << 7) * 2k) >> 16 == (d * k) >> 8 for |d| <= 128.
CYPERSTEREO_AVX2_TARGET inline void FusedOutputAvx2Ycc32(
    const cv::Mat &y8, const cv::Mat &a_q16, const cv::Mat &b_q16,
    const cv::Mat &cr_h, const cv::Mat &cb_h, cv::Mat &color,
    const FastBalancedToneLuts &luts) {
  const int full_width = color.cols;
  const int full_height = color.rows;
  const int half_height = cr_h.rows;
  const int quarter_height = a_q16.rows;
  const auto table = [](const void *p) CYPERSTEREO_AVX2_TARGET {
    return _mm256_broadcastsi128_si256(
        _mm_loadu_si128(static_cast<const __m128i *>(p)));
  };
  const __m256i tone_base_lo = table(luts.y_tone_base.data());
  const __m256i tone_base_hi = table(luts.y_tone_base.data() + 16);
  const __m256i tone_delta_lo = table(luts.y_tone_delta.data());
  const __m256i tone_delta_hi = table(luts.y_tone_delta.data() + 16);
  const __m256i gain_base_lo = table(luts.y_gain_base.data());
  const __m256i gain_base_hi = table(luts.y_gain_base.data() + 16);
  const __m256i gain_delta_lo = table(luts.y_gain_delta.data());
  const __m256i gain_delta_hi = table(luts.y_gain_delta.data() + 16);
  const __m256i clip_base = table(luts.clip_base.data());
  const __m256i clip_delta = table(luts.clip_delta.data());

  const __m256i zero = _mm256_setzero_si256();
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i four = _mm256_set1_epi16(4);
  const __m256i seven = _mm256_set1_epi16(7);
  const __m256i c64 = _mm256_set1_epi16(64);
  const __m256i c128 = _mm256_set1_epi16(128);
  const __m256i c255 = _mm256_set1_epi16(255);
  const __m256i c256 = _mm256_set1_epi16(256);
  const __m256i sign16 = _mm256_set1_epi16(static_cast<short>(0x8000));
  const __m256i fifteen8 = _mm256_set1_epi8(15);
  const __m256i k908 = _mm256_set1_epi16(908);
  const __m256i k718 = _mm256_set1_epi16(718);
  const __m256i k183_88 = _mm256_set1_epi32((88 << 16) | 183);
  const __m256i round_y = _mm256_set1_epi32(2048);
  const __m256i round_block = _mm256_set1_epi32(2);
  const __m128i lane_on = _mm_set1_epi32(-1);
  const __m128i lane_off = _mm_setzero_si128();

  // 32-entry byte table at 16-bit indices 0..31, zero-extended: the 0x80
  // high index byte makes PSHUFB write zero there.
  const auto lut32 = [&](__m256i lo, __m256i hi, __m256i index16)
      CYPERSTEREO_AVX2_TARGET {
    const __m256i index = _mm256_or_si256(index16, sign16);
    return _mm256_blendv_epi8(_mm256_shuffle_epi8(lo, index),
                              _mm256_shuffle_epi8(hi, index),
                              _mm256_cmpgt_epi8(index, fifteen8));
  };

  constexpr char Z = static_cast<char>(-128);
  const __m256i bgr_b0 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(0, Z, Z, 1, Z, Z, 2, Z, Z, 3, Z, Z, 4, Z, Z, 5));
  const __m256i bgr_g0 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(Z, 0, Z, Z, 1, Z, Z, 2, Z, Z, 3, Z, Z, 4, Z, Z));
  const __m256i bgr_r0 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(Z, Z, 0, Z, Z, 1, Z, Z, 2, Z, Z, 3, Z, Z, 4, Z));
  const __m256i bgr_b1 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(Z, Z, 6, Z, Z, 7, Z, Z, 8, Z, Z, 9, Z, Z, 10, Z));
  const __m256i bgr_g1 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(5, Z, Z, 6, Z, Z, 7, Z, Z, 8, Z, Z, 9, Z, Z, 10));
  const __m256i bgr_r1 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(Z, 5, Z, Z, 6, Z, Z, 7, Z, Z, 8, Z, Z, 9, Z, Z));
  const __m256i bgr_b2 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(Z, 11, Z, Z, 12, Z, Z, 13, Z, Z, 14, Z, Z, 15, Z, Z));
  const __m256i bgr_g2 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(Z, Z, 11, Z, Z, 12, Z, Z, 13, Z, Z, 14, Z, Z, 15, Z));
  const __m256i bgr_r2 = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(10, Z, Z, 11, Z, Z, 12, Z, Z, 13, Z, Z, 14, Z, Z, 15));
  // Both 16-pixel halves are interleaved in-lane, then the six 16-byte
  // pieces are stored in order with three lane permutes.
  const auto store_bgr32 = [&](uchar *dst, __m256i blue, __m256i green,
                               __m256i red) CYPERSTEREO_AVX2_TARGET {
    const __m256i o0 = _mm256_or_si256(
        _mm256_or_si256(_mm256_shuffle_epi8(blue, bgr_b0),
                        _mm256_shuffle_epi8(green, bgr_g0)),
        _mm256_shuffle_epi8(red, bgr_r0));
    const __m256i o1 = _mm256_or_si256(
        _mm256_or_si256(_mm256_shuffle_epi8(blue, bgr_b1),
                        _mm256_shuffle_epi8(green, bgr_g1)),
        _mm256_shuffle_epi8(red, bgr_r1));
    const __m256i o2 = _mm256_or_si256(
        _mm256_or_si256(_mm256_shuffle_epi8(blue, bgr_b2),
                        _mm256_shuffle_epi8(green, bgr_g2)),
        _mm256_shuffle_epi8(red, bgr_r2));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst),
                        _mm256_permute2x128_si256(o0, o1, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 32),
                        _mm256_permute2x128_si256(o2, o0, 0x30));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + 64),
                        _mm256_permute2x128_si256(o1, o2, 0x31));
  };

  for (int y = 0; y < full_height; y += 2) {
    const int yh = (std::min)(y >> 1, half_height - 1);
    const int yq = (std::min)(y >> 2, quarter_height - 1);
    const uchar *py0 = y8.ptr<uchar>(y);
    const uchar *py1 = y8.ptr<uchar>(y + 1);
    uchar *pc0 = color.ptr<uchar>(y);
    uchar *pc1 = color.ptr<uchar>(y + 1);
    const ushort *pa = a_q16.ptr<ushort>(yq);
    const ushort *pb = b_q16.ptr<ushort>(yq);
    const uchar *pcr = cr_h.ptr<uchar>(yh);
    const uchar *pcb = cb_h.ptr<uchar>(yh);
    for (int x0 = 0; x0 < full_width; x0 += 32) {
      const int xh = x0 >> 1;
      const int xq = x0 >> 2;
      // [a,b] pairs of quarter cells [0..3|4..7]; pshufd broadcasts cell k
      // and k+4 to the four pixels of each unpack-order group.
      const __m128i a8 =
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(pa + xq));
      const __m128i b8 =
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(pb + xq));
      const __m256i ab = _mm256_set_m128i(_mm_unpackhi_epi16(a8, b8),
                                          _mm_unpacklo_epi16(a8, b8));
      const __m256i ab0 = _mm256_shuffle_epi32(ab, 0x00);
      const __m256i ab1 = _mm256_shuffle_epi32(ab, 0x55);
      const __m256i ab2 = _mm256_shuffle_epi32(ab, 0xaa);
      const __m256i ab3 = _mm256_shuffle_epi32(ab, 0xff);
      const auto guided = [&](const uchar *py, __m256i &lo, __m256i &hi)
          CYPERSTEREO_AVX2_TARGET {
        const __m256i yv =
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(py + x0));
        const __m256i y_lo = _mm256_unpacklo_epi8(yv, zero);
        const __m256i y_hi = _mm256_unpackhi_epi8(yv, zero);
        const auto quad = [&](__m256i pairs, __m256i y_pairs)
            CYPERSTEREO_AVX2_TARGET {
          return _mm256_srli_epi32(
              _mm256_add_epi32(_mm256_madd_epi16(pairs, y_pairs), round_y),
              12);
        };
        lo = _mm256_packus_epi32(quad(ab0, _mm256_unpacklo_epi16(y_lo, c256)),
                                 quad(ab1, _mm256_unpackhi_epi16(y_lo, c256)));
        hi = _mm256_packus_epi32(quad(ab2, _mm256_unpacklo_epi16(y_hi, c256)),
                                 quad(ab3, _mm256_unpackhi_epi16(y_hi, c256)));
      };
      __m256i yn0_lo, yn0_hi, yn1_lo, yn1_hi;
      guided(py0, yn0_lo, yn0_hi);
      guided(py1, yn1_lo, yn1_hi);

      const __m256i dcr = _mm256_sub_epi16(
          _mm256_cvtepu8_epi16(
              _mm_loadu_si128(reinterpret_cast<const __m128i *>(pcr + xh))),
          c128);
      const __m256i dcb = _mm256_sub_epi16(
          _mm256_cvtepu8_epi16(
              _mm_loadu_si128(reinterpret_cast<const __m128i *>(pcb + xh))),
          c128);
      const __m256i tb = _mm256_mulhi_epi16(_mm256_slli_epi16(dcb, 7), k908);
      const __m256i tr = _mm256_mulhi_epi16(_mm256_slli_epi16(dcr, 7), k718);
      const __m256i tg = _mm256_packs_epi32(
          _mm256_srai_epi32(
              _mm256_madd_epi16(_mm256_unpacklo_epi16(dcr, dcb), k183_88), 8),
          _mm256_srai_epi32(
              _mm256_madd_epi16(_mm256_unpackhi_epi16(dcr, dcb), k183_88),
              8));

      const auto block_sum = [&](__m256i row0, __m256i row1)
          CYPERSTEREO_AVX2_TARGET {
        return _mm256_srai_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_add_epi16(row0, row1), ones),
                round_block),
            2);
      };
      const __m256i block_luma = _mm256_min_epi16(
          _mm256_max_epi16(_mm256_packs_epi32(block_sum(yn0_lo, yn1_lo),
                                              block_sum(yn0_hi, yn1_hi)),
                           zero),
          c255);
      const __m256i chroma_max = _mm256_max_epi16(
          tb, _mm256_max_epi16(_mm256_sub_epi16(zero, tg), tr));
      const __m256i block_max = _mm256_min_epi16(
          _mm256_max_epi16(_mm256_add_epi16(block_luma, chroma_max), zero),
          c255);
      const __m256i seg = _mm256_srli_epi16(block_luma, 3);
      const __m256i gain_delta = _mm256_srai_epi16(
          _mm256_slli_epi16(lut32(gain_delta_lo, gain_delta_hi, seg), 8), 8);
      const __m256i tone_q7 = _mm256_srai_epi16(
          _mm256_add_epi16(
              _mm256_add_epi16(
                  _mm256_slli_epi16(lut32(gain_base_lo, gain_base_hi, seg),
                                    3),
                  _mm256_mullo_epi16(gain_delta,
                                     _mm256_and_si256(block_luma, seven))),
              four),
          3);
      const __m256i over =
          _mm256_max_epi16(_mm256_sub_epi16(block_max, c128), zero);
      const __m256i clip_index =
          _mm256_or_si256(_mm256_srli_epi16(over, 3), sign16);
      const __m256i clip_q7 = _mm256_srli_epi16(
          _mm256_add_epi16(
              _mm256_sub_epi16(
                  _mm256_slli_epi16(_mm256_shuffle_epi8(clip_base, clip_index),
                                    3),
                  _mm256_mullo_epi16(
                      _mm256_shuffle_epi8(clip_delta, clip_index),
                      _mm256_and_si256(over, seven))),
              four),
          3);
      const __m256i gain =
          _mm256_slli_epi16(_mm256_min_epi16(tone_q7, clip_q7), 5);
      const __m256i clip_binds =
          _mm256_cmpgt_epi16(_mm256_xor_si256(tone_q7, sign16),
                             _mm256_xor_si256(clip_q7, sign16));
      const unsigned bind_bits =
          static_cast<unsigned>(_mm256_movemask_epi8(clip_binds));
      const bool clip_lo = (bind_bits & 0xffffu) != 0;
      const bool clip_hi = (bind_bits >> 16) != 0;
      const bool any_clip = clip_lo || clip_hi;
      const __m256i cap_lanes = _mm256_set_m128i(clip_hi ? lane_on : lane_off,
                                                 clip_lo ? lane_on : lane_off);
      const __m256i luma_cap = _mm256_blendv_epi8(c256, clip_q7, clip_binds);
      const __m256i sb = _mm256_mulhrs_epi16(_mm256_slli_epi16(tb, 3), gain);
      const __m256i sg = _mm256_mulhrs_epi16(_mm256_slli_epi16(tg, 3), gain);
      const __m256i sr = _mm256_mulhrs_epi16(_mm256_slli_epi16(tr, 3), gain);
      const __m256i sb_lo = _mm256_unpacklo_epi16(sb, sb);
      const __m256i sb_hi = _mm256_unpackhi_epi16(sb, sb);
      const __m256i sg_lo = _mm256_unpacklo_epi16(sg, sg);
      const __m256i sg_hi = _mm256_unpackhi_epi16(sg, sg);
      const __m256i sr_lo = _mm256_unpacklo_epi16(sr, sr);
      const __m256i sr_hi = _mm256_unpackhi_epi16(sr, sr);
      const __m256i cap_lo = _mm256_unpacklo_epi16(luma_cap, luma_cap);
      const __m256i cap_hi = _mm256_unpackhi_epi16(luma_cap, luma_cap);

      const auto tone16 = [&](__m256i yn, __m256i cap)
          CYPERSTEREO_AVX2_TARGET {
        const __m256i yi = _mm256_min_epi16(_mm256_max_epi16(yn, zero), c255);
        const __m256i index = _mm256_srli_epi16(yi, 3);
        __m256i u = _mm256_srli_epi16(
            _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_slli_epi16(
                        lut32(tone_base_lo, tone_base_hi, index), 3),
                    _mm256_mullo_epi16(
                        lut32(tone_delta_lo, tone_delta_hi, index),
                        _mm256_and_si256(yi, seven))),
                four),
            3);
        if (any_clip) {
          const __m256i capped = _mm256_min_epu16(
              u, _mm256_srli_epi16(
                     _mm256_add_epi16(_mm256_mullo_epi16(yi, cap), c64), 7));
          u = _mm256_blendv_epi8(u, capped, cap_lanes);
        }
        return u;
      };
      const auto tone_row = [&](__m256i yn_lo, __m256i yn_hi, uchar *pc)
          CYPERSTEREO_AVX2_TARGET {
        const __m256i u_lo = tone16(yn_lo, cap_lo);
        const __m256i u_hi = tone16(yn_hi, cap_hi);
        store_bgr32(pc + 3 * x0,
                    _mm256_packus_epi16(_mm256_add_epi16(u_lo, sb_lo),
                                        _mm256_add_epi16(u_hi, sb_hi)),
                    _mm256_packus_epi16(_mm256_sub_epi16(u_lo, sg_lo),
                                        _mm256_sub_epi16(u_hi, sg_hi)),
                    _mm256_packus_epi16(_mm256_add_epi16(u_lo, sr_lo),
                                        _mm256_add_epi16(u_hi, sr_hi)));
      };
      tone_row(yn0_lo, yn0_hi, pc0);
      tone_row(yn1_lo, yn1_hi, pc1);
    }
  }
}

// Two adjacent full-resolution rows share the same 4:2:0 chroma row and
// quarter-grid guided coefficients. Compute those terms once per pair while
// retaining the exact per-row tone and interleaved store equations.
CYPERSTEREO_AVX2_TARGET inline void FusedOutputAvx2Paired(
    const cv::Mat &y8, const cv::Mat &a_q16, const cv::Mat &b_q16,
    const cv::Mat &cr_h, const cv::Mat &cb_h, cv::Mat &color,
    const FastBalancedToneLuts *tone_luts = nullptr) {
  const int full_width = color.cols;
  const int full_height = color.rows;
  const int half_width = cr_h.cols;
  const int half_height = cr_h.rows;
  const int quarter_height = a_q16.rows;
  const __m256i round_y = _mm256_set1_epi32(2048);
  const __m256i c128_32 = _mm256_set1_epi32(128);
  const __m256i k454 = _mm256_set1_epi32(454);
  const __m256i k183 = _mm256_set1_epi32(183);
  const __m256i k88 = _mm256_set1_epi32(88);
  const __m256i k359 = _mm256_set1_epi32(359);
  const __m256i zero16 = _mm256_setzero_si256();
  const __m256i max255_16 = _mm256_set1_epi16(255);
  const __m256i k29_16 = _mm256_set1_epi16(29);
  const __m256i k150_16 = _mm256_set1_epi16(150);
  const __m256i k77_16 = _mm256_set1_epi16(77);
  const __m256i round128_16 = _mm256_set1_epi16(128);
  const bool ycc_tone = tone_luts && tone_luts->y_tone_segments_ok &&
                        FastToneYccEnabled();
  __m128i y_tone_base_lo = _mm_setzero_si128();
  if (ycc_tone && FastOutputYcc32Enabled() && (full_height & 1) == 0 &&
      (full_width & 31) == 0 && full_width == 2 * half_width &&
      full_width == 4 * a_q16.cols) {
    FusedOutputAvx2Ycc32(y8, a_q16, b_q16, cr_h, cb_h, color, *tone_luts);
    return;
  }
  __m128i y_tone_base_hi = _mm_setzero_si128();
  __m128i y_tone_delta_lo = _mm_setzero_si128();
  __m128i y_tone_delta_hi = _mm_setzero_si128();
  __m128i y_gain_base_lo = _mm_setzero_si128();
  __m128i y_gain_base_hi = _mm_setzero_si128();
  __m128i y_gain_delta_lo = _mm_setzero_si128();
  __m128i y_gain_delta_hi = _mm_setzero_si128();
  __m128i clip_base = _mm_setzero_si128();
  __m128i clip_delta = _mm_setzero_si128();
  if (ycc_tone) {
    const auto load16 = [](const void *p) {
      return _mm_loadu_si128(static_cast<const __m128i *>(p));
    };
    const uint8_t *tb = tone_luts->y_tone_base.data();
    const uint8_t *td = tone_luts->y_tone_delta.data();
    const uint8_t *gb = tone_luts->y_gain_base.data();
    const int8_t *gd = tone_luts->y_gain_delta.data();
    y_tone_base_lo = load16(tb);
    y_tone_base_hi = load16(tb + 16);
    y_tone_delta_lo = load16(td);
    y_tone_delta_hi = load16(td + 16);
    y_gain_base_lo = load16(gb);
    y_gain_base_hi = load16(gb + 16);
    y_gain_delta_lo = load16(gd);
    y_gain_delta_hi = load16(gd + 16);
    clip_base = load16(tone_luts->clip_base.data());
    clip_delta = load16(tone_luts->clip_delta.data());
  }
  // 32-entry byte table lookup for indices 0..31 (NEON vqtbl2).
  const auto lut32 = [](__m128i lo, __m128i hi, __m128i index)
      CYPERSTEREO_AVX2_TARGET {
    return _mm_blendv_epi8(_mm_shuffle_epi8(lo, index),
                           _mm_shuffle_epi8(hi, index),
                           _mm_cmpgt_epi8(index, _mm_set1_epi8(15)));
  };
  const auto repeat2 = [](__m128i v) CYPERSTEREO_AVX2_TARGET {
    return _mm256_set_m128i(_mm_unpackhi_epi16(v, v),
                            _mm_unpacklo_epi16(v, v));
  };

  const int paired_height = full_height & ~1;
  for (int y = 0; y < paired_height; y += 2) {
    const int yh = (std::min)(y >> 1, half_height - 1);
    const int yq = (std::min)(y >> 2, quarter_height - 1);
    const uchar *py0 = y8.ptr<uchar>(y);
    const uchar *py1 = y8.ptr<uchar>(y + 1);
    uchar *pc0 = color.ptr<uchar>(y);
    uchar *pc1 = color.ptr<uchar>(y + 1);
    const ushort *pa = a_q16.ptr<ushort>(yq);
    const ushort *pb = b_q16.ptr<ushort>(yq);
    const uchar *pcr = cr_h.ptr<uchar>(yh);
    const uchar *pcb = cb_h.ptr<uchar>(yh);
    int xh = 0;

    for (; xh + 8 <= half_width; xh += 8) {
      const int x0 = xh << 1;
      const int xq = xh >> 1;
      const __m128i a4 =
          _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pa + xq));
      const __m128i b4 =
          _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pb + xq));
      const __m128i a8 = _mm_unpacklo_epi16(a4, a4);
      const __m128i b8 = _mm_unpacklo_epi16(b4, b4);
      const __m256i a16 = _mm256_set_m128i(
          _mm_unpackhi_epi16(a8, a8), _mm_unpacklo_epi16(a8, a8));
      const __m256i b16 = _mm256_set_m128i(
          _mm_unpackhi_epi16(b8, b8), _mm_unpacklo_epi16(b8, b8));
      const __m128i a_lo128 = _mm256_castsi256_si128(a16);
      const __m128i a_hi128 = _mm256_extracti128_si256(a16, 1);
      const __m128i b_lo128 = _mm256_castsi256_si128(b16);
      const __m128i b_hi128 = _mm256_extracti128_si256(b16, 1);
      const __m256i ab_lo = _mm256_set_m128i(
          _mm_unpackhi_epi16(a_lo128, b_lo128),
          _mm_unpacklo_epi16(a_lo128, b_lo128));
      const __m256i ab_hi = _mm256_set_m128i(
          _mm_unpackhi_epi16(a_hi128, b_hi128),
          _mm_unpacklo_epi16(a_hi128, b_hi128));

      const auto guided_luma16 = [&](const uchar *py)
          CYPERSTEREO_AVX2_TARGET {
        const __m256i y16 = _mm256_cvtepu8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(py + x0)));
        const __m128i y_lo128 = _mm256_castsi256_si128(y16);
        const __m128i y_hi128 = _mm256_extracti128_si256(y16, 1);
        const __m128i c256 = _mm_set1_epi16(256);
        const __m256i yb_lo = _mm256_set_m128i(
            _mm_unpackhi_epi16(y_lo128, c256),
            _mm_unpacklo_epi16(y_lo128, c256));
        const __m256i yb_hi = _mm256_set_m128i(
            _mm_unpackhi_epi16(y_hi128, c256),
            _mm_unpacklo_epi16(y_hi128, c256));
        const __m256i yn32_lo = _mm256_srli_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(ab_lo, yb_lo), round_y),
            12);
        const __m256i yn32_hi = _mm256_srli_epi32(
            _mm256_add_epi32(_mm256_madd_epi16(ab_hi, yb_hi), round_y),
            12);
        return _mm256_permute4x64_epi64(
            _mm256_packus_epi32(yn32_lo, yn32_hi), 0xd8);
      };
      const __m256i yn16_0 = guided_luma16(py0);
      const __m256i yn16_1 = guided_luma16(py1);

      const __m256i dcr = _mm256_sub_epi32(
          _mm256_cvtepu8_epi32(
              _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pcr + xh))),
          c128_32);
      const __m256i dcb = _mm256_sub_epi32(
          _mm256_cvtepu8_epi32(
              _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pcb + xh))),
          c128_32);
      const __m256i tb32 = _mm256_srai_epi32(_mm256_mullo_epi32(dcb, k454), 8);
      const __m256i tg32 = _mm256_srai_epi32(
          _mm256_add_epi32(_mm256_mullo_epi32(dcr, k183),
                           _mm256_mullo_epi32(dcb, k88)),
          8);
      const __m256i tr32 = _mm256_srai_epi32(_mm256_mullo_epi32(dcr, k359), 8);

      if (ycc_tone) {
        // Lane-for-lane port of the FusedOutputNeon YCC branch: eight 2x2
        // blocks per step, and the luma clip cap is enabled per eight-block
        // group exactly like its any_clip test.
        const auto pack8 = [](__m256i v32) CYPERSTEREO_AVX2_TARGET {
          return _mm_packs_epi32(_mm256_castsi256_si128(v32),
                                 _mm256_extracti128_si256(v32, 1));
        };
        const __m128i zero8 = _mm_setzero_si128();
        const __m128i max255_8 = _mm_set1_epi16(255);
        const __m128i seven8 = _mm_set1_epi16(7);
        const __m128i tb8 = pack8(tb32);
        const __m128i tg8 = pack8(tg32);
        const __m128i tr8 = pack8(tr32);
        const __m256i pair_sum = _mm256_madd_epi16(
            _mm256_add_epi16(yn16_0, yn16_1), _mm256_set1_epi16(1));
        const __m128i block_luma = _mm_min_epi16(
            _mm_max_epi16(pack8(_mm256_srai_epi32(
                              _mm256_add_epi32(pair_sum,
                                               _mm256_set1_epi32(2)),
                              2)),
                          zero8),
            max255_8);
        const __m128i chroma_max = _mm_max_epi16(
            tb8, _mm_max_epi16(_mm_sub_epi16(zero8, tg8), tr8));
        const __m128i block_max = _mm_min_epi16(
            _mm_max_epi16(_mm_add_epi16(block_luma, chroma_max), zero8),
            max255_8);
        const __m128i seg = _mm_packus_epi16(_mm_srli_epi16(block_luma, 3),
                                             zero8);
        const __m128i tone_q7 = _mm_srai_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    _mm_slli_epi16(_mm_cvtepu8_epi16(lut32(
                                       y_gain_base_lo, y_gain_base_hi, seg)),
                                   3),
                    _mm_mullo_epi16(
                        _mm_cvtepi8_epi16(lut32(y_gain_delta_lo,
                                                y_gain_delta_hi, seg)),
                        _mm_and_si128(block_luma, seven8))),
                _mm_set1_epi16(4)),
            3);
        const __m128i over = _mm_max_epi16(
            _mm_sub_epi16(block_max, _mm_set1_epi16(128)), zero8);
        const __m128i clip_seg =
            _mm_packus_epi16(_mm_srli_epi16(over, 3), zero8);
        const __m128i clip_q7 = _mm_srli_epi16(
            _mm_add_epi16(
                _mm_sub_epi16(
                    _mm_slli_epi16(_mm_cvtepu8_epi16(
                                       _mm_shuffle_epi8(clip_base, clip_seg)),
                                   3),
                    _mm_mullo_epi16(_mm_cvtepu8_epi16(_mm_shuffle_epi8(
                                        clip_delta, clip_seg)),
                                    _mm_and_si128(over, seven8))),
                _mm_set1_epi16(4)),
            3);
        const __m128i gain =
            _mm_slli_epi16(_mm_min_epi16(tone_q7, clip_q7), 5);
        const __m128i sign16 = _mm_set1_epi16(static_cast<short>(0x8000));
        const __m128i clip_binds =
            _mm_cmpgt_epi16(_mm_xor_si128(tone_q7, sign16),
                            _mm_xor_si128(clip_q7, sign16));
        const bool any_clip = _mm_movemask_epi8(clip_binds) != 0;
        const __m256i luma_cap = repeat2(
            _mm_blendv_epi8(_mm_set1_epi16(256), clip_q7, clip_binds));
        // mulhrs(8 * t, gain) = round(t * gain / 4096), as NEON SQRDMULH.
        const __m256i sb = repeat2(_mm_mulhrs_epi16(_mm_slli_epi16(tb8, 3), gain));
        const __m256i sg = repeat2(_mm_mulhrs_epi16(_mm_slli_epi16(tg8, 3), gain));
        const __m256i sr = repeat2(_mm_mulhrs_epi16(_mm_slli_epi16(tr8, 3), gain));
        const auto pack_u8 = [](__m256i v) CYPERSTEREO_AVX2_TARGET {
          return _mm_packus_epi16(_mm256_castsi256_si128(v),
                                  _mm256_extracti128_si256(v, 1));
        };
        const auto tone_row = [&](__m256i yn16, uchar *pc)
            CYPERSTEREO_AVX2_TARGET {
          const __m256i yi16 = _mm256_min_epi16(
              _mm256_max_epi16(yn16, zero16), max255_16);
          const __m128i yi = pack_u8(yi16);
          const __m128i s8 = _mm_and_si128(_mm_srli_epi16(yi, 3),
                                           _mm_set1_epi8(0x1f));
          const __m256i base16 = _mm256_cvtepu8_epi16(
              lut32(y_tone_base_lo, y_tone_base_hi, s8));
          const __m256i delta16 = _mm256_cvtepu8_epi16(
              lut32(y_tone_delta_lo, y_tone_delta_hi, s8));
          __m256i u = _mm256_srli_epi16(
              _mm256_add_epi16(
                  _mm256_add_epi16(
                      _mm256_slli_epi16(base16, 3),
                      _mm256_mullo_epi16(
                          delta16,
                          _mm256_and_si256(yi16, _mm256_set1_epi16(7)))),
                  _mm256_set1_epi16(4)),
              3);
          if (any_clip)
            u = _mm256_min_epu16(
                u, _mm256_srli_epi16(
                       _mm256_add_epi16(_mm256_mullo_epi16(yi16, luma_cap),
                                        _mm256_set1_epi16(64)),
                       7));
          FastOutputStoreBgr16Avx2(pc + 3 * x0,
                                   pack_u8(_mm256_add_epi16(u, sb)),
                                   pack_u8(_mm256_sub_epi16(u, sg)),
                                   pack_u8(_mm256_add_epi16(u, sr)));
        };
        tone_row(yn16_0, pc0);
        tone_row(yn16_1, pc1);
        continue;
      }

      const __m256i tb16 = PackAndRepeat2Avx2(tb32);
      const __m256i tg16 = PackAndRepeat2Avx2(tg32);
      const __m256i tr16 = PackAndRepeat2Avx2(tr32);

      const auto emit_row = [&](const __m256i yn16, uchar *pc)
          CYPERSTEREO_AVX2_TARGET {
        const __m256i outb16 = _mm256_add_epi16(yn16, tb16);
        const __m256i outg16 = _mm256_sub_epi16(yn16, tg16);
        const __m256i outr16 = _mm256_add_epi16(yn16, tr16);
        __m128i outb, outg, outr;
        if (tone_luts) {
          const auto clip16 = [&](const __m256i value)
              CYPERSTEREO_AVX2_TARGET {
            return _mm256_min_epi16(max255_16,
                                    _mm256_max_epi16(zero16, value));
          };
          const __m256i b_clipped = clip16(outb16);
          const __m256i g_clipped = clip16(outg16);
          const __m256i r_clipped = clip16(outr16);
          // The BT.601 numerator tops out at 65408, so luma can stay in
          // unsigned u16. Only the two 8-lane LUT indices need widening.
          const __m256i luma16 = _mm256_srli_epi16(
              _mm256_add_epi16(
                  _mm256_add_epi16(_mm256_mullo_epi16(b_clipped, k29_16),
                                   _mm256_mullo_epi16(g_clipped, k150_16)),
                  _mm256_add_epi16(_mm256_mullo_epi16(r_clipped, k77_16),
                                   round128_16)),
              8);
          const __m256i max16 = _mm256_max_epu16(
              b_clipped, _mm256_max_epu16(g_clipped, r_clipped));
          const __m256i luma_lo = _mm256_cvtepu16_epi32(
              _mm256_castsi256_si128(luma16));
          const __m256i luma_hi = _mm256_cvtepu16_epi32(
              _mm256_extracti128_si256(luma16, 1));
          const __m256i max_lo = _mm256_cvtepu16_epi32(
              _mm256_castsi256_si128(max16));
          const __m256i max_hi = _mm256_cvtepu16_epi32(
              _mm256_extracti128_si256(max16, 1));
          const int *gain_table = tone_luts->gain_q12_i32.data();
          const int *clip_table = tone_luts->clip_q12_i32.data();
          const __m256i gain_lo = _mm256_min_epi32(
              _mm256_i32gather_epi32(gain_table, luma_lo, 4),
              _mm256_i32gather_epi32(clip_table, max_lo, 4));
          const __m256i gain_hi = _mm256_min_epi32(
              _mm256_i32gather_epi32(gain_table, luma_hi, 4),
              _mm256_i32gather_epi32(clip_table, max_hi, 4));
          const __m256i gain16 = _mm256_permute4x64_epi64(
              _mm256_packus_epi32(gain_lo, gain_hi), 0xd8);
          // (value * gain + 2048) >> 12, evaluated as
          // ((value << 4) * gain + 32768) >> 16: mulhi supplies the quotient
          // and bit 15 of the low half is the rounding carry. A signed Q15
          // mulhrs would be cheaper but only tolerates gains below 12288,
          // and the filmic curve reaches 3.5x (14336) in the deep shadows.
          const auto tone_channel = [&](const __m256i value)
              CYPERSTEREO_AVX2_TARGET {
            const __m256i scaled = _mm256_slli_epi16(value, 4);
            return _mm256_add_epi16(
                _mm256_mulhi_epu16(scaled, gain16),
                _mm256_srli_epi16(_mm256_mullo_epi16(scaled, gain16), 15));
          };
          const __m256i toned_b = tone_channel(b_clipped);
          const __m256i toned_g = tone_channel(g_clipped);
          const __m256i toned_r = tone_channel(r_clipped);
          outb = _mm_packus_epi16(_mm256_castsi256_si128(toned_b),
                                  _mm256_extracti128_si256(toned_b, 1));
          outg = _mm_packus_epi16(_mm256_castsi256_si128(toned_g),
                                  _mm256_extracti128_si256(toned_g, 1));
          outr = _mm_packus_epi16(_mm256_castsi256_si128(toned_r),
                                  _mm256_extracti128_si256(toned_r, 1));
        } else {
          outb = _mm_packus_epi16(_mm256_castsi256_si128(outb16),
                                  _mm256_extracti128_si256(outb16, 1));
          outg = _mm_packus_epi16(_mm256_castsi256_si128(outg16),
                                  _mm256_extracti128_si256(outg16, 1));
          outr = _mm_packus_epi16(_mm256_castsi256_si128(outr16),
                                  _mm256_extracti128_si256(outr16, 1));
        }
        FastOutputStoreBgr16Avx2(pc + 3 * x0, outb, outg, outr);
      };
      emit_row(yn16_0, pc0);
      emit_row(yn16_1, pc1);
    }

    for (; xh < half_width; ++xh) {
      const int a = pa[xh >> 1];
      const int b256 = pb[xh >> 1] << 8;
      const int dcr = static_cast<int>(pcr[xh]) - 128;
      const int dcb = static_cast<int>(pcb[xh]) - 128;
      const int tb = (454 * dcb) >> 8;
      const int tg = (183 * dcr + 88 * dcb) >> 8;
      const int tr = (359 * dcr) >> 8;
      const int x0 = xh << 1;
      for (int row = 0; row < 2; ++row) {
        const uchar *py = row ? py1 : py0;
        uchar *pc = row ? pc1 : pc0;
        for (int k = 0; k < 2 && x0 + k < full_width; ++k) {
          const int yn = (a * py[x0 + k] + b256 + 2048) >> 12;
          uchar *out = pc + 3 * (x0 + k);
          out[0] = cv::saturate_cast<uchar>(yn + tb);
          out[1] = cv::saturate_cast<uchar>(yn - tg);
          out[2] = cv::saturate_cast<uchar>(yn + tr);
          if (tone_luts)
            ApplyFastBalancedTonePixel(out[0], out[1], out[2], *tone_luts);
        }
      }
    }
  }

  // Aligned camera frames never enter this tail; keep arbitrary SDK input
  // safe and identical to the scalar reference.
  for (int y = paired_height; y < full_height; ++y) {
    const int yh = (std::min)(y >> 1, half_height - 1);
    const int yq = (std::min)(y >> 2, quarter_height - 1);
    const uchar *py = y8.ptr<uchar>(y);
    uchar *pc = color.ptr<uchar>(y);
    const ushort *pa = a_q16.ptr<ushort>(yq);
    const ushort *pb = b_q16.ptr<ushort>(yq);
    const uchar *pcr = cr_h.ptr<uchar>(yh);
    const uchar *pcb = cb_h.ptr<uchar>(yh);
    for (int xh = 0; xh < half_width; ++xh) {
      const int a = pa[xh >> 1];
      const int b256 = pb[xh >> 1] << 8;
      const int dcr = static_cast<int>(pcr[xh]) - 128;
      const int dcb = static_cast<int>(pcb[xh]) - 128;
      const int tb = (454 * dcb) >> 8;
      const int tg = (183 * dcr + 88 * dcb) >> 8;
      const int tr = (359 * dcr) >> 8;
      const int x0 = xh << 1;
      for (int k = 0; k < 2 && x0 + k < full_width; ++k) {
        const int yn = (a * py[x0 + k] + b256 + 2048) >> 12;
        uchar *out = pc + 3 * (x0 + k);
        out[0] = cv::saturate_cast<uchar>(yn + tb);
        out[1] = cv::saturate_cast<uchar>(yn - tg);
        out[2] = cv::saturate_cast<uchar>(yn + tr);
        if (tone_luts)
          ApplyFastBalancedTonePixel(out[0], out[1], out[2], *tone_luts);
      }
    }
  }
}
#endif

#if defined(CYPERSTEREO_HAVE_NEON)
inline bool UseNeonOutput() {
  // Cached A/B switch for measuring the explicit NEON kernel against the
  // universal-intrinsics fallback on the actual ARM board.
  static const bool enabled =
      std::getenv("CYPERSTEREO_DISABLE_NEON_OUTPUT") == nullptr;
  return enabled;
}

#if defined(__aarch64__)
// Standalone row-pair YCC-tone kernel (default on; =1 restores the inline
// lambda branch of FusedOutputNeon, which is byte-identical).
inline bool FastNeonYccRowEnabled() {
  static const bool enabled =
      !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_NEON_YCC_ROW");
  return enabled;
}

inline bool FastNeonYccX2Enabled() {
  static const bool enabled =
      !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_NEON_YCC_X2");
  return enabled;
}

inline bool FastNeonYccAsmEnabled() {
  static const bool enabled = [] {
    if (FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_NEON_YCC_ASM")) return false;
#if defined(CYPERSTEREO_RK3576)
    // Cortex-A72 runs the intrinsic row kernel faster than the A78-scheduled
    // asm (BGR output 3.4 vs 4.1 ms per camera, four cameras in parallel);
    // CYPERSTEREO_FAST_NEON_YCC_ASM=1 selects the asm anyway.
    return FastEnvTruthy("CYPERSTEREO_FAST_NEON_YCC_ASM");
#else
    return true;
#endif
  }();
  return enabled;
}

// GCC 9 lowers vget_low_* operands, vcombine and the narrow + *_high pairs
// with extra d-register moves, and copies vst3q_u8 operands into a fresh
// register triple. These single-purpose asm forms avoid both. Clang rejects
// the GCC-only "x" constraint and a few of the tied multi-width operands, so
// it uses the matching intrinsics (same instructions).
#if defined(__clang__)
inline uint8x16_t FastNeonQmovunPair(int16x8_t lo, int16x8_t hi) {
  return vqmovun_high_s16(vqmovun_s16(lo), hi);
}

inline uint16x8_t FastNeonRshrn12Pair(uint32x4_t lo, uint32x4_t hi) {
  return vrshrn_high_n_u32(vrshrn_n_u32(lo, 12), hi, 12);
}

inline uint8x16_t FastNeonRshrn3Pair(uint16x8_t lo, uint16x8_t hi) {
  return vrshrn_high_n_u16(vrshrn_n_u16(lo, 3), hi, 3);
}

inline uint8x16_t FastNeonUqrshrn7Pair(uint16x8_t lo, uint16x8_t hi) {
  return vqrshrn_high_n_u16(vqrshrn_n_u16(lo, 7), hi, 7);
}

inline uint32x4_t FastNeonUmlalLoLane0(uint32x4_t acc, uint16x8_t y,
                                      uint16x4_t a) {
  return vmlal_lane_u16(acc, vget_low_u16(y), a, 0);
}

inline uint32x4_t FastNeonUmlalLoLane2(uint32x4_t acc, uint16x8_t y,
                                      uint16x4_t a) {
  return vmlal_lane_u16(acc, vget_low_u16(y), a, 2);
}

inline uint16x8_t FastNeonUmullLo(uint8x16_t a, uint8x16_t b) {
  return vmull_u8(vget_low_u8(a), vget_low_u8(b));
}

inline uint16x8_t FastNeonUxtlLo(uint8x16_t v) {
  return vmovl_u8(vget_low_u8(v));
}

// sat_u8 of eight s16 lanes with each byte doubled: [p0 p0 p1 p1 .. p7 p7].
inline uint8x16_t FastNeonSatDup(int16x8_t v) {
  const uint8x8_t n = vqmovun_s16(v);
  const uint8x8x2_t z = vzip_u8(n, n);
  return vcombine_u8(z.val[0], z.val[1]);
}
#else
inline uint8x16_t FastNeonQmovunPair(int16x8_t lo, int16x8_t hi) {
  uint8x16_t r;
  __asm__("sqxtun %0.8b, %1.8h\n\tsqxtun2 %0.16b, %2.8h"
          : "=&w"(r)
          : "w"(lo), "w"(hi));
  return r;
}

inline uint16x8_t FastNeonRshrn12Pair(uint32x4_t lo, uint32x4_t hi) {
  uint16x8_t r;
  __asm__("rshrn %0.4h, %1.4s, #12\n\trshrn2 %0.8h, %2.4s, #12"
          : "=&w"(r)
          : "w"(lo), "w"(hi));
  return r;
}

inline uint8x16_t FastNeonRshrn3Pair(uint16x8_t lo, uint16x8_t hi) {
  uint8x16_t r;
  __asm__("rshrn %0.8b, %1.8h, #3\n\trshrn2 %0.16b, %2.8h, #3"
          : "=&w"(r)
          : "w"(lo), "w"(hi));
  return r;
}

inline uint8x16_t FastNeonUqrshrn7Pair(uint16x8_t lo, uint16x8_t hi) {
  uint8x16_t r;
  __asm__("uqrshrn %0.8b, %1.8h, #7\n\tuqrshrn2 %0.16b, %2.8h, #7"
          : "=&w"(r)
          : "w"(lo), "w"(hi));
  return r;
}

// acc + y[0..3] * a[lane]
#define CYPERSTEREO_NEON_UMLAL_LO_LANE(L)                                    \
  inline uint32x4_t FastNeonUmlalLoLane##L(uint32x4_t acc, uint16x8_t y,     \
                                           uint16x4_t a) {                   \
    __asm__("umlal %0.4s, %1.4h, %2.h[" #L "]" : "+w"(acc) : "w"(y), "x"(a)); \
    return acc;                                                              \
  }
CYPERSTEREO_NEON_UMLAL_LO_LANE(0)
CYPERSTEREO_NEON_UMLAL_LO_LANE(2)
#undef CYPERSTEREO_NEON_UMLAL_LO_LANE

inline uint16x8_t FastNeonUmullLo(uint8x16_t a, uint8x16_t b) {
  uint16x8_t r;
  __asm__("umull %0.8h, %1.8b, %2.8b" : "=w"(r) : "w"(a), "w"(b));
  return r;
}

inline uint16x8_t FastNeonUxtlLo(uint8x16_t v) {
  uint16x8_t r;
  __asm__("uxtl %0.8h, %1.8b" : "=w"(r) : "w"(v));
  return r;
}

// sat_u8 of eight s16 lanes with each byte doubled: [p0 p0 p1 p1 .. p7 p7].
inline uint8x16_t FastNeonSatDup(int16x8_t v) {
  uint8x16_t r;
  __asm__("sqxtun %0.8b, %1.8h\n\tzip1 %0.16b, %0.16b, %0.16b"
          : "=&w"(r)
          : "w"(v));
  return r;
}
#endif

// out_c = uqsub(uqadd(u, p_c), n_c) for B/G/R, then ST3 of 16 pixels.
inline void FastNeonStoreBgrU8(uchar *dst, uint8x16_t u, uint8x16_t bp,
                               uint8x16_t bn, uint8x16_t gp, uint8x16_t gn,
                               uint8x16_t rp, uint8x16_t rn) {
  // Same uqadd / uqsub / st3 sequence as the GCC asm below. Clang rejects
  // a uint8x16x3_t early-clobber "w" operand.
#if defined(__clang__)
  uint8x16x3_t t;
  t.val[0] = vqsubq_u8(vqaddq_u8(u, bp), bn);
  t.val[1] = vqsubq_u8(vqaddq_u8(u, gp), gn);
  t.val[2] = vqsubq_u8(vqaddq_u8(u, rp), rn);
  vst3q_u8(dst, t);
#else
  uint8x16x3_t t;
  __asm__("uqadd %S1.16b, %3.16b, %4.16b\n\t"
          "uqadd %T1.16b, %3.16b, %6.16b\n\t"
          "uqadd %U1.16b, %3.16b, %8.16b\n\t"
          "uqsub %S1.16b, %S1.16b, %5.16b\n\t"
          "uqsub %T1.16b, %T1.16b, %7.16b\n\t"
          "uqsub %U1.16b, %U1.16b, %9.16b\n\t"
          "st3 {%S1.16b - %U1.16b}, [%2]"
          : "=m"(*reinterpret_cast<uchar(*)[48]>(dst)), "=&w"(t)
          : "r"(dst), "w"(u), "w"(bp), "w"(bn), "w"(gp), "w"(gn), "w"(rp),
            "w"(rn));
#endif
}

// BT.601 limited-range NV12 from 8-bit RGB with the same 20-bit fixed-point
// equations as the scalar PackBgrRowsToNv12 path (verified over all 2^24
// colours). Each coefficient is split as hi * 65536 + lo so the products are
// 8- and 16-bit widening MACs; negative U/V terms use c * (255 - x) with the
// constant folded into the bias. No clamp is needed: Y stays in [16, 235]
// and U/V in [16, 240].
inline uint8x8_t FastNv12Shr20(uint32x4_t lo, uint32x4_t hi) {
  return vshrn_n_u16(vshrn_high_n_u32(vshrn_n_u32(lo, 16), hi, 16), 4);
}

inline uint8x16_t FastNv12Y16Exact(uint8x16_t r, uint8x16_t g, uint8x16_t b) {
  const uint32x4_t bias = vdupq_n_u32((1u << 19) + (16u << 20));
  const uint16x8_t hl = vmlal_u8(
      vmlal_u8(vmovl_u8(vget_low_u8(b)), vget_low_u8(r), vdup_n_u8(4)),
      vget_low_u8(g), vdup_n_u8(8));
  const uint16x8_t hh = vmlal_high_u8(
      vmlal_high_u8(vmovl_high_u8(b), r, vdupq_n_u8(4)), g, vdupq_n_u8(8));
  const uint16x8_t rl = vmovl_u8(vget_low_u8(r)), rh = vmovl_high_u8(r);
  const uint16x8_t gl = vmovl_u8(vget_low_u8(g)), gh = vmovl_high_u8(g);
  const uint16x8_t bl = vmovl_u8(vget_low_u8(b)), bh = vmovl_high_u8(b);
  const auto lo4 = [&](uint16x8_t h, uint16x8_t r16, uint16x8_t g16,
                       uint16x8_t b16) {
    const uint32x4_t a = vmlal_n_u16(
        vmlal_n_u16(vmlal_n_u16(bias, vget_low_u16(r16), 7340),
                    vget_low_u16(g16), 4194),
        vget_low_u16(b16), 37224);
    return vaddq_u32(a, vshll_n_u16(vget_low_u16(h), 16));
  };
  const auto hi4 = [&](uint16x8_t h, uint16x8_t r16, uint16x8_t g16,
                       uint16x8_t b16) {
    const uint32x4_t a = vmlal_high_n_u16(
        vmlal_high_n_u16(vmlal_high_n_u16(bias, r16, 7340), g16, 4194), b16,
        37224);
    return vaddq_u32(a, vshll_high_n_u16(h, 16));
  };
  return vcombine_u8(FastNv12Shr20(lo4(hl, rl, gl, bl), hi4(hl, rl, gl, bl)),
                     FastNv12Shr20(lo4(hh, rh, gh, bh), hi4(hh, rh, gh, bh)));
}

inline void FastNv12UV8Exact(uint8x8_t r, uint8x8_t g, uint8x8_t b,
                             uint8_t *uv_dst) {
  // (1 << 19) + (128 << 20) - (155188 + 305135) * 255; V sums to the same.
  const uint32x4_t bias = vdupq_n_u32(17359651u);
  const uint8x8_t ri = vmvn_u8(r), gi = vmvn_u8(g), bi = vmvn_u8(b);
  const uint16x8_t uh = vmlal_u8(
      vmlal_u8(vmull_u8(b, vdup_n_u8(7)), ri, vdup_n_u8(2)), gi, vdup_n_u8(4));
  const uint16x8_t vh = vmlal_u8(
      vmlal_u8(vmull_u8(r, vdup_n_u8(7)), gi, vdup_n_u8(5)), bi, vdup_n_u8(1));
  const uint16x8_t r16 = vmovl_u8(r), b16 = vmovl_u8(b);
  const uint16x8_t ri16 = vmovl_u8(ri), gi16 = vmovl_u8(gi),
                   bi16 = vmovl_u8(bi);
  uint32x4_t u0 = vmlal_n_u16(
      vmlal_n_u16(vmlal_n_u16(bias, vget_low_u16(b16), 1572),
                  vget_low_u16(ri16), 24116),
      vget_low_u16(gi16), 42991);
  uint32x4_t u1 = vmlal_high_n_u16(
      vmlal_high_n_u16(vmlal_high_n_u16(bias, b16, 1572), ri16, 24116), gi16,
      42991);
  uint32x4_t v0 = vmlal_n_u16(
      vmlal_n_u16(vmlal_n_u16(bias, vget_low_u16(r16), 1572),
                  vget_low_u16(gi16), 58195),
      vget_low_u16(bi16), 8912);
  uint32x4_t v1 = vmlal_high_n_u16(
      vmlal_high_n_u16(vmlal_high_n_u16(bias, r16, 1572), gi16, 58195), bi16,
      8912);
  u0 = vaddq_u32(u0, vshll_n_u16(vget_low_u16(uh), 16));
  u1 = vaddq_u32(u1, vshll_high_n_u16(uh, 16));
  v0 = vaddq_u32(v0, vshll_n_u16(vget_low_u16(vh), 16));
  v1 = vaddq_u32(v1, vshll_high_n_u16(vh, 16));
  const uint8x8x2_t uv = {{FastNv12Shr20(u0, u1), FastNv12Shr20(v0, v1)}};
  vst2_u8(uv_dst, uv);
}

inline uint8x8_t FastNv12EvenLanes(uint8x16_t v) {
  return vmovn_u16(vreinterpretq_u16_u8(v));
}

// Same results as the ycc_tone branch of FusedOutputNeon for the 8-aligned
// part of one row pair; returns the first unprocessed half-res column.
// A separate function with __restrict outputs keeps the loop state in
// registers: inside the row lambda every byte store may alias the
// by-reference captures, so GCC reloads them each step. The per-pixel tail
// runs in u8: the segment tone 8*base + delta*f rounds to
// base + ((delta*f + 4) >> 3) <= 255, the luma cap saturates to 255 before
// the min, and sat(u + s) == uqsub(uqadd(u, sat(s)), sat(-s)).
// kNv12: pc0/pc1 are NV12 Y rows and nuv the UV row of the pair.
template <bool kNv12>
static inline __attribute__((always_inline)) int FusedOutputNeonYccRowPairImpl(
    const uchar *__restrict py0, const uchar *__restrict py1,
    const ushort *__restrict pa, const ushort *__restrict pb,
    const uchar *__restrict pcr, const uchar *__restrict pcb,
    uchar *__restrict pc0, uchar *__restrict pc1, uchar *__restrict nuv,
    int half_width, const FastBalancedToneLuts &luts) {
  // The tables are re-read from L1 at each use with one two-register LD1:
  // held across the loop they spill and get copied into consecutive pairs.
  // The empty asm makes the pointers opaque so GCC cannot hoist the loads.
  const uint8_t *tone_base_ptr = luts.y_tone_base.data();
  const uint8_t *tone_delta_ptr = luts.y_tone_delta.data();
  const uint8_t *gain_base_ptr = luts.y_gain_base.data();
  const uint8_t *gain_delta_ptr =
      reinterpret_cast<const uint8_t *>(luts.y_gain_delta.data());
  const uint8_t *clip_base_ptr = luts.clip_base.data();
  const uint8_t *clip_delta_ptr = luts.clip_delta.data();
  const uint8x16_t c7 = vdupq_n_u8(7);
  const uint8x8_t c128_8 = vdup_n_u8(128);
  const uint16x4_t c256_4 = vdup_n_u16(256);
  const uint16x8_t c256 = vdupq_n_u16(256);

  int xh = 0;
  // Two independent 8-column blocks per iteration, stage by stage. One block
  // is a ~60-cycle dependency chain that the A72 window cannot overlap with
  // the next iteration; interleaving two cuts BGR output 2.68 -> 2.18 ms per
  // frame on A72 (A53 4.17 -> 3.87). Same operations, byte-identical.
  const int x2_end = FastNeonYccX2Enabled() ? half_width : 0;
  for (; xh + 16 <= x2_end; xh += 16) {
    __asm__("" : "+r"(tone_base_ptr), "+r"(tone_delta_ptr),
            "+r"(gain_base_ptr), "+r"(gain_delta_ptr), "+r"(clip_base_ptr),
            "+r"(clip_delta_ptr));
    int16x8_t l00[2], l01[2], l10[2], l11[2], tb[2], tg[2], tr[2];
    for (int k = 0; k < 2; ++k) {
      const int x0 = (xh + 8 * k) << 1;
      const int xq = (xh + 8 * k) >> 1;
      const uint16x4_t a4 = vld1_u16(pa + xq);
      const uint16x4_t b4 = vld1_u16(pb + xq);
      const uint32x4_t b0_lo = vmull_lane_u16(c256_4, b4, 0);
      const uint32x4_t b0_hi = vmull_lane_u16(c256_4, b4, 1);
      const uint32x4_t b1_lo = vmull_lane_u16(c256_4, b4, 2);
      const uint32x4_t b1_hi = vmull_lane_u16(c256_4, b4, 3);
      const int16x8_t dcr = vreinterpretq_s16_u16(
          vsubl_u8(vld1_u8(pcr + xh + 8 * k), c128_8));
      const int16x8_t dcb = vreinterpretq_s16_u16(
          vsubl_u8(vld1_u8(pcb + xh + 8 * k), c128_8));
      tb[k] = vqdmulhq_n_s16(vshlq_n_s16(dcb, 7), 454);
      tr[k] = vqdmulhq_n_s16(vshlq_n_s16(dcr, 7), 359);
      tg[k] = vaddq_s16(
          dcr, vshrq_n_s16(vmlaq_n_s16(vmulq_n_s16(dcr, -73), dcb, 88), 8));
      const auto luma_row = [&](const uchar *py, int16x8_t &l0,
                                int16x8_t &l1) {
        const uint8x16_t yv = vld1q_u8(py + x0);
        const uint16x8_t y0 = FastNeonUxtlLo(yv);
        const uint16x8_t y1 = vmovl_high_u8(yv);
        l0 = vreinterpretq_s16_u16(FastNeonRshrn12Pair(
            FastNeonUmlalLoLane0(b0_lo, y0, a4),
            vmlal_high_lane_u16(b0_hi, y0, a4, 1)));
        l1 = vreinterpretq_s16_u16(FastNeonRshrn12Pair(
            FastNeonUmlalLoLane2(b1_lo, y1, a4),
            vmlal_high_lane_u16(b1_hi, y1, a4, 3)));
      };
      luma_row(py0, l00[k], l01[k]);
      luma_row(py1, l10[k], l11[k]);
    }
    int16x8_t gain[2];
    uint16x8_t clip_binds[2], clip_q7[2];
    for (int k = 0; k < 2; ++k) {
      const uint8x8_t block_luma = vqmovun_s16(vrshrq_n_s16(
          vpaddq_s16(vaddq_s16(l00[k], l10[k]), vaddq_s16(l01[k], l11[k])),
          2));
      const int16x8_t chroma_max =
          vmaxq_s16(tb[k], vmaxq_s16(vnegq_s16(tg[k]), tr[k]));
      const uint8x8_t block_max = vqmovun_s16(vaddq_s16(
          vreinterpretq_s16_u16(vmovl_u8(block_luma)), chroma_max));
      const uint8x8_t seg = vshr_n_u8(block_luma, 3);
      const int16x8_t tone_q7 = vrshrq_n_s16(
          vmlal_s8(vreinterpretq_s16_u16(vshll_n_u8(
                       vqtbl2_u8(vld1q_u8_x2(gain_base_ptr), seg), 3)),
                   vreinterpret_s8_u8(
                       vqtbl2_u8(vld1q_u8_x2(gain_delta_ptr), seg)),
                   vreinterpret_s8_u8(
                       vand_u8(block_luma, vget_low_u8(c7)))),
          3);
      const uint8x8_t over = vqsub_u8(block_max, c128_8);
      const uint8x8_t clip_seg = vshr_n_u8(over, 3);
      clip_q7[k] = vrshrq_n_u16(
          vmlsl_u8(vshll_n_u8(vqtbl1_u8(vld1q_u8(clip_base_ptr), clip_seg),
                              3),
                   vqtbl1_u8(vld1q_u8(clip_delta_ptr), clip_seg),
                   vand_u8(over, vget_low_u8(c7))),
          3);
      gain[k] = vshlq_n_s16(
          vminq_s16(tone_q7, vreinterpretq_s16_u16(clip_q7[k])), 5);
      clip_binds[k] =
          vcltq_u16(clip_q7[k], vreinterpretq_u16_s16(tone_q7));
    }
    const bool any_clip[2] = {vmaxvq_u16(clip_binds[0]) != 0,
                              vmaxvq_u16(clip_binds[1]) != 0};
    uint8x16_t bp[2], bn[2], gp[2], gn[2], rp[2], rn[2];
    for (int k = 0; k < 2; ++k) {
      const int16x8_t sb = vqrdmulhq_s16(vshlq_n_s16(tb[k], 3), gain[k]);
      const int16x8_t sg = vqrdmulhq_s16(vshlq_n_s16(tg[k], 3), gain[k]);
      const int16x8_t sr = vqrdmulhq_s16(vshlq_n_s16(tr[k], 3), gain[k]);
      bp[k] = FastNeonSatDup(sb);
      bn[k] = FastNeonSatDup(vnegq_s16(sb));
      gp[k] = FastNeonSatDup(vnegq_s16(sg));
      gn[k] = FastNeonSatDup(sg);
      rp[k] = FastNeonSatDup(sr);
      rn[k] = FastNeonSatDup(vnegq_s16(sr));
    }
    // j = 2 * block + row.
    const int16x8_t lo_src[4] = {l00[0], l10[0], l00[1], l10[1]};
    const int16x8_t hi_src[4] = {l01[0], l11[0], l01[1], l11[1]};
    uint8x16_t yi[4], u[4];
    for (int j = 0; j < 4; ++j) {
      yi[j] = FastNeonQmovunPair(lo_src[j], hi_src[j]);
      const uint8x16_t s = vshrq_n_u8(yi[j], 3);
      const uint8x16_t f = vandq_u8(yi[j], c7);
      const uint8x16_t base = vqtbl2q_u8(vld1q_u8_x2(tone_base_ptr), s);
      const uint8x16_t delta = vqtbl2q_u8(vld1q_u8_x2(tone_delta_ptr), s);
      u[j] = vaddq_u8(base, FastNeonRshrn3Pair(FastNeonUmullLo(delta, f),
                                               vmull_high_u8(delta, f)));
    }
    for (int j = 0; j < 4; ++j) {
      const int k = j >> 1;
      if (any_clip[k]) {
        const uint16x8_t luma_cap =
            vbslq_u16(clip_binds[k], clip_q7[k], c256);
        u[j] = vminq_u8(u[j], FastNeonUqrshrn7Pair(
                                  vmulq_u16(FastNeonUxtlLo(yi[j]),
                                            vzip1q_u16(luma_cap, luma_cap)),
                                  vmulq_u16(vmovl_high_u8(yi[j]),
                                            vzip2q_u16(luma_cap, luma_cap))));
      }
    }
    for (int j = 0; j < 4; ++j) {
      const int k = j >> 1;
      const int x0 = (xh + 8 * k) << 1;
      uchar *pc = (j & 1) ? pc1 : pc0;
      if (kNv12) {
        const uint8x16_t b = vqsubq_u8(vqaddq_u8(u[j], bp[k]), bn[k]);
        const uint8x16_t g = vqsubq_u8(vqaddq_u8(u[j], gp[k]), gn[k]);
        const uint8x16_t r = vqsubq_u8(vqaddq_u8(u[j], rp[k]), rn[k]);
        vst1q_u8(pc + x0, FastNv12Y16Exact(r, g, b));
        if ((j & 1) == 0)
          FastNv12UV8Exact(FastNv12EvenLanes(r), FastNv12EvenLanes(g),
                           FastNv12EvenLanes(b), nuv + x0);
      } else {
        FastNeonStoreBgrU8(pc + 3 * x0, u[j], bp[k], bn[k], gp[k], gn[k],
                           rp[k], rn[k]);
      }
    }
  }
  for (; xh + 8 <= half_width; xh += 8) {
    __asm__("" : "+r"(tone_base_ptr), "+r"(tone_delta_ptr),
            "+r"(gain_base_ptr), "+r"(gain_delta_ptr), "+r"(clip_base_ptr),
            "+r"(clip_delta_ptr));
    const int x0 = xh << 1;
    const int xq = xh >> 1;
    const uint16x4_t a4 = vld1_u16(pa + xq);
    const uint16x4_t b4 = vld1_u16(pb + xq);
    const uint32x4_t b0_lo = vmull_lane_u16(c256_4, b4, 0);
    const uint32x4_t b0_hi = vmull_lane_u16(c256_4, b4, 1);
    const uint32x4_t b1_lo = vmull_lane_u16(c256_4, b4, 2);
    const uint32x4_t b1_hi = vmull_lane_u16(c256_4, b4, 3);

    // (cr - 128) by a wrapping widening subtract; the 454/256 and 359/256
    // floors as SQDMULH((d << 7), k) = (d * k) >> 8 for |d| <= 128.
    const int16x8_t dcr =
        vreinterpretq_s16_u16(vsubl_u8(vld1_u8(pcr + xh), c128_8));
    const int16x8_t dcb =
        vreinterpretq_s16_u16(vsubl_u8(vld1_u8(pcb + xh), c128_8));
    const int16x8_t tb = vqdmulhq_n_s16(vshlq_n_s16(dcb, 7), 454);
    const int16x8_t tr = vqdmulhq_n_s16(vshlq_n_s16(dcr, 7), 359);
    const int16x8_t tg = vaddq_s16(
        dcr, vshrq_n_s16(vmlaq_n_s16(vmulq_n_s16(dcr, -73), dcb, 88), 8));

    const auto luma_row = [&](const uchar *py, int16x8_t &l0, int16x8_t &l1) {
      const uint8x16_t yv = vld1q_u8(py + x0);
      const uint16x8_t y0 = FastNeonUxtlLo(yv);
      const uint16x8_t y1 = vmovl_high_u8(yv);
      l0 = vreinterpretq_s16_u16(FastNeonRshrn12Pair(
          FastNeonUmlalLoLane0(b0_lo, y0, a4),
          vmlal_high_lane_u16(b0_hi, y0, a4, 1)));
      l1 = vreinterpretq_s16_u16(FastNeonRshrn12Pair(
          FastNeonUmlalLoLane2(b1_lo, y1, a4),
          vmlal_high_lane_u16(b1_hi, y1, a4, 3)));
    };
    int16x8_t l00, l01, l10, l11;
    luma_row(py0, l00, l01);
    luma_row(py1, l10, l11);

    const uint8x8_t block_luma = vqmovun_s16(vrshrq_n_s16(
        vpaddq_s16(vaddq_s16(l00, l10), vaddq_s16(l01, l11)), 2));
    const int16x8_t chroma_max = vmaxq_s16(tb, vmaxq_s16(vnegq_s16(tg), tr));
    const uint8x8_t block_max = vqmovun_s16(
        vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(block_luma)), chroma_max));
    const uint8x8_t seg = vshr_n_u8(block_luma, 3);
    const int16x8_t tone_q7 = vrshrq_n_s16(
        vmlal_s8(vreinterpretq_s16_u16(vshll_n_u8(
                     vqtbl2_u8(vld1q_u8_x2(gain_base_ptr), seg), 3)),
                 vreinterpret_s8_u8(
                     vqtbl2_u8(vld1q_u8_x2(gain_delta_ptr), seg)),
                 vreinterpret_s8_u8(vand_u8(block_luma, vget_low_u8(c7)))),
        3);
    const uint8x8_t over = vqsub_u8(block_max, c128_8);
    const uint8x8_t clip_seg = vshr_n_u8(over, 3);
    const uint16x8_t clip_q7 = vrshrq_n_u16(
        vmlsl_u8(vshll_n_u8(vqtbl1_u8(vld1q_u8(clip_base_ptr), clip_seg), 3),
                 vqtbl1_u8(vld1q_u8(clip_delta_ptr), clip_seg),
                 vand_u8(over, vget_low_u8(c7))),
        3);
    const int16x8_t gain =
        vshlq_n_s16(vminq_s16(tone_q7, vreinterpretq_s16_u16(clip_q7)), 5);
    const uint16x8_t clip_binds =
        vcltq_u16(clip_q7, vreinterpretq_u16_s16(tone_q7));
    const bool any_clip = vmaxvq_u16(clip_binds) != 0;
    const int16x8_t sb = vqrdmulhq_s16(vshlq_n_s16(tb, 3), gain);
    const int16x8_t sg = vqrdmulhq_s16(vshlq_n_s16(tg, 3), gain);
    const int16x8_t sr = vqrdmulhq_s16(vshlq_n_s16(tr, 3), gain);
    const uint8x16_t bp = FastNeonSatDup(sb);
    const uint8x16_t bn = FastNeonSatDup(vnegq_s16(sb));
    const uint8x16_t gp = FastNeonSatDup(vnegq_s16(sg));
    const uint8x16_t gn = FastNeonSatDup(sg);
    const uint8x16_t rp = FastNeonSatDup(sr);
    const uint8x16_t rn = FastNeonSatDup(vnegq_s16(sr));

    const auto tone_row = [&](int16x8_t l0, int16x8_t l1, uchar *pc,
                              bool first_row) {
      const uint8x16_t yi = FastNeonQmovunPair(l0, l1);
      const uint8x16_t s = vshrq_n_u8(yi, 3);
      const uint8x16_t f = vandq_u8(yi, c7);
      const uint8x16_t base = vqtbl2q_u8(vld1q_u8_x2(tone_base_ptr), s);
      const uint8x16_t delta = vqtbl2q_u8(vld1q_u8_x2(tone_delta_ptr), s);
      uint8x16_t u = vaddq_u8(base, FastNeonRshrn3Pair(
                                        FastNeonUmullLo(delta, f),
                                        vmull_high_u8(delta, f)));
      if (any_clip) {
        // Where the clip binds, cap luma at y * clip; 256 (2x) elsewhere.
        const uint16x8_t luma_cap = vbslq_u16(clip_binds, clip_q7, c256);
        u = vminq_u8(u, FastNeonUqrshrn7Pair(
                            vmulq_u16(FastNeonUxtlLo(yi),
                                      vzip1q_u16(luma_cap, luma_cap)),
                            vmulq_u16(vmovl_high_u8(yi),
                                      vzip2q_u16(luma_cap, luma_cap))));
      }
      if (kNv12) {
        // Same saturating sums as FastNeonStoreBgrU8.
        const uint8x16_t b = vqsubq_u8(vqaddq_u8(u, bp), bn);
        const uint8x16_t g = vqsubq_u8(vqaddq_u8(u, gp), gn);
        const uint8x16_t r = vqsubq_u8(vqaddq_u8(u, rp), rn);
        vst1q_u8(pc + x0, FastNv12Y16Exact(r, g, b));
        if (first_row)
          FastNv12UV8Exact(FastNv12EvenLanes(r), FastNv12EvenLanes(g),
                           FastNv12EvenLanes(b), nuv + x0);
      } else {
        (void)first_row;
        FastNeonStoreBgrU8(pc + 3 * x0, u, bp, bn, gp, gn, rp, rn);
      }
    };
    tone_row(l00, l01, pc0, true);
    tone_row(l10, l11, pc1, false);
  }
  return xh;
}

static __attribute__((noinline)) int FusedOutputNeonYccRowPair(
    const uchar *__restrict py0, const uchar *__restrict py1,
    const ushort *__restrict pa, const ushort *__restrict pb,
    const uchar *__restrict pcr, const uchar *__restrict pcb,
    uchar *__restrict pc0, uchar *__restrict pc1, int half_width,
    const FastBalancedToneLuts &luts) {
  return FusedOutputNeonYccRowPairImpl<false>(
      py0, py1, pa, pb, pcr, pcb, pc0, pc1, nullptr, half_width, luts);
}

// NV12 rows y, y+1 straight from the toned registers, byte-identical to
// FusedOutputNeonYccRowPair followed by PackBgrRowsToNv12. Uses the
// intrinsic kernel: on Cortex-A72 it beats the A78-scheduled asm.
static __attribute__((noinline)) int FusedOutputNeonYccRowPairNv12(
    const uchar *__restrict py0, const uchar *__restrict py1,
    const ushort *__restrict pa, const ushort *__restrict pb,
    const uchar *__restrict pcr, const uchar *__restrict pcb, int y,
    int width, const IspNv12Target &dst, int half_width,
    const FastBalancedToneLuts &luts) {
  const size_t hs = static_cast<size_t>(dst.hor_stride);
  uchar *y0 = dst.data + static_cast<size_t>(y) * hs;
  uchar *y1 = y0 + hs;
  uchar *uv = dst.data + hs * static_cast<size_t>(dst.ver_stride) +
              static_cast<size_t>(y / 2) * hs;
  const int xh = FusedOutputNeonYccRowPairImpl<true>(
      py0, py1, pa, pb, pcr, pcb, y0, y1, uv, half_width, luts);
  if (dst.hor_stride > width) {
    const size_t pad = static_cast<size_t>(dst.hor_stride - width);
    std::memset(y0 + width, 0x10, pad);
    std::memset(y1 + width, 0x10, pad);
    std::memset(uv + width, 0x80, pad);
  }
  return xh;
}
// FusedOutputNeonYccRowPair as hand-scheduled asm in two passes over
// chunks of 8-column blocks. One fused loop is latency-bound on A78: the
// luma -> block gain -> chroma offset chain is ~70 cycles deep in a ~160
// instruction iteration, which the out-of-order window cannot overlap.
// Pass A (luma, chroma, gain, clip) writes per block to an L1 scratch:
// yi0 q, yi1 q, bp bn gp gn rp rn (8 B each), luma cap 8h; flags[k] != 0
// where a clip binds. Pass B (tone, clip cap, BGR store) is short. Same
// operations and order per lane, so the output is byte-identical. A whole
// row pair per chunk measured fastest on Orin (smaller chunks: 0-10% slower).
// Registers: v26-v31 / v22-v25 tables, v19 = 256.h, v20 = 128.b,
// v21 = 7.b, v15 = by-element constants (must be v0-v15).
static __attribute__((noinline)) void FusedOutputNeonYccPassAAsm(
    const uchar *py0, const uchar *py1, const ushort *pa, const ushort *pb,
    const uchar *pcr, const uchar *pcb, uchar *scr, uchar *flags,
    int64_t blocks, const FastBalancedToneLuts &luts) {
  static const int16_t kConstants[8] = {454, 359, -73, 88, 0, 0, 0, 0};
  uint64_t any_clip;
  __asm__ volatile(
      "ld1 {v26.16b, v27.16b}, [%[gain_base]]\n\t"
      "ld1 {v28.16b, v29.16b}, [%[gain_delta]]\n\t"
      "ldr q30, [%[clip_base]]\n\t"
      "ldr q31, [%[clip_delta]]\n\t"
      "ldr q15, [%[constants]]\n\t"
      "movi v19.8h, #1, lsl #8\n\t"
      "movi v20.16b, #128\n\t"
      "movi v21.16b, #7\n\t"
      "1:\n\t"
      "ldr d0, [%[pa]], #8\n\t"
      "ldr d1, [%[pb]], #8\n\t"
      "ldr q8, [%[py0]], #16\n\t"
      "ldr q9, [%[py1]], #16\n\t"
      "ldr d2, [%[pcr]], #8\n\t"
      "ldr d3, [%[pcb]], #8\n\t"
      "umull v4.4s, v19.4h, v1.h[0]\n\t"
      "umull v5.4s, v19.4h, v1.h[1]\n\t"
      "umull v6.4s, v19.4h, v1.h[2]\n\t"
      "umull v7.4s, v19.4h, v1.h[3]\n\t"
      "uxtl v10.8h, v8.8b\n\t"
      "uxtl2 v11.8h, v8.16b\n\t"
      "umull v12.4s, v10.4h, v0.h[0]\n\t"
      "umull2 v13.4s, v10.8h, v0.h[1]\n\t"
      "add v12.4s, v12.4s, v4.4s\n\t"
      "add v13.4s, v13.4s, v5.4s\n\t"
      "rshrn v14.4h, v12.4s, #12\n\t"
      "rshrn2 v14.8h, v13.4s, #12\n\t"
      "umull v12.4s, v11.4h, v0.h[2]\n\t"
      "umull2 v13.4s, v11.8h, v0.h[3]\n\t"
      "add v12.4s, v12.4s, v6.4s\n\t"
      "add v13.4s, v13.4s, v7.4s\n\t"
      "rshrn v16.4h, v12.4s, #12\n\t"
      "rshrn2 v16.8h, v13.4s, #12\n\t"
      "uxtl v10.8h, v9.8b\n\t"
      "uxtl2 v11.8h, v9.16b\n\t"
      "umull v12.4s, v10.4h, v0.h[0]\n\t"
      "umull2 v13.4s, v10.8h, v0.h[1]\n\t"
      "add v12.4s, v12.4s, v4.4s\n\t"
      "add v13.4s, v13.4s, v5.4s\n\t"
      "rshrn v17.4h, v12.4s, #12\n\t"
      "rshrn2 v17.8h, v13.4s, #12\n\t"
      "umull v12.4s, v11.4h, v0.h[2]\n\t"
      "umull2 v13.4s, v11.8h, v0.h[3]\n\t"
      "add v12.4s, v12.4s, v6.4s\n\t"
      "add v13.4s, v13.4s, v7.4s\n\t"
      "rshrn v18.4h, v12.4s, #12\n\t"
      "rshrn2 v18.8h, v13.4s, #12\n\t"
      "add v10.8h, v14.8h, v17.8h\n\t"
      "add v11.8h, v16.8h, v18.8h\n\t"
      "addp v10.8h, v10.8h, v11.8h\n\t"
      "srshr v10.8h, v10.8h, #2\n\t"
      "sqxtun v10.8b, v10.8h\n\t"
      "sqxtun v8.8b, v14.8h\n\t"
      "sqxtun2 v8.16b, v16.8h\n\t"
      "sqxtun v9.8b, v17.8h\n\t"
      "sqxtun2 v9.16b, v18.8h\n\t"
      "stp q8, q9, [%[scr]]\n\t"
      "usubl v2.8h, v2.8b, v20.8b\n\t"
      "usubl v3.8h, v3.8b, v20.8b\n\t"
      "shl v4.8h, v3.8h, #7\n\t"
      "sqdmulh v4.8h, v4.8h, v15.h[0]\n\t"
      "shl v5.8h, v2.8h, #7\n\t"
      "sqdmulh v5.8h, v5.8h, v15.h[1]\n\t"
      "mul v6.8h, v2.8h, v15.h[2]\n\t"
      "mla v6.8h, v3.8h, v15.h[3]\n\t"
      "sshr v6.8h, v6.8h, #8\n\t"
      "add v6.8h, v6.8h, v2.8h\n\t"
      "neg v7.8h, v6.8h\n\t"
      "smax v7.8h, v7.8h, v5.8h\n\t"
      "smax v7.8h, v4.8h, v7.8h\n\t"
      "uxtl v11.8h, v10.8b\n\t"
      "add v11.8h, v11.8h, v7.8h\n\t"
      "sqxtun v11.8b, v11.8h\n\t"
      "ushr v12.8b, v10.8b, #3\n\t"
      "tbl v13.8b, {v26.16b, v27.16b}, v12.8b\n\t"
      "tbl v17.8b, {v28.16b, v29.16b}, v12.8b\n\t"
      "and v18.8b, v10.8b, v21.8b\n\t"
      "ushll v13.8h, v13.8b, #3\n\t"
      "smlal v13.8h, v17.8b, v18.8b\n\t"
      "srshr v13.8h, v13.8h, #3\n\t"
      "uqsub v11.8b, v11.8b, v20.8b\n\t"
      "ushr v12.8b, v11.8b, #3\n\t"
      "tbl v17.8b, {v30.16b}, v12.8b\n\t"
      "tbl v18.8b, {v31.16b}, v12.8b\n\t"
      "and v11.8b, v11.8b, v21.8b\n\t"
      "ushll v17.8h, v17.8b, #3\n\t"
      "umlsl v17.8h, v18.8b, v11.8b\n\t"
      "urshr v17.8h, v17.8h, #3\n\t"
      "smin v18.8h, v13.8h, v17.8h\n\t"
      "shl v18.8h, v18.8h, #5\n\t"
      "cmhi v12.8h, v13.8h, v17.8h\n\t"
      "umaxv h10, v12.8h\n\t"
      "bsl v12.16b, v17.16b, v19.16b\n\t"
      "str q12, [%[scr], #80]\n\t"
      "umov %w[any_clip], v10.h[0]\n\t"
      "strb %w[any_clip], [%[flags]], #1\n\t"
      "shl v4.8h, v4.8h, #3\n\t"
      "sqrdmulh v4.8h, v4.8h, v18.8h\n\t"
      "shl v6.8h, v6.8h, #3\n\t"
      "sqrdmulh v6.8h, v6.8h, v18.8h\n\t"
      "shl v5.8h, v5.8h, #3\n\t"
      "sqrdmulh v5.8h, v5.8h, v18.8h\n\t"
      "sqxtun v0.8b, v4.8h\n\t"
      "neg v4.8h, v4.8h\n\t"
      "sqxtun v1.8b, v4.8h\n\t"
      "sqxtun v3.8b, v6.8h\n\t"
      "neg v6.8h, v6.8h\n\t"
      "sqxtun v2.8b, v6.8h\n\t"
      "sqxtun v4.8b, v5.8h\n\t"
      "neg v5.8h, v5.8h\n\t"
      "sqxtun v5.8b, v5.8h\n\t"
      "stp d0, d1, [%[scr], #32]\n\t"
      "stp d2, d3, [%[scr], #48]\n\t"
      "stp d4, d5, [%[scr], #64]\n\t"
      "add %[scr], %[scr], #96\n\t"
      "subs %[blocks], %[blocks], #1\n\t"
      "b.ne 1b\n\t"
      : [py0] "+r"(py0), [py1] "+r"(py1), [pa] "+r"(pa), [pb] "+r"(pb),
        [pcr] "+r"(pcr), [pcb] "+r"(pcb), [scr] "+r"(scr), [flags] "+r"(flags),
        [blocks] "+r"(blocks), [any_clip] "=&r"(any_clip)
      : [gain_base] "r"(luts.y_gain_base.data()),
        [gain_delta] "r"(luts.y_gain_delta.data()),
        [clip_base] "r"(luts.clip_base.data()),
        [clip_delta] "r"(luts.clip_delta.data()),
        [constants] "r"(kConstants)
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
        "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
        "v21", "v26", "v27", "v28", "v29", "v30", "v31", "cc", "memory");
}

static __attribute__((noinline)) void FusedOutputNeonYccPassBAsm(
    const uchar *scr, const uchar *flags, uchar *pc0, uchar *pc1,
    int64_t blocks, const FastBalancedToneLuts &luts) {
  uint64_t any_clip;
  __asm__ volatile(
      "ld1 {v22.16b, v23.16b}, [%[tone_base]]\n\t"
      "ld1 {v24.16b, v25.16b}, [%[tone_delta]]\n\t"
      "movi v21.16b, #7\n\t"
      "1:\n\t"
      "ldp q8, q9, [%[scr]]\n\t"
      "ldp d0, d1, [%[scr], #32]\n\t"
      "ldp d2, d3, [%[scr], #48]\n\t"
      "ldp d4, d5, [%[scr], #64]\n\t"
      "ldrb %w[any_clip], [%[flags]], #1\n\t"
      "ushr v11.16b, v8.16b, #3\n\t"
      "and v12.16b, v8.16b, v21.16b\n\t"
      "tbl v14.16b, {v22.16b, v23.16b}, v11.16b\n\t"
      "tbl v13.16b, {v24.16b, v25.16b}, v11.16b\n\t"
      "umull v11.8h, v13.8b, v12.8b\n\t"
      "umull2 v13.8h, v13.16b, v12.16b\n\t"
      "rshrn v11.8b, v11.8h, #3\n\t"
      "rshrn2 v11.16b, v13.8h, #3\n\t"
      "add v14.16b, v14.16b, v11.16b\n\t"
      "ushr v11.16b, v9.16b, #3\n\t"
      "and v12.16b, v9.16b, v21.16b\n\t"
      "tbl v16.16b, {v22.16b, v23.16b}, v11.16b\n\t"
      "tbl v13.16b, {v24.16b, v25.16b}, v11.16b\n\t"
      "umull v11.8h, v13.8b, v12.8b\n\t"
      "umull2 v13.8h, v13.16b, v12.16b\n\t"
      "rshrn v11.8b, v11.8h, #3\n\t"
      "rshrn2 v11.16b, v13.8h, #3\n\t"
      "add v16.16b, v16.16b, v11.16b\n\t"
      "zip1 v0.16b, v0.16b, v0.16b\n\t"
      "zip1 v1.16b, v1.16b, v1.16b\n\t"
      "zip1 v2.16b, v2.16b, v2.16b\n\t"
      "zip1 v3.16b, v3.16b, v3.16b\n\t"
      "zip1 v4.16b, v4.16b, v4.16b\n\t"
      "zip1 v5.16b, v5.16b, v5.16b\n\t"
      "cbz %w[any_clip], 2f\n\t"
      "ldr q12, [%[scr], #80]\n\t"
      "zip1 v13.8h, v12.8h, v12.8h\n\t"
      "zip2 v12.8h, v12.8h, v12.8h\n\t"
      "uxtl v6.8h, v8.8b\n\t"
      "uxtl2 v7.8h, v8.16b\n\t"
      "mul v6.8h, v6.8h, v13.8h\n\t"
      "mul v7.8h, v7.8h, v12.8h\n\t"
      "uqrshrn v6.8b, v6.8h, #7\n\t"
      "uqrshrn2 v6.16b, v7.8h, #7\n\t"
      "umin v14.16b, v14.16b, v6.16b\n\t"
      "uxtl v6.8h, v9.8b\n\t"
      "uxtl2 v7.8h, v9.16b\n\t"
      "mul v6.8h, v6.8h, v13.8h\n\t"
      "mul v7.8h, v7.8h, v12.8h\n\t"
      "uqrshrn v6.8b, v6.8h, #7\n\t"
      "uqrshrn2 v6.16b, v7.8h, #7\n\t"
      "umin v16.16b, v16.16b, v6.16b\n\t"
      "2:\n\t"
      "add %[scr], %[scr], #96\n\t"
      "uqadd v6.16b, v14.16b, v0.16b\n\t"
      "uqadd v7.16b, v14.16b, v2.16b\n\t"
      "uqadd v8.16b, v14.16b, v4.16b\n\t"
      "uqsub v6.16b, v6.16b, v1.16b\n\t"
      "uqsub v7.16b, v7.16b, v3.16b\n\t"
      "uqsub v8.16b, v8.16b, v5.16b\n\t"
      "st3 {v6.16b, v7.16b, v8.16b}, [%[pc0]], #48\n\t"
      "uqadd v10.16b, v16.16b, v0.16b\n\t"
      "uqadd v11.16b, v16.16b, v2.16b\n\t"
      "uqadd v12.16b, v16.16b, v4.16b\n\t"
      "uqsub v10.16b, v10.16b, v1.16b\n\t"
      "uqsub v11.16b, v11.16b, v3.16b\n\t"
      "uqsub v12.16b, v12.16b, v5.16b\n\t"
      "st3 {v10.16b, v11.16b, v12.16b}, [%[pc1]], #48\n\t"
      "subs %[blocks], %[blocks], #1\n\t"
      "b.ne 1b\n\t"
      : [scr] "+r"(scr), [flags] "+r"(flags), [pc0] "+r"(pc0), [pc1] "+r"(pc1),
        [blocks] "+r"(blocks), [any_clip] "=&r"(any_clip)
      : [tone_base] "r"(luts.y_tone_base.data()),
        [tone_delta] "r"(luts.y_tone_delta.data())
      : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
        "v11", "v12", "v13", "v14", "v16", "v21", "v22", "v23", "v24", "v25",
        "cc", "memory");
}

static __attribute__((noinline)) int FusedOutputNeonYccRowPairAsm(
    const uchar *py0, const uchar *py1, const ushort *pa, const ushort *pb,
    const uchar *pcr, const uchar *pcb, uchar *pc0, uchar *pc1,
    int half_width, const FastBalancedToneLuts &luts) {
  constexpr int64_t kChunk = 128;
  alignas(64) uchar scratch[kChunk * 96];
  uchar flags[kChunk];
  const int64_t blocks = half_width >> 3;
  for (int64_t k = 0; k < blocks;) {
    const int64_t n = std::min<int64_t>(kChunk, blocks - k);
    FusedOutputNeonYccPassAAsm(py0 + 16 * k, py1 + 16 * k, pa + 4 * k,
                               pb + 4 * k, pcr + 8 * k, pcb + 8 * k, scratch,
                               flags, n, luts);
    FusedOutputNeonYccPassBAsm(scratch, flags, pc0 + 48 * k, pc1 + 48 * k, n,
                               luts);
    k += n;
  }
  return static_cast<int>(blocks) << 3;
}
#endif

// AArch64/ARM NEON backend for RK3588 and other ARM targets. NEON is
// 128-bit (16 output pixels per vector step like the portable path), but
// this kernel walks TWO image rows per iteration: rows 2k and 2k+1 share
// one chroma row and one coefficient row, so the a/b unpack and the whole
// Cr/Cb term computation run once per row PAIR instead of once per row
// (measured on A76: 2.27 -> 2.01 ms, bit-exact). Native widening MACs and
// a direct vst3q_u8 BGR store; bit-exact vs the scalar reference.
inline uint8_t *FastIspBgrPairRow(int row, int width) {
  struct Buf {
    int width = 0;
    std::vector<uint8_t> bytes;
  };
  thread_local Buf buf;
  if (buf.width < width) {
    buf.bytes.resize(static_cast<size_t>(width) * 6);
    buf.width = width;
  }
  return buf.bytes.data() + static_cast<size_t>(row) * static_cast<size_t>(width) * 3;
}

#if defined(__aarch64__)
inline uint8x8_t FastNv12Y8(uint8x8_t r, uint8x8_t g, uint8x8_t b) {
  constexpr int kShift = 20;
  const int32x4_t bias = vdupq_n_s32((1 << 19) + (16 << 20));
  const int32x4_t cry = vdupq_n_s32(269484);
  const int32x4_t cgy = vdupq_n_s32(528482);
  const int32x4_t cby = vdupq_n_s32(102760);
  const uint16x8_t r16 = vmovl_u8(r);
  const uint16x8_t g16 = vmovl_u8(g);
  const uint16x8_t b16 = vmovl_u8(b);
  const int32x4_t rlo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(r16)));
  const int32x4_t rhi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(r16)));
  const int32x4_t glo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(g16)));
  const int32x4_t ghi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(g16)));
  const int32x4_t blo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(b16)));
  const int32x4_t bhi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(b16)));
  int32x4_t ylo = vaddq_s32(vaddq_s32(vaddq_s32(vmulq_s32(rlo, cry), vmulq_s32(glo, cgy)), vmulq_s32(blo, cby)), bias);
  int32x4_t yhi = vaddq_s32(vaddq_s32(vaddq_s32(vmulq_s32(rhi, cry), vmulq_s32(ghi, cgy)), vmulq_s32(bhi, cby)), bias);
  ylo = vshrq_n_s32(ylo, kShift);
  yhi = vshrq_n_s32(yhi, kShift);
  return vqmovun_s16(vcombine_s16(vqmovn_s32(ylo), vqmovn_s32(yhi)));
}

inline void FastNv12UV8(uint8x8_t r, uint8x8_t g, uint8x8_t b, uint8_t *uv_dst) {
  constexpr int kShift = 20;
  const int32x4_t bias = vdupq_n_s32((1 << 19) + (128 << 20));
  const int32x4_t cru = vdupq_n_s32(-155188);
  const int32x4_t cgu = vdupq_n_s32(-305135);
  const int32x4_t cbu = vdupq_n_s32(460324);
  const int32x4_t cgv = vdupq_n_s32(-385875);
  const int32x4_t cbv = vdupq_n_s32(-74448);
  const uint16x8_t r16 = vmovl_u8(r);
  const uint16x8_t g16 = vmovl_u8(g);
  const uint16x8_t b16 = vmovl_u8(b);
  const int32x4_t rlo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(r16)));
  const int32x4_t rhi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(r16)));
  const int32x4_t glo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(g16)));
  const int32x4_t ghi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(g16)));
  const int32x4_t blo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(b16)));
  const int32x4_t bhi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(b16)));
  int32x4_t ulo = vaddq_s32(vaddq_s32(vaddq_s32(vmulq_s32(rlo, cru), vmulq_s32(glo, cgu)), vmulq_s32(blo, cbu)), bias);
  int32x4_t uhi = vaddq_s32(vaddq_s32(vaddq_s32(vmulq_s32(rhi, cru), vmulq_s32(ghi, cgu)), vmulq_s32(bhi, cbu)), bias);
  int32x4_t vlo = vaddq_s32(vaddq_s32(vaddq_s32(vmulq_s32(rlo, cbu), vmulq_s32(glo, cgv)), vmulq_s32(blo, cbv)), bias);
  int32x4_t vhi = vaddq_s32(vaddq_s32(vaddq_s32(vmulq_s32(rhi, cbu), vmulq_s32(ghi, cgv)), vmulq_s32(bhi, cbv)), bias);
  ulo = vshrq_n_s32(ulo, kShift);
  uhi = vshrq_n_s32(uhi, kShift);
  vlo = vshrq_n_s32(vlo, kShift);
  vhi = vshrq_n_s32(vhi, kShift);
  const uint8x8_t u8 = vqmovun_s16(vcombine_s16(vqmovn_s32(ulo), vqmovn_s32(uhi)));
  const uint8x8_t v8 = vqmovun_s16(vcombine_s16(vqmovn_s32(vlo), vqmovn_s32(vhi)));
  const uint8x8x2_t uv = {{u8, v8}};
  vst2_u8(uv_dst, uv);
}

inline uint8x8_t FastNv12Even(uint8x16_t px) {
  static const uint8_t kIdx[8] = {0, 2, 4, 6, 8, 10, 12, 14};
  return vqtbl1_u8(px, vld1_u8(kIdx));
}
#endif

inline void PackBgrRowsToNv12(const uint8_t *bgr0, const uint8_t *bgr1, int width, int y,
                              const IspNv12Target &dst) {
  const size_t hs = static_cast<size_t>(dst.hor_stride);
  uint8_t *y0 = dst.data + static_cast<size_t>(y) * hs;
  uint8_t *y1p = bgr1 ? y0 + hs : nullptr;
  uint8_t *uv = bgr1 ? dst.data + hs * static_cast<size_t>(dst.ver_stride) +
                           static_cast<size_t>(y / 2) * hs
                     : nullptr;
  auto y_of = [](int r, int g, int b) {
    const int yy = 269484 * r + 528482 * g + 102760 * b + (1 << 19) + (16 << 20);
    return static_cast<uint8_t>(yy < 0 ? 0 : (yy >> 20) > 255 ? 255 : (yy >> 20));
  };
  auto uv_of = [](int r, int g, int b, uint8_t &u, uint8_t &v) {
    const int uu = -155188 * r + -305135 * g + 460324 * b + (1 << 19) + (128 << 20);
    const int vv = 460324 * r + -385875 * g + -74448 * b + (1 << 19) + (128 << 20);
    u = static_cast<uint8_t>(uu < 0 ? 0 : (uu >> 20) > 255 ? 255 : (uu >> 20));
    v = static_cast<uint8_t>(vv < 0 ? 0 : (vv >> 20) > 255 ? 255 : (vv >> 20));
  };
  int x = 0;
#if defined(__aarch64__)
  for (; x + 16 <= width; x += 16) {
    const uint8x16x3_t p0 = vld3q_u8(bgr0 + static_cast<size_t>(x) * 3);
    vst1q_u8(y0 + x, FastNv12Y16Exact(p0.val[2], p0.val[1], p0.val[0]));
    if (bgr1) {
      const uint8x16x3_t p1 = vld3q_u8(bgr1 + static_cast<size_t>(x) * 3);
      vst1q_u8(y1p + x, FastNv12Y16Exact(p1.val[2], p1.val[1], p1.val[0]));
      FastNv12UV8Exact(FastNv12EvenLanes(p0.val[2]), FastNv12EvenLanes(p0.val[1]),
                       FastNv12EvenLanes(p0.val[0]), uv + x);
    }
  }
#endif
  for (; x < width; x += 2) {
    const uint8_t *p0 = bgr0 + static_cast<size_t>(x) * 3;
    y0[x] = y_of(p0[2], p0[1], p0[0]);
    y0[x + 1] = y_of(p0[5], p0[4], p0[3]);
    if (bgr1) {
      const uint8_t *p1 = bgr1 + static_cast<size_t>(x) * 3;
      y1p[x] = y_of(p1[2], p1[1], p1[0]);
      y1p[x + 1] = y_of(p1[5], p1[4], p1[3]);
      uint8_t u = 0, v = 0;
      uv_of(p0[2], p0[1], p0[0], u, v);
      uv[x] = u;
      uv[x + 1] = v;
    }
  }
  if (dst.hor_stride > width) {
    std::memset(y0 + width, 0x10, static_cast<size_t>(dst.hor_stride - width));
    if (y1p) std::memset(y1p + width, 0x10, static_cast<size_t>(dst.hor_stride - width));
    if (uv) std::memset(uv + width, 0x80, static_cast<size_t>(dst.hor_stride - width));
  }
}

inline void FusedOutputNeon(
    const cv::Mat &y8, const cv::Mat &a_q16, const cv::Mat &b_q16,
    const cv::Mat &cr_h, const cv::Mat &cb_h, cv::Mat &color,
    const FastBalancedToneLuts *tone_luts, const IspNv12Target *nv12 = nullptr) {
  const int full_width = color.cols;
  const int full_height = color.rows;
  const int half_width = cr_h.cols;
  const int half_height = cr_h.rows;
  const int quarter_height = a_q16.rows;
#if !defined(__aarch64__)
  const uint32x4_t round_y = vdupq_n_u32(2048);
#endif
  const int16x8_t c128_16 = vdupq_n_s16(128);
#if defined(__aarch64__)
  const bool ycc_tone = tone_luts && tone_luts->y_tone_segments_ok &&
                        FastToneYccEnabled();
  const bool ycc_row = ycc_tone && FastNeonYccRowEnabled();
  const bool ycc_asm = ycc_row && FastNeonYccAsmEnabled();
  uint8x16x2_t y_tone_base{}, y_tone_delta{}, y_gain_base{}, y_gain_delta{};
  uint8x16_t clip_base{}, clip_delta{};
  if (ycc_tone) {
    const auto load32 = [](const void *p) {
      const uint8_t *b = static_cast<const uint8_t *>(p);
      return uint8x16x2_t{{vld1q_u8(b), vld1q_u8(b + 16)}};
    };
    y_tone_base = load32(tone_luts->y_tone_base.data());
    y_tone_delta = load32(tone_luts->y_tone_delta.data());
    y_gain_base = load32(tone_luts->y_gain_base.data());
    y_gain_delta = load32(tone_luts->y_gain_delta.data());
    clip_base = vld1q_u8(tone_luts->clip_base.data());
    clip_delta = vld1q_u8(tone_luts->clip_delta.data());
  }
#endif

  const int paired_height = full_height & ~1;
  FastParallelForRows(paired_height / 2, "output", [&](int pair_row) {
    const int y = pair_row << 1;
    // Rows y and y+1 (y even) always share yh = y>>1 and yq = y>>2.
    const int yh = std::min(y >> 1, half_height - 1);
    const int yq = std::min(y >> 2, quarter_height - 1);
    const uchar *py0 = y8.ptr<uchar>(y);
    const uchar *py1 = y8.ptr<uchar>(y + 1);
    const ushort *pa = a_q16.ptr<ushort>(yq);
    const ushort *pb = b_q16.ptr<ushort>(yq);
    const uchar *pcr = cr_h.ptr<uchar>(yh);
    const uchar *pcb = cb_h.ptr<uchar>(yh);
    uchar *pc0 = nv12 ? FastIspBgrPairRow(0, full_width) : color.ptr<uchar>(y);
    uchar *pc1 = nv12 ? FastIspBgrPairRow(1, full_width) : color.ptr<uchar>(y + 1);
    int xh = 0;
    bool nv12_done = false;
#if defined(__aarch64__)
    if (ycc_row && nv12 && (half_width & 7) == 0 &&
        full_width == 2 * half_width) {
      xh = FusedOutputNeonYccRowPairNv12(py0, py1, pa, pb, pcr, pcb, y,
                                         full_width, *nv12, half_width,
                                         *tone_luts);
      nv12_done = true;
    } else if (ycc_row)
      xh = (ycc_asm ? FusedOutputNeonYccRowPairAsm : FusedOutputNeonYccRowPair)(
          py0, py1, pa, pb, pcr, pcb, pc0, pc1, half_width, *tone_luts);
#endif

    for (; xh + 8 <= half_width; xh += 8) {
      const int x0 = xh << 1;
      const int xq = xh >> 1;
      const uint16x4_t a4 = vld1_u16(pa + xq);
      const uint16x4_t b4 = vld1_u16(pb + xq);
      const uint16x4x2_t a8 = vzip_u16(a4, a4);
      const uint16x4x2_t b8 = vzip_u16(b4, b4);
      const uint16x4x2_t a01 = vzip_u16(a8.val[0], a8.val[0]);
      const uint16x4x2_t a23 = vzip_u16(a8.val[1], a8.val[1]);
      const uint16x4x2_t b01 = vzip_u16(b8.val[0], b8.val[0]);
      const uint16x4x2_t b23 = vzip_u16(b8.val[1], b8.val[1]);
      const uint16x8_t av0 = vcombine_u16(a01.val[0], a01.val[1]);
      const uint16x8_t av1 = vcombine_u16(a23.val[0], a23.val[1]);
      const uint16x8_t bv0 = vcombine_u16(b01.val[0], b01.val[1]);
      const uint16x8_t bv1 = vcombine_u16(b23.val[0], b23.val[1]);

      // Chroma terms: once per row pair.
      const int16x8_t dcr = vsubq_s16(
          vreinterpretq_s16_u16(vmovl_u8(vld1_u8(pcr + xh))), c128_16);
      const int16x8_t dcb = vsubq_s16(
          vreinterpretq_s16_u16(vmovl_u8(vld1_u8(pcb + xh))), c128_16);
      // Decompose each coefficient around 256 so all residual products fit
      // in signed 16 bits. This is bit-exact with the previous widening MAC.
      const int16x8_t tb = vaddq_s16(
          dcb, vshrq_n_s16(vmulq_n_s16(dcb, 198), 8));
      const int16x8_t tr = vaddq_s16(
          dcr, vshrq_n_s16(vmulq_n_s16(dcr, 103), 8));
      const int16x8_t tg_residual =
          vmlaq_n_s16(vmulq_n_s16(dcr, -73), dcb, 88);
      const int16x8_t tg =
          vaddq_s16(dcr, vshrq_n_s16(tg_residual, 8));
      const int16x8x2_t tb2 = vzipq_s16(tb, tb);
      const int16x8x2_t tg2 = vzipq_s16(tg, tg);
      const int16x8x2_t tr2 = vzipq_s16(tr, tr);

#if defined(__aarch64__)
      // a*y + (b << 8) < 2^26, so RSHRN #12 equals the add/shift/narrow.
      const uint32x4_t b0_lo = vshll_n_u16(vget_low_u16(bv0), 8);
      const uint32x4_t b0_hi = vshll_high_n_u16(bv0, 8);
      const uint32x4_t b1_lo = vshll_n_u16(vget_low_u16(bv1), 8);
      const uint32x4_t b1_hi = vshll_high_n_u16(bv1, 8);
      const auto make_row = [&](const uchar *py) {
        const uint8x16_t yv = vld1q_u8(py + x0);
        const uint16x8_t y0 = vmovl_u8(vget_low_u8(yv));
        const uint16x8_t y1 = vmovl_high_u8(yv);
        const int16x8_t yns0 = vreinterpretq_s16_u16(vrshrn_high_n_u32(
            vrshrn_n_u32(vmlal_u16(b0_lo, vget_low_u16(av0),
                                   vget_low_u16(y0)), 12),
            vmlal_high_u16(b0_hi, av0, y0), 12));
        const int16x8_t yns1 = vreinterpretq_s16_u16(vrshrn_high_n_u32(
            vrshrn_n_u32(vmlal_u16(b1_lo, vget_low_u16(av1),
                                   vget_low_u16(y1)), 12),
            vmlal_high_u16(b1_hi, av1, y1), 12));
#else
      const auto luma_mac = [&](uint16x8_t a, uint16x8_t b,
                                uint16x8_t yy) {
        uint32x4_t lo =
            vmlal_u16(vshll_n_u16(vget_low_u16(b), 8),
                      vget_low_u16(a), vget_low_u16(yy));
        uint32x4_t hi =
            vmlal_u16(vshll_n_u16(vget_high_u16(b), 8),
                      vget_high_u16(a), vget_high_u16(yy));
        lo = vshrq_n_u32(vaddq_u32(lo, round_y), 12);
        hi = vshrq_n_u32(vaddq_u32(hi, round_y), 12);
        return vcombine_u16(vmovn_u32(lo), vmovn_u32(hi));
      };
      const auto make_row = [&](const uchar *py) {
        const uint8x16_t yv = vld1q_u8(py + x0);
        const int16x8_t yns0 = vreinterpretq_s16_u16(
            luma_mac(av0, bv0, vmovl_u8(vget_low_u8(yv))));
        const int16x8_t yns1 = vreinterpretq_s16_u16(
            luma_mac(av1, bv1, vmovl_u8(vget_high_u8(yv))));
#endif
        uint8x16x3_t out;
        out.val[0] = vcombine_u8(
            vqmovun_s16(vaddq_s16(yns0, tb2.val[0])),
            vqmovun_s16(vaddq_s16(yns1, tb2.val[1])));
        out.val[1] = vcombine_u8(
            vqmovun_s16(vsubq_s16(yns0, tg2.val[0])),
            vqmovun_s16(vsubq_s16(yns1, tg2.val[1])));
        out.val[2] = vcombine_u8(
            vqmovun_s16(vaddq_s16(yns0, tr2.val[0])),
            vqmovun_s16(vaddq_s16(yns1, tr2.val[1])));
        return out;
      };
#if defined(__aarch64__)
      if (ycc_tone) {
        const auto luma_row = [&](const uchar *py, int16x8_t &l0,
                                  int16x8_t &l1) {
          const uint8x16_t yv = vld1q_u8(py + x0);
          const uint16x8_t y0 = vmovl_u8(vget_low_u8(yv));
          const uint16x8_t y1 = vmovl_high_u8(yv);
          l0 = vreinterpretq_s16_u16(vrshrn_high_n_u32(
              vrshrn_n_u32(vmlal_u16(b0_lo, vget_low_u16(av0),
                                     vget_low_u16(y0)), 12),
              vmlal_high_u16(b0_hi, av0, y0), 12));
          l1 = vreinterpretq_s16_u16(vrshrn_high_n_u32(
              vrshrn_n_u32(vmlal_u16(b1_lo, vget_low_u16(av1),
                                     vget_low_u16(y1)), 12),
              vmlal_high_u16(b1_hi, av1, y1), 12));
        };
        int16x8_t l00, l01, l10, l11;
        luma_row(py0, l00, l01);
        luma_row(py1, l10, l11);
        // Per-block gain min(gain(Y), 255/max) in Q7 from the segments;
        // Y = rounded 2x2 mean luma, max = Y + largest chroma term.
        const uint8x8_t block_luma = vqmovun_s16(vrshrq_n_s16(
            vpaddq_s16(vaddq_s16(l00, l10), vaddq_s16(l01, l11)), 2));
        const int16x8_t chroma_max =
            vmaxq_s16(tb, vmaxq_s16(vnegq_s16(tg), tr));
        const uint8x8_t block_max = vqmovun_s16(vaddq_s16(
            vreinterpretq_s16_u16(vmovl_u8(block_luma)), chroma_max));
        const uint8x8_t seg = vshr_n_u8(block_luma, 3);
        const int16x8_t tone_q7 = vrshrq_n_s16(
            vmlal_s8(vreinterpretq_s16_u16(
                         vshll_n_u8(vqtbl2_u8(y_gain_base, seg), 3)),
                     vreinterpret_s8_u8(vqtbl2_u8(y_gain_delta, seg)),
                     vreinterpret_s8_u8(vand_u8(block_luma, vdup_n_u8(7)))),
            3);
        const uint8x8_t over = vqsub_u8(block_max, vdup_n_u8(128));
        const uint8x8_t clip_seg = vshr_n_u8(over, 3);
        const uint16x8_t clip_q7 = vrshrq_n_u16(
            vmlsl_u8(vshll_n_u8(vqtbl1_u8(clip_base, clip_seg), 3),
                     vqtbl1_u8(clip_delta, clip_seg),
                     vand_u8(over, vdup_n_u8(7))),
            3);
        const int16x8_t gain = vshlq_n_s16(
            vminq_s16(tone_q7, vreinterpretq_s16_u16(clip_q7)), 5);
        // Where the clip binds, the per-pixel tone dims the whole pixel (hue
        // kept), so cap luma at y * clip too; 256 (2x) leaves it untouched.
        const uint16x8_t clip_binds =
            vcltq_u16(clip_q7, vreinterpretq_u16_s16(tone_q7));
        const bool any_clip = vmaxvq_u16(clip_binds) != 0;
        const uint16x8_t luma_cap =
            vbslq_u16(clip_binds, clip_q7, vdupq_n_u16(256));
        const uint16x8x2_t luma_cap2 = vzipq_u16(luma_cap, luma_cap);
        // SQRDMULH(8 * t, gain) = round(t * gain / 4096); |8 * t| < 2048.
        const int16x8_t sb = vqrdmulhq_s16(vshlq_n_s16(tb, 3), gain);
        const int16x8_t sg = vqrdmulhq_s16(vshlq_n_s16(tg, 3), gain);
        const int16x8_t sr = vqrdmulhq_s16(vshlq_n_s16(tr, 3), gain);
        const int16x8x2_t sb2 = vzipq_s16(sb, sb);
        const int16x8x2_t sg2 = vzipq_s16(sg, sg);
        const int16x8x2_t sr2 = vzipq_s16(sr, sr);
        const auto tone_row = [&](int16x8_t l0, int16x8_t l1) {
          const uint8x16_t yi = vcombine_u8(vqmovun_s16(l0), vqmovun_s16(l1));
          const uint8x16_t s = vshrq_n_u8(yi, 3);
          const uint8x16_t f = vandq_u8(yi, vdupq_n_u8(7));
          const uint8x16_t base = vqtbl2q_u8(y_tone_base, s);
          const uint8x16_t delta = vqtbl2q_u8(y_tone_delta, s);
          uint16x8_t u0 = vrshrq_n_u16(
              vmlal_u8(vshll_n_u8(vget_low_u8(base), 3), vget_low_u8(delta),
                       vget_low_u8(f)),
              3);
          uint16x8_t u1 = vrshrq_n_u16(
              vmlal_high_u8(vshll_high_n_u8(base, 3), delta, f), 3);
          if (any_clip) {
            u0 = vminq_u16(u0, vrshrq_n_u16(vmulq_u16(vmovl_u8(vget_low_u8(yi)),
                                                      luma_cap2.val[0]),
                                            7));
            u1 = vminq_u16(u1, vrshrq_n_u16(vmulq_u16(vmovl_high_u8(yi),
                                                      luma_cap2.val[1]),
                                            7));
          }
          const int16x8_t t0 = vreinterpretq_s16_u16(u0);
          const int16x8_t t1 = vreinterpretq_s16_u16(u1);
          uint8x16x3_t out;
          out.val[0] = vcombine_u8(vqmovun_s16(vaddq_s16(t0, sb2.val[0])),
                                   vqmovun_s16(vaddq_s16(t1, sb2.val[1])));
          out.val[1] = vcombine_u8(vqmovun_s16(vsubq_s16(t0, sg2.val[0])),
                                   vqmovun_s16(vsubq_s16(t1, sg2.val[1])));
          out.val[2] = vcombine_u8(vqmovun_s16(vaddq_s16(t0, sr2.val[0])),
                                   vqmovun_s16(vaddq_s16(t1, sr2.val[1])));
          return out;
        };
        vst3q_u8(pc0 + 3 * x0, tone_row(l00, l01));
        vst3q_u8(pc1 + 3 * x0, tone_row(l10, l11));
        continue;
      }
#endif
      uint8x16x3_t out0 = make_row(py0);
      uint8x16x3_t out1 = make_row(py1);
      const auto apply_tone_row = [&](uint8x16x3_t &out) {
#if defined(__aarch64__)
        ApplyFastBalancedTone16Neon(out.val[0], out.val[1], out.val[2],
                                    *tone_luts);
#elif CV_SIMD128
        // Reuse the architecture-neutral reference helper after clipping,
        // while B/G/R are still planar in registers.
        cv::v_uint8x16 blue(out.val[0]);
        cv::v_uint8x16 green(out.val[1]);
        cv::v_uint8x16 red(out.val[2]);
        ApplyFastBalancedTone16(blue, green, red, *tone_luts);
        out.val[0] = blue.val;
        out.val[1] = green.val;
        out.val[2] = red.val;
#else
        alignas(16) uchar blue[16], green[16], red[16];
        vst1q_u8(blue, out.val[0]);
        vst1q_u8(green, out.val[1]);
        vst1q_u8(red, out.val[2]);
        for (int lane = 0; lane < 16; ++lane)
          ApplyFastBalancedTonePixel(blue[lane], green[lane], red[lane],
                                     *tone_luts);
        out.val[0] = vld1q_u8(blue);
        out.val[1] = vld1q_u8(green);
        out.val[2] = vld1q_u8(red);
#endif
      };
      if (tone_luts) {
        apply_tone_row(out0);
        apply_tone_row(out1);
      }
      vst3q_u8(pc0 + 3 * x0, out0);
      vst3q_u8(pc1 + 3 * x0, out1);
    }

    for (; xh < half_width; ++xh) {
      const int a = pa[xh >> 1];
      const int b256 = pb[xh >> 1] << 8;
      const int dcr = static_cast<int>(pcr[xh]) - 128;
      const int dcb = static_cast<int>(pcb[xh]) - 128;
      const int tb = (454 * dcb) >> 8;
      const int tg = (183 * dcr + 88 * dcb) >> 8;
      const int tr = (359 * dcr) >> 8;
      const int x0 = xh << 1;
      for (int r = 0; r < 2; ++r) {
        const uchar *py = r ? py1 : py0;
        uchar *pc = r ? pc1 : pc0;
        for (int k = 0; k < 2 && x0 + k < full_width; ++k) {
          const int yn = (a * py[x0 + k] + b256 + 2048) >> 12;
          uchar *o = pc + 3 * (x0 + k);
          o[0] = cv::saturate_cast<uchar>(yn + tb);
          o[1] = cv::saturate_cast<uchar>(yn - tg);
          o[2] = cv::saturate_cast<uchar>(yn + tr);
          if (tone_luts)
            ApplyFastBalancedTonePixel(o[0], o[1], o[2], *tone_luts);
        }
      }
    }
    if (nv12 && !nv12_done) PackBgrRowsToNv12(pc0, pc1, full_width, y, *nv12);
  });

  // Odd trailing row (not hit by the 1024/480-high sensor modes).
  for (int y = paired_height; y < full_height; ++y) {
    const int yh = std::min(y >> 1, half_height - 1);
    const int yq = std::min(y >> 2, quarter_height - 1);
    const uchar *py = y8.ptr<uchar>(y);
    const ushort *pa = a_q16.ptr<ushort>(yq);
    const ushort *pb = b_q16.ptr<ushort>(yq);
    const uchar *pcr = cr_h.ptr<uchar>(yh);
    const uchar *pcb = cb_h.ptr<uchar>(yh);
    uchar *pc = nv12 ? FastIspBgrPairRow(0, full_width) : color.ptr<uchar>(y);
    for (int xh = 0; xh < half_width; ++xh) {
      const int a = pa[xh >> 1];
      const int b256 = pb[xh >> 1] << 8;
      const int dcr = static_cast<int>(pcr[xh]) - 128;
      const int dcb = static_cast<int>(pcb[xh]) - 128;
      const int tb = (454 * dcb) >> 8;
      const int tg = (183 * dcr + 88 * dcb) >> 8;
      const int tr = (359 * dcr) >> 8;
      const int x0 = xh << 1;
      for (int k = 0; k < 2 && x0 + k < full_width; ++k) {
        const int yn = (a * py[x0 + k] + b256 + 2048) >> 12;
        uchar *o = pc + 3 * (x0 + k);
        o[0] = cv::saturate_cast<uchar>(yn + tb);
        o[1] = cv::saturate_cast<uchar>(yn - tg);
        o[2] = cv::saturate_cast<uchar>(yn + tr);
        if (tone_luts)
          ApplyFastBalancedTonePixel(o[0], o[1], o[2], *tone_luts);
      }
    }
    if (nv12) PackBgrRowsToNv12(pc, nullptr, full_width, y, *nv12);
  }
}
#endif

// Portable reference for the direct ISP-to-UYVY output.  The luma equation
// and nearest-neighbour coefficient/chroma coordinates are deliberately the
// same as the BGR output kernel above.  Only the colour conversion and the
// three-channel RGB store are omitted.  `uyvy` may have an arbitrary OpenCV
// row stride; each row is addressed through Mat::ptr().
inline void FusedOutputUyvy422Portable(
    const cv::Mat &y8, const cv::Mat &a_q16, const cv::Mat &b_q16,
    const cv::Mat &cr_h, const cv::Mat &cb_h, cv::Mat &uyvy) {
  CV_Assert(y8.type() == CV_8UC1 && a_q16.type() == CV_16UC1 &&
            b_q16.type() == CV_16UC1 && cr_h.type() == CV_8UC1 &&
            cb_h.type() == CV_8UC1);
  CV_Assert(y8.cols >= 2 && (y8.cols & 1) == 0 && y8.rows > 0);
  CV_Assert(a_q16.size() == b_q16.size() && cr_h.size() == cb_h.size());
  CV_Assert(a_q16.cols >= (y8.cols + 3) / 4 && a_q16.rows > 0 &&
            cr_h.cols >= y8.cols / 2 && cr_h.rows > 0);
  uyvy.create(y8.size(), CV_8UC2);

  const int half_height = cr_h.rows;
  const int quarter_height = a_q16.rows;
  FastParallelForRows(y8.rows, "output", [&](int y) {
    const int yh = std::min(y >> 1, half_height - 1);
    const int yq = std::min(y >> 2, quarter_height - 1);
    const uchar *src_y = y8.ptr<uchar>(y);
    const ushort *src_a = a_q16.ptr<ushort>(yq);
    const ushort *src_b = b_q16.ptr<ushort>(yq);
    const uchar *src_cr = cr_h.ptr<uchar>(yh);
    const uchar *src_cb = cb_h.ptr<uchar>(yh);
    uchar *dst = uyvy.ptr<uchar>(y);
    for (int x = 0; x < y8.cols; x += 2) {
      const int a = src_a[x >> 2];
      const int b256 = src_b[x >> 2] << 8;
      const int y0 = (a * src_y[x] + b256 + 2048) >> 12;
      const int y1 = (a * src_y[x + 1] + b256 + 2048) >> 12;
      dst[0] = src_cb[x >> 1];
      dst[1] = static_cast<uchar>(y0 > 255 ? 255 : y0);
      dst[2] = src_cr[x >> 1];
      dst[3] = static_cast<uchar>(y1 > 255 ? 255 : y1);
      dst += 4;
    }
  });
}

#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
// AVX2 direct UYVY backend. The guided coefficients are in their production
// ranges (a Q12 <=4096, b Q4 <=4080), so one signed pmaddwd over [a,b] and
// [Y,256] computes a*Y+(b<<8) without changing the unsigned result. Sixteen
// luma pixels and eight Cb/Cr samples produce 32 output bytes per iteration;
// adjacent rows reuse both coefficient expansion and 4:2:0 chroma.
struct FastUyvyCoeff16Avx2 {
  __m256i pixels_0_3_8_11;
  __m256i pixels_4_7_12_15;
};

CYPERSTEREO_AVX2_TARGET inline FastUyvyCoeff16Avx2
FastUyvyExpandCoeff16Avx2(const ushort *src_a, const ushort *src_b) {
  const __m128i a4 =
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src_a));
  const __m128i b4 =
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src_b));
  const __m128i ab4 = _mm_unpacklo_epi16(a4, b4);
  const __m256i ab = _mm256_broadcastsi128_si256(ab4);
  const __m256i idx02 =
      _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2);
  const __m256i idx13 =
      _mm256_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3);
  return {_mm256_permutevar8x32_epi32(ab, idx02),
          _mm256_permutevar8x32_epi32(ab, idx13)};
}

CYPERSTEREO_AVX2_TARGET inline __m128i FastUyvyLuma16Avx2(
    const uchar *src_y, const FastUyvyCoeff16Avx2 &coeff) {
  const __m128i y8 =
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(src_y));
  const __m256i y16 = _mm256_cvtepu8_epi16(y8);
  const __m256i q256 = _mm256_set1_epi16(256);
  const __m256i y256_lo = _mm256_unpacklo_epi16(y16, q256);
  const __m256i y256_hi = _mm256_unpackhi_epi16(y16, q256);
  const __m256i rounding = _mm256_set1_epi32(2048);
  __m256i lo = _mm256_madd_epi16(coeff.pixels_0_3_8_11, y256_lo);
  __m256i hi = _mm256_madd_epi16(coeff.pixels_4_7_12_15, y256_hi);
  lo = _mm256_srli_epi32(_mm256_add_epi32(lo, rounding), 12);
  hi = _mm256_srli_epi32(_mm256_add_epi32(hi, rounding), 12);
  const __m256i max255 = _mm256_set1_epi32(255);
  lo = _mm256_min_epu32(lo, max255);
  hi = _mm256_min_epu32(hi, max255);
  const __m256i y16_out = _mm256_packus_epi32(lo, hi);
  return _mm_packus_epi16(_mm256_castsi256_si128(y16_out),
                          _mm256_extracti128_si256(y16_out, 1));
}

CYPERSTEREO_AVX2_TARGET inline void FastUyvyEmit16Avx2(
    const uchar *src_y, const uchar *src_cr, const uchar *src_cb,
    uchar *dst, const FastUyvyCoeff16Avx2 &coeff) {
  const __m128i y = FastUyvyLuma16Avx2(src_y, coeff);
  const __m128i cb =
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src_cb));
  const __m128i cr =
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src_cr));
  const __m128i chroma = _mm_unpacklo_epi8(cb, cr);
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst),
                   _mm_unpacklo_epi8(chroma, y));
  _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + 16),
                   _mm_unpackhi_epi8(chroma, y));
}

CYPERSTEREO_AVX2_TARGET inline void FusedOutputUyvy422Avx2(
    const cv::Mat &y8, const cv::Mat &a_q16, const cv::Mat &b_q16,
    const cv::Mat &cr_h, const cv::Mat &cb_h, cv::Mat &uyvy) {
  CV_Assert(y8.type() == CV_8UC1 && a_q16.type() == CV_16UC1 &&
            b_q16.type() == CV_16UC1 && cr_h.type() == CV_8UC1 &&
            cb_h.type() == CV_8UC1);
  CV_Assert(y8.cols >= 2 && (y8.cols & 1) == 0 && y8.rows > 0);
  CV_Assert(a_q16.size() == b_q16.size() && cr_h.size() == cb_h.size());
  CV_Assert(a_q16.cols >= (y8.cols + 3) / 4 && a_q16.rows > 0 &&
            cr_h.cols >= y8.cols / 2 && cr_h.rows > 0);
  uyvy.create(y8.size(), CV_8UC2);

  const int full_width = y8.cols;
  const int paired_height = y8.rows & ~1;
  const int half_height = cr_h.rows;
  const int quarter_height = a_q16.rows;
  FastParallelForRows(paired_height / 2, "output", [&](int pair_row) {
    const int y = pair_row << 1;
    const int yh = (std::min)(y >> 1, half_height - 1);
    const int yq = (std::min)(y >> 2, quarter_height - 1);
    const uchar *src_y0 = y8.ptr<uchar>(y);
    const uchar *src_y1 = y8.ptr<uchar>(y + 1);
    const ushort *src_a = a_q16.ptr<ushort>(yq);
    const ushort *src_b = b_q16.ptr<ushort>(yq);
    const uchar *src_cr = cr_h.ptr<uchar>(yh);
    const uchar *src_cb = cb_h.ptr<uchar>(yh);
    uchar *dst0 = uyvy.ptr<uchar>(y);
    uchar *dst1 = uyvy.ptr<uchar>(y + 1);
    int x = 0;
    for (; x + 16 <= full_width; x += 16) {
      const FastUyvyCoeff16Avx2 coeff = FastUyvyExpandCoeff16Avx2(
          src_a + (x >> 2), src_b + (x >> 2));
      FastUyvyEmit16Avx2(src_y0 + x, src_cr + (x >> 1),
                         src_cb + (x >> 1), dst0 + 2 * x, coeff);
      FastUyvyEmit16Avx2(src_y1 + x, src_cr + (x >> 1),
                         src_cb + (x >> 1), dst1 + 2 * x, coeff);
    }
    for (; x < full_width; x += 2) {
      const int a = src_a[x >> 2];
      const int b256 = src_b[x >> 2] << 8;
      for (int row = 0; row < 2; ++row) {
        const uchar *src_y = row ? src_y1 : src_y0;
        uchar *dst = (row ? dst1 : dst0) + 2 * x;
        const int y0 = (a * src_y[x] + b256 + 2048) >> 12;
        const int y1 = (a * src_y[x + 1] + b256 + 2048) >> 12;
        dst[0] = src_cb[x >> 1];
        dst[1] = static_cast<uchar>(y0 > 255 ? 255 : y0);
        dst[2] = src_cr[x >> 1];
        dst[3] = static_cast<uchar>(y1 > 255 ? 255 : y1);
      }
    }
  });

  for (int y = paired_height; y < y8.rows; ++y) {
    const int yh = (std::min)(y >> 1, half_height - 1);
    const int yq = (std::min)(y >> 2, quarter_height - 1);
    const uchar *src_y = y8.ptr<uchar>(y);
    const ushort *src_a = a_q16.ptr<ushort>(yq);
    const ushort *src_b = b_q16.ptr<ushort>(yq);
    const uchar *src_cr = cr_h.ptr<uchar>(yh);
    const uchar *src_cb = cb_h.ptr<uchar>(yh);
    uchar *dst = uyvy.ptr<uchar>(y);
    for (int x = 0; x < full_width; x += 2) {
      const int a = src_a[x >> 2];
      const int b256 = src_b[x >> 2] << 8;
      const int y0 = (a * src_y[x] + b256 + 2048) >> 12;
      const int y1 = (a * src_y[x + 1] + b256 + 2048) >> 12;
      dst[0] = src_cb[x >> 1];
      dst[1] = static_cast<uchar>(y0 > 255 ? 255 : y0);
      dst[2] = src_cr[x >> 1];
      dst[3] = static_cast<uchar>(y1 > 255 ? 255 : y1);
      dst += 4;
    }
  }
}
#endif

#if defined(CYPERSTEREO_HAVE_NEON)
// AArch64/ARM NEON direct UYVY backend.  Sixteen luma pixels are generated
// per iteration.  Eight Cb/Cr samples are zipped to Cb0,Cr0,... and vst2
// interleaves that vector with Y0,Y1,..., producing Cb,Y0,Cr,Y1 exactly.
// Two adjacent image rows reuse the same 4:2:0 chroma and guided coefficients.
inline void FusedOutputUyvy422Neon(
    const cv::Mat &y8, const cv::Mat &a_q16, const cv::Mat &b_q16,
    const cv::Mat &cr_h, const cv::Mat &cb_h, cv::Mat &uyvy) {
  CV_Assert(y8.type() == CV_8UC1 && a_q16.type() == CV_16UC1 &&
            b_q16.type() == CV_16UC1 && cr_h.type() == CV_8UC1 &&
            cb_h.type() == CV_8UC1);
  CV_Assert(y8.cols >= 2 && (y8.cols & 1) == 0 && y8.rows > 0);
  CV_Assert(a_q16.size() == b_q16.size() && cr_h.size() == cb_h.size());
  CV_Assert(a_q16.cols >= (y8.cols + 3) / 4 && a_q16.rows > 0 &&
            cr_h.cols >= y8.cols / 2 && cr_h.rows > 0);
  uyvy.create(y8.size(), CV_8UC2);

  const int full_width = y8.cols;
  const int paired_height = y8.rows & ~1;
  const int half_height = cr_h.rows;
  const int quarter_height = a_q16.rows;
  FastParallelForRows(paired_height / 2, "output", [&](int pair_row) {
    const int y = pair_row << 1;
    const int yh = std::min(y >> 1, half_height - 1);
    const int yq = std::min(y >> 2, quarter_height - 1);
    const uchar *src_y0 = y8.ptr<uchar>(y);
    const uchar *src_y1 = y8.ptr<uchar>(y + 1);
    const ushort *src_a = a_q16.ptr<ushort>(yq);
    const ushort *src_b = b_q16.ptr<ushort>(yq);
    const uchar *src_cr = cr_h.ptr<uchar>(yh);
    const uchar *src_cb = cb_h.ptr<uchar>(yh);
    uchar *dst0 = uyvy.ptr<uchar>(y);
    uchar *dst1 = uyvy.ptr<uchar>(y + 1);
    int xh = 0;

    for (; xh + 8 <= full_width / 2; xh += 8) {
      const int x0 = xh << 1;
      const int xq = xh >> 1;
      const uint16x4_t a4 = vld1_u16(src_a + xq);
      const uint16x4_t b4 = vld1_u16(src_b + xq);
      const uint16x4x2_t a8 = vzip_u16(a4, a4);
      const uint16x4x2_t b8 = vzip_u16(b4, b4);
      const uint16x4x2_t a01 = vzip_u16(a8.val[0], a8.val[0]);
      const uint16x4x2_t a23 = vzip_u16(a8.val[1], a8.val[1]);
      const uint16x4x2_t b01 = vzip_u16(b8.val[0], b8.val[0]);
      const uint16x4x2_t b23 = vzip_u16(b8.val[1], b8.val[1]);
      const uint16x8_t av0 = vcombine_u16(a01.val[0], a01.val[1]);
      const uint16x8_t av1 = vcombine_u16(a23.val[0], a23.val[1]);
      const uint16x8_t bv0 = vcombine_u16(b01.val[0], b01.val[1]);
      const uint16x8_t bv1 = vcombine_u16(b23.val[0], b23.val[1]);

      const uint8x8_t cb8 = vld1_u8(src_cb + xh);
      const uint8x8_t cr8 = vld1_u8(src_cr + xh);
      const uint8x8x2_t chroma_zip = vzip_u8(cb8, cr8);
      const uint8x16_t chroma =
          vcombine_u8(chroma_zip.val[0], chroma_zip.val[1]);

      const auto luma_mac = [&](uint16x8_t a, uint16x8_t b,
                                uint16x8_t yy) {
        uint32x4_t lo =
            vmlal_u16(vshll_n_u16(vget_low_u16(b), 8),
                      vget_low_u16(a), vget_low_u16(yy));
        uint32x4_t hi =
            vmlal_u16(vshll_n_u16(vget_high_u16(b), 8),
                      vget_high_u16(a), vget_high_u16(yy));
        return vcombine_u16(vqrshrn_n_u32(lo, 12),
                            vqrshrn_n_u32(hi, 12));
      };
      const auto emit_row = [&](const uchar *src_y, uchar *dst) {
        const uint8x16_t y_src = vld1q_u8(src_y + x0);
        const uint16x8_t yn0 =
            luma_mac(av0, bv0, vmovl_u8(vget_low_u8(y_src)));
        const uint16x8_t yn1 =
            luma_mac(av1, bv1, vmovl_u8(vget_high_u8(y_src)));
        const uint8x16_t yn =
            vcombine_u8(vqmovn_u16(yn0), vqmovn_u16(yn1));
        uint8x16x2_t packed;
        packed.val[0] = chroma;
        packed.val[1] = yn;
        vst2q_u8(dst + (xh << 2), packed);
      };
      emit_row(src_y0, dst0);
      emit_row(src_y1, dst1);
    }

    for (; xh < full_width / 2; ++xh) {
      const int x = xh << 1;
      const int a = src_a[x >> 2];
      const int b256 = src_b[x >> 2] << 8;
      for (int row = 0; row < 2; ++row) {
        const uchar *src_y = row ? src_y1 : src_y0;
        uchar *dst = (row ? dst1 : dst0) + (xh << 2);
        const int y0 = (a * src_y[x] + b256 + 2048) >> 12;
        const int y1 = (a * src_y[x + 1] + b256 + 2048) >> 12;
        dst[0] = src_cb[xh];
        dst[1] = static_cast<uchar>(y0 > 255 ? 255 : y0);
        dst[2] = src_cr[xh];
        dst[3] = static_cast<uchar>(y1 > 255 ? 255 : y1);
      }
    }
  });

  // Camera modes are even-height, and arbitrary SDK input is padded to a
  // multiple of four before this kernel.  Keep a safe scalar last-row path
  // for direct/internal calls nevertheless.
  for (int y = paired_height; y < y8.rows; ++y) {
    const int yh = std::min(y >> 1, half_height - 1);
    const int yq = std::min(y >> 2, quarter_height - 1);
    const uchar *src_y = y8.ptr<uchar>(y);
    const ushort *src_a = a_q16.ptr<ushort>(yq);
    const ushort *src_b = b_q16.ptr<ushort>(yq);
    const uchar *src_cr = cr_h.ptr<uchar>(yh);
    const uchar *src_cb = cb_h.ptr<uchar>(yh);
    uchar *dst = uyvy.ptr<uchar>(y);
    for (int x = 0; x < full_width; x += 2) {
      const int a = src_a[x >> 2];
      const int b256 = src_b[x >> 2] << 8;
      const int y0 = (a * src_y[x] + b256 + 2048) >> 12;
      const int y1 = (a * src_y[x + 1] + b256 + 2048) >> 12;
      dst[0] = src_cb[x >> 1];
      dst[1] = static_cast<uchar>(y0 > 255 ? 255 : y0);
      dst[2] = src_cr[x >> 1];
      dst[3] = static_cast<uchar>(y1 > 255 ? 255 : y1);
      dst += 4;
    }
  }
}
#endif

inline void FusedOutputUyvy422(
    const cv::Mat &y8, const cv::Mat &a_q16, const cv::Mat &b_q16,
    const cv::Mat &cr_h, const cv::Mat &cb_h, cv::Mat &uyvy) {
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  // Separate opt-out permits whole-pipeline, same-binary byte-exact A/B while
  // leaving the established AVX2 front/filter/reconstruct stages unchanged.
  if (CpuHasAvx2Output() &&
      std::getenv("CYPERSTEREO_DISABLE_AVX2_UYVY") == nullptr) {
    FusedOutputUyvy422Avx2(y8, a_q16, b_q16, cr_h, cb_h, uyvy);
    return;
  }
#endif
#if defined(CYPERSTEREO_HAVE_NEON)
  if (UseNeonOutput()) {
    FusedOutputUyvy422Neon(y8, a_q16, b_q16, cr_h, cb_h, uyvy);
    return;
  }
#endif
  FusedOutputUyvy422Portable(y8, a_q16, b_q16, cr_h, cb_h, uyvy);
}

// Shared BGR rendering backend. Both public output formats must select the
// same SIMD tone implementation, including the default YCC approximation.
inline void FusedOutputDisplayBgr(
    const cv::Mat &y8, const cv::Mat &a_q16, const cv::Mat &b_q16,
    const cv::Mat &cr_h, const cv::Mat &cb_h, cv::Mat &color,
    const FastBalancedToneLuts *tone_luts, const IspNv12Target *nv12 = nullptr) {
  color.create(y8.size(), CV_8UC3);
  const cv::Size full = y8.size(), half = cr_h.size(), quarter = a_q16.size();
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  if (CpuHasAvx2Output()) {
    FusedOutputAvx2Paired(y8, a_q16, b_q16, cr_h, cb_h, color, tone_luts);
    return;
  }
#endif
#if defined(CYPERSTEREO_HAVE_NEON)
  if (UseNeonOutput()) {
    FusedOutputNeon(y8, a_q16, b_q16, cr_h, cb_h, color, tone_luts, nv12);
    return;
  }
#endif
  for (int y = 0; y < full.height; ++y) {
    const int yh = (y >> 1) < half.height ? (y >> 1) : half.height - 1;
    const int yq = (y >> 2) < quarter.height ? (y >> 2) : quarter.height - 1;
    const uchar *py = y8.ptr<uchar>(y);
    const ushort *pa = a_q16.ptr<ushort>(yq);
    const ushort *pb = b_q16.ptr<ushort>(yq);
    const uchar *pcr = cr_h.ptr<uchar>(yh);
    const uchar *pcb = cb_h.ptr<uchar>(yh);
    uchar *pc = color.ptr<uchar>(y);
    int xh = 0;
#if CV_SIMD128
    // 8 half-grid samples -> 16 output pixels per iteration.
    for (; xh + 8 <= half.width; xh += 8) {
      const int x0 = 2 * xh;
      const int xq = xh >> 1;
      // 4 quarter coeffs -> 8 half lanes -> (below) 16 full lanes.
      cv::v_uint16x8 a4 = cv::v_load_low(pa + xq);
      cv::v_uint16x8 b4 = cv::v_load_low(pb + xq);
      cv::v_uint16x8 a8, b8, zip_hi;
      cv::v_zip(a4, a4, a8, zip_hi);
      cv::v_zip(b4, b4, b8, zip_hi);
      cv::v_uint16x8 a_lo, a_hi, b_lo, b_hi;
      cv::v_zip(a8, a8, a_lo, a_hi);
      cv::v_zip(b8, b8, b_lo, b_hi);

      cv::v_uint16x8 y_lo, y_hi;
      cv::v_expand(cv::v_load(py + x0), y_lo, y_hi);

      cv::v_uint32x4 ay0, ay1, ay2, ay3;
      cv::v_mul_expand(a_lo, y_lo, ay0, ay1);
      cv::v_mul_expand(a_hi, y_hi, ay2, ay3);
      cv::v_uint32x4 b0, b1, b2, b3;
      cv::v_expand(b_lo, b0, b1);
      cv::v_expand(b_hi, b2, b3);
      const cv::v_uint32x4 rnd = cv::v_setall_u32(2048);
      ay0 = (ay0 + (b0 << 8) + rnd) >> 12;
      ay1 = (ay1 + (b1 << 8) + rnd) >> 12;
      ay2 = (ay2 + (b2 << 8) + rnd) >> 12;
      ay3 = (ay3 + (b3 << 8) + rnd) >> 12;
      cv::v_int16x8 yn_lo = cv::v_reinterpret_as_s16(cv::v_pack(ay0, ay1));
      cv::v_int16x8 yn_hi = cv::v_reinterpret_as_s16(cv::v_pack(ay2, ay3));

      const cv::v_int16x8 c128 = cv::v_setall_s16(128);
      cv::v_int16x8 dcr =
          cv::v_reinterpret_as_s16(cv::v_load_expand(pcr + xh)) - c128;
      cv::v_int16x8 dcb =
          cv::v_reinterpret_as_s16(cv::v_load_expand(pcb + xh)) - c128;

      // BT.601: B += (454*dCb)>>8; G -= (183*dCr + 88*dCb)>>8;
      //         R += (359*dCr)>>8   (i32 to avoid i16 overflow).
      cv::v_int32x4 dcr0, dcr1, dcb0, dcb1;
      cv::v_expand(dcr, dcr0, dcr1);
      cv::v_expand(dcb, dcb0, dcb1);
      const cv::v_int32x4 k454 = cv::v_setall_s32(454);
      const cv::v_int32x4 k183 = cv::v_setall_s32(183);
      const cv::v_int32x4 k88 = cv::v_setall_s32(88);
      const cv::v_int32x4 k359 = cv::v_setall_s32(359);
      cv::v_int16x8 tb = cv::v_pack((dcb0 * k454) >> 8, (dcb1 * k454) >> 8);
      cv::v_int16x8 tg = cv::v_pack((dcr0 * k183 + dcb0 * k88) >> 8,
                                    (dcr1 * k183 + dcb1 * k88) >> 8);
      cv::v_int16x8 tr = cv::v_pack((dcr0 * k359) >> 8, (dcr1 * k359) >> 8);

      cv::v_int16x8 tb_lo, tb_hi, tg_lo, tg_hi, tr_lo, tr_hi;
      cv::v_zip(tb, tb, tb_lo, tb_hi);
      cv::v_zip(tg, tg, tg_lo, tg_hi);
      cv::v_zip(tr, tr, tr_lo, tr_hi);

      cv::v_uint8x16 outb = cv::v_pack_u(yn_lo + tb_lo, yn_hi + tb_hi);
      cv::v_uint8x16 outg = cv::v_pack_u(yn_lo - tg_lo, yn_hi - tg_hi);
      cv::v_uint8x16 outr = cv::v_pack_u(yn_lo + tr_lo, yn_hi + tr_hi);
      if (tone_luts)
        ApplyFastBalancedTone16(outb, outg, outr, *tone_luts);
      cv::v_store_interleave(pc + 3 * x0, outb, outg, outr);
    }
#endif
    for (; xh < half.width; ++xh) {
      const int a = pa[xh >> 1];
      const int b256 = pb[xh >> 1] << 8;
      const int dcr = static_cast<int>(pcr[xh]) - 128;
      const int dcb = static_cast<int>(pcb[xh]) - 128;
      const int tb = (454 * dcb) >> 8;
      const int tg = (183 * dcr + 88 * dcb) >> 8;
      const int tr = (359 * dcr) >> 8;
      const int x0 = 2 * xh;
      for (int k = 0; k < 2; ++k) {
        const int yn = (a * py[x0 + k] + b256 + 2048) >> 12;
        uchar *o = pc + 3 * (x0 + k);
        const int vb = yn + tb, vg = yn - tg, vr = yn + tr;
        o[0] = static_cast<uchar>(vb < 0 ? 0 : (vb > 255 ? 255 : vb));
        o[1] = static_cast<uchar>(vg < 0 ? 0 : (vg > 255 ? 255 : vg));
        o[2] = static_cast<uchar>(vr < 0 ? 0 : (vr > 255 ? 255 : vr));
        if (tone_luts)
          ApplyFastBalancedTonePixel(o[0], o[1], o[2], *tone_luts);
      }
    }
  }
#if defined(CYPERSTEREO_HAVE_NEON)
  if (nv12) {
    for (int y = 0; y + 1 < full.height; y += 2)
      PackBgrRowsToNv12(color.ptr<uchar>(y), color.ptr<uchar>(y + 1), full.width, y, *nv12);
  }
#else
  (void)nv12;
#endif
}

#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
// Same Q16 reconstruction as Ar0234DisplayRows, eight pixels at a time.
// Vertical sums fit signed words. Horizontal interpolation and the colour
// matrix stay in dwords until the final rounded, clipped BGR components.
CYPERSTEREO_AVX2_TARGET inline int Ar0234InteriorAvx2(
    const uchar *py, const ushort *a0, const ushort *a1, const ushort *b0,
    const ushort *b1, const uchar *r0, const uchar *r1, const uchar *c0,
    const uchar *c1, int fy, int width, uchar *dst, const FastBalancedToneLuts *tone) {
  const auto num = [](int v) CYPERSTEREO_AVX2_TARGET { return _mm256_set1_epi32(v); };
  const __m256i w4 = _mm256_setr_epi16(4,0,3,1,2,2,1,3, 4,0,3,1,2,2,1,3);
  const __m256i w2 = _mm256_setr_epi16(1,3,3,1,1,3,3,1, 1,3,3,1,1,3,3,1);
  const auto coeff = [&](const ushort *p, const ushort *n) CYPERSTEREO_AVX2_TARGET {
    const __m128i v = _mm_add_epi16(
        _mm_mullo_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p)),
                        _mm_set1_epi16(4 - fy)),
        _mm_mullo_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(n)),
                        _mm_set1_epi16(fy)));
    return _mm256_madd_epi16(_mm256_set_m128i(
        _mm_shuffle_epi32(_mm_srli_si128(v, 2), 0), _mm_shuffle_epi32(v, 0)), w4);
  };
  const auto bytes = [](const uchar *p) CYPERSTEREO_AVX2_TARGET {
    return _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p));
  };
  const auto chroma = [&](const uchar *p, const uchar *n) CYPERSTEREO_AVX2_TARGET {
    const __m128i v = _mm_add_epi16(
        _mm_mullo_epi16(_mm_cvtepu8_epi16(bytes(p - 1)), _mm_set1_epi16(3)),
        _mm_cvtepu8_epi16(bytes(n - 1)));
    // Sample pairs AB BC BC CD | CD DE DE EF for eight centred pixels.
    const __m128i a = _mm_unpacklo_epi16(v, _mm_srli_si128(v, 2));
    const __m128i b = _mm_unpacklo_epi16(_mm_srli_si128(v, 2), _mm_srli_si128(v, 4));
    const __m256i pairs = _mm256_set_m128i(_mm_unpackhi_epi32(a,b), _mm_unpacklo_epi32(a,b));
    return _mm256_sub_epi32(_mm256_madd_epi16(pairs, w2), num(16 * 128));
  };
  const auto clip = [&](__m256i v) CYPERSTEREO_AVX2_TARGET {
    return _mm256_max_epi32(num(0), _mm256_min_epi32(num(255), _mm256_srai_epi32(v, 16)));
  };
  const auto pack = [](const __m256i *v) CYPERSTEREO_AVX2_TARGET {
    const __m256i words = _mm256_permute4x64_epi64(_mm256_packus_epi32(v[0], v[1]), 0xd8);
    return _mm_packus_epi16(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1));
  };
  int x = 4;
  // Leave room for the right lookahead of both vertical loads.
  for (; x + 20 < width; x += 16) {
    __m256i blue[2], green[2], red[2];
    for (int i = 0; i < 2; ++i) {
      const int p = x + 8*i, q = p/4, h = p/2;
      const __m256i ay = _mm256_mullo_epi32(
          coeff(a0+q, a1+q), _mm256_cvtepu8_epi32(bytes(py+p)));
      const __m256i yy = _mm256_add_epi32(_mm256_add_epi32(ay, num(32768)),
          _mm256_slli_epi32(coeff(b0+q, b1+q), 8));
      const __m256i dr = chroma(r0+h, r1+h), db = chroma(c0+h, c1+h);
      __m256i b = clip(_mm256_add_epi32(yy, _mm256_mullo_epi32(num(454*16), db)));
      __m256i g = clip(_mm256_sub_epi32(yy, _mm256_add_epi32(
          _mm256_mullo_epi32(num(183*16), dr), _mm256_mullo_epi32(num(88*16), db))));
      __m256i r = clip(_mm256_add_epi32(yy, _mm256_mullo_epi32(num(359*16), dr)));
      if (tone) {
        const __m256i y = _mm256_srli_epi32(_mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(b, num(29)), _mm256_mullo_epi32(g, num(150))),
            _mm256_add_epi32(_mm256_mullo_epi32(r, num(77)), num(128))), 8);
        const __m256i peak = _mm256_max_epi32(b, _mm256_max_epi32(g, r));
        const __m256i gain = _mm256_min_epi32(
            _mm256_i32gather_epi32(tone->gain_q12_i32.data(), y, 4),
            _mm256_i32gather_epi32(tone->clip_q12_i32.data(), peak, 4));
        const auto apply = [&](__m256i c) CYPERSTEREO_AVX2_TARGET {
          return _mm256_srli_epi32(_mm256_add_epi32(_mm256_mullo_epi32(c, gain), num(2048)), 12);
        };
        b = apply(b); g = apply(g); r = apply(r);
      }
      blue[i] = b; green[i] = g; red[i] = r;
    }
    FastOutputStoreBgr16Avx2(dst + 3*x, pack(blue), pack(green), pack(red));
  }
  return x;
}
#endif

// AR0234 FastBalanced output. The guided coefficients were sampled at
// (4i,4j), whereas each chroma sample is centred on a 2x2 pixel footprint.
// Interpolate on those distinct grids before clipping and per-pixel tone.
// Read the full planes even when UYVY requests only a strip of output rows.
inline void Ar0234DisplayRows(
    const cv::Mat &y8, const cv::Mat &a, const cv::Mat &b,
    const cv::Mat &cr, const cv::Mat &cb, cv::Mat &bgr, int first,
    const FastBalancedToneLuts *tone) {
  CV_Assert(a.size() == b.size() && cr.size() == cb.size() &&
            a.cols * 4 == y8.cols && a.rows * 4 == y8.rows &&
            cr.cols * 2 == y8.cols && cr.rows * 2 == y8.rows &&
            bgr.type() == CV_8UC3 && bgr.cols == y8.cols &&
            first >= 0 && first + bgr.rows <= y8.rows);
  FastParallelForRows(bgr.rows, "output", [&](int row) {
    const int y = first + row;
    const int q = y / 4, q1 = (std::min)(q + 1, a.rows - 1), fy = y & 3;
    const int h = y / 2;
    const int h1 = (std::max)(0, (std::min)(h + ((y & 1) ? 1 : -1), cr.rows - 1));
    const ushort *a0 = a.ptr<ushort>(q), *a1 = a.ptr<ushort>(q1);
    const ushort *b0 = b.ptr<ushort>(q), *b1 = b.ptr<ushort>(q1);
    const uchar *r0 = cr.ptr<uchar>(h), *r1 = cr.ptr<uchar>(h1);
    const uchar *c0 = cb.ptr<uchar>(h), *c1 = cb.ptr<uchar>(h1);
    const uchar *py = y8.ptr<uchar>(y);
    uchar *out = bgr.ptr<uchar>(row);
    const auto vertical = [fy](const ushort *p, const ushort *n, int i) {
      return (4 - fy) * p[i] + fy * n[i];
    };
    // Keep luma and chroma in Q16 through the BT.601 matrix. A single
    // rounding avoids re-quantizing shallow gradients to whole DN twice.
    const auto pixel = [&](int x) {
      const int i = x / 4, j = (std::min)(i + 1, a.cols - 1), fx = x & 3;
      const auto coeff = [&](const ushort *p, const ushort *n) {
        return (4 - fx) * vertical(p, n, i) + fx * vertical(p, n, j);
      };
      const int k = x / 2;
      const int l = (std::max)(0, (std::min)(k + ((x & 1) ? 1 : -1), cr.cols - 1));
      const auto chroma = [&](const uchar *p, const uchar *n) {
        return 3 * (3 * p[k] + n[k]) + 3 * p[l] + n[l] - 16 * 128;
      };
      const int yy = py[x] * coeff(a0, a1) + (coeff(b0, b1) << 8) + 32768;
      const int dr = chroma(r0, r1), db = chroma(c0, c1);
      uchar *dst = out + 3 * x;
      dst[0] = cv::saturate_cast<uchar>((yy + 454 * 16 * db) >> 16);
      dst[1] = cv::saturate_cast<uchar>((yy - 183 * 16 * dr - 88 * 16 * db) >> 16);
      dst[2] = cv::saturate_cast<uchar>((yy + 359 * 16 * dr) >> 16);
      if (tone) ApplyFastBalancedTonePixel(dst[0], dst[1], dst[2], *tone);
    };
    int x = 0;
#if CV_SIMD128
    // One guard sample either side of the 8 chroma pairs. Start on
    // a quarter-grid boundary and handle the two borders explicitly.
    for (; x < 4; ++x) pixel(x);
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
    if (CpuHasAvx2Output())
      x = Ar0234InteriorAvx2(py, a0, a1, b0, b1, r0, r1, c0, c1, fy, y8.cols, out, tone);
#endif
    using V = cv::v_int32x4;
    using S = cv::v_int16x8;
    const auto splat = [](int v) { return cv::v_setall_s32(v); };
    const V fx(0, 1, 2, 3);
    const auto chroma16 = [](const uchar *p, const uchar *n, V *values) {
      const auto sample = [&](int offset) {
        return cv::v_reinterpret_as_s16(cv::v_load_expand(p + offset)) *
            cv::v_setall_s16(3) + cv::v_reinterpret_as_s16(cv::v_load_expand(n + offset));
      };
      const S mid = sample(0) * cv::v_setall_s16(3) - cv::v_setall_s16(16 * 128);
      S lo, hi;
      cv::v_zip(mid + sample(-1), mid + sample(1), lo, hi);
      cv::v_expand(lo, values[0], values[1]);
      cv::v_expand(hi, values[2], values[3]);
    };
    for (; x + 16 < y8.cols; x += 16) {
      V dr[4], db[4], blue[4], green[4], red[4];
      chroma16(r0 + x/2, r1 + x/2, dr);
      chroma16(c0 + x/2, c1 + x/2, db);
      int va = vertical(a0, a1, x/4), vb = vertical(b0, b1, x/4);
      for (int k = 0; k < 4; ++k) {
        const int na = vertical(a0, a1, x/4 + k + 1);
        const int nb = vertical(b0, b1, x/4 + k + 1);
        const V aa = splat(4 * va) + fx * splat(na - va);
        const V bb = splat(4 * vb) + fx * splat(nb - vb);
        const V yy = cv::v_reinterpret_as_s32(cv::v_load_expand_q(py + x + 4*k)) *
                       aa + (bb << 8) + splat(32768);
        blue[k] = (yy + splat(454 * 16) * db[k]) >> 16;
        green[k] = (yy - splat(183 * 16) * dr[k] - splat(88 * 16) * db[k]) >> 16;
        red[k] = (yy + splat(359 * 16) * dr[k]) >> 16;
        va = na;
        vb = nb;
      }
      const auto pack = [](const V *p) {
        return cv::v_pack_u(cv::v_pack(p[0], p[1]), cv::v_pack(p[2], p[3]));
      };
      auto bv = pack(blue), gv = pack(green), rv = pack(red);
      if (tone) ApplyFastBalancedTone16(bv, gv, rv, *tone);
      cv::v_store_interleave(out + 3*x, bv, gv, rv);
    }
#endif
    for (; x < y8.cols; ++x) pixel(x);
  });
}
#endif

// Render through the exact BGR backend, then encode full-range BT.601 with
// post-tone horizontal chroma averaging. 64-row tiles preserve the 2x2 and
// 4x4 kernel phase and avoid allocating a full-frame BGR/YCrCb intermediate.
inline void FusedOutputDisplayUyvy422(
    const cv::Mat &y8, const cv::Mat &a_q16, const cv::Mat &b_q16,
    const cv::Mat &cr_h, const cv::Mat &cb_h, cv::Mat &uyvy,
    const FastBalancedToneLuts *tone_luts, bool interpolate = false) {
  CV_Assert(y8.type() == CV_8UC1 && a_q16.type() == CV_16UC1 &&
            b_q16.type() == CV_16UC1 && cr_h.type() == CV_8UC1 &&
            cb_h.type() == CV_8UC1 && y8.cols >= 2 && !(y8.cols & 1));
  CV_Assert(a_q16.size() == b_q16.size() && cr_h.size() == cb_h.size() &&
            a_q16.cols >= (y8.cols + 3) / 4 && a_q16.rows > 0 &&
            cr_h.cols >= y8.cols / 2 && cr_h.rows > 0);
  uyvy.create(y8.size(), CV_8UC2);
  static thread_local cv::Mat bgr_storage, ycc_storage;
  const int tile_rows = std::min(64, y8.rows);
  bgr_storage.create(tile_rows, y8.cols, CV_8UC3);
  ycc_storage.create(tile_rows, y8.cols, CV_8UC3);
  for (int y = 0; y < y8.rows; y += tile_rows) {
    const int end = std::min(y + tile_rows, y8.rows);
    cv::Mat bgr = bgr_storage.rowRange(0, end - y);
    cv::Mat ycc = ycc_storage.rowRange(0, end - y);
    const int q0 = std::min(y >> 2, a_q16.rows - 1);
    const int q1 = std::min((end + 3) >> 2, a_q16.rows);
    const int h0 = std::min(y >> 1, cr_h.rows - 1);
    const int h1 = std::min((end + 1) >> 1, cr_h.rows);
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
    if (interpolate) {
      Ar0234DisplayRows(y8, a_q16, b_q16, cr_h, cb_h, bgr, y, tone_luts);
    } else
#else
    (void)interpolate;
#endif
    {
      FusedOutputDisplayBgr(y8.rowRange(y, end), a_q16.rowRange(q0, q1),
          b_q16.rowRange(q0, q1), cr_h.rowRange(h0, h1), cb_h.rowRange(h0, h1),
          bgr, tone_luts);
    }
    cv::cvtColor(bgr, ycc, cv::COLOR_BGR2YCrCb);
    for (int row = 0; row < end - y; ++row) {
      const uchar *src = ycc.ptr<uchar>(row);
      uchar *dst = uyvy.ptr<uchar>(y + row);
      for (int x = 0; x < y8.cols; x += 2, src += 6, dst += 4) {
        dst[0] = static_cast<uchar>((int(src[2]) + src[5] + 1) >> 1);
        dst[1] = src[0];
        dst[2] = static_cast<uchar>((int(src[1]) + src[4] + 1) >> 1);
        dst[3] = src[3];
      }
    }
  }
}

// raw_wb: white-balanced Bayer plane, or nullptr. When given (ARM fused
// demosaic path) the EA demosaic runs fused with the front-end and the
// interleaved BGR frame is never materialized; `color` is only written by
// the output kernel at the end.
inline bool FastPostDetailProfileEnabled() {
  static const bool enabled =
      std::getenv("CYPERSTEREO_ISP_PROFILE_DETAIL") != nullptr;
  return enabled;
}

inline void AddFastPostDetailProfile(int width, int height,
                                     const std::array<double, 9> &ms) {
  struct Bucket {
    std::array<double, 9> sums{};
    int count = 0;
  };
  static std::mutex mutex;
  static std::map<int, Bucket> buckets;
  std::lock_guard<std::mutex> lock(mutex);
  Bucket &bucket = buckets[(width << 16) | height];
  for (size_t i = 0; i < bucket.sums.size(); ++i) bucket.sums[i] += ms[i];
  if (++bucket.count < 300) return;
  static const char *names[9] = {
      "front",          "luma",          "chroma-front",
      "chroma-filter",  "chroma-texture", "chroma-gate",
      "reconstruct",    "blend-hue",      "output-tone"};
  std::cout << "[isp-detail] " << width << "x" << height;
  double total = 0.0;
  for (size_t i = 0; i < bucket.sums.size(); ++i) {
    const double value = bucket.sums[i] / bucket.count;
    total += value;
    std::cout << "  " << names[i] << " " << std::fixed
              << std::setprecision(2) << value;
  }
  std::cout << "  total " << total << " ms" << std::endl;
  bucket.sums.fill(0.0);
  bucket.count = 0;
}

#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
// Exact floor(value / 255) for every non-negative value used by the quarter
// chroma gate (the largest one is 255*255).  The identity avoids scalar
// integer divides while retaining C++ truncation exactly.
inline uint32x4_t FastDiv255U32Neon(const uint32x4_t value) {
  return vshrq_n_u32(
      vaddq_u32(vaddq_u32(value, vdupq_n_u32(1)),
                vshrq_n_u32(value, 8)),
      8);
}

inline int32x4_t FastClamp255S32Neon(const int32x4_t value) {
  return vminq_s32(vdupq_n_s32(255),
                   vmaxq_s32(vdupq_n_s32(0), value));
}

inline void FastLoad8U32Neon(const uchar *source, uint32x4_t &lo,
                             uint32x4_t &hi) {
  const uint16x8_t value16 = vmovl_u8(vld1_u8(source));
  lo = vmovl_u16(vget_low_u16(value16));
  hi = vmovl_u16(vget_high_u16(value16));
}

inline int16x8_t FastCenter8U8Neon(const uint8x8_t value) {
  return vreinterpretq_s16_u16(
      vsubq_u16(vmovl_u8(value), vdupq_n_u16(128)));
}

inline void FastChromaPairStats16Neon(
    const uchar *row0, const uchar *row1, int32x4_t &sum_lo,
    int32x4_t &sum_hi, uint32x4_t &abs_lo, uint32x4_t &abs_hi) {
  const uint8x16_t source0 = vld1q_u8(row0);
  const uint8x16_t source1 = vld1q_u8(row1);
  const int16x8_t value00 = FastCenter8U8Neon(vget_low_u8(source0));
  const int16x8_t value01 = FastCenter8U8Neon(vget_high_u8(source0));
  const int16x8_t value10 = FastCenter8U8Neon(vget_low_u8(source1));
  const int16x8_t value11 = FastCenter8U8Neon(vget_high_u8(source1));
  sum_lo = vaddq_s32(vpaddlq_s16(value00), vpaddlq_s16(value10));
  sum_hi = vaddq_s32(vpaddlq_s16(value01), vpaddlq_s16(value11));
  abs_lo = vaddq_u32(
      vpaddlq_u16(vreinterpretq_u16_s16(vabsq_s16(value00))),
      vpaddlq_u16(vreinterpretq_u16_s16(vabsq_s16(value10))));
  abs_hi = vaddq_u32(
      vpaddlq_u16(vreinterpretq_u16_s16(vabsq_s16(value01))),
      vpaddlq_u16(vreinterpretq_u16_s16(vabsq_s16(value11))));
}

inline void FastChromaGate4Neon(
    const int32x4_t sum_cr, const int32x4_t sum_cb,
    const uint32x4_t abs_sum, const uint32x4_t texture_source,
    const float32x4_t mean_luma, const uint32x4_t base_cr_source,
    const uint32x4_t base_cb_source, const float shadow_lo,
    const float shadow_scale, const int sat_q128, uint32x4_t &residual_q7,
    uint32x4_t &blend, uint32x4_t &hue, uint32x4_t &min_keep) {
  const int32x4_t zero32 = vdupq_n_s32(0);
  const uint32x4_t c255 = vdupq_n_u32(255);
  const uint32x4_t vector_sum = vaddq_u32(
      vreinterpretq_u32_s32(vabsq_s32(sum_cr)),
      vreinterpretq_u32_s32(vabsq_s32(sum_cb)));

  const uint32x4_t texture = vreinterpretq_u32_s32(FastClamp255S32Neon(
      vsubq_s32(vreinterpretq_s32_u32(vmulq_n_u32(texture_source, 30)),
                vdupq_n_s32(195))));
  const float32x4_t shade_float = vmulq_f32(
      vsubq_f32(mean_luma, vdupq_n_f32(shadow_lo)),
      vdupq_n_f32(shadow_scale));
  const uint32x4_t shade = vreinterpretq_u32_s32(
      FastClamp255S32Neon(vcvtq_s32_f32(shade_float)));

  const int32x4_t base_cr = vsubq_s32(
      vreinterpretq_s32_u32(base_cr_source), vdupq_n_s32(128));
  const int32x4_t base_cb = vsubq_s32(
      vreinterpretq_s32_u32(base_cb_source), vdupq_n_s32(128));
  const int32x4_t base_chroma = vaddq_s32(vabsq_s32(base_cr),
                                           vabsq_s32(base_cb));
  const uint32x4_t protect_delta = vreinterpretq_u32_s32(vminq_s32(
      vdupq_n_s32(18),
      vmaxq_s32(zero32, vsubq_s32(base_chroma, vdupq_n_s32(10)))));
  // floor(delta*255/18), delta in [0,18].  This reciprocal is exact for all
  // nineteen possible inputs (the same identity as the AVX2 path).
  const uint32x4_t protect =
      vshrq_n_u32(vmulq_n_u32(protect_delta, 928455), 16);

  uint32x4_t residual_keep = FastDiv255U32Neon(
      vmulq_u32(shade, vsubq_u32(c255, texture)));
  const uint32x4_t local_chroma =
      vshrq_n_u32(vaddq_u32(vector_sum, vdupq_n_u32(2)), 2);
  const uint32x4_t local_delta = vreinterpretq_u32_s32(vminq_s32(
      vdupq_n_s32(16),
      vmaxq_s32(zero32,
                vsubq_s32(vreinterpretq_s32_u32(local_chroma),
                          vdupq_n_s32(4)))));
  uint32x4_t local_protect =
      vshrq_n_u32(vmulq_n_u32(local_delta, 255), 4);
  const uint32x4_t adjusted_local =
      FastDiv255U32Neon(vmulq_u32(local_protect, protect));
  local_protect = vbslq_u32(vcgtq_u32(texture, vdupq_n_u32(0)),
                            adjusted_local, local_protect);
  const uint32x4_t coherent = vcgeq_u32(
      vshlq_n_u32(vector_sum, 2), vmulq_n_u32(abs_sum, 3));
  local_protect = vandq_u32(local_protect, coherent);
  residual_keep = vmaxq_u32(residual_keep, local_protect);
  const uint32x4_t color_protect = vmaxq_u32(protect, local_protect);

  residual_q7 = vminq_u32(
      c255, FastDiv255U32Neon(
                vmulq_u32(residual_keep,
                          vdupq_n_u32(static_cast<unsigned>(sat_q128)))));
  const uint32x4_t base_blend = vsubq_u32(
      vdupq_n_u32(144),
      FastDiv255U32Neon(vmulq_n_u32(color_protect, 104)));
  const uint32x4_t texture_blend = FastDiv255U32Neon(
      vmulq_u32(texture, vsubq_u32(c255, protect)));
  blend = vmaxq_u32(base_blend, texture_blend);
  hue = color_protect;
  min_keep = FastDiv255U32Neon(vmulq_n_u32(protect, 216));
}

inline void FastStoreGate8Neon(uchar *destination, const uint32x4_t lo,
                               const uint32x4_t hi) {
  vst1_u8(destination,
          vmovn_u16(vcombine_u16(vmovn_u32(lo), vmovn_u32(hi))));
}

// Evaluate eight quarter cells (a 16x2 block of half-resolution Cr/Cb) and
// emit all four gate maps in one NEON pass.
inline void FastChromaGate8Neon(
    const uchar *src_cr0, const uchar *src_cr1, const uchar *src_cb0,
    const uchar *src_cb1, const uchar *texture, const float *mean_luma,
    const uchar *base_cr, const uchar *base_cb, const float shadow_lo,
    const float shadow_scale, const int sat_q128, uchar *residual_q7,
    uchar *blend, uchar *hue, uchar *min_keep) {
  int32x4_t sum_cr_lo, sum_cr_hi, sum_cb_lo, sum_cb_hi;
  uint32x4_t abs_cr_lo, abs_cr_hi, abs_cb_lo, abs_cb_hi;
  FastChromaPairStats16Neon(src_cr0, src_cr1, sum_cr_lo, sum_cr_hi,
                            abs_cr_lo, abs_cr_hi);
  FastChromaPairStats16Neon(src_cb0, src_cb1, sum_cb_lo, sum_cb_hi,
                            abs_cb_lo, abs_cb_hi);
  uint32x4_t texture_lo, texture_hi, base_cr_lo, base_cr_hi;
  uint32x4_t base_cb_lo, base_cb_hi;
  FastLoad8U32Neon(texture, texture_lo, texture_hi);
  FastLoad8U32Neon(base_cr, base_cr_lo, base_cr_hi);
  FastLoad8U32Neon(base_cb, base_cb_lo, base_cb_hi);
  uint32x4_t residual_lo, residual_hi, blend_lo, blend_hi;
  uint32x4_t hue_lo, hue_hi, min_lo, min_hi;
  FastChromaGate4Neon(
      sum_cr_lo, sum_cb_lo, vaddq_u32(abs_cr_lo, abs_cb_lo), texture_lo,
      vld1q_f32(mean_luma), base_cr_lo, base_cb_lo, shadow_lo, shadow_scale,
      sat_q128, residual_lo, blend_lo, hue_lo, min_lo);
  FastChromaGate4Neon(
      sum_cr_hi, sum_cb_hi, vaddq_u32(abs_cr_hi, abs_cb_hi), texture_hi,
      vld1q_f32(mean_luma + 4), base_cr_hi, base_cb_hi, shadow_lo,
      shadow_scale, sat_q128, residual_hi, blend_hi, hue_hi, min_hi);
  FastStoreGate8Neon(residual_q7, residual_lo, residual_hi);
  FastStoreGate8Neon(blend, blend_lo, blend_hi);
  FastStoreGate8Neon(hue, hue_lo, hue_hi);
  FastStoreGate8Neon(min_keep, min_lo, min_hi);
}

// Eight-lane counterpart of the u32 gate above. Every integer quantity in
// the quarter-grid gate is bounded by 16 bits: the largest source statistic
// is abs_sum<=1024, and every divided product is at most 255*255=65025.
// Keeping all eight cells together avoids splitting the gate into two
// four-lane u32 chains. The float shadow conversion is intentionally left in
// the same order as the established implementation.
inline uint16x8_t FastDiv255U16Neon(const uint16x8_t value) {
  // Exact floor(value/255) for value<=65025. The intermediate is <=65280.
  return vshrq_n_u16(
      vaddq_u16(vaddq_u16(value, vdupq_n_u16(1)),
                vshrq_n_u16(value, 8)),
      8);
}

inline void FastChromaPairStats8U16Neon(
    const uchar *row0, const uchar *row1, int16x8_t &sum,
    uint16x8_t &abs_sum) {
  // XOR 0x80 is the two's-complement representation of u8-128. VPADDL then
  // evaluates each horizontal pair directly, before the two rows are added.
  const int8x16_t centered0 = vreinterpretq_s8_u8(
      veorq_u8(vld1q_u8(row0), vdupq_n_u8(128)));
  const int8x16_t centered1 = vreinterpretq_s8_u8(
      veorq_u8(vld1q_u8(row1), vdupq_n_u8(128)));
  sum = vaddq_s16(vpaddlq_s8(centered0), vpaddlq_s8(centered1));

  // ABS.S8 leaves -128 as bit pattern 0x80. Reinterpreting that lane as u8
  // therefore recovers the required magnitude 128 exactly.
  const uint8x16_t magnitude0 =
      vreinterpretq_u8_s8(vabsq_s8(centered0));
  const uint8x16_t magnitude1 =
      vreinterpretq_u8_s8(vabsq_s8(centered1));
  abs_sum =
      vaddq_u16(vpaddlq_u8(magnitude0), vpaddlq_u8(magnitude1));
}

// Eight-cell counterpart of FastFlatChromaCell.
inline void FastFlatChroma8U16Neon(
    const int16x8_t sum_cr, const int16x8_t sum_cb, const uint8x8_t base_cr,
    const uint8x8_t base_cb, uint16x8_t &keep, uint16x8_t &blend,
    uint16x8_t &hue) {
  const int8x8_t center8 = vdup_n_s8(static_cast<int8_t>(-128));
  const int16x8_t base_cr4 = vshll_n_s8(
      veor_s8(vreinterpret_s8_u8(base_cr), center8), 2);
  const int16x8_t base_cb4 = vshll_n_s8(
      veor_s8(vreinterpret_s8_u8(base_cb), center8), 2);
  const uint16x8_t departure = vshrq_n_u16(
      vaddq_u16(
          vaddq_u16(vreinterpretq_u16_s16(
                        vabsq_s16(vsubq_s16(sum_cr, base_cr4))),
                    vreinterpretq_u16_s16(
                        vabsq_s16(vsubq_s16(sum_cb, base_cb4)))),
          vdupq_n_u16(2)),
      2);
  const uint16x8_t c255 = vdupq_n_u16(255);
  const uint16x8_t flat_delta = vminq_u16(
      vdupq_n_u16(9), vqsubq_u16(vdupq_n_u16(14), departure));
  const uint16x8_t flat = vshrq_n_u16(vmulq_n_u16(flat_delta, 3627), 7);
  keep = FastDiv255U16Neon(vmulq_u16(
      keep, vsubq_u16(c255, vshrq_n_u16(vmulq_n_u16(flat, 3), 2))));
  blend = vaddq_u16(
      blend, FastDiv255U16Neon(vmulq_u16(
                 vqsubq_u16(vdupq_n_u16(224), blend), flat)));
  hue = vbicq_u16(hue, vcgtq_u16(flat, vdupq_n_u16(127)));
  const uint16x8_t detail_delta = vminq_u16(
      vdupq_n_u16(12), vqsubq_u16(departure, vdupq_n_u16(12)));
  const uint16x8_t detail =
      vshrq_n_u16(vmulq_n_u16(detail_delta, 2720), 7);
  blend = FastDiv255U16Neon(vmulq_u16(blend, vsubq_u16(c255, detail)));
}

inline void FastChromaGate8U16Neon(
    const uchar *src_cr0, const uchar *src_cr1, const uchar *src_cb0,
    const uchar *src_cb1, const uchar *texture_source,
    const float *mean_luma, const uchar *base_cr_source,
    const uchar *base_cb_source, const float shadow_lo,
    const float shadow_scale, const int sat_q128, const bool flat_chroma,
    uchar *residual_q7, uchar *blend, uchar *hue, uchar *min_keep) {
  int16x8_t sum_cr, sum_cb;
  uint16x8_t abs_cr, abs_cb;
  FastChromaPairStats8U16Neon(src_cr0, src_cr1, sum_cr, abs_cr);
  FastChromaPairStats8U16Neon(src_cb0, src_cb1, sum_cb, abs_cb);
  const uint16x8_t vector_sum = vaddq_u16(
      vreinterpretq_u16_s16(vabsq_s16(sum_cr)),
      vreinterpretq_u16_s16(vabsq_s16(sum_cb)));
  const uint16x8_t abs_sum = vaddq_u16(abs_cr, abs_cb);

  const uint16x8_t texture16 = vmovl_u8(vld1_u8(texture_source));
  const int16x8_t texture_signed = vsubq_s16(
      vreinterpretq_s16_u16(vmulq_n_u16(texture16, 30)),
      vdupq_n_s16(195));
  const uint16x8_t texture = vreinterpretq_u16_s16(vminq_s16(
      vdupq_n_s16(255),
      vmaxq_s16(vdupq_n_s16(0), texture_signed)));

  const auto shade4 = [&](const float32x4_t mean) {
    const float32x4_t value = vmulq_f32(
        vsubq_f32(mean, vdupq_n_f32(shadow_lo)),
        vdupq_n_f32(shadow_scale));
    return vqmovun_s32(FastClamp255S32Neon(vcvtq_s32_f32(value)));
  };
  const uint16x8_t shade = vcombine_u16(
      shade4(vld1q_f32(mean_luma)), shade4(vld1q_f32(mean_luma + 4)));

  const uint8x8_t center8 = vdup_n_u8(128);
  const uint8x8_t base_cr = vld1_u8(base_cr_source);
  const uint8x8_t base_cb = vld1_u8(base_cb_source);
  const uint16x8_t base_chroma =
      vaddl_u8(vabd_u8(base_cr, center8), vabd_u8(base_cb, center8));
  const uint16x8_t protect_delta = vminq_u16(
      vdupq_n_u16(18), vqsubq_u16(base_chroma, vdupq_n_u16(10)));
  // For delta in [0,18], floor(delta*255/18) == (delta*907)>>6.
  const uint16x8_t protect =
      vshrq_n_u16(vmulq_n_u16(protect_delta, 907), 6);
  const uint16x8_t c255 = vdupq_n_u16(255);

  uint16x8_t residual_keep = FastDiv255U16Neon(
      vmulq_u16(shade, vsubq_u16(c255, texture)));
  const uint16x8_t local_chroma =
      vshrq_n_u16(vaddq_u16(vector_sum, vdupq_n_u16(2)), 2);
  const uint16x8_t local_delta = vminq_u16(
      vdupq_n_u16(16), vqsubq_u16(local_chroma, vdupq_n_u16(4)));
  uint16x8_t local_protect =
      vshrq_n_u16(vmulq_n_u16(local_delta, 255), 4);
  const uint16x8_t adjusted_local =
      FastDiv255U16Neon(vmulq_u16(local_protect, protect));
  local_protect = vbslq_u16(vcgtq_u16(texture, vdupq_n_u16(0)),
                            adjusted_local, local_protect);
  const uint16x8_t coherent = vcgeq_u16(
      vshlq_n_u16(vector_sum, 2), vmulq_n_u16(abs_sum, 3));
  local_protect = vandq_u16(local_protect, coherent);
  residual_keep = vmaxq_u16(residual_keep, local_protect);
  const uint16x8_t color_protect = vmaxq_u16(protect, local_protect);

  uint16x8_t residual = FastDiv255U16Neon(vmulq_n_u16(
      residual_keep, static_cast<uint16_t>(sat_q128)));
  const uint16x8_t base_blend = vsubq_u16(
      vdupq_n_u16(144),
      FastDiv255U16Neon(vmulq_n_u16(color_protect, 104)));
  const uint16x8_t texture_blend = FastDiv255U16Neon(
      vmulq_u16(texture, vsubq_u16(c255, protect)));
  uint16x8_t blend_value = vmaxq_u16(base_blend, texture_blend);
  uint16x8_t hue_value = color_protect;
  if (flat_chroma) {
    FastFlatChroma8U16Neon(sum_cr, sum_cb, base_cr, base_cb, residual,
                           blend_value, hue_value);
  }

  vst1_u8(residual_q7, vmovn_u16(residual));
  vst1_u8(blend, vmovn_u16(blend_value));
  vst1_u8(hue, vmovn_u16(hue_value));
  vst1_u8(min_keep, vmovn_u16(
      FastDiv255U16Neon(vmulq_n_u16(protect, 216))));
}

inline uint8x16_t FastRepeatEach2U8Neon(const uint8x8_t value) {
  const uint8x8x2_t repeated = vzip_u8(value, value);
  return vcombine_u8(repeated.val[0], repeated.val[1]);
}

inline int16x8_t FastBlendChroma8Neon(const uint16x8_t source,
                                      const uint16x8_t filtered,
                                      const uint16x8_t alpha) {
  const int16x8_t source_s = vreinterpretq_s16_u16(source);
  const int16x8_t delta = vreinterpretq_s16_u16(vsubq_u16(filtered, source));
  const uint16x8_t magnitude =
      vreinterpretq_u16_s16(vabsq_s16(delta));
  const uint16x8_t rounded = vshrq_n_u16(
      vaddq_u16(vmulq_u16(magnitude, alpha), vdupq_n_u16(128)), 8);
  const int16x8_t sign = vshrq_n_s16(delta, 15);
  const int16x8_t signed_rounded = vsubq_s16(
      vreinterpretq_s16_u16(
          veorq_u16(rounded, vreinterpretq_u16_s16(sign))),
      sign);
  return vaddq_s16(source_s, signed_rounded);
}

inline uint16x8_t FastHueViolations8Neon(
    const int16x8_t cr0, const int16x8_t cb0, const int16x8_t cr1,
    const int16x8_t cb1, const uint16x8_t active,
    const uint16x8_t low_mag) {
  const int32x4_t dot_lo = vmlal_s16(
      vmull_s16(vget_low_s16(cr0), vget_low_s16(cr1)),
      vget_low_s16(cb0), vget_low_s16(cb1));
  const int32x4_t dot_hi = vmlal_s16(
      vmull_s16(vget_high_s16(cr0), vget_high_s16(cr1)),
      vget_high_s16(cb0), vget_high_s16(cb1));
  const int32x4_t cross_lo = vabsq_s32(vsubq_s32(
      vmull_s16(vget_low_s16(cr0), vget_low_s16(cb1)),
      vmull_s16(vget_low_s16(cb0), vget_low_s16(cr1))));
  const int32x4_t cross_hi = vabsq_s32(vsubq_s32(
      vmull_s16(vget_high_s16(cr0), vget_high_s16(cb1)),
      vmull_s16(vget_high_s16(cb0), vget_high_s16(cr1))));
  uint32x4_t bad_lo = vorrq_u32(
      vcleq_s32(dot_lo, vdupq_n_s32(0)),
      vcgtq_s32(vshlq_n_s32(cross_lo, 8), vmulq_n_s32(dot_lo, 9)));
  uint32x4_t bad_hi = vorrq_u32(
      vcleq_s32(dot_hi, vdupq_n_s32(0)),
      vcgtq_s32(vshlq_n_s32(cross_hi, 8), vmulq_n_s32(dot_hi, 9)));
  const int16x8_t low_s = vreinterpretq_s16_u16(low_mag);
  const int16x8_t active_s = vreinterpretq_s16_u16(active);
  bad_lo = vandq_u32(
      vorrq_u32(bad_lo, vreinterpretq_u32_s32(vmovl_s16(
                              vget_low_s16(low_s)))),
      vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(active_s))));
  bad_hi = vandq_u32(
      vorrq_u32(bad_hi, vreinterpretq_u32_s32(vmovl_s16(
                              vget_high_s16(low_s)))),
      vreinterpretq_u32_s32(vmovl_s16(vget_high_s16(active_s))));
  return vcombine_u16(vmovn_u32(bad_lo), vmovn_u32(bad_hi));
}

// For d=1..256 this produces exactly (32768+d/2)/d.  There is no half-way
// quotient in this divisor range, and binary32 division error is far below
// the nearest quotient boundary; an exhaustive host-side check guards the
// identity in the accompanying validation program.
inline void FastHueReciprocal8Neon(const uint16x8_t divisor,
                                   uint32x4_t &reciprocal_lo,
                                   uint32x4_t &reciprocal_hi) {
  const uint16x8_t safe_divisor = vmaxq_u16(divisor, vdupq_n_u16(1));
  const uint32x4_t divisor_lo = vmovl_u16(vget_low_u16(safe_divisor));
  const uint32x4_t divisor_hi = vmovl_u16(vget_high_u16(safe_divisor));
  const float32x4_t numerator = vdupq_n_f32(32768.0f);
  const float32x4_t half = vdupq_n_f32(0.5f);
  reciprocal_lo = vcvtq_u32_f32(vaddq_f32(
      vdivq_f32(numerator, vcvtq_f32_u32(divisor_lo)), half));
  reciprocal_hi = vcvtq_u32_f32(vaddq_f32(
      vdivq_f32(numerator, vcvtq_f32_u32(divisor_hi)), half));
}

inline int16x8_t FastScaleHue8Neon(const int16x8_t value,
                                   const uint16x8_t target,
                                   const uint32x4_t reciprocal_lo,
                                   const uint32x4_t reciprocal_hi) {
  const uint16x8_t magnitude =
      vreinterpretq_u16_s16(vabsq_s16(value));
  uint32x4_t scaled_lo = vmull_u16(vget_low_u16(magnitude),
                                    vget_low_u16(target));
  uint32x4_t scaled_hi = vmull_u16(vget_high_u16(magnitude),
                                    vget_high_u16(target));
  scaled_lo = vshrq_n_u32(
      vaddq_u32(vmulq_u32(scaled_lo, reciprocal_lo),
                vdupq_n_u32(16384)),
      15);
  scaled_hi = vshrq_n_u32(
      vaddq_u32(vmulq_u32(scaled_hi, reciprocal_hi),
                vdupq_n_u32(16384)),
      15);
  int32x4_t signed_lo = vreinterpretq_s32_u32(scaled_lo);
  int32x4_t signed_hi = vreinterpretq_s32_u32(scaled_hi);
  signed_lo = vbslq_s32(
      vcltq_s32(vmovl_s16(vget_low_s16(value)), vdupq_n_s32(0)),
      vnegq_s32(signed_lo), signed_lo);
  signed_hi = vbslq_s32(
      vcltq_s32(vmovl_s16(vget_high_s16(value)), vdupq_n_s32(0)),
      vnegq_s32(signed_hi), signed_hi);
  return vcombine_s16(vmovn_s32(signed_lo), vmovn_s32(signed_hi));
}

inline void FastBlendHue16Neon(
    const uchar *source_cr, const uchar *source_cb,
    const uchar *filtered_cr, const uchar *filtered_cb,
    const uchar *blend_q8, const uchar *hue_active,
    const uchar *hue_min_keep, const bool apply_hue, uchar *output_cr,
    uchar *output_cb) {
  const uint8x16_t alpha8 = FastRepeatEach2U8Neon(vld1_u8(blend_q8));
  const uint16x8_t alpha_lo = vmovl_u8(vget_low_u8(alpha8));
  const uint16x8_t alpha_hi = vmovl_u8(vget_high_u8(alpha8));
  const uint8x16_t source_cr8 = vld1q_u8(source_cr);
  const uint8x16_t source_cb8 = vld1q_u8(source_cb);
  const uint8x16_t filtered_cr8 = vld1q_u8(filtered_cr);
  const uint8x16_t filtered_cb8 = vld1q_u8(filtered_cb);
  const uint16x8_t source_cr_lo = vmovl_u8(vget_low_u8(source_cr8));
  const uint16x8_t source_cr_hi = vmovl_u8(vget_high_u8(source_cr8));
  const uint16x8_t source_cb_lo = vmovl_u8(vget_low_u8(source_cb8));
  const uint16x8_t source_cb_hi = vmovl_u8(vget_high_u8(source_cb8));
  int16x8_t cr_out_lo = FastBlendChroma8Neon(
      source_cr_lo, vmovl_u8(vget_low_u8(filtered_cr8)), alpha_lo);
  int16x8_t cr_out_hi = FastBlendChroma8Neon(
      source_cr_hi, vmovl_u8(vget_high_u8(filtered_cr8)), alpha_hi);
  int16x8_t cb_out_lo = FastBlendChroma8Neon(
      source_cb_lo, vmovl_u8(vget_low_u8(filtered_cb8)), alpha_lo);
  int16x8_t cb_out_hi = FastBlendChroma8Neon(
      source_cb_hi, vmovl_u8(vget_high_u8(filtered_cb8)), alpha_hi);

  if (apply_hue) {
    const uint8x8_t active_q = vld1_u8(hue_active);
    if (vget_lane_u64(vreinterpret_u64_u8(active_q), 0) != 0) {
      const uint8x16_t active8 = FastRepeatEach2U8Neon(active_q);
      const uint8x16_t min_keep8 =
          FastRepeatEach2U8Neon(vld1_u8(hue_min_keep));
      const int16x8_t center = vdupq_n_s16(128);
      const int16x8_t cr0_lo =
          vsubq_s16(vreinterpretq_s16_u16(source_cr_lo), center);
      const int16x8_t cr0_hi =
          vsubq_s16(vreinterpretq_s16_u16(source_cr_hi), center);
      const int16x8_t cb0_lo =
          vsubq_s16(vreinterpretq_s16_u16(source_cb_lo), center);
      const int16x8_t cb0_hi =
          vsubq_s16(vreinterpretq_s16_u16(source_cb_hi), center);
      int16x8_t cr1_lo = vsubq_s16(cr_out_lo, center);
      int16x8_t cr1_hi = vsubq_s16(cr_out_hi, center);
      int16x8_t cb1_lo = vsubq_s16(cb_out_lo, center);
      int16x8_t cb1_hi = vsubq_s16(cb_out_hi, center);
      const uint16x8_t mag0_lo = vaddq_u16(
          vreinterpretq_u16_s16(vabsq_s16(cr0_lo)),
          vreinterpretq_u16_s16(vabsq_s16(cb0_lo)));
      const uint16x8_t mag0_hi = vaddq_u16(
          vreinterpretq_u16_s16(vabsq_s16(cr0_hi)),
          vreinterpretq_u16_s16(vabsq_s16(cb0_hi)));
      const uint16x8_t mag1_lo = vaddq_u16(
          vreinterpretq_u16_s16(vabsq_s16(cr1_lo)),
          vreinterpretq_u16_s16(vabsq_s16(cb1_lo)));
      const uint16x8_t mag1_hi = vaddq_u16(
          vreinterpretq_u16_s16(vabsq_s16(cr1_hi)),
          vreinterpretq_u16_s16(vabsq_s16(cb1_hi)));
      const uint16x8_t active_lo = vandq_u16(
          vcgtq_u16(vmovl_u8(vget_low_u8(active8)), vdupq_n_u16(0)),
          vcgtq_u16(mag0_lo, vdupq_n_u16(7)));
      const uint16x8_t active_hi = vandq_u16(
          vcgtq_u16(vmovl_u8(vget_high_u8(active8)), vdupq_n_u16(0)),
          vcgtq_u16(mag0_hi, vdupq_n_u16(7)));
      const uint16x8_t min_lo = vshrq_n_u16(
          vaddq_u16(
              vmulq_u16(mag0_lo, vmovl_u8(vget_low_u8(min_keep8))),
              vdupq_n_u16(128)),
          8);
      const uint16x8_t min_hi = vshrq_n_u16(
          vaddq_u16(
              vmulq_u16(mag0_hi, vmovl_u8(vget_high_u8(min_keep8))),
              vdupq_n_u16(128)),
          8);
      const uint16x8_t violation_lo = FastHueViolations8Neon(
          cr0_lo, cb0_lo, cr1_lo, cb1_lo, active_lo,
          vcgtq_u16(min_lo, mag1_lo));
      const uint16x8_t violation_hi = FastHueViolations8Neon(
          cr0_hi, cb0_hi, cr1_hi, cb1_hi, active_hi,
          vcgtq_u16(min_hi, mag1_hi));
      const uint64x2_t violations = vreinterpretq_u64_u16(
          vorrq_u16(violation_lo, violation_hi));
      if ((vgetq_lane_u64(violations, 0) |
           vgetq_lane_u64(violations, 1)) != 0) {
        uint32x4_t reciprocal_lo0, reciprocal_lo1;
        uint32x4_t reciprocal_hi0, reciprocal_hi1;
        FastHueReciprocal8Neon(mag0_lo, reciprocal_lo0, reciprocal_lo1);
        FastHueReciprocal8Neon(mag0_hi, reciprocal_hi0, reciprocal_hi1);
        const uint16x8_t target_lo = vmaxq_u16(mag1_lo, min_lo);
        const uint16x8_t target_hi = vmaxq_u16(mag1_hi, min_hi);
        int16x8_t scaled_cr_lo = FastScaleHue8Neon(
            cr0_lo, target_lo, reciprocal_lo0, reciprocal_lo1);
        int16x8_t scaled_cr_hi = FastScaleHue8Neon(
            cr0_hi, target_hi, reciprocal_hi0, reciprocal_hi1);
        int16x8_t scaled_cb_lo = FastScaleHue8Neon(
            cb0_lo, target_lo, reciprocal_lo0, reciprocal_lo1);
        int16x8_t scaled_cb_hi = FastScaleHue8Neon(
            cb0_hi, target_hi, reciprocal_hi0, reciprocal_hi1);
        const int16x8_t min_chroma = vdupq_n_s16(-128);
        const int16x8_t max_chroma = vdupq_n_s16(127);
        scaled_cr_lo = vmaxq_s16(
            min_chroma, vminq_s16(max_chroma, scaled_cr_lo));
        scaled_cr_hi = vmaxq_s16(
            min_chroma, vminq_s16(max_chroma, scaled_cr_hi));
        scaled_cb_lo = vmaxq_s16(
            min_chroma, vminq_s16(max_chroma, scaled_cb_lo));
        scaled_cb_hi = vmaxq_s16(
            min_chroma, vminq_s16(max_chroma, scaled_cb_hi));
        cr1_lo = vbslq_s16(violation_lo, scaled_cr_lo, cr1_lo);
        cr1_hi = vbslq_s16(violation_hi, scaled_cr_hi, cr1_hi);
        cb1_lo = vbslq_s16(violation_lo, scaled_cb_lo, cb1_lo);
        cb1_hi = vbslq_s16(violation_hi, scaled_cb_hi, cb1_hi);
        cr_out_lo = vaddq_s16(cr1_lo, center);
        cr_out_hi = vaddq_s16(cr1_hi, center);
        cb_out_lo = vaddq_s16(cb1_lo, center);
        cb_out_hi = vaddq_s16(cb1_hi, center);
      }
    }
  }
  vst1q_u8(output_cr, vcombine_u8(vqmovun_s16(cr_out_lo),
                                   vqmovun_s16(cr_out_hi)));
  vst1q_u8(output_cb, vcombine_u8(vqmovun_s16(cb_out_lo),
                                   vqmovun_s16(cb_out_hi)));
}

// Standalone reconstruct / blend row kernels (default on; =1 restores the
// per-block helpers above, which are byte-identical).
inline bool FastNeonTailRowsEnabled() {
  static const bool enabled =
      !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_NEON_TAIL_ROWS");
  return enabled;
}

// Eight bytes from p, each doubled: [p0 p0 p1 p1 .. p7 p7].
inline uint8x16_t FastNeonLoadRepeat2(const uchar *p) {
#if defined(__clang__)
  const uint8x8_t n = vld1_u8(p);
  const uint8x8x2_t z = vzip_u8(n, n);
  return vcombine_u8(z.val[0], z.val[1]);
#else
  const uint8x16_t q = vcombine_u8(vld1_u8(p), vdup_n_u8(0));
  uint8x16_t r;
  __asm__("zip1 %0.16b, %1.16b, %1.16b" : "=w"(r) : "w"(q));
  return r;
#endif
}

// Round half away from zero of x / 128 for both halves, narrowed:
// (x + (x >> 31) + 64) >> 7.
inline int16x8_t FastNeonRoundAway7Pair(int32x4_t lo, int32x4_t hi) {
#if defined(__clang__)
  lo = vaddq_s32(lo, vshrq_n_s32(lo, 31));
  hi = vaddq_s32(hi, vshrq_n_s32(hi, 31));
  return vcombine_s16(vrshrn_n_s32(lo, 7), vrshrn_n_s32(hi, 7));
#else
  int16x8_t r;
  __asm__("ssra %1.4s, %1.4s, #31\n\tssra %2.4s, %2.4s, #31\n\t"
          "rshrn %0.4h, %1.4s, #7\n\trshrn2 %0.8h, %2.4s, #7"
          : "=&w"(r), "+w"(lo), "+w"(hi));
  return r;
#endif
}

inline int32x4_t FastNeonAddwLo(int32x4_t acc, uint16x8_t v) {
#if defined(__clang__)
  return vreinterpretq_s32_u32(
      vaddw_u16(vreinterpretq_u32_s32(acc), vget_low_u16(v)));
#else
  int32x4_t r;
  __asm__("uaddw %0.4s, %1.4s, %2.4h" : "=w"(r) : "w"(acc), "w"(v));
  return r;
#endif
}

// FastReconstructChroma16Neon for one row pair of one plane, 16-aligned
// part; returns the first unprocessed column. The same integer delta is
// regrouped per quarter cell:
//   (base - 128) * bq7 + (v - base) * keep
//     = [base * (bq7 - keep) - 128 * bq7] + v * keep,
// so each pixel costs one u8 x u8 multiply and a widening add.
static __attribute__((noinline)) int FastReconstructRowPairNeon(
    const uchar *__restrict base_q, const uchar *__restrict keep_q,
    uchar *__restrict row0, uchar *__restrict row1, int width,
    int base_q7) {
  const int16x8_t bq7 = vdupq_n_s16(static_cast<int16_t>(base_q7));
  const int32x4_t offset = vdupq_n_s32(-128 * base_q7);
  const int16x8_t c128 = vdupq_n_s16(128);
  int x = 0;
  for (; x + 16 <= width; x += 16) {
    const int xq = x >> 1;
    const uint8x16_t base16 = FastNeonLoadRepeat2(base_q + xq);
    const uint8x16_t keep16 = FastNeonLoadRepeat2(keep_q + xq);
    const int16x8_t base_lo =
        vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(base16)));
    const int16x8_t base_hi = vreinterpretq_s16_u16(vmovl_high_u8(base16));
    const int16x8_t gain_lo = vsubq_s16(
        bq7, vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(keep16))));
    const int16x8_t gain_hi =
        vsubq_s16(bq7, vreinterpretq_s16_u16(vmovl_high_u8(keep16)));
    const int32x4_t c0 =
        vmlal_s16(offset, vget_low_s16(base_lo), vget_low_s16(gain_lo));
    const int32x4_t c1 = vmlal_high_s16(offset, base_lo, gain_lo);
    const int32x4_t c2 =
        vmlal_s16(offset, vget_low_s16(base_hi), vget_low_s16(gain_hi));
    const int32x4_t c3 = vmlal_high_s16(offset, base_hi, gain_hi);
    const auto row = [&](uchar *pv) {
      const uint8x16_t v = vld1q_u8(pv + x);
      const uint16x8_t p_lo = FastNeonUmullLo(v, keep16);
      const uint16x8_t p_hi = vmull_high_u8(v, keep16);
      const int16x8_t r_lo = FastNeonRoundAway7Pair(
          FastNeonAddwLo(c0, p_lo),
          vreinterpretq_s32_u32(
              vaddw_high_u16(vreinterpretq_u32_s32(c1), p_lo)));
      const int16x8_t r_hi = FastNeonRoundAway7Pair(
          FastNeonAddwLo(c2, p_hi),
          vreinterpretq_s32_u32(
              vaddw_high_u16(vreinterpretq_u32_s32(c3), p_hi)));
      vst1q_u8(pv + x, FastNeonQmovunPair(vaddq_s16(r_lo, c128),
                                          vaddq_s16(r_hi, c128)));
    };
    row(row0);
    row(row1);
  }
  return x;
}

// out = s + sign(f - s) * ((|f - s| * alpha + 128) >> 8) in u8, exactly
// FastBlendChroma8Neon: the step never passes f, so s +/- m cannot wrap.
inline uint8x16_t FastNeonBlendU8(uint8x16_t s, uint8x16_t f, uint8x16_t a) {
  const uint8x16_t d = vabdq_u8(f, s);
#if defined(__clang__)
  const uint8x16_t m = vrshrn_high_n_u16(
      vrshrn_n_u16(vmull_u8(vget_low_u8(d), vget_low_u8(a)), 8),
      vmull_high_u8(d, a), 8);
#else
  uint8x16_t m;
  __asm__("umull %0.8h, %1.8b, %2.8b" : "=&w"(m) : "w"(d), "w"(a));
  const uint16x8_t p_hi = vmull_high_u8(d, a);
  __asm__("rshrn %0.8b, %0.8h, #8\n\trshrn2 %0.16b, %1.8h, #8"
          : "+w"(m)
          : "w"(p_hi));
#endif
  return vbslq_u8(vcgtq_u8(f, s), vaddq_u8(s, m), vsubq_u8(s, m));
}

// The blend_row NEON loop for the 16-aligned part of one half-grid row;
// returns the first unprocessed column. Blocks with any hue-active cell go
// through FastBlendHue16Neon unchanged; the rest blend in u8.
static __attribute__((noinline)) int FastBlendRowNeon(
    const uchar *__restrict src_cr, const uchar *__restrict src_cb,
    uchar *__restrict dst_cr, uchar *__restrict dst_cb,
    const uchar *__restrict blend_q8, const uchar *__restrict hue_active,
    const uchar *__restrict hue_min_keep, bool apply_hue, int width) {
  int x = 0;
  for (; x + 16 <= width; x += 16) {
    const int xq = x >> 1;
    if (apply_hue &&
        vget_lane_u64(vreinterpret_u64_u8(vld1_u8(hue_active + xq)), 0) !=
            0) {
      FastBlendHue16Neon(src_cr + x, src_cb + x, dst_cr + x, dst_cb + x,
                         blend_q8 + xq, hue_active + xq, hue_min_keep + xq,
                         true, dst_cr + x, dst_cb + x);
      continue;
    }
    const uint8x16_t alpha = FastNeonLoadRepeat2(blend_q8 + xq);
    vst1q_u8(dst_cr + x,
             FastNeonBlendU8(vld1q_u8(src_cr + x), vld1q_u8(dst_cr + x),
                             alpha));
    vst1q_u8(dst_cb + x,
             FastNeonBlendU8(vld1q_u8(src_cb + x), vld1q_u8(dst_cb + x),
                             alpha));
  }
  return x;
}

// FastReconstructRowPairNeon for a single row, written to `dst` instead of
// in place, followed by the scalar reference for any right tail.
static __attribute__((noinline)) void FastReconstructRowNeon(
    const uchar *__restrict src, uchar *__restrict dst,
    const uchar *__restrict base_q, const uchar *__restrict keep_q,
    int width, int quarter_width, int base_q7) {
  const int16x8_t bq7 = vdupq_n_s16(static_cast<int16_t>(base_q7));
  const int32x4_t offset = vdupq_n_s32(-128 * base_q7);
  const int16x8_t c128 = vdupq_n_s16(128);
  int x = 0;
  for (; x + 16 <= width; x += 16) {
    const int xq = x >> 1;
    const uint8x16_t base16 = FastNeonLoadRepeat2(base_q + xq);
    const uint8x16_t keep16 = FastNeonLoadRepeat2(keep_q + xq);
    const int16x8_t base_lo =
        vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(base16)));
    const int16x8_t base_hi = vreinterpretq_s16_u16(vmovl_high_u8(base16));
    const int16x8_t gain_lo = vsubq_s16(
        bq7, vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(keep16))));
    const int16x8_t gain_hi =
        vsubq_s16(bq7, vreinterpretq_s16_u16(vmovl_high_u8(keep16)));
    const int32x4_t c0 =
        vmlal_s16(offset, vget_low_s16(base_lo), vget_low_s16(gain_lo));
    const int32x4_t c1 = vmlal_high_s16(offset, base_lo, gain_lo);
    const int32x4_t c2 =
        vmlal_s16(offset, vget_low_s16(base_hi), vget_low_s16(gain_hi));
    const int32x4_t c3 = vmlal_high_s16(offset, base_hi, gain_hi);
    const uint8x16_t v = vld1q_u8(src + x);
    const uint16x8_t p_lo = FastNeonUmullLo(v, keep16);
    const uint16x8_t p_hi = vmull_high_u8(v, keep16);
    const int16x8_t r_lo = FastNeonRoundAway7Pair(
        FastNeonAddwLo(c0, p_lo),
        vreinterpretq_s32_u32(
            vaddw_high_u16(vreinterpretq_u32_s32(c1), p_lo)));
    const int16x8_t r_hi = FastNeonRoundAway7Pair(
        FastNeonAddwLo(c2, p_hi),
        vreinterpretq_s32_u32(
            vaddw_high_u16(vreinterpretq_u32_s32(c3), p_hi)));
    vst1q_u8(dst + x, FastNeonQmovunPair(vaddq_s16(r_lo, c128),
                                         vaddq_s16(r_hi, c128)));
  }
  for (; x < width; ++x) {
    const int xq = (std::min)(x >> 1, quarter_width - 1);
    const int base = base_q[xq];
    const int delta = (base - 128) * base_q7 +
                      (static_cast<int>(src[x]) - base) * keep_q[xq];
    const int rounded = delta >= 0 ? (delta + 64) >> 7
                                   : -((-delta + 64) >> 7);
    dst[x] = cv::saturate_cast<uchar>(128 + rounded);
  }
}

// 3x3 median of one row with replicate border columns (the caller clamps the
// rows), byte-identical to FastMedian3U8Neon; width % 16 == 0, width >= 32.
// Each 16-column block's vertical triples are sorted once and shared with
// both neighbours through EXT; the median is med3(max of lows, med3 of mids,
// min of highs), the identity FastMedian3RowAvx2 uses, at 24 instead of 38
// min/max per vector.
static __attribute__((noinline)) void FastMedian3RowSortedNeon(
    const uchar *__restrict row0, const uchar *__restrict row1,
    const uchar *__restrict row2, uchar *__restrict output, int width) {
  const auto sort3 = [](const uchar *a, const uchar *b, const uchar *c,
                        uint8x16_t &lo, uint8x16_t &mi, uint8x16_t &hi) {
    const uint8x16_t va = vld1q_u8(a), vb = vld1q_u8(b), vc = vld1q_u8(c);
    const uint8x16_t ab_lo = vminq_u8(va, vb), ab_hi = vmaxq_u8(va, vb);
    lo = vminq_u8(ab_lo, vc);
    const uint8x16_t t = vmaxq_u8(ab_lo, vc);
    mi = vminq_u8(ab_hi, t);
    hi = vmaxq_u8(ab_hi, t);
  };
  const auto med3 = [](uint8x16_t a, uint8x16_t b, uint8x16_t c) {
    return vmaxq_u8(vminq_u8(a, b), vminq_u8(vmaxq_u8(a, b), c));
  };
  uint8x16_t lo_c, mi_c, hi_c;
  sort3(row0, row1, row2, lo_c, mi_c, hi_c);
  // Lane 0 of the first block and lane 15 of the last see a stand-in
  // neighbour; both border pixels are rewritten by the scalar path below.
  uint8x16_t lo_p = lo_c, mi_p = mi_c, hi_p = hi_c;
  for (int x = 0; x < width; x += 16) {
    uint8x16_t lo_n = lo_c, mi_n = mi_c, hi_n = hi_c;
    if (x + 16 < width)
      sort3(row0 + x + 16, row1 + x + 16, row2 + x + 16, lo_n, mi_n, hi_n);
    const uint8x16_t max_lo = vmaxq_u8(
        lo_c, vmaxq_u8(vextq_u8(lo_p, lo_c, 15), vextq_u8(lo_c, lo_n, 1)));
    const uint8x16_t min_hi = vminq_u8(
        hi_c, vminq_u8(vextq_u8(hi_p, hi_c, 15), vextq_u8(hi_c, hi_n, 1)));
    const uint8x16_t mid = med3(vextq_u8(mi_p, mi_c, 15), mi_c,
                                vextq_u8(mi_c, mi_n, 1));
    vst1q_u8(output + x, med3(max_lo, mid, min_hi));
    lo_p = lo_c; mi_p = mi_c; hi_p = hi_c;
    lo_c = lo_n; mi_c = mi_n; hi_c = hi_n;
  }
  output[0] = FastMedian9U8Scalar(row0[0], row0[0], row0[1], row1[0],
                                  row1[0], row1[1], row2[0], row2[0],
                                  row2[1]);
  const int right = width - 1;
  output[right] = FastMedian9U8Scalar(
      row0[right - 1], row0[right], row0[right], row1[right - 1],
      row1[right], row1[right], row2[right - 1], row2[right], row2[right]);
}

// Per-thread row rings of the streamed NEON chroma tail: four quarter rows
// of gate maps, four reconstructed half rows per chroma plane, and the final
// chroma row handed to the output kernel.  Slots carry the row they hold and
// a per-call epoch, so a helper thread never reuses rows of another frame.
struct FastNeonChromaTailRing {
  uint64_t epoch = 0;
  int half_stride = 0;
  int quarter_stride = 0;
  int gate_row[4] = {-1, -1, -1, -1};
  int recon_row[4] = {-1, -1, -1, -1};
  std::vector<uchar> gate, recon, final_rows;
  std::vector<int16_t> hd_keep;
  void Reset(uint64_t call_epoch, int half_width, int quarter_width) {
    if (epoch == call_epoch) return;
    epoch = call_epoch;
    half_stride = (half_width + 63) & ~63;
    quarter_stride = (quarter_width + 63) & ~63;
    gate.resize(static_cast<size_t>(quarter_stride) * 16);
    recon.resize(static_cast<size_t>(half_stride) * 8);
    final_rows.resize(static_cast<size_t>(half_stride) * 2);
    hd_keep.resize(static_cast<size_t>(quarter_width) + 8);
    for (int &r : gate_row) r = -1;
    for (int &r : recon_row) r = -1;
  }
  // map: 0 residual keep, 1 blend, 2 hue protect, 3 hue minimum keep.
  uchar *Gate(int slot, int map) {
    return gate.data() + static_cast<size_t>(4 * slot + map) * quarter_stride;
  }
  uchar *Recon(int slot, int channel) {
    return recon.data() + static_cast<size_t>(2 * slot + channel) * half_stride;
  }
  uchar *Final(int channel) {
    return final_rows.data() + static_cast<size_t>(channel) * half_stride;
  }
};

inline FastNeonChromaTailRing &GetFastNeonChromaTailRing() {
  static thread_local FastNeonChromaTailRing ring;
  return ring;
}

inline uint64_t NextFastNeonChromaTailEpoch() {
  static std::atomic<uint64_t> counter{0};
  return ++counter;
}

// Row pairs of software prefetch ahead of the streamed tail (0 = off).
inline int FastNeonStreamedTailPrefetch() {
  static const int distance = [] {
    const char *value = std::getenv("CYPERSTEREO_FAST_TAIL_PREFETCH");
    if (!value) return 1;
    const int parsed = std::atoi(value);
    return parsed < 0 ? 0 : (parsed > 8 ? 8 : parsed);
  }();
  return distance;
}

inline void FastPrefetchL2(const void *address, size_t bytes) {
  const char *p = static_cast<const char *>(address);
  for (size_t offset = 0; offset < bytes; offset += 64)
    CYPERSTEREO_PREFETCH(p + offset, 2);
}

// Gate, reconstruct, median3, blend/hue, highlight fade and the BGR output
// as one streamed pass over half-grid rows (default on; =1 restores the
// separate full-plane passes, which are byte-identical).
inline bool FastNeonStreamedTailEnabled() {
  static const bool enabled =
      !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_NEON_STREAMED_TAIL");
  return enabled;
}
#endif

// The colour protection of the chroma gate is keyed on how saturated the wide
// base is, so on a flat saturated surface (a ColorChecker patch) it keeps the
// whole per-pixel residual and the noise survives as colour grain. What it
// should protect is a colour edge or fine coloured detail, where the local
// 2x2 mean departs from the wide base by much more than the noise of a 2x2
// mean. Where it does not, filter like a flat neutral area. sum_cr / sum_cb
// are the 2x2 sums of u8-128.
inline void FastFlatChromaCell(int sum_cr, int sum_cb, int base_cr,
                               int base_cb, int &keep, int &blend, int &hue) {
  constexpr int kFlatLo = 5;  // |dCr| + |dCb| of the 2x2 mean, 8-bit
  constexpr int kFlatHi = 14;
  constexpr int kFlatBlend = 224;
  constexpr int kDetailLo = 12;  // well above the noise of a 2x2 mean
  constexpr int kDetailHi = 24;
  const int departure = (std::abs(sum_cr - 4 * (base_cr - 128)) +
                         std::abs(sum_cb - 4 * (base_cb - 128)) + 2) >>
                        2;
  int f = (kFlatHi - departure) * 255 / (kFlatHi - kFlatLo);
  f = f < 0 ? 0 : (f > 255 ? 255 : f);
  if (f > 0) {
    keep = keep * (255 - f * 3 / 4) / 255;
    if (blend < kFlatBlend) blend += (kFlatBlend - blend) * f / 255;
    if (f >= 128) hue = 0;
  }
  // Conversely a departure far above the noise is a colour edge or coloured
  // detail (backlit key legends): the half-grid gauss5 + median3 candidate
  // would smear it, so pass the source through.
  int d = (departure - kDetailLo) * 255 / (kDetailHi - kDetailLo);
  d = d < 0 ? 0 : (d > 255 ? 255 : d);
  if (d > 0) blend = blend * (255 - d) / 255;
}

#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
// Eight-cell x86 counterpart of FastChromaGate8U16Neon.  The gate's full
// integer domain fits in unsigned 16-bit lanes (abs_sum<=1024; products
// passed to /255 are <=65025), so keep all eight cells in one XMM register
// instead of widening the complete chain to eight 32-bit AVX2 lanes.
CYPERSTEREO_AVX2_TARGET inline __m128i FastDiv255U16Avx2(
    const __m128i value) {
  // Exact floor(value/255) for value<=65025. The intermediate is <=65280.
  return _mm_srli_epi16(
      _mm_add_epi16(_mm_add_epi16(value, _mm_set1_epi16(1)),
                    _mm_srli_epi16(value, 8)),
      8);
}

CYPERSTEREO_AVX2_TARGET inline __m128i FastLoad8U16Avx2(
    const uchar *source) {
  return _mm_cvtepu8_epi16(
      _mm_loadl_epi64(reinterpret_cast<const __m128i *>(source)));
}

CYPERSTEREO_AVX2_TARGET inline void FastStore8U16Avx2(
    uchar *destination, const __m128i value) {
  _mm_storel_epi64(
      reinterpret_cast<__m128i *>(destination),
      _mm_packus_epi16(value, _mm_setzero_si128()));
}

CYPERSTEREO_AVX2_TARGET inline void FastChromaPairStats8U16Avx2(
    const uchar *row0, const uchar *row1, __m128i &sum,
    __m128i &abs_sum) {
  const __m128i center = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i ones = _mm_set1_epi8(1);
  // XOR 0x80 gives the signed byte representation of u8-128. With unsigned
  // one as PMADDUBSW's first operand, each result is one horizontal pair.
  const __m128i centered0 = _mm_xor_si128(
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(row0)), center);
  const __m128i centered1 = _mm_xor_si128(
      _mm_loadu_si128(reinterpret_cast<const __m128i *>(row1)), center);
  sum = _mm_add_epi16(_mm_maddubs_epi16(ones, centered0),
                      _mm_maddubs_epi16(ones, centered1));

  // PABSB leaves -128 as bit pattern 0x80. Treating that as PMADDUBSW's
  // unsigned operand recovers magnitude 128 exactly, matching NEON ABS.S8.
  abs_sum = _mm_add_epi16(
      _mm_maddubs_epi16(_mm_abs_epi8(centered0), ones),
      _mm_maddubs_epi16(_mm_abs_epi8(centered1), ones));
}

// Eight-cell counterpart of FastFlatChromaCell.
CYPERSTEREO_AVX2_TARGET inline void FastFlatChroma8U16Avx2(
    const __m128i sum_cr, const __m128i sum_cb, const __m128i base_cr,
    const __m128i base_cb, __m128i &keep, __m128i &blend, __m128i &hue) {
  const __m128i center16 = _mm_set1_epi16(128);
  const __m128i c255 = _mm_set1_epi16(255);
  const __m128i departure = _mm_srli_epi16(
      _mm_add_epi16(
          _mm_add_epi16(
              _mm_abs_epi16(_mm_sub_epi16(
                  sum_cr,
                  _mm_slli_epi16(_mm_sub_epi16(base_cr, center16), 2))),
              _mm_abs_epi16(_mm_sub_epi16(
                  sum_cb,
                  _mm_slli_epi16(_mm_sub_epi16(base_cb, center16), 2)))),
          _mm_set1_epi16(2)),
      2);
  const __m128i flat_delta = _mm_min_epu16(
      _mm_set1_epi16(9), _mm_subs_epu16(_mm_set1_epi16(14), departure));
  const __m128i flat = _mm_srli_epi16(
      _mm_mullo_epi16(flat_delta, _mm_set1_epi16(3627)), 7);
  keep = FastDiv255U16Avx2(_mm_mullo_epi16(
      keep, _mm_sub_epi16(
                c255, _mm_srli_epi16(
                          _mm_mullo_epi16(flat, _mm_set1_epi16(3)), 2))));
  blend = _mm_add_epi16(
      blend, FastDiv255U16Avx2(_mm_mullo_epi16(
                 _mm_subs_epu16(_mm_set1_epi16(224), blend), flat)));
  hue = _mm_andnot_si128(_mm_cmpgt_epi16(flat, _mm_set1_epi16(127)), hue);
  const __m128i detail_delta = _mm_min_epu16(
      _mm_set1_epi16(12), _mm_subs_epu16(departure, _mm_set1_epi16(12)));
  const __m128i detail = _mm_srli_epi16(
      _mm_mullo_epi16(detail_delta, _mm_set1_epi16(2720)), 7);
  blend = FastDiv255U16Avx2(
      _mm_mullo_epi16(blend, _mm_sub_epi16(c255, detail)));
}

CYPERSTEREO_AVX2_TARGET inline void FastChromaGate8U16Avx2(
    const uchar *src_cr0, const uchar *src_cr1, const uchar *src_cb0,
    const uchar *src_cb1, const uchar *texture_source,
    const float *mean_luma, const uchar *base_cr_source,
    const uchar *base_cb_source, const float shadow_lo,
    const float shadow_scale, const int sat_q128, const bool flat_chroma,
    uchar *residual_q7, uchar *blend, uchar *hue, uchar *min_keep) {
  __m128i sum_cr, sum_cb, abs_cr, abs_cb;
  FastChromaPairStats8U16Avx2(src_cr0, src_cr1, sum_cr, abs_cr);
  FastChromaPairStats8U16Avx2(src_cb0, src_cb1, sum_cb, abs_cb);
  const __m128i vector_sum =
      _mm_add_epi16(_mm_abs_epi16(sum_cr), _mm_abs_epi16(sum_cb));
  const __m128i abs_sum = _mm_add_epi16(abs_cr, abs_cb);
  const __m128i zero = _mm_setzero_si128();
  const __m128i c255 = _mm_set1_epi16(255);

  const __m128i texture_signed = _mm_sub_epi16(
      _mm_mullo_epi16(FastLoad8U16Avx2(texture_source),
                      _mm_set1_epi16(30)),
      _mm_set1_epi16(195));
  const __m128i texture =
      _mm_min_epi16(c255, _mm_max_epi16(zero, texture_signed));

  // CVTTPS preserves the established truncation-toward-zero operation; do
  // the float-to-int conversion in 32-bit lanes, then narrow the clamped
  // [0,255] result before entering the u16 chain.
  const __m256 shade_float = _mm256_mul_ps(
      _mm256_sub_ps(_mm256_loadu_ps(mean_luma),
                    _mm256_set1_ps(shadow_lo)),
      _mm256_set1_ps(shadow_scale));
  __m256i shade32 = _mm256_cvttps_epi32(shade_float);
  shade32 = _mm256_min_epi32(
      _mm256_set1_epi32(255),
      _mm256_max_epi32(_mm256_setzero_si256(), shade32));
  const __m128i shade = _mm_packus_epi32(
      _mm256_castsi256_si128(shade32),
      _mm256_extracti128_si256(shade32, 1));

  const __m128i center16 = _mm_set1_epi16(128);
  const __m128i base_cr = FastLoad8U16Avx2(base_cr_source);
  const __m128i base_cb = FastLoad8U16Avx2(base_cb_source);
  const __m128i base_chroma = _mm_add_epi16(
      _mm_abs_epi16(_mm_sub_epi16(base_cr, center16)),
      _mm_abs_epi16(_mm_sub_epi16(base_cb, center16)));
  const __m128i protect_delta = _mm_min_epu16(
      _mm_set1_epi16(18),
      _mm_subs_epu16(base_chroma, _mm_set1_epi16(10)));
  // For delta in [0,18], floor(delta*255/18) == (delta*907)>>6.
  const __m128i protect = _mm_srli_epi16(
      _mm_mullo_epi16(protect_delta, _mm_set1_epi16(907)), 6);

  __m128i residual_keep = FastDiv255U16Avx2(
      _mm_mullo_epi16(shade, _mm_sub_epi16(c255, texture)));
  const __m128i local_chroma = _mm_srli_epi16(
      _mm_add_epi16(vector_sum, _mm_set1_epi16(2)), 2);
  const __m128i local_delta = _mm_min_epu16(
      _mm_set1_epi16(16),
      _mm_subs_epu16(local_chroma, _mm_set1_epi16(4)));
  __m128i local_protect = _mm_srli_epi16(
      _mm_mullo_epi16(local_delta, c255), 4);
  const __m128i adjusted_local = FastDiv255U16Avx2(
      _mm_mullo_epi16(local_protect, protect));
  local_protect = _mm_blendv_epi8(
      local_protect, adjusted_local, _mm_cmpgt_epi16(texture, zero));
  const __m128i coherent = _mm_xor_si128(
      _mm_cmpgt_epi16(_mm_mullo_epi16(abs_sum, _mm_set1_epi16(3)),
                      _mm_slli_epi16(vector_sum, 2)),
      _mm_set1_epi16(static_cast<short>(-1)));
  local_protect = _mm_and_si128(local_protect, coherent);
  residual_keep = _mm_max_epu16(residual_keep, local_protect);
  const __m128i color_protect =
      _mm_max_epu16(protect, local_protect);

  __m128i residual = FastDiv255U16Avx2(_mm_mullo_epi16(
      residual_keep, _mm_set1_epi16(static_cast<short>(sat_q128))));
  const __m128i base_blend = _mm_sub_epi16(
      _mm_set1_epi16(144), FastDiv255U16Avx2(_mm_mullo_epi16(
                                   color_protect, _mm_set1_epi16(104))));
  const __m128i texture_blend = FastDiv255U16Avx2(
      _mm_mullo_epi16(texture, _mm_sub_epi16(c255, protect)));
  __m128i blend_value = _mm_max_epu16(base_blend, texture_blend);
  __m128i hue_value = color_protect;
  if (flat_chroma) {
    FastFlatChroma8U16Avx2(sum_cr, sum_cb, base_cr, base_cb, residual,
                           blend_value, hue_value);
  }

  FastStore8U16Avx2(residual_q7, residual);
  FastStore8U16Avx2(blend, blend_value);
  FastStore8U16Avx2(hue, hue_value);
  FastStore8U16Avx2(min_keep, FastDiv255U16Avx2(
      _mm_mullo_epi16(protect, _mm_set1_epi16(216))));
}

// Reconstruct sixteen half-grid chroma samples. Pairing [base,residual] with
// [base gain,keep] lets vpmaddwd evaluate both products and their sum in one
// instruction while preserving the scalar signed rounding exactly.
CYPERSTEREO_AVX2_TARGET inline __m128i FastReconstructChroma16Avx2(
    const __m128i value8, const __m128i base8, const __m128i keep8,
    const int base_q7) {
  const __m256i value16 = _mm256_cvtepu8_epi16(value8);
  const __m256i base16 = _mm256_cvtepu8_epi16(base8);
  const __m256i keep16 = _mm256_cvtepu8_epi16(keep8);
  const __m256i base_centered =
      _mm256_sub_epi16(base16, _mm256_set1_epi16(128));
  const __m256i residual = _mm256_sub_epi16(value16, base16);
  const __m256i base_gain =
      _mm256_set1_epi16(static_cast<short>(base_q7));
  const __m256i coefficient_lo =
      _mm256_unpacklo_epi16(base_gain, keep16);
  const __m256i coefficient_hi =
      _mm256_unpackhi_epi16(base_gain, keep16);
  __m256i delta_lo = _mm256_madd_epi16(
      _mm256_unpacklo_epi16(base_centered, residual), coefficient_lo);
  __m256i delta_hi = _mm256_madd_epi16(
      _mm256_unpackhi_epi16(base_centered, residual), coefficient_hi);
  const __m256i round64 = _mm256_set1_epi32(64);
  delta_lo = _mm256_srai_epi32(
      _mm256_add_epi32(
          delta_lo,
          _mm256_add_epi32(round64, _mm256_srai_epi32(delta_lo, 31))),
      7);
  delta_hi = _mm256_srai_epi32(
      _mm256_add_epi32(
          delta_hi,
          _mm256_add_epi32(round64, _mm256_srai_epi32(delta_hi, 31))),
      7);
  const __m256i result16 = _mm256_add_epi16(
      _mm256_packs_epi32(delta_lo, delta_hi),
      _mm256_set1_epi16(128));
  return _mm_packus_epi16(_mm256_castsi256_si128(result16),
                          _mm256_extracti128_si256(result16, 1));
}

CYPERSTEREO_AVX2_TARGET inline __m256i FastHueViolations8Avx2(
    const __m128i cr0, const __m128i cb0, const __m128i cr1,
    const __m128i cb1, const __m128i enabled,
    const __m128i low_mag) {
  const __m256i lhs = _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_unpacklo_epi16(cr0, cb0)),
      _mm_unpackhi_epi16(cr0, cb0), 1);
  const __m256i dot_rhs = _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_unpacklo_epi16(cr1, cb1)),
      _mm_unpackhi_epi16(cr1, cb1), 1);
  const __m128i neg_cr1 = _mm_sub_epi16(_mm_setzero_si128(), cr1);
  const __m256i cross_rhs = _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_unpacklo_epi16(cb1, neg_cr1)),
      _mm_unpackhi_epi16(cb1, neg_cr1), 1);
  const __m256i dot = _mm256_madd_epi16(lhs, dot_rhs);
  const __m256i cross =
      _mm256_abs_epi32(_mm256_madd_epi16(lhs, cross_rhs));
  const __m256i direction_bad = _mm256_or_si256(
      _mm256_cmpgt_epi32(_mm256_set1_epi32(1), dot),
      _mm256_cmpgt_epi32(
          _mm256_slli_epi32(cross, 8),
          _mm256_mullo_epi32(dot, _mm256_set1_epi32(9))));
  return _mm256_and_si256(
      _mm256_or_si256(direction_bad,
                      _mm256_cvtepi16_epi32(low_mag)),
      _mm256_cvtepi16_epi32(enabled));
}

CYPERSTEREO_AVX2_TARGET inline __m256i FastScaleHue8Avx2(
    const __m128i value16, const __m128i target16,
    const __m128i divisor16, const int32_t *reciprocal_q15) {
  const __m256i value32 = _mm256_cvtepi16_epi32(value16);
  const __m256i target32 = _mm256_cvtepu16_epi32(target16);
  const __m256i divisor32 = _mm256_cvtepu16_epi32(divisor16);
  const __m256i reciprocal =
      _mm256_i32gather_epi32(reciprocal_q15, divisor32, 4);
  const __m256i product =
      _mm256_mullo_epi32(_mm256_abs_epi32(value32), target32);
  const __m256i scaled = _mm256_srli_epi32(
      _mm256_add_epi32(
          _mm256_mullo_epi32(product, reciprocal),
          _mm256_set1_epi32(16384)),
      15);
  return _mm256_sign_epi32(scaled, value32);
}

// Apply the sparse hue-protection correction to a whole blend block. The
// blend vectors remain live, dot/cross use vpmaddwd, and corrected lanes are
// selected before the block's single final store.
CYPERSTEREO_AVX2_TARGET inline void FastApplyHueGuard16Avx2(
    const __m256i src_cr_u16, const __m256i src_cb_u16,
    const __m256i active16, const __m256i min_keep16,
    const int32_t *reciprocal_q15, __m256i &dst_cr_u16,
    __m256i &dst_cb_u16) {
  const __m256i center16 = _mm256_set1_epi16(128);
  const __m256i cr0 = _mm256_sub_epi16(src_cr_u16, center16);
  const __m256i cb0 = _mm256_sub_epi16(src_cb_u16, center16);
  __m256i cr1 = _mm256_sub_epi16(dst_cr_u16, center16);
  __m256i cb1 = _mm256_sub_epi16(dst_cb_u16, center16);
  const __m256i mag0 = _mm256_add_epi16(_mm256_abs_epi16(cr0),
                                         _mm256_abs_epi16(cb0));
  const __m256i mag1 = _mm256_add_epi16(_mm256_abs_epi16(cr1),
                                         _mm256_abs_epi16(cb1));
  const __m256i min_mag = _mm256_srli_epi16(
      _mm256_add_epi16(_mm256_mullo_epi16(mag0, min_keep16),
                       _mm256_set1_epi16(128)),
      8);
  const __m256i enabled = _mm256_and_si256(
      _mm256_cmpgt_epi16(active16, _mm256_setzero_si256()),
      _mm256_cmpgt_epi16(mag0, _mm256_set1_epi16(7)));
  const __m256i low_mag = _mm256_cmpgt_epi16(min_mag, mag1);
  const __m256i violations_lo = FastHueViolations8Avx2(
      _mm256_castsi256_si128(cr0), _mm256_castsi256_si128(cb0),
      _mm256_castsi256_si128(cr1), _mm256_castsi256_si128(cb1),
      _mm256_castsi256_si128(enabled),
      _mm256_castsi256_si128(low_mag));
  const __m256i violations_hi = FastHueViolations8Avx2(
      _mm256_extracti128_si256(cr0, 1),
      _mm256_extracti128_si256(cb0, 1),
      _mm256_extracti128_si256(cr1, 1),
      _mm256_extracti128_si256(cb1, 1),
      _mm256_extracti128_si256(enabled, 1),
      _mm256_extracti128_si256(low_mag, 1));
  const __m256i violation16 = _mm256_permute4x64_epi64(
      _mm256_packs_epi32(violations_lo, violations_hi), 0xd8);
  if (_mm256_testz_si256(violation16, violation16)) return;

  const __m256i target_mag = _mm256_max_epi16(mag1, min_mag);
  const __m256i cr_scaled_lo = FastScaleHue8Avx2(
      _mm256_castsi256_si128(cr0),
      _mm256_castsi256_si128(target_mag),
      _mm256_castsi256_si128(mag0), reciprocal_q15);
  const __m256i cr_scaled_hi = FastScaleHue8Avx2(
      _mm256_extracti128_si256(cr0, 1),
      _mm256_extracti128_si256(target_mag, 1),
      _mm256_extracti128_si256(mag0, 1), reciprocal_q15);
  const __m256i cb_scaled_lo = FastScaleHue8Avx2(
      _mm256_castsi256_si128(cb0),
      _mm256_castsi256_si128(target_mag),
      _mm256_castsi256_si128(mag0), reciprocal_q15);
  const __m256i cb_scaled_hi = FastScaleHue8Avx2(
      _mm256_extracti128_si256(cb0, 1),
      _mm256_extracti128_si256(target_mag, 1),
      _mm256_extracti128_si256(mag0, 1), reciprocal_q15);
  __m256i cr_scaled = _mm256_permute4x64_epi64(
      _mm256_packs_epi32(cr_scaled_lo, cr_scaled_hi), 0xd8);
  __m256i cb_scaled = _mm256_permute4x64_epi64(
      _mm256_packs_epi32(cb_scaled_lo, cb_scaled_hi), 0xd8);
  const __m256i lo16 = _mm256_set1_epi16(-128);
  const __m256i hi16 = _mm256_set1_epi16(127);
  cr_scaled = _mm256_min_epi16(hi16, _mm256_max_epi16(lo16, cr_scaled));
  cb_scaled = _mm256_min_epi16(hi16, _mm256_max_epi16(lo16, cb_scaled));
  cr1 = _mm256_blendv_epi8(cr1, cr_scaled, violation16);
  cb1 = _mm256_blendv_epi8(cb1, cb_scaled, violation16);
  dst_cr_u16 = _mm256_add_epi16(cr1, center16);
  dst_cb_u16 = _mm256_add_epi16(cb1, center16);
}

// One half-grid row of the chroma reconstruction, exactly as the full-plane
// reconstruct pass computes it, written to `dst` instead of in place.
CYPERSTEREO_AVX2_TARGET inline void FastReconstructRowAvx2(
    const uchar *src, uchar *dst, const uchar *pbase, const uchar *pkeep,
    int half_width, int quarter_width, int base_q7) {
  int x = 0;
  for (; x + 16 <= half_width; x += 16) {
    const int xq = x >> 1;
    const __m128i base8 =
        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pbase + xq));
    const __m128i keep8 =
        _mm_loadl_epi64(reinterpret_cast<const __m128i *>(pkeep + xq));
    _mm_storeu_si128(
        reinterpret_cast<__m128i *>(dst + x),
        FastReconstructChroma16Avx2(
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + x)),
            _mm_unpacklo_epi8(base8, base8), _mm_unpacklo_epi8(keep8, keep8),
            base_q7));
  }
  for (; x < half_width; ++x) {
    const int xq = (std::min)(x >> 1, quarter_width - 1);
    const int base = pbase[xq];
    const int delta = (base - 128) * base_q7 +
                      (static_cast<int>(src[x]) - base) * pkeep[xq];
    const int rounded = delta >= 0 ? (delta + 64) >> 7
                                   : -((-delta + 64) >> 7);
    dst[x] = cv::saturate_cast<uchar>(128 + rounded);
  }
}

// 3x3 median of one row with BORDER_REPLICATE columns (the caller clamps the
// rows), byte-identical to cv::medianBlur(src, dst, 3).  Each column triple
// is sorted once; the median is med3(max of lows, med3 of mids, min of
// highs).  Requires width >= 34.
CYPERSTEREO_AVX2_TARGET inline void FastMedian3RowAvx2(
    const uchar *up, const uchar *cc, const uchar *dn, uchar *out,
    int width) {
  const auto scalar = [&](int x) {
    const int xl = x > 0 ? x - 1 : 0;
    const int xr = x < width - 1 ? x + 1 : width - 1;
    int v[9] = {up[xl], up[x], up[xr], cc[xl], cc[x],
                cc[xr], dn[xl], dn[x], dn[xr]};
    std::nth_element(v, v + 4, v + 9);
    out[x] = static_cast<uchar>(v[4]);
  };
  const auto sort3 = [](__m256i &a, __m256i &b, __m256i &c)
      CYPERSTEREO_AVX2_TARGET {
    __m256i t = _mm256_min_epu8(a, b);
    b = _mm256_max_epu8(a, b);
    a = t;
    t = _mm256_min_epu8(b, c);
    c = _mm256_max_epu8(b, c);
    b = t;
    t = _mm256_min_epu8(a, b);
    b = _mm256_max_epu8(a, b);
    a = t;
  };
  const auto med3 = [](__m256i a, __m256i b, __m256i c)
      CYPERSTEREO_AVX2_TARGET {
    return _mm256_max_epu8(_mm256_min_epu8(a, b),
                           _mm256_min_epu8(_mm256_max_epu8(a, b), c));
  };
  scalar(0);
  scalar(width - 1);
  const int last = width - 33;
  for (int x = 1; x <= last;
       x = (x == last || x + 32 <= last) ? x + 32 : last) {
    __m256i lo[3], mi[3], hi[3];
    for (int k = 0; k < 3; ++k) {
      const int o = x - 1 + k;
      lo[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(up + o));
      mi[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(cc + o));
      hi[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dn + o));
      sort3(lo[k], mi[k], hi[k]);
    }
    const __m256i max_lo =
        _mm256_max_epu8(lo[0], _mm256_max_epu8(lo[1], lo[2]));
    const __m256i min_hi =
        _mm256_min_epu8(hi[0], _mm256_min_epu8(hi[1], hi[2]));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + x),
                        med3(max_lo, med3(mi[0], mi[1], mi[2]), min_hi));
  }
}

// Per-thread reconstructed-chroma rows for the fused chroma tail.  Slots are
// tagged with the row they hold and invalidated by a per-call epoch, so a
// helper thread that served another frame never reuses stale rows.
struct FastChromaTailRing {
  uint64_t epoch = 0;
  int stride = 0;
  int row[4] = {-1, -1, -1, -1};
  std::vector<uchar> rows;
  std::vector<int16_t> hd_keep;
  void Reset(uint64_t call_epoch, int half_width, int quarter_width) {
    if (epoch == call_epoch) return;
    epoch = call_epoch;
    stride = (half_width + 63) & ~63;
    rows.resize(static_cast<size_t>(stride) * 8);
    hd_keep.resize(static_cast<size_t>(quarter_width) + 8);
    for (int &r : row) r = -1;
  }
  uchar *Row(int slot, int channel) {
    return rows.data() + static_cast<size_t>(2 * slot + channel) * stride;
  }
};

inline FastChromaTailRing &GetFastChromaTailRing() {
  static thread_local FastChromaTailRing ring;
  return ring;
}

inline uint64_t NextFastChromaTailEpoch() {
  static std::atomic<uint64_t> counter{0};
  return ++counter;
}

// Reconstruct, median3, blend/hue and the highlight fade as one streamed
// half-grid pass (default on; =1 restores the four full-plane passes).
inline bool FastFusedChromaTailEnabled() {
  static const bool enabled =
      !FastEnvTruthy("CYPERSTEREO_FAST_DISABLE_FUSED_CHROMA_TAIL");
  return enabled;
}
#endif

// Keep the persistent ISP working planes behind one block-scope TLS object.
// MSVC has a per-function limit on separately initialized/destructed local
// statics (C2603); one aggregate preserves the existing per-thread lifetime
// and reuse semantics without disabling thread-safe static initialization.
struct SuppressFalseColorScratch {
  cv::Mat y8, y_bl, colsum;
  cv::Mat yq8, sq_q, mean_i, mean_ii, a_q, b_q;
  cv::Mat a_q16, b_q16;
  cv::Mat hf_q8, tex_q;
  cv::Mat luma_hf_ring, luma_hs_ring;
  cv::Mat residual_keep_q8;
  cv::Mat chroma_blend_q8;
  cv::Mat hue_protect_q8;
  cv::Mat hue_min_keep_q8;
  cv::Mat bgr_h, ycc_h, ch_h[3];
  cv::Mat cr_h, cb_h;
  cv::Mat cr_med_h, cb_med_h;
  cv::Mat base_cr_q, base_cb_q;
  cv::Mat g5_tmp_full, g5_tmp_half;
  cv::Mat y8_tall, cr_tall, cb_tall;  // front output before half_height
#if (defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)) || \
    defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  cv::Mat chroma_gauss_ring_cr, chroma_gauss_ring_cb;
  cv::Mat chroma_box_ring_cr, chroma_box_ring_cb;
  cv::Mat chroma_down_cr, chroma_down_cb;
#endif
};

// dst row k = rounded mean of src rows 2k and 2k+1, byte by byte, so it is
// valid for every 8-bit interleaved layout (gray, BGR, UYVY).
inline void VerticalHalveRows(const cv::Mat &src, cv::Mat &dst) {
  CV_Assert(src.depth() == CV_8U && (src.rows & 1) == 0);
  CV_Assert(dst.data != src.data);
  dst.create(src.rows / 2, src.cols, src.type());
  const int bytes = src.cols * static_cast<int>(src.elemSize());
  for (int y = 0; y < dst.rows; ++y) {
    const uchar *a = src.ptr<uchar>(2 * y);
    const uchar *b = src.ptr<uchar>(2 * y + 1);
    uchar *d = dst.ptr<uchar>(y);
    int x = 0;
#if defined(CYPERSTEREO_HAVE_NEON)
    for (; x + 16 <= bytes; x += 16)
      vst1q_u8(d + x, vrhaddq_u8(vld1q_u8(a + x), vld1q_u8(b + x)));
#elif defined(__SSE2__) || defined(_M_X64)
    for (; x + 16 <= bytes; x += 16)
      _mm_storeu_si128(
          reinterpret_cast<__m128i *>(d + x),
          _mm_avg_epu8(
              _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + x)),
              _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + x))));
#endif
    for (; x < bytes; ++x)
      d[x] = static_cast<uchar>((a[x] + b[x] + 1) >> 1);
  }
}

// half_height: noise left after averaging two demosaiced rows, relative to
// the tall RAW the front end (BayerNR) saw.
constexpr double kHalfHeightPostFrontNrRatio =
    kHalfResNrGainScale / kHalfResTallNrGainScale;

inline void SuppressFalseColorImpl(const cv::Mat *raw_wb, cv::Mat &color,
                                   double sensor_gain = 1.0,
                                   bool linear_input = false,
                                   bool apply_tone = false,
                                   BayerConversion raw_bayer =
                                       BayerConversion::kColorBayerRg2Bgr,
                                   const cv::Mat *stream_raw = nullptr,
                                   WhiteBalance *stream_wb = nullptr,
                                   bool stream_bayer_nr = false,
                                   IspPixelFormat output_format =
                                       IspPixelFormat::kBgr888,
                                   double exposure_scale = 1.0,
                                   const IspNv12Target *nv12 = nullptr,
                                   double luma_eps_factor = 1.0,
                                   bool half_height = false) {
#if !defined(CYPERSTEREO_HAVE_NEON) || !defined(__aarch64__)
  (void)stream_wb;
  (void)stream_bayer_nr;
#endif
  CV_Assert(raw_wb == nullptr || stream_raw == nullptr);
  // half_height: demosaic the RAW at full height, average the front-end
  // luma/chroma rows 2:1, and run NR, tone and output at half height.
  const cv::Mat *front_raw = raw_wb ? raw_wb : stream_raw;
  CV_Assert(!half_height ||
            (front_raw && (front_raw->rows & 7) == 0 &&
             (front_raw->cols & 3) == 0));
  CV_Assert(output_format == IspPixelFormat::kBgr888 ||
            output_format == IspPixelFormat::kUyvy422Bt601FullRange);
  const bool output_uyvy =
      output_format == IspPixelFormat::kUyvy422Bt601FullRange;
  // Both outputs use the same RGB-domain clipping/tone semantics.
  // UYVY is encoded from those display-matched pixels in its fused tail.
  static thread_local SuppressFalseColorScratch scratch;
  cv::Mat &y8 = scratch.y8, &y_bl = scratch.y_bl,
          &colsum = scratch.colsum;                           // u8 full res
  cv::Mat &yq8 = scratch.yq8, &sq_q = scratch.sq_q,
          &mean_i = scratch.mean_i, &mean_ii = scratch.mean_ii,
          &a_q = scratch.a_q, &b_q = scratch.b_q;
  cv::Mat &a_q16 = scratch.a_q16, &b_q16 = scratch.b_q16;    // u16 coeffs
  cv::Mat &hf_q8 = scratch.hf_q8, &tex_q = scratch.tex_q;    // u8 quarter
  cv::Mat &luma_hf_ring = scratch.luma_hf_ring,
          &luma_hs_ring = scratch.luma_hs_ring;               // AVX2 rings
  cv::Mat &residual_keep_q8 = scratch.residual_keep_q8;       // u8 Q7 gate
  cv::Mat &chroma_blend_q8 = scratch.chroma_blend_q8;         // u8 HDR mix
  cv::Mat &hue_protect_q8 = scratch.hue_protect_q8;           // sparse guard
  cv::Mat &hue_min_keep_q8 = scratch.hue_min_keep_q8;         // magnitude floor
  cv::Mat &bgr_h = scratch.bgr_h, &ycc_h = scratch.ycc_h;     // half res
  cv::Mat (&ch_h)[3] = scratch.ch_h;
  cv::Mat &cr_h = scratch.cr_h, &cb_h = scratch.cb_h;         // u8 half
  // Keep median3 out-of-place. OpenCV must clone the whole source when its
  // input/output alias; these persistent ping-pong planes remove that hidden
  // copy while executing the exact same optimized median sorting network.
  cv::Mat &cr_med_h = scratch.cr_med_h,
          &cb_med_h = scratch.cb_med_h;                       // u8 half
  cv::Mat &base_cr_q = scratch.base_cr_q,
          &base_cb_q = scratch.base_cb_q;                     // u8 quarter
  cv::Mat &g5_tmp_full = scratch.g5_tmp_full,
          &g5_tmp_half = scratch.g5_tmp_half;                 // u16 scratch
#if (defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)) || \
    defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  // Persistent 8-row rings for exact Gauss5 -> area/2 -> box7 streaming.
  // At the production 640x512 half-grid these total 31,360 bytes/thread.
  cv::Mat &chroma_gauss_ring_cr = scratch.chroma_gauss_ring_cr,
          &chroma_gauss_ring_cb = scratch.chroma_gauss_ring_cb;
  cv::Mat &chroma_box_ring_cr = scratch.chroma_box_ring_cr,
          &chroma_box_ring_cb = scratch.chroma_box_ring_cb;
  cv::Mat &chroma_down_cr = scratch.chroma_down_cr,
          &chroma_down_cb = scratch.chroma_down_cb;
#endif

  const int output_type = output_uyvy ? CV_8UC2 : CV_8UC3;
  if (front_raw)
    color.create(front_raw->rows >> (half_height ? 1 : 0), front_raw->cols,
                 output_type);
  // With neither raw source, `color` is the materialized BGR input for the
  // front end.  It is reallocated to CV_8UC2 only after all internal planes
  // have been derived.
  if (!raw_wb && !stream_raw) CV_Assert(color.type() == CV_8UC3);
  const cv::Size full(color.cols, color.rows);
  CV_Assert(full.width >= 4 && full.height >= 4);
  CV_Assert(!output_uyvy || (full.width & 1) == 0);
  // The only streaming caller checks this before entering; fail loudly if a
  // future internal caller bypasses the materialized padding fallback.
  CV_Assert(stream_raw == nullptr ||
            (((full.width | full.height) & 3) == 0 && full.width >= 36));
  // The fused 4:2:0/quarter-grid kernels process 4x4 tiles. Camera modes are
  // naturally aligned, but SDK callers and offline tests may supply arbitrary
  // geometry. Replicate-pad at most three right/bottom pixels, process the
  // aligned frame, then crop; this keeps every tail access safe without
  // changing the visible image dimensions.
  if ((full.width & 3) != 0 || (full.height & 3) != 0) {
    const int padded_width = (full.width + 3) & ~3;
    const int padded_height = (full.height + 3) & ~3;
    const int right = padded_width - full.width;
    const int bottom = padded_height - full.height;
    cv::Mat padded_color;
    if (raw_wb) {
      cv::Mat padded_raw;
      cv::copyMakeBorder(*raw_wb, padded_raw, 0, bottom, 0, right,
                         cv::BORDER_REPLICATE);
      SuppressFalseColorImpl(&padded_raw, padded_color, sensor_gain,
                             linear_input, apply_tone, raw_bayer, nullptr,
                             nullptr, false, output_format, exposure_scale,
                             nullptr, luma_eps_factor);
    } else {
      cv::copyMakeBorder(color, padded_color, 0, bottom, 0, right,
                         cv::BORDER_REPLICATE);
      SuppressFalseColorImpl(nullptr, padded_color, sensor_gain, linear_input,
                             apply_tone,
                             BayerConversion::kColorBayerRg2Bgr, nullptr,
                             nullptr, false, output_format, exposure_scale,
                             nullptr, luma_eps_factor);
    }
    padded_color(cv::Rect(0, 0, full.width, full.height)).copyTo(color);
    return;
  }
  const cv::Size half(color.cols / 2, color.rows / 2);
  const cv::Size quarter(color.cols / 4, color.rows / 4);
  int gain_t_q8 = 0;
  if (linear_input) {
    if (!(sensor_gain >= 1.0)) sensor_gain = 1.0;  // also rejects NaN
    if (!(exposure_scale >= 1.0)) exposure_scale = 1.0;
    if (exposure_scale > 8.0) exposure_scale = 8.0;
    // Luma NR saturates at 8x: stronger guided smoothing above it was
    // measured to trade edge contrast for grain one-for-one.
    sensor_gain = (std::min)(sensor_gain, 8.0);
  }
  const double front_gain = sensor_gain;
  if (half_height) {
    sensor_gain = (std::max)(1.0, sensor_gain * kHalfHeightPostFrontNrRatio);
    luma_eps_factor *= kHalfHeightPostFrontNrRatio * kHalfHeightPostFrontNrRatio;
  }
  if (linear_input)
    gain_t_q8 = static_cast<int>(
        (sensor_gain - 1.0) * (256.0 / 7.0) + 0.5);
  const FastBalancedToneLuts *tone_luts =
      apply_tone ? &GetFastBalancedToneLuts() : nullptr;
  int guided_strength_q8 =
      linear_input ? 64 + ((192 - 64) * gain_t_q8 + 128) / 256 : 256;
  using DetailClock = std::chrono::steady_clock;
  const bool detail_profile = FastPostDetailProfileEnabled();
  const auto detail_now = [&] {
    return detail_profile ? DetailClock::now() : DetailClock::time_point{};
  };
  const auto detail_t0 = detail_now();

  // Luma plane + its gauss5 low-pass (shared by the texture band-pass
  // below and by the guided-filter stats). With the fused front-end the
  // same pass also emits the raw half-res chroma (into ch_h[1]/ch_h[2]);
  // its gauss5 NR happens further down, exactly where the split-path
  // chroma gets blurred.
  const bool fused_front = UseFusedFront();
  const bool have_chroma =
      raw_wb != nullptr || stream_raw != nullptr || fused_front;
  cv::Mat &front_y = half_height ? scratch.y8_tall : y8;
  cv::Mat &front_cr = half_height ? scratch.cr_tall : ch_h[1];
  cv::Mat &front_cb = half_height ? scratch.cb_tall : ch_h[2];
  bool front_from_raw = false;
  bool front_luma_streamed = false;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
  FusedLumaChainStreamNeon luma_stream;
#endif
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  if (stream_raw) {
    CV_Assert(stream_wb != nullptr && !stream_bayer_nr);
    stream_wb->ApplyStreamedDemosaicFrontAvx2(*stream_raw, front_y, front_cr,
                                              front_cb, raw_bayer);
    front_from_raw = true;
  } else if (raw_wb) {
    FusedDemosaicFrontAvx2(*raw_wb, front_y, front_cr, front_cb, raw_bayer);
    front_from_raw = true;
  } else
#elif defined(CYPERSTEREO_HAVE_NEON)
#if defined(__aarch64__)
  if (stream_raw) {
    CV_Assert(stream_wb != nullptr);
    front_luma_streamed = !half_height && FastFrontLumaStreamEnabled() &&
                          !FastSkipLumaNr() && UseNeonGauss5() &&
                          UseNeonGuided() && UseFusedLumaChain();
    // Feeding the luma chain in batches of pairs keeps each kernel's rings
    // resident in L1 between switches, while the batch itself stays in L2.
    struct LumaFeed {
      FusedLumaChainStreamNeon *luma;
      int batch_rows;
      int fed_rows;
    } feed = {&luma_stream, 2 * FastFrontStreamBatchPairs(), 0};
    if (front_luma_streamed) {
      y8.create(stream_raw->size(), CV_8U);
      luma_stream.Begin(y8, hf_q8, colsum, yq8, sq_q, g5_tmp_full,
                        FastLumaLiteEnabled());
    }
    stream_wb->ApplyStreamedDemosaicFrontNeon(
        *stream_raw, front_y, front_cr, front_cb, front_gain,
        stream_bayer_nr, raw_bayer,
        front_luma_streamed
            ? +[](void *ctx, int rows) {
                auto *f = static_cast<LumaFeed *>(ctx);
                if (rows - f->fed_rows < f->batch_rows) return;
                f->fed_rows = rows;
                f->luma->Advance(rows);
              }
            : nullptr,
        &feed);
    if (front_luma_streamed) luma_stream.Advance(y8.rows);
    front_from_raw = true;
  } else
#endif
  if (raw_wb) {
    FusedDemosaicFrontNeon(*raw_wb, front_y, front_cr, front_cb, raw_bayer);
    front_from_raw = true;
  } else
#endif
  if (fused_front) {
    FusedFrontYCbCr420(color, y8, ch_h[1], ch_h[2]);
  } else {
    cv::cvtColor(color, y8, cv::COLOR_BGR2GRAY);
  }
  (void)front_gain;
  (void)front_luma_streamed;
  if (half_height) {
    CV_Assert(front_from_raw);
    VerticalHalveRows(front_y, y8);
    VerticalHalveRows(front_cr, ch_h[1]);
    VerticalHalveRows(front_cb, ch_h[2]);
  }
  const auto detail_t1 = detail_now();

  // Digital exposure scales the luma noise together with the signal, so the
  // guided filter's variance threshold grows with it -- linearly, as the
  // full square over-smooths edges -- and the blend toward the unfiltered
  // luma closes as the exposure goes from 1x to 2x.
  double nr_exposure = linear_input ? exposure_scale : 1.0;
#if (defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)) || \
    defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  if (linear_input && stream_wb != nullptr &&
      stream_wb->DisplayExposure() >= 1.0)
    nr_exposure = (std::min)(8.0, stream_wb->DisplayExposure());
#endif
  const float luma_eps_scale = static_cast<float>(
      nr_exposure *
      ((luma_eps_factor > 0.0 && luma_eps_factor <= 1.0) ? luma_eps_factor
                                                          : 1.0) *
      (linear_input ? FastLumaEpsGain() : 1.0));
  if (nr_exposure > 1.0) {
    const double t = (std::min)(1.0, nr_exposure - 1.0);
    guided_strength_q8 +=
        static_cast<int>((256 - guided_strength_q8) * t);
  }

  // Luma NR (mechanism 3): self-guided filter, stats on the 1/4 grid
  // (box3 there ~= 12px full-res support). eps ~= (edge threshold)^2:
  // variation below ~4.5 DN local contrast is treated as noise. Guided
  // filtering is edge-preserving by construction (a->1 at edges, a->0 on
  // flats), so luma needs no texture gating. The stats source is a NN
  // decimation of the ALREADY-COMPUTED gauss5 plane (y_bl) -- reusing it
  // costs 0.05 ms where INTER_AREA of y8 cost 0.67 ms, and the measured
  // guided coefficients match within 1% (mean a: 0.415 vs 0.419).
  // var/a/b arithmetic runs as ONE scalar loop over the 80K-float grid
  // instead of six whole-plane cv:: ops (multiply/subtract/add/divide each
  // re-walked 320 KB; measured 1.0 -> 0.55 ms, output identical).
  //
  // ARM takes the fully-fused row-streaming version of this whole stretch
  // (gauss5 + band-pass pooling + guided-stats source; the blurred plane
  // never exists in memory) -- outputs verified bit-exact, and under
  // 4-worker DRAM contention it is 1.90 -> 1.47 ms. The AbsDiffPool4 call
  // further down stays for the non-fused paths only.
  bool luma_prepared = false;
  bool luma_fused = false;
  bool guided_strength_fused = false;
  bool quarter_texture_fused = false;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
  if (FastSkipLumaNr()) {
    a_q16.create(quarter, CV_16U);
    b_q16.create(quarter, CV_16U);
    a_q16.setTo(4096);
    b_q16.setTo(0);
    mean_i.create(quarter, CV_32F);
    tex_q.create(quarter, CV_8U);
    tex_q.setTo(0);
    for (int y = 0; y < quarter.height; ++y) {
      const uchar *src = y8.ptr<uchar>((std::min)(y * 4, y8.rows - 1));
      float *dst = mean_i.ptr<float>(y);
      for (int x = 0; x < quarter.width; ++x)
        dst[x] = static_cast<float>(src[(std::min)(x * 4, y8.cols - 1)]);
    }
    luma_prepared = true;
    luma_fused = true;
    guided_strength_fused = true;
    quarter_texture_fused = true;
  } else if (UseNeonGauss5() && UseNeonGuided() && UseFusedLumaChain()) {
    if (!front_luma_streamed)
      FusedLumaChainNeon(y8, hf_q8, colsum, yq8, sq_q, g5_tmp_full,
                         FastLumaLiteEnabled());
    if (UseStreamedGuidedStatsNeon()) {
      GuidedStatsStreamedNeon(yq8, sq_q, a_q16, b_q16, mean_i,
                              guided_strength_q8, 20.0f * luma_eps_scale);
      guided_strength_fused = true;
    } else {
      GuidedStatsFromDecimNeon(yq8, sq_q, a_q16, b_q16, mean_i,
                               20.0f * luma_eps_scale);
    }
    luma_prepared = true;
    luma_fused = true;
  }
#endif
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  // The exact x86 stream is valid only for an independent Mat. OpenCV allows
  // GaussianBlur on an ROI to read the enclosing parent across ROI borders;
  // preserve that behavior by retaining the legacy path for every submatrix
  // or non-contiguous input.
  if (!luma_prepared && quarter.width >= 2 && quarter.height >= 2 &&
      CpuHasAvx2Output() && UseStreamedLumaAvx2() &&
      UseFusedQuarterTextureAvx2() && y8.isContinuous() &&
      !y8.isSubmatrix()) {
    FusedLumaChainAvx2Exact(y8, tex_q, yq8, sq_q, FastLumaLiteEnabled());
    luma_prepared = true;
    quarter_texture_fused = true;
  }
#endif
  if (!luma_prepared) Gauss5U8(y8, y_bl, g5_tmp_full);
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  // On the fallback path, consume y_bl only once for all quarter-grid luma
  // products; the opt-out supports bit-exact same-binary performance A/B.
  if (!quarter_texture_fused && !luma_fused &&
      quarter.width >= 2 && quarter.height >= 2 &&
      CpuHasAvx2Output() && UseFusedQuarterTextureAvx2()) {
    FusedQuarterTextureAvx2(y8, y_bl, tex_q, yq8, sq_q, luma_hf_ring,
                            luma_hs_ring);
    quarter_texture_fused = true;
  }
#endif
  // Gain-adaptive variance threshold. The quarter-grid fast implementation
  // is slightly stronger than the HDR reference at the same numerical eps,
  // so cap the high-gain value at 20 to retain the same strong-edge contrast.
  const float luma_nr_eps =
      (linear_input
           ? static_cast<float>(8 + ((20 - 8) * gain_t_q8 + 128) / 256)
           : 20.0f) *
      luma_eps_scale;
#if defined(CYPERSTEREO_HAVE_NEON)
  if (!luma_fused && UseNeonGuided()) {
    GuidedStatsIntNeon(y_bl, a_q16, b_q16, mean_i, 20.0f * luma_eps_scale);
  } else if (!luma_fused)
#else
  if (!luma_fused)
#endif
  {
    if (!quarter_texture_fused)
      cv::resize(y_bl, yq8, quarter, 0, 0, cv::INTER_NEAREST);
    const cv::Size w3(3, 3);
    if (!quarter_texture_fused)
      cv::multiply(yq8, yq8, sq_q, 1.0, CV_16U);
    bool guided_stats_fused = false;
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
    if (CpuHasAvx2Output() && UseStreamedGuidedCoeffAvx2() &&
        FastFusedGuidedStatsEnabled() && quarter.width >= 8 &&
        (quarter.width & 7) == 0 && quarter.height >= 2) {
      FastGuidedStatsCoeffStreamedAvx2(yq8, sq_q, luma_nr_eps,
                                       guided_strength_q8, mean_i, a_q16,
                                       b_q16);
      guided_stats_fused = true;
      guided_strength_fused = true;
    }
#endif
    if (!guided_stats_fused) {
      cv::boxFilter(yq8, mean_i, CV_32F, w3, cv::Point(-1, -1), true,
                    cv::BORDER_REFLECT);
      cv::boxFilter(sq_q, mean_ii, CV_32F, w3, cv::Point(-1, -1), true,
                    cv::BORDER_REFLECT);
    }
    // a,b are quantized to fixed point HERE (a Q12, b Q4) and the smoothing
    // box3 runs on u16 planes: vs f32 boxes + convertTo this is 1.08 ->
    // 0.70 ms and the rounding lands within 1 LSB of the f32 path (the box
    // average smooths the quantization noise).
    bool guided_coeff_done = guided_stats_fused;
    bool guided_smooth_done = guided_stats_fused;
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
    if (guided_stats_fused) {
    } else if (CpuHasAvx2Output() && UseStreamedGuidedCoeffAvx2() &&
        quarter.width >= 2 && quarter.height >= 2) {
      FastGuidedCoeffStrengthStreamedAvx2(
          mean_i, mean_ii, luma_nr_eps, guided_strength_q8,
          a_q16, b_q16);
      guided_coeff_done = true;
      guided_smooth_done = true;
      guided_strength_fused = true;
    } else if (CpuHasAvx2Output()) {
      FastGuidedRawCoeffAvx2(mean_i, mean_ii, luma_nr_eps, a_q, b_q);
      guided_coeff_done = true;
    }
#endif
    if (!guided_coeff_done) {
      a_q.create(quarter, CV_16U);
      b_q.create(quarter, CV_16U);
      for (int y = 0; y < quarter.height; ++y) {
        const float *pi = mean_i.ptr<float>(y);
        const float *pii = mean_ii.ptr<float>(y);
        ushort *pa = a_q.ptr<ushort>(y);
        ushort *pb = b_q.ptr<ushort>(y);
        for (int x = 0; x < quarter.width; ++x) {
          const float m = pi[x];
          float v = pii[x] - m * m;
          if (v < 0.f) v = 0.f;
          const float a = v / (v + luma_nr_eps);
          pa[x] = static_cast<ushort>(a * 4096.0f + 0.5f);
          pb[x] = static_cast<ushort>((m - a * m) * 16.0f + 0.5f);
        }
      }
    }
    if (!guided_smooth_done) {
      cv::boxFilter(a_q, a_q16, -1, w3, cv::Point(-1, -1), true,
                    cv::BORDER_REFLECT);
      cv::boxFilter(b_q, b_q16, -1, w3, cv::Point(-1, -1), true,
                    cv::BORDER_REFLECT);
    }
  }
  // The quality/reference HDR path blends guided luma NR from 25% at 1x to
  // 75% at the sensor's 8x ceiling.  The legacy fused path used the full
  // guided result at every gain.  Blend the quarter-grid coefficients here,
  // before the fused output, so the fast-balanced path follows the same
  // gain-adaptive intent without adding a full-resolution pass.
  if (linear_input && !guided_strength_fused) {
    const int strength_q8 = guided_strength_q8;
    bool guided_strength_done = false;
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
    if (CpuHasAvx2Output()) {
      FastGuidedStrengthAvx2(a_q16, b_q16, strength_q8);
      guided_strength_done = true;
    }
#endif
    if (!guided_strength_done) {
      for (int y = 0; y < quarter.height; ++y) {
        ushort *pa = a_q16.ptr<ushort>(y);
        ushort *pb = b_q16.ptr<ushort>(y);
        for (int x = 0; x < quarter.width; ++x) {
          const int one_minus_a = 4096 - pa[x];
          pa[x] = static_cast<ushort>(
              4096 - ((one_minus_a * strength_q8 + 128) >> 8));
          pb[x] = static_cast<ushort>(
              (static_cast<int>(pb[x]) * strength_q8 + 128) >> 8);
        }
      }
    }
  }
  const auto detail_t2 = detail_now();

  // a in [0,1] -> Q12; b in [0,255] -> Q4. y' = (a*y + (b<<8) + 2048) >> 12.
  // The coefficient planes stay on the quarter grid; the output loop
  // expands them NN (bilinear upsampling cost 0.65 ms/frame and measurably
  // changed < 0.11% of pixels; residual 4px-seam energy on flat walls is
  // 0.43 vs 0.30 DN -- invisible at unity zoom).

  // Materialize the half-resolution source chroma before building the gate.
  // Besides feeding the NR below, a coherent 2x2 half-grid colour vector is
  // the evidence that a dark area contains real colour rather than random
  // red/blue sensor noise.  The old gate looked only at luma, so saturated
  // dark blue/red patches were forced all the way to grey before gamma.
  if (!have_chroma) {
    cv::resize(color, bgr_h, half, 0, 0, cv::INTER_AREA);
    cv::cvtColor(bgr_h, ycc_h, cv::COLOR_BGR2YCrCb);
    cv::split(ycc_h, ch_h);
  }
  const auto detail_t2a = detail_now();

  // Ordinary half-grid chroma NR candidate plus a much wider stable base
  // colour. The latter spans roughly 28x28 full-resolution pixels, wide
  // enough to average out isolated sensor speckles and demosaic colour beats
  // without erasing a genuine coloured surface.
  const cv::Size base_window(7, 7);
  bool chroma_fullstream = false;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
  // Preserve all four observable planes bit-for-bit while avoiding complete
  // Gaussian-u16, resized, and box-filter temporaries. The streamed kernel
  // is deliberately upstream of the gate: base_cr_q/base_cb_q and cr_h/cb_h
  // retain their existing types, geometry, border rules and rounding, so a
  // u16 gate implementation can be applied independently after this patch.
  if (FastSkipChromaFilter()) {
    ch_h[1].copyTo(cr_h);
    ch_h[2].copyTo(cb_h);
    base_cr_q.create(quarter, CV_8U);
    base_cb_q.create(quarter, CV_8U);
    for (int y = 0; y < quarter.height; ++y) {
      const uchar *cr0 = cr_h.ptr<uchar>(y * 2);
      const uchar *cb0 = cb_h.ptr<uchar>(y * 2);
      uchar *dcr = base_cr_q.ptr<uchar>(y);
      uchar *dcb = base_cb_q.ptr<uchar>(y);
      for (int x = 0; x < quarter.width; ++x) {
        const int hx = x * 2;
        dcr[x] = cr0[hx];
        dcb[x] = cb0[hx];
      }
    }
    chroma_fullstream = true;
  } else if (UseNeonGauss5() && UseChromaFullStreamNeon() &&
      half.width >= 8 && half.height >= 8 &&
      (half.width & 1) == 0 && (half.height & 1) == 0) {
    cr_h.create(half, CV_8U);
    cb_h.create(half, CV_8U);
    base_cr_q.create(quarter, CV_8U);
    base_cb_q.create(quarter, CV_8U);
    chroma_gauss_ring_cr.create(8, half.width, CV_16U);
    chroma_gauss_ring_cb.create(8, half.width, CV_16U);
    chroma_box_ring_cr.create(8, quarter.width, CV_16U);
    chroma_box_ring_cb.create(8, quarter.width, CV_16U);
    chroma_down_cr.create(1, quarter.width, CV_8U);
    chroma_down_cb.create(1, quarter.width, CV_8U);
    const cyper_chroma_proto::Scratch scratch = {
        chroma_gauss_ring_cr.ptr<uint16_t>(),
        chroma_gauss_ring_cb.ptr<uint16_t>(),
        chroma_box_ring_cr.ptr<uint16_t>(),
        chroma_box_ring_cb.ptr<uint16_t>(),
        chroma_down_cr.ptr<uint8_t>(), chroma_down_cb.ptr<uint8_t>()};
    const int status = (FastChromaLiteEnabled()
                            ? cyper_chroma_proto::ChromaGauss3AreaBox7Neon
                            : cyper_chroma_proto::ChromaGaussAreaBox7Neon)(
        ch_h[1].ptr<uint8_t>(), ch_h[1].step,
        ch_h[2].ptr<uint8_t>(), ch_h[2].step,
        cr_h.ptr<uint8_t>(), cr_h.step, cb_h.ptr<uint8_t>(), cb_h.step,
        base_cr_q.ptr<uint8_t>(), base_cr_q.step,
        base_cb_q.ptr<uint8_t>(), base_cb_q.step,
        half.width, half.height, scratch);
    CV_Assert(status == 0);
    chroma_fullstream = true;
  }
#endif
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  if (CpuHasAvx2Output() && UseChromaFullStreamAvx2() &&
      half.width >= 8 && half.height >= 8 &&
      (half.width & 1) == 0 && (half.height & 1) == 0) {
    cr_h.create(half, CV_8U);
    cb_h.create(half, CV_8U);
    base_cr_q.create(quarter, CV_8U);
    base_cb_q.create(quarter, CV_8U);
    chroma_gauss_ring_cr.create(8, half.width, CV_16U);
    chroma_gauss_ring_cb.create(8, half.width, CV_16U);
    chroma_box_ring_cr.create(8, quarter.width, CV_16U);
    chroma_box_ring_cb.create(8, quarter.width, CV_16U);
    chroma_down_cr.create(1, quarter.width, CV_8U);
    chroma_down_cb.create(1, quarter.width, CV_8U);
    const cyper_chroma_x86_proto::Scratch scratch = {
        chroma_gauss_ring_cr.ptr<uint16_t>(),
        chroma_gauss_ring_cb.ptr<uint16_t>(),
        chroma_box_ring_cr.ptr<uint16_t>(),
        chroma_box_ring_cb.ptr<uint16_t>(),
        chroma_down_cr.ptr<uint8_t>(), chroma_down_cb.ptr<uint8_t>()};
    const int status =
        (FastChromaLiteEnabled()
             ? cyper_chroma_x86_proto::ChromaGauss3AreaBox7Avx2
             : cyper_chroma_x86_proto::ChromaGaussAreaBox7Avx2)(
        ch_h[1].ptr<uint8_t>(), ch_h[1].step,
        ch_h[2].ptr<uint8_t>(), ch_h[2].step,
        cr_h.ptr<uint8_t>(), cr_h.step, cb_h.ptr<uint8_t>(), cb_h.step,
        base_cr_q.ptr<uint8_t>(), base_cr_q.step,
        base_cb_q.ptr<uint8_t>(), base_cb_q.step,
        half.width, half.height, scratch);
    CV_Assert(status == 0);
    chroma_fullstream = true;
  }
#endif
  if (!chroma_fullstream) {
    Gauss5U8(ch_h[1], cr_h, g5_tmp_half);
    Gauss5U8(ch_h[2], cb_h, g5_tmp_half);
    cv::resize(cr_h, base_cr_q, quarter, 0, 0, cv::INTER_AREA);
    cv::resize(cb_h, base_cb_q, quarter, 0, 0, cv::INTER_AREA);
    cv::boxFilter(base_cr_q, base_cr_q, -1, base_window,
                  cv::Point(-1, -1), true, cv::BORDER_REFLECT);
    cv::boxFilter(base_cb_q, base_cb_q, -1, base_window,
                  cv::Point(-1, -1), true, cv::BORDER_REFLECT);
  }
  const auto detail_t2b = detail_now();

  // Gate maps at quarter res. Texture suppression remains available for
  // dense near-neutral aliasing, while coherent real chroma establishes a
  // minimum keep value.  This mirrors the HDR quality path: strong colour is
  // only lightly filtered; aggressive attenuation is reserved for locally
  // neutral noise/false colour.
  // The band-pass energy |y8 - y_bl| is STILL evaluated at full res (see
  // note d in the header comment) -- AbsDiffPool4 only fuses the pooling.
  // (On the ARM fused-luma path hf_q8 was already produced above.)
  if (!quarter_texture_fused) {
    if (!luma_fused) AbsDiffPool4(y8, y_bl, hf_q8, colsum);
    cv::GaussianBlur(hf_q8, tex_q, cv::Size(3, 3), 0);
  }
  const bool ar0234_precise = linear_input && UseAr0234Luma(full);
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
  // All paths (including streamed NEON) have finished measuring the
  // unmodified image. Reuse the now-dead blur plane for the output so
  // neither the RAW input nor the chroma/texture decisions are changed.
  if (ar0234_precise) {
    ar0234_luma::Process(y8, y_bl, ar0234_luma::Settings(sensor_gain, nr_exposure));
    std::swap(y8, y_bl);
  }
#endif
  const auto detail_t2c = detail_now();
  residual_keep_q8.create(quarter, CV_8U);
  chroma_blend_q8.create(quarter, CV_8U);
  hue_protect_q8.create(quarter, CV_8U);
  hue_min_keep_q8.create(quarter, CV_8U);
  // The shadow gate (0 at/below Y=16, 1 at/above Y=64) was tuned on the
  // LINEAR pipeline; luma now arrives tone-mapped by the WB LUT, so map
  // the thresholds through the same curve to keep the gate firing on the
  // same scene content.
  // Digital exposure multiplies luma before this gate. Scale the shadow
  // band with it, or a region that was dark enough to suppress chroma noise
  // is lifted into the "keep" band and the noise comes back as colour.
  double gate_exposure = exposure_scale;
#if (defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)) || \
    defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  if (stream_wb != nullptr && stream_wb->DisplayExposure() >= 1.0)
    gate_exposure = stream_wb->DisplayExposure();
#endif
  if (!(gate_exposure >= 1.0)) gate_exposure = 1.0;
  if (gate_exposure > 8.0) gate_exposure = 8.0;
  float shadow_lo = static_cast<float>(linear_input ? 16.0 * gate_exposure
                                                    : ToneEncode(16.0));
  float shadow_hi = static_cast<float>(linear_input ? 64.0 * gate_exposure
                                                    : ToneEncode(64.0));
  if (linear_input && shadow_hi > 220.0f) {
    shadow_lo *= 220.0f / shadow_hi;
    shadow_hi = 220.0f;
  }
  const float kShadowLo = shadow_lo;
  const float kShadowHi = shadow_hi;
  const float kShadowScale = 255.0f / (kShadowHi - kShadowLo);
  // The saturation gain (HSC) is folded into the keep gate, which turns it
  // from a Q8 attenuator (255 = 1.0x) into a Q7 chroma gain (128 = 1.0x,
  // 255 = ~2.0x); the multiply loop below shifts by 7 accordingly. Shadow /
  // texture desaturation still wins where the gate is low.
  static const int kSatQ128 =
      static_cast<int>(IspSaturation() * 128.0 + 0.5);
  // These planes are thread_local scratch owned by the submitting ISP
  // thread. Capture explicit addresses before dispatch: referring to the TLS
  // names from a worker would otherwise resolve that worker's empty scratch.
  const cv::Mat *gate_source_cr = &ch_h[1];
  const cv::Mat *gate_source_cb = &ch_h[2];
  const cv::Mat *gate_texture = &tex_q;
  const cv::Mat *gate_mean_luma = &mean_i;
  const cv::Mat *gate_base_cr = &base_cr_q;
  const cv::Mat *gate_base_cb = &base_cb_q;
  cv::Mat *gate_residual = &residual_keep_q8;
  cv::Mat *gate_blend = &chroma_blend_q8;
  cv::Mat *gate_hue = &hue_protect_q8;
  cv::Mat *gate_min_keep = &hue_min_keep_q8;
  const bool flat_chroma_nr = linear_input && FastFlatChromaEnabled();
  const auto gate_row = [&](int y, uchar *pr, uchar *pblend, uchar *phue,
                            uchar *pmin) {
    const int hy = y << 1;
    const uchar *src_cr0 = gate_source_cr->ptr<uchar>(hy);
    const uchar *src_cr1 = gate_source_cr->ptr<uchar>(hy + 1);
    const uchar *src_cb0 = gate_source_cb->ptr<uchar>(hy);
    const uchar *src_cb1 = gate_source_cb->ptr<uchar>(hy + 1);
    const uchar *pt = gate_texture->ptr<uchar>(y);
    const float *pl =
        gate_mean_luma->ptr<float>(y);  // box3 quarter luma ~ 12px LP
    const uchar *pbase_cr = gate_base_cr->ptr<uchar>(y);
    const uchar *pbase_cb = gate_base_cb->ptr<uchar>(y);
    int x = 0;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
    for (; x + 8 <= quarter.width; x += 8) {
      const int hx = x << 1;
      FastChromaGate8U16Neon(
          src_cr0 + hx, src_cr1 + hx, src_cb0 + hx, src_cb1 + hx,
          pt + x, pl + x, pbase_cr + x, pbase_cb + x, kShadowLo,
          kShadowScale, kSatQ128, flat_chroma_nr, pr + x, pblend + x,
          phue + x, pmin + x);
    }
#elif defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
    if (CpuHasAvx2Output()) {
      for (; x + 8 <= quarter.width; x += 8) {
        const int hx = x << 1;
        FastChromaGate8U16Avx2(
            src_cr0 + hx, src_cr1 + hx, src_cb0 + hx, src_cb1 + hx,
            pt + x, pl + x, pbase_cr + x, pbase_cb + x, kShadowLo,
            kShadowScale, kSatQ128, flat_chroma_nr, pr + x, pblend + x,
            phue + x, pmin + x);
      }
    }
#endif
    for (; x < quarter.width; ++x) {
      int strength = pt[x] * 30 - 195;
      strength = strength < 0 ? 0 : (strength > 255 ? 255 : strength);
      int shade = static_cast<int>((pl[x] - kShadowLo) * kShadowScale);
      shade = shade < 0 ? 0 : (shade > 255 ? 255 : shade);
      constexpr int kColorProtectLo = 10;
      constexpr int kColorProtectHi = 28;
      const int base_chroma =
          std::abs(static_cast<int>(pbase_cr[x]) - 128) +
          std::abs(static_cast<int>(pbase_cb[x]) - 128);
      int protect = (base_chroma - kColorProtectLo) * 255 /
                    (kColorProtectHi - kColorProtectLo);
      protect = protect < 0 ? 0 : (protect > 255 ? 255 : protect);

      // A stable low-frequency base is not random noise, even when it is dark
      // and only weakly coloured. Keep it exactly as the HDR joint ChromaNR
      // does; use shadow/texture confidence only on the residual around it.
      int residual_keep = shade * (255 - strength) / 255;

      // At a genuine colour edge the wide base is diluted, while the local
      // 2x2 half-grid vector remains coherent. Protect that residual in flat
      // or ordinary edge regions. On dense high-frequency texture require a
      // coloured wide base too, otherwise the vector is likely CFA moire.
      const int hx = x << 1;
      const int crv[4] = {static_cast<int>(src_cr0[hx]) - 128,
                          static_cast<int>(src_cr0[hx + 1]) - 128,
                          static_cast<int>(src_cr1[hx]) - 128,
                          static_cast<int>(src_cr1[hx + 1]) - 128};
      const int cbv[4] = {static_cast<int>(src_cb0[hx]) - 128,
                          static_cast<int>(src_cb0[hx + 1]) - 128,
                          static_cast<int>(src_cb1[hx]) - 128,
                          static_cast<int>(src_cb1[hx + 1]) - 128};
      const int sum_cr = crv[0] + crv[1] + crv[2] + crv[3];
      const int sum_cb = cbv[0] + cbv[1] + cbv[2] + cbv[3];
      const int vector_sum = std::abs(sum_cr) + std::abs(sum_cb);
      const int abs_sum = std::abs(crv[0]) + std::abs(crv[1]) +
                          std::abs(crv[2]) + std::abs(crv[3]) +
                          std::abs(cbv[0]) + std::abs(cbv[1]) +
                          std::abs(cbv[2]) + std::abs(cbv[3]);
      int color_protect = protect;
      if (vector_sum * 4 >= abs_sum * 3) {
        constexpr int kLocalProtectLo = 4;
        constexpr int kLocalProtectHi = 20;
        const int local_chroma = (vector_sum + 2) >> 2;
        int local_protect =
            (local_chroma - kLocalProtectLo) * 255 /
            (kLocalProtectHi - kLocalProtectLo);
        local_protect = local_protect < 0
                            ? 0
                            : (local_protect > 255 ? 255 : local_protect);
        if (strength > 0)
          local_protect = local_protect * protect / 255;
        residual_keep = (std::max)(residual_keep, local_protect);
        color_protect = (std::max)(color_protect, local_protect);
      }
      int residual_q7 = residual_keep * kSatQ128 / 255;
      if (residual_q7 > 255) residual_q7 = 255;
      // HDR ChromaNR blends 56.25% around neutral and only 15.625% on
      // stable saturated colour. Dense near-neutral texture may use the full
      // false-colour correction, while colour confidence reduces the blend.
      int blend_q8 = 144 + (40 - 144) * color_protect / 255;
      // Fade texture suppression continuously as stable colour confidence
      // rises.  A binary protect==0 gate caused a large blend discontinuity
      // around weakly coloured high-frequency detail.
      const int texture_blend = strength * (255 - protect) / 255;
      blend_q8 = (std::max)(blend_q8, texture_blend);
      int hue_q8 = color_protect;
      if (flat_chroma_nr) {
        FastFlatChromaCell(sum_cr, sum_cb, pbase_cr[x], pbase_cb[x],
                           residual_q7, blend_q8, hue_q8);
      }
      pr[x] = static_cast<uchar>(residual_q7);
      pblend[x] = static_cast<uchar>(blend_q8);
      phue[x] = static_cast<uchar>(hue_q8);
      pmin[x] = static_cast<uchar>(protect * 216 / 255);
    }
  };
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
  // The streamed tail keeps every intermediate in per-thread rings and
  // renders BGR rows directly, so it needs the exact 2x grid, the YCC row
  // kernel covering the whole width, and no alternative output target.
  const bool streamed_tail =
      !ar0234_precise && FastNeonStreamedTailEnabled() && FastNeonTailRowsEnabled() &&
      !FastSkipChromaMedian() && !output_uyvy && nv12 == nullptr &&
      tone_luts != nullptr && tone_luts->y_tone_segments_ok &&
      UseNeonOutput() && FastToneYccEnabled() && FastNeonYccRowEnabled() &&
      full.width == 2 * half.width &&
      full.height == 2 * half.height && half.width == 2 * quarter.width &&
      half.height == 2 * quarter.height && (half.width & 15) == 0 &&
      half.width >= 34 && y8.size() == full && a_q16.size() == quarter &&
      b_q16.size() == quarter;
#else
  const bool streamed_tail = false;
#endif
  if (!streamed_tail) {
    FastParallelForRows(quarter.height, "gate", [&](int y) {
      gate_row(y, gate_residual->ptr<uchar>(y), gate_blend->ptr<uchar>(y),
               gate_hue->ptr<uchar>(y), gate_min_keep->ptr<uchar>(y));
    });
  }
  const bool highlight_nr = linear_input && FastHighlightEnabled();
  const auto detail_t3 = detail_now();
  // Reconstruct the filtered chroma candidate on the half grid, then remove
  // isolated speckle with median3. The source half-grid chroma remains the
  // dominant term on real colour and edges in the blend below.
  const int base_q7 = (std::min)(kSatQ128, 255);
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  const bool fused_chroma_tail = !ar0234_precise && CpuHasAvx2Output() &&
                                 FastFusedChromaTailEnabled() &&
                                 half.width >= 34;
#else
  const bool fused_chroma_tail = false;
#endif
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
  const bool tail_rows = FastNeonTailRowsEnabled();
#endif
#if CV_SIMD128
  const cv::v_int32x4 round63 = cv::v_setall_s32(63);
  const cv::v_int32x4 round64 = cv::v_setall_s32(64);
  const cv::v_int32x4 base_gain = cv::v_setall_s32(base_q7);
  const cv::v_int16x8 offset128 = cv::v_setall_s16(128);
  const auto reconstruct8 = [&](const cv::v_uint16x8 &value_u,
                                const cv::v_uint16x8 &base_u,
                                const cv::v_uint16x8 &keep_u) {
    const cv::v_int16x8 base_s =
        cv::v_reinterpret_as_s16(base_u) - offset128;
    const cv::v_int16x8 residual_s =
        cv::v_reinterpret_as_s16(value_u) -
        cv::v_reinterpret_as_s16(base_u);
    cv::v_int32x4 base0, base1, residual0, residual1;
    cv::v_uint32x4 keep0_u, keep1_u;
    cv::v_expand(base_s, base0, base1);
    cv::v_expand(residual_s, residual0, residual1);
    cv::v_expand(keep_u, keep0_u, keep1_u);
    cv::v_int32x4 delta0 =
        base0 * base_gain +
        residual0 * cv::v_reinterpret_as_s32(keep0_u);
    cv::v_int32x4 delta1 =
        base1 * base_gain +
        residual1 * cv::v_reinterpret_as_s32(keep1_u);
    const cv::v_int32x4 neg0 = delta0 < cv::v_setzero_s32();
    const cv::v_int32x4 neg1 = delta1 < cv::v_setzero_s32();
    delta0 = (delta0 + ((neg0 & round63) | (~neg0 & round64))) >> 7;
    delta1 = (delta1 + ((neg1 & round63) | (~neg1 & round64))) >> 7;
    return cv::v_pack(delta0, delta1) + offset128;
  };
#endif
  // These planes are static thread_local scratch in the caller.  Capture
  // their resolved addresses before dispatch; referring to the Mat names in
  // a helper would instead select that helper thread's empty TLS instance.
  cv::Mat *const reconstruct_planes[2] = {&cr_h, &cb_h};
  const cv::Mat *const reconstruct_bases[2] = {&base_cr_q, &base_cb_q};
  const cv::Mat *const reconstruct_keep = &residual_keep_q8;
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
  // The chroma base is an area average. Restore its cell-centred phase
  // before the median pass, otherwise a 4-pixel staircase remains even
  // with smooth final 4:2:0 reconstruction. Reuse the median scratch.
  if (ar0234_precise) {
    cv::resize(residual_keep_q8, ch_h[0], half, 0, 0, cv::INTER_LINEAR);
    cv::resize(base_cr_q, cr_med_h, half, 0, 0, cv::INTER_LINEAR);
    cv::resize(base_cb_q, cb_med_h, half, 0, 0, cv::INTER_LINEAR);
    const cv::Mat *const bases[2] = {&cr_med_h, &cb_med_h};
    const cv::Mat *const keep = &ch_h[0];
    FastParallelForRows(half.height, "reconstruct", [&](int y) {
      const uchar *k = keep->ptr<uchar>(y);
      for (int c = 0; c < 2; ++c) {
        uchar *v = reconstruct_planes[c]->ptr<uchar>(y);
        const uchar *base = bases[c]->ptr<uchar>(y);
        int x = 0;
#if CV_SIMD128
        for (; x + 8 <= half.width; x += 8) {
          const auto value = reconstruct8(cv::v_load_expand(v + x),
                                          cv::v_load_expand(base + x),
                                          cv::v_load_expand(k + x));
          cv::v_pack_u_store(v + x, value);
        }
#endif
        for (; x < half.width; ++x) {
          const int delta = (base[x] - 128) * base_q7 + (v[x] - base[x]) * k[x];
          const int rounded = delta >= 0 ? (delta + 64) >> 7 : -((-delta + 64) >> 7);
          v[x] = cv::saturate_cast<uchar>(128 + rounded);
        }
      }
    });
  }
#endif
  FastParallelForRows(fused_chroma_tail || streamed_tail || ar0234_precise ? 0 : half.height / 2,
                      "reconstruct",
                      [&](int pair_row) {
    const int y = pair_row << 1;
    const int yq = (std::min)(y >> 1, quarter.height - 1);
    const uchar *pr = reconstruct_keep->ptr<uchar>(yq);
    for (int channel = 0; channel < 2; ++channel) {
      cv::Mat *plane = reconstruct_planes[channel];
      const uchar *pbase = reconstruct_bases[channel]->ptr<uchar>(yq);
      uchar *pv0 = plane->ptr<uchar>(y);
      uchar *pv1 = plane->ptr<uchar>(y + 1);
      int x = 0;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
      if (tail_rows)
        x = FastReconstructRowPairNeon(pbase, pr, pv0, pv1, half.width,
                                       base_q7);
#endif
#if CV_SIMD128 || \
    (defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__))
      for (; x + 16 <= half.width; x += 16) {
        const int xq = x >> 1;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
        FastReconstructCoefficients16Neon coefficient;
        FastPrepareReconstruct16Neon(pbase + xq, pr + xq, base_q7,
                                     coefficient);
        vst1q_u8(pv0 + x,
                 FastReconstructChroma16Neon(pv0 + x, coefficient));
        vst1q_u8(pv1 + x,
                 FastReconstructChroma16Neon(pv1 + x, coefficient));
#elif defined(__AVX2__) || defined(_M_AVX2)
        const __m128i base8 = _mm_loadl_epi64(
            reinterpret_cast<const __m128i *>(pbase + xq));
        const __m128i keep8 = _mm_loadl_epi64(
            reinterpret_cast<const __m128i *>(pr + xq));
        const __m128i base16 = _mm_unpacklo_epi8(base8, base8);
        const __m128i keep16 = _mm_unpacklo_epi8(keep8, keep8);
        const auto reconstruct_row = [&](uchar *pv) {
          const __m128i value = _mm_loadu_si128(
              reinterpret_cast<const __m128i *>(pv + x));
          _mm_storeu_si128(
              reinterpret_cast<__m128i *>(pv + x),
              FastReconstructChroma16Avx2(value, base16, keep16, base_q7));
        };
#else
        cv::v_uint8x16 base8 = cv::v_load_low(pbase + xq);
        cv::v_uint8x16 keep8 = cv::v_load_low(pr + xq);
        cv::v_uint8x16 base16, keep16, unused;
        cv::v_zip(base8, base8, base16, unused);
        cv::v_zip(keep8, keep8, keep16, unused);
        cv::v_uint16x8 base_lo, base_hi;
        cv::v_uint16x8 keep_lo, keep_hi;
        cv::v_expand(base16, base_lo, base_hi);
        cv::v_expand(keep16, keep_lo, keep_hi);
        const auto reconstruct_row = [&](uchar *pv) {
          cv::v_uint16x8 value_lo, value_hi;
          cv::v_expand(cv::v_load(pv + x), value_lo, value_hi);
          cv::v_store(pv + x,
                      cv::v_pack_u(reconstruct8(value_lo, base_lo, keep_lo),
                                   reconstruct8(value_hi, base_hi, keep_hi)));
        };
#endif
#if !defined(CYPERSTEREO_HAVE_NEON) || !defined(__aarch64__)
        reconstruct_row(pv0);
        reconstruct_row(pv1);
#endif
      }
#endif
      for (; x < half.width; ++x) {
        const int xq = (std::min)(x >> 1, quarter.width - 1);
        const int base = pbase[xq];
        for (int row = 0; row < 2; ++row) {
          uchar *pv = row == 0 ? pv0 : pv1;
          const int delta = (base - 128) * base_q7 +
                            (static_cast<int>(pv[x]) - base) * pr[xq];
          const int rounded = delta >= 0 ? (delta + 64) >> 7
                                         : -((-delta + 64) >> 7);
          pv[x] = cv::saturate_cast<uchar>(128 + rounded);
        }
      }
    }
  });
  if (!fused_chroma_tail && !streamed_tail && (half.height & 1) != 0) {
    const int reconstruction_y = half.height - 1;
    const int yq = (std::min)(reconstruction_y >> 1,
                              quarter.height - 1);
    const uchar *pr = reconstruct_keep->ptr<uchar>(yq);
    for (int channel = 0; channel < 2; ++channel) {
      cv::Mat *plane = reconstruct_planes[channel];
      const uchar *pbase = reconstruct_bases[channel]->ptr<uchar>(yq);
      uchar *pv = plane->ptr<uchar>(reconstruction_y);
      for (int x = 0; x < half.width; ++x) {
        const int xq = (std::min)(x >> 1, quarter.width - 1);
        const int base = pbase[xq];
        const int delta = (base - 128) * base_q7 +
                          (static_cast<int>(pv[x]) - base) * pr[xq];
        const int rounded = delta >= 0 ? (delta + 64) >> 7
                                       : -((-delta + 64) >> 7);
        pv[x] = cv::saturate_cast<uchar>(128 + rounded);
      }
    }
  }
  if (!fused_chroma_tail && !streamed_tail && !FastSkipChromaMedian()) {
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
    FastMedian3U8Neon(cr_h, cr_med_h);
    FastMedian3U8Neon(cb_h, cb_med_h);
#else
    cv::medianBlur(cr_h, cr_med_h, 3);
    cv::medianBlur(cb_h, cb_med_h, 3);
#endif
    std::swap(cr_h, cr_med_h);
    std::swap(cb_h, cb_med_h);
  }
  const auto detail_t4 = detail_now();

  // Match the HDR ChromaNR strength policy instead of replacing every pixel
  // by the half-resolution candidate. Blend and hue protection share this one
  // half-grid pass, avoiding a second read/write of both chroma planes while
  // preserving the exact scalar equations and rounding order.
  const auto round_shift8_signed = [](int value) {
    return value >= 0 ? (value + 128) >> 8 : -((-value + 128) >> 8);
  };
  const bool hue_guard = linear_input && FastBalancedHueGuardEnabled();
  constexpr int kSaturatedChroma = 8;
  constexpr int kMaxHueTanQ8 = 9;  // tan(about 2 degrees) * 256
  static const std::array<int32_t, 257> reciprocal_q15 = [] {
    std::array<int32_t, 257> v{};
    for (int d = 1; d <= 256; ++d)
      v[d] = (32768 + d / 2) / d;
    return v;
  }();
  const auto scale_signed = [&](int value, int magnitude, int divisor) {
    const int product = std::abs(value * magnitude);
    const int scaled =
        (product * reciprocal_q15[divisor] + 16384) >> 15;
    return value < 0 ? -scaled : scaled;
  };
  const auto apply_hue_guard = [&](int cr0, int cb0, int xq,
                                   const uchar *pbase_cr,
                                   const uchar *pbase_cb, int &cr, int &cb) {
    const int mag0 = std::abs(cr0) + std::abs(cb0);
    if (mag0 < kSaturatedChroma) return;
    const int dot = cr0 * cr + cb0 * cb;
    const int cross = std::abs(cr0 * cb - cb0 * cr);
    const int mag1 = std::abs(cr) + std::abs(cb);
    const int base_chroma =
        std::abs(static_cast<int>(pbase_cr[xq]) - 128) +
        std::abs(static_cast<int>(pbase_cb[xq]) - 128);
    constexpr int kProtectLo = 10;
    constexpr int kProtectHi = 28;
    int protect = (base_chroma - kProtectLo) * 255 /
                  (kProtectHi - kProtectLo);
    protect = protect < 0 ? 0 : (protect > 255 ? 255 : protect);
    const int min_keep_q8 = protect * 216 / 255;
    const int min_mag = (mag0 * min_keep_q8 + 128) >> 8;
    const bool hue_ok = dot > 0 && cross * 256 <= kMaxHueTanQ8 * dot;
    if (!hue_ok || mag1 < min_mag) {
      const int target_mag = (std::max)(mag1, min_mag);
      cr = scale_signed(cr0, target_mag, mag0);
      cb = scale_signed(cb0, target_mag, mag0);
    }
  };
  const cv::Mat *blend_source_cr = &ch_h[1];
  const cv::Mat *blend_source_cb = &ch_h[2];
  const cv::Mat *blend_map = &chroma_blend_q8;
  const cv::Mat *blend_hue_map = &hue_protect_q8;
  const cv::Mat *blend_min_map = &hue_min_keep_q8;
  const cv::Mat *blend_base_cr = &base_cr_q;
  const cv::Mat *blend_base_cb = &base_cb_q;
  const auto blend_row_maps = [&](int y, uchar *dst_cr, uchar *dst_cb,
                                  const uchar *pblend, const uchar *phue,
                                  const uchar *pmin) {
    const uchar *src_cr = blend_source_cr->ptr<uchar>(y);
    const uchar *src_cb = blend_source_cb->ptr<uchar>(y);
    const int yq = (std::min)(y >> 1, quarter.height - 1);
    const uchar *pbase_cr = blend_base_cr->ptr<uchar>(yq);
    const uchar *pbase_cb = blend_base_cb->ptr<uchar>(yq);
    int x = 0;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
    if (tail_rows)
      x = FastBlendRowNeon(src_cr, src_cb, dst_cr, dst_cb, pblend, phue,
                           pmin, hue_guard, half.width);
    for (; x + 16 <= half.width; x += 16) {
      const int xq = x >> 1;
      FastBlendHue16Neon(
          src_cr + x, src_cb + x, dst_cr + x, dst_cb + x, pblend + xq,
          phue + xq, pmin + xq, hue_guard, dst_cr + x, dst_cb + x);
    }
#elif CV_SIMD128
#if defined(__AVX2__) || defined(_M_AVX2)
    // Bit-exact signed round((filtered-source)*alpha/256) without expanding
    // to i32.  abs(delta)*alpha is at most 255*255=65025, and +128 is at
    // most 65153, so the unsigned u16 multiply/round cannot overflow.  The
    // sign restore reproduces the scalar +128/-128 symmetric rounding.
    const auto blend16_avx2 = [&](const __m256i source_u16,
                                  const __m256i filtered_u16,
                                  const __m256i alpha_u16) {
      const __m256i delta =
          _mm256_sub_epi16(filtered_u16, source_u16);
      const __m256i sign = _mm256_srai_epi16(delta, 15);
      const __m256i magnitude = _mm256_abs_epi16(delta);
      const __m256i product =
          _mm256_mullo_epi16(magnitude, alpha_u16);
      const __m256i rounded = _mm256_srli_epi16(
          _mm256_add_epi16(product, _mm256_set1_epi16(128)), 8);
      const __m256i signed_rounded = _mm256_sub_epi16(
          _mm256_xor_si256(rounded, sign), sign);
      return _mm256_add_epi16(source_u16, signed_rounded);
    };
#else
    const cv::v_int32x4 round127 = cv::v_setall_s32(127);
    const cv::v_int32x4 round128 = cv::v_setall_s32(128);
    const auto blend8 = [&](const cv::v_uint16x8 &source_u,
                            const cv::v_uint16x8 &filtered_u,
                            const cv::v_uint16x8 &alpha_u) {
      const cv::v_int16x8 source_s = cv::v_reinterpret_as_s16(source_u);
      const cv::v_int16x8 delta_s =
          cv::v_reinterpret_as_s16(filtered_u) - source_s;
      cv::v_int32x4 d0, d1;
      cv::v_uint32x4 a0_u, a1_u;
      cv::v_expand(delta_s, d0, d1);
      cv::v_expand(alpha_u, a0_u, a1_u);
      cv::v_int32x4 p0 = d0 * cv::v_reinterpret_as_s32(a0_u);
      cv::v_int32x4 p1 = d1 * cv::v_reinterpret_as_s32(a1_u);
      const cv::v_int32x4 neg0 = p0 < cv::v_setzero_s32();
      const cv::v_int32x4 neg1 = p1 < cv::v_setzero_s32();
      p0 = (p0 + ((neg0 & round127) | (~neg0 & round128))) >> 8;
      p1 = (p1 + ((neg1 & round127) | (~neg1 & round128))) >> 8;
      return source_s + cv::v_pack(p0, p1);
    };
#endif
    for (; x + 16 <= half.width; x += 16) {
      const int xq = x >> 1;
#if defined(__AVX2__) || defined(_M_AVX2)
      const __m128i alpha8 = _mm_loadl_epi64(
          reinterpret_cast<const __m128i *>(pblend + xq));
      const __m128i alpha16 = _mm_unpacklo_epi8(alpha8, alpha8);
      const __m256i alpha_u16 = _mm256_cvtepu8_epi16(alpha16);
      const __m256i src_cr_u16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
          reinterpret_cast<const __m128i *>(src_cr + x)));
      const __m256i src_cb_u16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
          reinterpret_cast<const __m128i *>(src_cb + x)));
      const __m256i dst_cr_u16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
          reinterpret_cast<const __m128i *>(dst_cr + x)));
      const __m256i dst_cb_u16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
          reinterpret_cast<const __m128i *>(dst_cb + x)));
      __m256i cr_out_u16 =
          blend16_avx2(src_cr_u16, dst_cr_u16, alpha_u16);
      __m256i cb_out_u16 =
          blend16_avx2(src_cb_u16, dst_cb_u16, alpha_u16);
#else
      cv::v_uint8x16 alpha8 = cv::v_load_low(pblend + xq);
      cv::v_uint8x16 alpha16, unused;
      cv::v_zip(alpha8, alpha8, alpha16, unused);
      cv::v_uint16x8 alpha_lo, alpha_hi;
      cv::v_uint16x8 src_cr_lo, src_cr_hi, src_cb_lo, src_cb_hi;
      cv::v_uint16x8 dst_cr_lo, dst_cr_hi, dst_cb_lo, dst_cb_hi;
      cv::v_expand(alpha16, alpha_lo, alpha_hi);
      cv::v_expand(cv::v_load(src_cr + x), src_cr_lo, src_cr_hi);
      cv::v_expand(cv::v_load(src_cb + x), src_cb_lo, src_cb_hi);
      cv::v_expand(cv::v_load(dst_cr + x), dst_cr_lo, dst_cr_hi);
      cv::v_expand(cv::v_load(dst_cb + x), dst_cb_lo, dst_cb_hi);
      const cv::v_uint8x16 cr_out = cv::v_pack_u(
          blend8(src_cr_lo, dst_cr_lo, alpha_lo),
          blend8(src_cr_hi, dst_cr_hi, alpha_hi));
      const cv::v_uint8x16 cb_out = cv::v_pack_u(
          blend8(src_cb_lo, dst_cb_lo, alpha_lo),
          blend8(src_cb_hi, dst_cb_hi, alpha_hi));
      cv::v_store(dst_cr + x, cr_out);
      cv::v_store(dst_cb + x, cb_out);
#endif

      unsigned guard_lanes = 0;
      if (hue_guard) {
#if defined(__AVX2__) || defined(_M_AVX2)
        const __m128i active_q = _mm_loadl_epi64(
            reinterpret_cast<const __m128i *>(phue + xq));
        if (_mm_cvtsi128_si64(active_q) != 0) {
          const __m128i min_q = _mm_loadl_epi64(
              reinterpret_cast<const __m128i *>(pmin + xq));
          const __m128i active_bytes = _mm_unpacklo_epi8(active_q, active_q);
          const __m128i min_bytes = _mm_unpacklo_epi8(min_q, min_q);
          const __m256i active16 = _mm256_cvtepu8_epi16(active_bytes);
          const __m256i min_keep16 = _mm256_cvtepu8_epi16(min_bytes);
          FastApplyHueGuard16Avx2(
              src_cr_u16, src_cb_u16, active16, min_keep16,
              reciprocal_q15.data(), cr_out_u16, cb_out_u16);
        }
#else
        for (int lane = 0; lane < 16; ++lane)
          if (phue[(x + lane) >> 1] != 0) guard_lanes |= 1u << lane;
#endif
      }
#if defined(__AVX2__) || defined(_M_AVX2)
      const __m128i cr_out = _mm_packus_epi16(
          _mm256_castsi256_si128(cr_out_u16),
          _mm256_extracti128_si256(cr_out_u16, 1));
      const __m128i cb_out = _mm_packus_epi16(
          _mm256_castsi256_si128(cb_out_u16),
          _mm256_extracti128_si256(cb_out_u16, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_cr + x), cr_out);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_cb + x), cb_out);
#endif
      if (guard_lanes != 0) {
        for (int lane = 0; lane < 16; ++lane) {
          if ((guard_lanes & (1u << lane)) == 0) continue;
          const int px = x + lane;
          const int q = px >> 1;
          const int cr0 = static_cast<int>(src_cr[px]) - 128;
          const int cb0 = static_cast<int>(src_cb[px]) - 128;
          int cr = static_cast<int>(dst_cr[px]) - 128;
          int cb = static_cast<int>(dst_cb[px]) - 128;
          apply_hue_guard(cr0, cb0, q, pbase_cr, pbase_cb, cr, cb);
          cr = (std::max)(-128, (std::min)(cr, 127));
          cb = (std::max)(-128, (std::min)(cb, 127));
          dst_cr[px] = static_cast<uchar>(128 + cr);
          dst_cb[px] = static_cast<uchar>(128 + cb);
        }
      }
    }
#endif
    for (; x < half.width; ++x) {
      const int xq = (std::min)(x >> 1, quarter.width - 1);
      const int cr0 = static_cast<int>(src_cr[x]) - 128;
      const int cb0 = static_cast<int>(src_cb[x]) - 128;
      const int cr1 = static_cast<int>(dst_cr[x]) - 128;
      const int cb1 = static_cast<int>(dst_cb[x]) - 128;
      const int alpha_q8 = pblend[xq];
      int cr = cr0 + round_shift8_signed((cr1 - cr0) * alpha_q8);
      int cb = cb0 + round_shift8_signed((cb1 - cb0) * alpha_q8);

      if (hue_guard && phue[xq] != 0)
        apply_hue_guard(cr0, cb0, xq, pbase_cr, pbase_cb, cr, cb);
      cr = (std::max)(-128, (std::min)(cr, 127));
      cb = (std::max)(-128, (std::min)(cb, 127));
      dst_cr[x] = static_cast<uchar>(128 + cr);
      dst_cb[x] = static_cast<uchar>(128 + cb);
    }
  };
  const auto blend_row = [&](int y, uchar *dst_cr, uchar *dst_cb) {
    const int yq = (std::min)(y >> 1, quarter.height - 1);
    blend_row_maps(y, dst_cr, dst_cb, blend_map->ptr<uchar>(yq),
                   blend_hue_map->ptr<uchar>(yq),
                   blend_min_map->ptr<uchar>(yq));
  };
  // Once green clips, the colour of what is left is wrong (a lamp's rim
  // turns blue under a warm WB), so fade chroma to neutral as the local
  // luma approaches the WB LUT's full-scale white.
  float hd_lo = 0.0f, hd_scale = 0.0f;
  if (highlight_nr) {
    const float white = static_cast<float>(
        (std::min)(255.0, (255.0 - IspBlackLevel()) * gate_exposure));
    hd_lo = white * 0.80f;
    hd_scale = 256.0f / (white * (0.95f - 0.80f));
  }
  const cv::Mat *hd_luma = gate_mean_luma;
  // keep[xq] = 256 - clamp(t, 0, 256); returns false when the whole quarter
  // row keeps 256 (no highlight), so the fade can be skipped for it.
  const auto highlight_keep_row = [&](int yq, int16_t *keep) {
    const float *pl = hd_luma->ptr<float>(yq);
    int xq = 0;
    bool any = false;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
    // FCVTZS truncates toward zero like the scalar int cast.
    const float32x4_t lo = vdupq_n_f32(hd_lo);
    const float32x4_t scale = vdupq_n_f32(hd_scale);
    const int32x4_t zero = vdupq_n_s32(0);
    const int32x4_t full = vdupq_n_s32(256);
    uint32x4_t hit = vdupq_n_u32(0);
    for (; xq + 8 <= quarter.width; xq += 8) {
      const int32x4_t t0 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vmulq_f32(
          vsubq_f32(vld1q_f32(pl + xq), lo), scale)), zero), full);
      const int32x4_t t1 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vmulq_f32(
          vsubq_f32(vld1q_f32(pl + xq + 4), lo), scale)), zero), full);
      hit = vorrq_u32(hit, vreinterpretq_u32_s32(vorrq_s32(t0, t1)));
      vst1q_s16(keep + xq,
                vsubq_s16(vdupq_n_s16(256),
                          vcombine_s16(vmovn_s32(t0), vmovn_s32(t1))));
    }
    any = vmaxvq_u32(hit) != 0;
#elif defined(__AVX2__) || defined(_M_AVX2)
    // vcvttps truncates toward zero like the scalar int cast.
    const __m256 lo = _mm256_set1_ps(hd_lo);
    const __m256 scale = _mm256_set1_ps(hd_scale);
    const __m256i full = _mm256_set1_epi32(256);
    __m256i hit = _mm256_setzero_si256();
    for (; xq + 8 <= quarter.width; xq += 8) {
      const __m256i t = _mm256_min_epi32(
          _mm256_max_epi32(
              _mm256_cvttps_epi32(_mm256_mul_ps(
                  _mm256_sub_ps(_mm256_loadu_ps(pl + xq), lo), scale)),
              _mm256_setzero_si256()),
          full);
      hit = _mm256_or_si256(hit, t);
      const __m256i k = _mm256_sub_epi32(full, t);
      _mm_storeu_si128(reinterpret_cast<__m128i *>(keep + xq),
                       _mm_packs_epi32(_mm256_castsi256_si128(k),
                                       _mm256_extracti128_si256(k, 1)));
    }
    any = !_mm256_testz_si256(hit, hit);
#endif
    for (; xq < quarter.width; ++xq) {
      const int t = static_cast<int>((pl[xq] - hd_lo) * hd_scale);
      const int clamped = t <= 0 ? 0 : (t >= 256 ? 256 : t);
      keep[xq] = static_cast<int16_t>(256 - clamped);
      any = any || clamped != 0;
    }
    return any;
  };
  // dst = 128 + (dst - 128) * keep / 256 with C truncating division.  Half
  // pixels past 2 * quarter.width have no quarter cell and stay unchanged.
  const auto desaturate_row = [&](const int16_t *keep, uchar *dst_cr,
                                  uchar *dst_cb) {
    const int x_limit = (std::min)(half.width, 2 * quarter.width);
    int x = 0;
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
    const int16x8_t center = vdupq_n_s16(128);
    const int16x8_t round_toward_zero = vdupq_n_s16(255);
    // |d| <= 128 and keep <= 256, so d * keep fits in i16 ([-32768, 32512]).
    const auto fade8 = [&](uint8x8_t value, int16x8_t keep8) {
      const int16x8_t d =
          vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(value)), center);
      int16x8_t product = vmulq_s16(d, keep8);
      product = vaddq_s16(
          product, vandq_s16(vshrq_n_s16(product, 15), round_toward_zero));
      return vqmovun_s16(vaddq_s16(vshrq_n_s16(product, 8), center));
    };
    for (; x + 16 <= x_limit; x += 16) {
      const int16x8_t k = vld1q_s16(keep + (x >> 1));
      const int16x8x2_t k2 = vzipq_s16(k, k);
      for (uchar *plane : {dst_cr, dst_cb}) {
        const uint8x16_t value = vld1q_u8(plane + x);
        vst1q_u8(plane + x,
                 vcombine_u8(fade8(vget_low_u8(value), k2.val[0]),
                             fade8(vget_high_u8(value), k2.val[1])));
      }
    }
#elif defined(__AVX2__) || defined(_M_AVX2)
    // Same i16 product and toward-zero rounding as the NEON loop.
    const __m256i center = _mm256_set1_epi16(128);
    const __m256i round_toward_zero = _mm256_set1_epi16(255);
    for (; x + 16 <= x_limit; x += 16) {
      const __m128i k8 = _mm_loadu_si128(
          reinterpret_cast<const __m128i *>(keep + (x >> 1)));
      const __m256i k16 = _mm256_set_m128i(_mm_unpackhi_epi16(k8, k8),
                                           _mm_unpacklo_epi16(k8, k8));
      for (uchar *plane : {dst_cr, dst_cb}) {
        const __m256i d = _mm256_sub_epi16(
            _mm256_cvtepu8_epi16(_mm_loadu_si128(
                reinterpret_cast<const __m128i *>(plane + x))),
            center);
        __m256i product = _mm256_mullo_epi16(d, k16);
        product = _mm256_add_epi16(
            product, _mm256_and_si256(_mm256_srai_epi16(product, 15),
                                      round_toward_zero));
        const __m256i value =
            _mm256_add_epi16(_mm256_srai_epi16(product, 8), center);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(plane + x),
                         _mm_packus_epi16(_mm256_castsi256_si128(value),
                                          _mm256_extracti128_si256(value, 1)));
      }
    }
#endif
    for (; x < x_limit; ++x) {
      const int k = keep[x >> 1];
      if (k == 256) continue;
      dst_cr[x] = static_cast<uchar>(
          128 + (((static_cast<int>(dst_cr[x]) - 128) * k) / 256));
      dst_cb[x] = static_cast<uchar>(
          128 + (((static_cast<int>(dst_cb[x]) - 128) * k) / 256));
    }
  };

  // Blend/hue and the highlight fade share one pass over row pairs: both
  // rows of a pair use the same quarter-grid keep factors, and the fade
  // rewrites the blended row while it is still in L1.  Reconstruct and
  // median3 stay full-plane passes; streaming them per row measured slower
  // on Cortex-A78AE.
#if defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  if (fused_chroma_tail) {
    // The filtered planes are only read; reconstructed rows go to the ring,
    // and each median row is blended and faded while it is still in L1.
    const uint64_t epoch = NextFastChromaTailEpoch();
    const cv::Mat *const tail_src[2] = {&cr_h, &cb_h};
    const cv::Mat *const tail_base[2] = {&base_cr_q, &base_cb_q};
    const cv::Mat *const tail_keep = &residual_keep_q8;
    cv::Mat *const tail_dst[2] = {&cr_med_h, &cb_med_h};
    cr_med_h.create(half, CV_8UC1);
    cb_med_h.create(half, CV_8UC1);
    FastParallelForRows((half.height + 1) / 2, "blend", [&](int pair) {
      FastChromaTailRing &ring = GetFastChromaTailRing();
      ring.Reset(epoch, half.width, quarter.width);
      const auto ensure = [&](int r) {
        const int slot = r & 3;
        if (ring.row[slot] == r) return;
        const int yq = (std::min)(r >> 1, quarter.height - 1);
        for (int c = 0; c < 2; ++c)
          FastReconstructRowAvx2(tail_src[c]->ptr<uchar>(r),
                                 ring.Row(slot, c),
                                 tail_base[c]->ptr<uchar>(yq),
                                 tail_keep->ptr<uchar>(yq), half.width,
                                 quarter.width, base_q7);
        ring.row[slot] = r;
      };
      int16_t *const hd_keep = ring.hd_keep.data();
      const int y0 = pair << 1;
      const bool hd_any =
          highlight_nr &&
          highlight_keep_row((std::min)(pair, quarter.height - 1), hd_keep);
      for (int y = y0; y < (std::min)(y0 + 2, half.height); ++y) {
        const int up = y > 0 ? y - 1 : 0;
        const int dn = y + 1 < half.height ? y + 1 : half.height - 1;
        ensure(up);
        ensure(y);
        ensure(dn);
        uchar *dst[2];
        for (int c = 0; c < 2; ++c) {
          dst[c] = tail_dst[c]->ptr<uchar>(y);
          FastMedian3RowAvx2(ring.Row(up & 3, c), ring.Row(y & 3, c),
                             ring.Row(dn & 3, c), dst[c], half.width);
        }
        blend_row(y, dst[0], dst[1]);
        if (hd_any) desaturate_row(hd_keep, dst[0], dst[1]);
      }
    });
    std::swap(cr_h, cr_med_h);
    std::swap(cb_h, cb_med_h);
  }
#endif
  cv::Mat *const blend_planes[2] = {&cr_h, &cb_h};
  FastParallelForRows(fused_chroma_tail || streamed_tail
                          ? 0
                          : (half.height + 1) / 2,
                      "blend", [&](int pair) {
    static thread_local std::vector<int16_t> hd_scratch;
    hd_scratch.resize(static_cast<size_t>(quarter.width) + 8);
    int16_t *const hd_keep = hd_scratch.data();
    const int y0 = pair << 1;
    const bool hd_any =
        highlight_nr &&
        highlight_keep_row((std::min)(pair, quarter.height - 1), hd_keep);
    for (int y = y0; y < (std::min)(y0 + 2, half.height); ++y) {
      uchar *dst_cr = blend_planes[0]->ptr<uchar>(y);
      uchar *dst_cb = blend_planes[1]->ptr<uchar>(y);
      blend_row(y, dst_cr, dst_cb);
      if (hd_any) desaturate_row(hd_keep, dst_cr, dst_cb);
    }
  });
  const auto detail_t5 = detail_now();

  // Fused output: y' = a*y + b (coeffs NN from the quarter grid), chroma
  // NN-upsampled from the half grid, YCrCb->BGR in BT.601 integer math,
  // written straight into `color`. Use an architecture-specific backend
  // where available; the existing universal-intrinsics loop below remains
  // the bit-exact fallback for SSE-only x86 and other architectures.
  const auto report_detail = [&] {
    if (!detail_profile) return;
    const auto detail_t6 = DetailClock::now();
    const auto ms = [](DetailClock::duration duration) {
      return std::chrono::duration<double, std::milli>(duration).count();
    };
    AddFastPostDetailProfile(full.width, full.height, {ms(detail_t1 - detail_t0),
                              ms(detail_t2 - detail_t1),
                              ms(detail_t2a - detail_t2),
                              ms(detail_t2b - detail_t2a),
                              ms(detail_t2c - detail_t2b),
                              ms(detail_t3 - detail_t2c),
                              ms(detail_t4 - detail_t3),
                              ms(detail_t5 - detail_t4),
                              ms(detail_t6 - detail_t5)});
  };
#if defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)
  if (streamed_tail) {
    // Half row y needs reconstructed rows y-1..y+1 and gate row y/2; the
    // reconstructed rows need gate rows (y-1)/2..(y+1)/2.  Four ring slots
    // per kind therefore never evict a row still in use, and rows missing
    // from a helper's ring (at a shard start) are simply recomputed.
    color.create(full, CV_8UC3);
    const uint64_t epoch = NextFastNeonChromaTailEpoch();
    const cv::Mat *const tail_src[2] = {&cr_h, &cb_h};
    const cv::Mat *const tail_base[2] = {&base_cr_q, &base_cb_q};
    const cv::Mat *const out_y = &y8;
    const cv::Mat *const out_a = &a_q16;
    const cv::Mat *const out_b = &b_q16;
    cv::Mat *const out_color = &color;
    const auto output_row_pair = FastNeonYccAsmEnabled()
                                     ? FusedOutputNeonYccRowPairAsm
                                     : FusedOutputNeonYccRowPair;
    const int prefetch_distance = FastNeonStreamedTailPrefetch();
    // Detail profiling only: per-part time (summed over helper threads) so
    // the streamed stage still reports gate / reconstruct / blend / output.
    std::atomic<int64_t> part_ns[3] = {{0}, {0}, {0}};
    const auto timed = [&](int part, const auto &body) {
      if (!detail_profile) {
        body();
        return;
      }
      const auto start = DetailClock::now();
      body();
      part_ns[part].fetch_add(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              DetailClock::now() - start).count(),
          std::memory_order_relaxed);
    };
    const auto tail_pair = [&](int pair) {
      FastNeonChromaTailRing &ring = GetFastNeonChromaTailRing();
      ring.Reset(epoch, half.width, quarter.width);
      const auto ensure_gate = [&](int q) {
        const int slot = q & 3;
        if (ring.gate_row[slot] != q) {
          timed(0, [&] {
            gate_row(q, ring.Gate(slot, 0), ring.Gate(slot, 1),
                     ring.Gate(slot, 2), ring.Gate(slot, 3));
          });
          ring.gate_row[slot] = q;
        }
        return slot;
      };
      const auto ensure_recon = [&](int r) {
        const int slot = r & 3;
        if (ring.recon_row[slot] != r) {
          const int q = r >> 1;
          const uchar *keep = ring.Gate(ensure_gate(q), 0);
          timed(1, [&] {
            for (int c = 0; c < 2; ++c)
              FastReconstructRowNeon(tail_src[c]->ptr<uchar>(r),
                                     ring.Recon(slot, c),
                                     tail_base[c]->ptr<uchar>(q), keep,
                                     half.width, quarter.width, base_q7);
          });
          ring.recon_row[slot] = r;
        }
        return slot;
      };
      if (prefetch_distance > 0 && pair + prefetch_distance < quarter.height) {
        const int q = pair + prefetch_distance;
        const size_t hw = static_cast<size_t>(half.width);
        const size_t qw = static_cast<size_t>(quarter.width);
        for (int r = 2 * q; r < 2 * q + 2; ++r) {
          FastPrefetchL2(gate_source_cr->ptr<uchar>(r), hw);
          FastPrefetchL2(gate_source_cb->ptr<uchar>(r), hw);
          FastPrefetchL2(tail_src[0]->ptr<uchar>(r), hw);
          FastPrefetchL2(tail_src[1]->ptr<uchar>(r), hw);
        }
        for (int r = 4 * q; r < 4 * q + 4; ++r)
          FastPrefetchL2(out_y->ptr<uchar>(r), 2 * hw);
        FastPrefetchL2(gate_mean_luma->ptr<float>(q), qw * sizeof(float));
        FastPrefetchL2(gate_texture->ptr<uchar>(q), qw);
        FastPrefetchL2(tail_base[0]->ptr<uchar>(q), qw);
        FastPrefetchL2(tail_base[1]->ptr<uchar>(q), qw);
        FastPrefetchL2(out_a->ptr<ushort>(q), qw * sizeof(ushort));
        FastPrefetchL2(out_b->ptr<ushort>(q), qw * sizeof(ushort));
      }
      int16_t *const hd_keep = ring.hd_keep.data();
      const bool hd_any = highlight_nr && highlight_keep_row(pair, hd_keep);
      uchar *const final_cr = ring.Final(0);
      uchar *const final_cb = ring.Final(1);
      const ushort *const pa = out_a->ptr<ushort>(pair);
      const ushort *const pb = out_b->ptr<ushort>(pair);
      for (int y = pair << 1; y < (pair << 1) + 2; ++y) {
        const int up = ensure_recon(y > 0 ? y - 1 : 0);
        const int cc = ensure_recon(y);
        const int dn = ensure_recon(y + 1 < half.height ? y + 1 : y);
        const int gs = ensure_gate(y >> 1);
        timed(1, [&] {
          FastMedian3RowSortedNeon(ring.Recon(up, 0), ring.Recon(cc, 0),
                                   ring.Recon(dn, 0), final_cr, half.width);
          FastMedian3RowSortedNeon(ring.Recon(up, 1), ring.Recon(cc, 1),
                                   ring.Recon(dn, 1), final_cb, half.width);
        });
        timed(2, [&] {
          blend_row_maps(y, final_cr, final_cb, ring.Gate(gs, 1),
                         ring.Gate(gs, 2), ring.Gate(gs, 3));
          if (hd_any) desaturate_row(hd_keep, final_cr, final_cb);
        });
        const int fy = y << 1;
        output_row_pair(
            out_y->ptr<uchar>(fy), out_y->ptr<uchar>(fy + 1), pa, pb,
            final_cr, final_cb, out_color->ptr<uchar>(fy),
            out_color->ptr<uchar>(fy + 1), half.width, *tone_luts);
      }
    };
    FastParallelForRows(half.height / 2, "output", tail_pair);
    if (detail_profile) {
      const auto detail_t6 = DetailClock::now();
      const auto ms = [](DetailClock::duration duration) {
        return std::chrono::duration<double, std::milli>(duration).count();
      };
      const double gate_ms = part_ns[0].load() * 1e-6;
      const double reconstruct_ms = part_ns[1].load() * 1e-6;
      const double blend_ms = part_ns[2].load() * 1e-6;
      AddFastPostDetailProfile(
          full.width, full.height,
          {ms(detail_t1 - detail_t0), ms(detail_t2 - detail_t1),
           ms(detail_t2a - detail_t2), ms(detail_t2b - detail_t2a),
           ms(detail_t2c - detail_t2b), gate_ms, reconstruct_ms, blend_ms,
           ms(detail_t6 - detail_t2c) - gate_ms - reconstruct_ms - blend_ms});
    }
    return;
  }
#endif
  if (output_uyvy) {
    FusedOutputDisplayUyvy422(y8, a_q16, b_q16, cr_h, cb_h, color, tone_luts,
                             ar0234_precise);
    report_detail();
    return;
  }
#if CYPERSTEREO_AR0234_HIGH_PRECISION_ISP
  if (ar0234_precise) {
    color.create(full, CV_8UC3);
    Ar0234DisplayRows(y8, a_q16, b_q16, cr_h, cb_h, color, 0, tone_luts);
#if defined(CYPERSTEREO_HAVE_NEON)
    if (nv12) {
      for (int y = 0; y + 1 < full.height; y += 2)
        PackBgrRowsToNv12(color.ptr<uchar>(y), color.ptr<uchar>(y + 1), full.width, y, *nv12);
    }
#endif
    report_detail();
    return;
  }
#endif
  FusedOutputDisplayBgr(y8, a_q16, b_q16, cr_h, cb_h, color, tone_luts, nv12);
  report_detail();
}

inline void SuppressFalseColor(cv::Mat &color) {
  SuppressFalseColorImpl(nullptr, color);
}

inline void SuppressFalseColorLinear(cv::Mat &color, double sensor_gain,
                                     bool apply_tone = false) {
  SuppressFalseColorImpl(nullptr, color, sensor_gain, true, apply_tone);
}

// Per-stage ISP timing. Enable with CYPERSTEREO_ISP_PROFILE=1; averaged
// per-camera stats are printed every kReportEvery frames.
class IspProfiler {
 public:
  static bool Enabled() {
    static const bool enabled =
        std::getenv("CYPERSTEREO_ISP_PROFILE") != nullptr;
    return enabled;
  }
  static void Add(const char *name, double wb_ms, double demosaic_ms,
                  double post_ms) {
    static std::mutex mtx;
    static std::map<std::string, Acc> accs;
    constexpr int kReportEvery = 300;
    std::lock_guard<std::mutex> lock(mtx);
    Acc &a = accs[name];
    a.wb += wb_ms;
    a.demosaic += demosaic_ms;
    a.post += post_ms;
    if (++a.n >= kReportEvery) {
      std::cout << "[isp] " << name << std::fixed << std::setprecision(2)
                << "  wb " << a.wb / a.n << "  demosaic " << a.demosaic / a.n
                << "  post " << a.post / a.n << "  total "
                << (a.wb + a.demosaic + a.post) / a.n << " ms (avg of " << a.n
                << ")" << std::endl;
      a = Acc{};
    }
  }

 private:
  struct Acc {
    double wb{0}, demosaic{0}, post{0};
    int n{0};
  };
};

inline void ApplyISP(cv::Mat &raw, cv::Mat &color, WhiteBalance &wb,
                     const char *name,
                     BayerConversion bayer =
                         BayerConversion::kColorBayerRg2Bgr) {
  // Priority and board-aware core affinity only need to be applied once per
  // thread; pthread_setschedparam is a syscall we don't want 4x per frame.
  static thread_local bool sched_done = false;
  if (!sched_done) {
    sched_done = true;
    ApplyThreadPriority(ThreadRole::kWorker, name);
#if defined(__x86_64__) || defined(__i386__) || \
    defined(CYPERSTEREO_RK3588)
    // name is "wb-camN" (N=1..4). x86 uses physical cores CPU0-3;
    // RK3588 uses the four Cortex-A76 performance cores CPU4-7. The latter
    // is enabled only by -DTARGET_BOARD=rk3588 so other big.LITTLE layouts
    // are never guessed.
    const size_t len = std::strlen(name);
    if (len > 0) {
      const char last = name[len - 1];
      if (last >= '1' && last <= '4') {
#if defined(CYPERSTEREO_RK3588)
        PinThreadToCpu(4 + last - '1');
#else
        PinThreadToCpu(last - '1');
#endif
      }
    }
#endif
  }
  // ARM: EA demosaic runs fused with the YCbCr front-end inside
  // SuppressFalseColorImpl (bit-exact vs cvtColor(EA) + front; the BGR
  // intermediate is never materialized). Its cost is accounted under
  // "post" in the profile; "demosaic" reads ~0 on that path.
  // The hand-fused ARM kernel implements the legacy RG2BGR-equivalent CFA.
  // Use OpenCV EA for the opposite phase until that kernel has a pattern-aware
  // implementation; correctness takes priority for software versions 04/05/06.
  const bool fused_demosaic =
      UseFusedDemosaic() &&
      bayer == BayerConversion::kColorBayerRg2Bgr;
  const int bayer_code =
      bayer == BayerConversion::kColorBayerBg2Bgr
          ? cv::COLOR_BayerBG2BGR_EA
          : cv::COLOR_BayerRG2BGR_EA;
  if (!IspProfiler::Enabled()) {
    wb.Apply(raw, bayer);
    if (fused_demosaic) {
      SuppressFalseColorImpl(&raw, color);
    } else {
      cv::cvtColor(raw, color, bayer_code);
      ApplyCcmTone(color);
      SuppressFalseColor(color);
    }
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  wb.Apply(raw, bayer);
  const auto t1 = std::chrono::steady_clock::now();
  if (!fused_demosaic) {
    cv::cvtColor(raw, color, bayer_code);
    ApplyCcmTone(color);  // accounted under the "demosaic" bucket
  }
  const auto t2 = std::chrono::steady_clock::now();
  if (fused_demosaic)
    SuppressFalseColorImpl(&raw, color);
  else
    SuppressFalseColor(color);
  const auto t3 = std::chrono::steady_clock::now();
  const auto ms = [](std::chrono::steady_clock::duration d) {
    return std::chrono::duration<double, std::milli>(d).count();
  };
  IspProfiler::Add(name, ms(t1 - t0), ms(t2 - t1), ms(t3 - t2));
}

// Fast path with the colour-safe ordering used by the HDR quality pipeline:
// linear BLC/WB (+ BayerNR at gain >=3x) -> EA demosaic -> linear
// luma/chroma/false-colour NR -> one shared-luminance gamma. Stable and local
// colour vectors control a joint Cr/Cb blend, preventing the blanket shadow
// desaturation that previously made the fast result grey/dark. The caller's
// RAW frame is left untouched.
inline void ApplyFastBalancedISPImplCore(
    cv::Mat &raw, cv::Mat &color, WhiteBalance &wb, const char *name,
    double sensor_gain, BayerConversion bayer,
    IspPixelFormat output_format, bool raw_bayer_nr_done,
    const IspNv12Target *nv12, bool half_height);

// Radial lens-shading gain for the AR0234 + 7761 fisheye module, measured on
// three cameras from flat-wall RAW frames (relative illumination vs image
// height at 3.0 um pixels, optical centre at the frame centre):
//   r (mm)  1.0   1.2   1.4   1.6   1.8   2.0   2.2   2.4   2.6   2.8  >=3.0
//   RI      0.89  0.85  0.79  0.70  0.61  0.50  0.39  0.31  0.19  0.11  ~0
// The gain is 1/RI capped at 3x (r >= 2.4 mm) and tapers back to 1x past
// the 3.0 mm image circle so the black corners are not lifted into noise.
// It is applied to the RAW above the pedestal before the ISP, so WB,
// digital exposure metering and NR all see the flattened frame.
inline double Ar0234LscGainAtMm(double r_mm) {
  static const double kTable[] = {
      1.00, 1.00, 1.00, 1.00, 1.03, 1.12, 1.18, 1.27, 1.43,   // 0.0 .. 1.6
      1.64, 2.00, 2.56, 3.00, 3.00, 3.00, 2.00, 1.00, 1.00};  // 1.8 .. 3.4
  constexpr int kN = static_cast<int>(sizeof(kTable) / sizeof(kTable[0]));
  const double f = (std::max)(0.0, r_mm / 0.2);
  const int i = static_cast<int>(f);
  if (i >= kN - 1) return kTable[kN - 1];
  const double t = f - i;
  return kTable[i] + (kTable[i + 1] - kTable[i]) * t;
}

struct Ar0234LscPlane {
  int rows = 0;
  int cols = 0;
  std::vector<uint16_t> gain_q8;  // per pixel, 256 = 1x
};

inline const Ar0234LscPlane &GetAr0234LscPlane(int rows, int cols) {
  static std::mutex mutex;
  static std::vector<std::unique_ptr<Ar0234LscPlane>> planes;
  std::lock_guard<std::mutex> lock(mutex);
  for (const auto &p : planes)
    if (p->rows == rows && p->cols == cols) return *p;
  auto plane = std::make_unique<Ar0234LscPlane>();
  plane->rows = rows;
  plane->cols = cols;
  plane->gain_q8.resize(static_cast<size_t>(rows) * cols);
  constexpr double kPixelMm = 0.003;
  const double cx = (cols - 1) * 0.5;
  const double cy = (rows - 1) * 0.5;
  for (int y = 0; y < rows; ++y) {
    uint16_t *g = plane->gain_q8.data() + static_cast<size_t>(y) * cols;
    const double dy = (y - cy) * kPixelMm;
    for (int x = 0; x < cols; ++x) {
      const double dx = (x - cx) * kPixelMm;
      const double gain = Ar0234LscGainAtMm(std::sqrt(dx * dx + dy * dy));
      g[x] = static_cast<uint16_t>(std::lround(gain * 256.0));
    }
  }
  planes.push_back(std::move(plane));
  return *planes.back();
}

inline void ApplyAr0234Lsc(const cv::Mat &raw, cv::Mat &out) {
  CV_Assert(raw.type() == CV_8UC1);
  const Ar0234LscPlane &plane = GetAr0234LscPlane(raw.rows, raw.cols);
  out.create(raw.rows, raw.cols, CV_8UC1);
  const int kBlackQ8 = static_cast<int>(std::lround(IspBlackLevel() * 256.0));
  const int cols = raw.cols;
  for (int y = 0; y < raw.rows; ++y) {
    const uchar *s = raw.ptr<uchar>(y);
    uchar *d = out.ptr<uchar>(y);
    const uint16_t *g = plane.gain_q8.data() + static_cast<size_t>(y) * cols;
    for (int x = 0; x < cols; ++x) {
      int v = (static_cast<int>(s[x]) << 8) - kBlackQ8;
      v = v < 0 ? 0 : v;
      v = (((v * g[x] + 128) >> 8) + kBlackQ8) >> 8;
      d[x] = static_cast<uchar>(v > 255 ? 255 : v);
    }
  }
}

inline void ApplyFastBalancedISPImpl(
    cv::Mat &raw, cv::Mat &color, WhiteBalance &wb, const char *name,
    double sensor_gain, BayerConversion bayer,
    IspPixelFormat output_format, bool raw_bayer_nr_done = false,
    RawMetadataRegion metadata_region = {},
    const IspNv12Target *nv12 = nullptr, bool half_height = false) {
  // All front ends share one repaired row; the original RAW stays immutable.
  wb.PrepareRawMetadata(raw, metadata_region);
  ApplyFastBalancedISPImplCore(raw, color, wb, name, sensor_gain, bayer,
                               output_format, raw_bayer_nr_done, nv12,
                               half_height);
}

// half_height: `color` (and `nv12`) receive raw.rows / 2 rows, each the mean
// of two full-height rows. The demosaic still sees every RAW row.
inline void ApplyFastBalancedISPImplCore(
    cv::Mat &raw, cv::Mat &color, WhiteBalance &wb, const char *name,
    double sensor_gain, BayerConversion bayer,
    IspPixelFormat output_format, bool raw_bayer_nr_done,
    const IspNv12Target *nv12, bool half_height) {
  CV_Assert(output_format == IspPixelFormat::kBgr888 ||
            output_format == IspPixelFormat::kUyvy422Bt601FullRange);
  if (output_format == IspPixelFormat::kUyvy422Bt601FullRange)
    CV_Assert(raw.cols >= 2 && (raw.cols & 1) == 0);
  static thread_local bool sched_done = false;
  if (!sched_done) {
    sched_done = true;
    ApplyThreadPriority(ThreadRole::kWorker, name);
  }
  FastIspFrameParallelGuard frame_parallel_guard;
#if defined(CYPERSTEREO_HAVE_NEON)
  // FusedDemosaicFrontNeon processes a 32-column interior block beginning at
  // x=2 and therefore needs W>=36 (loads through x+33). H>=4 supplies the
  // two interior rows used to reproduce OpenCV's top/bottom border. Public
  // callers may pass images as small as 4x4, so keep those on the safe,
  // bit-compatible OpenCV EA fallback instead of entering the NEON kernel.
  const bool fused_geometry_safe = raw.cols >= 36 && raw.rows >= 4;
#else
  const bool fused_geometry_safe = true;
#endif
#if defined(CYPERSTEREO_HAVE_NEON)
  // The NEON front end is phase-aware: its native B-G/G-R reconstruction
  // can swap the red/blue planes in registers for the opposite CFA phase.
  const bool fused_bayer_supported = true;
#else
  // The AVX2 front exchanges red/blue in registers for the R-G/G-B phase;
  // CYPERSTEREO_FAST_FUSED_BG=0 restores OpenCV EA for that phase.
  const bool fused_bayer_supported =
      bayer == BayerConversion::kColorBayerRg2Bgr || FastFusedBgEnabled();
#endif
  const bool fused_demosaic = UseFastFusedDemosaic() &&
                              fused_geometry_safe &&
                              fused_bayer_supported;
  const int bayer_code = bayer == BayerConversion::kColorBayerBg2Bgr
      ? cv::COLOR_BayerBG2BGR_EA
      : cv::COLOR_BayerRG2BGR_EA;
  // NR follows the noise actually present in this RAW; display exposure
  // keeps the real analog gain. Luma eps is a variance threshold, so it
  // scales with the square of the noise ratio.
  const double nr_scale = wb.NrGainScale();
  const double nr_gain = sensor_gain * nr_scale;
  const double luma_eps_factor = nr_scale * nr_scale;
  const bool use_bayer_nr = FastBalancedBayerNrEnabled() &&
                            nr_gain >= 3.0 && !raw_bayer_nr_done;
  const bool apply_tone = FastBalancedGammaEnabled();
  wb.SetDisplayExposure(apply_tone && GetFastExposureConfig().enabled,
                        sensor_gain);
  const bool streamed_wb_front =
      fused_demosaic && FastBalancedStreamedWbFrontEnabled() &&
#if !defined(CYPERSTEREO_HAVE_NEON)
      !use_bayer_nr && raw.cols >= 36 &&
#endif
      (raw.cols & 3) == 0 && (raw.rows & 3) == 0;
  static thread_local cv::Mat raw_wb;
#if (defined(CYPERSTEREO_HAVE_NEON) && defined(__aarch64__)) || \
    defined(CYPERSTEREO_HAVE_AVX2_OUTPUT)
  const bool half_front = half_height && fused_demosaic &&
                          (raw.rows & 7) == 0 && (raw.cols & 3) == 0;
#else
  const bool half_front = false;
#endif
  if (half_height && !half_front) {
    // No RAW-reading front end for this geometry/platform: finish at full
    // height, then average the output rows.
    static thread_local cv::Mat tall;
    CV_Assert((raw.rows & 1) == 0);
    ApplyFastBalancedISPImplCore(raw, tall, wb, name, sensor_gain, bayer,
                                 output_format, raw_bayer_nr_done, nullptr,
                                 false);
    VerticalHalveRows(tall, color);
#if defined(CYPERSTEREO_HAVE_NEON)
    if (nv12) {
      CV_Assert(output_format == IspPixelFormat::kBgr888);
      for (int y = 0; y + 1 < color.rows; y += 2)
        PackBgrRowsToNv12(color.ptr<uchar>(y), color.ptr<uchar>(y + 1),
                          color.cols, y, *nv12);
    }
#endif
    return;
  }

  if (!IspProfiler::Enabled()) {
    if (streamed_wb_front) {
      SuppressFalseColorImpl(nullptr, color, nr_gain, true, apply_tone,
                             bayer, &raw, &wb, use_bayer_nr, output_format,
                             wb.DisplayExposure(), nv12, luma_eps_factor,
                             half_front);
      return;
    }
    if (use_bayer_nr) {
      wb.ApplyWithBayerNr(raw, raw_wb, nr_gain, bayer);
    } else if (FastBalancedFusedWbCopyEnabled()) {
      wb.ApplyTo(raw, raw_wb, bayer);
    } else {
      raw.copyTo(raw_wb);
      wb.RepairExistingRawCopy(raw, raw_wb);
      wb.Apply(raw_wb, bayer);
    }
    if (fused_demosaic)
      SuppressFalseColorImpl(&raw_wb, color, nr_gain, true, apply_tone,
                             bayer, nullptr, nullptr, false, output_format,
                             wb.DisplayExposure(), nv12, luma_eps_factor,
                             half_front);
    else {
      cv::cvtColor(raw_wb, color, bayer_code);
      SuppressFalseColorImpl(nullptr, color, nr_gain, true, apply_tone,
                             bayer, nullptr, nullptr, false, output_format,
                             wb.DisplayExposure(), nv12, luma_eps_factor);
    }
    return;
  }

  const auto t0 = std::chrono::steady_clock::now();
  if (streamed_wb_front) {
    SuppressFalseColorImpl(nullptr, color, nr_gain, true, apply_tone,
                           bayer, &raw, &wb, use_bayer_nr, output_format,
                           wb.DisplayExposure(), nv12, luma_eps_factor,
                           half_front);
    const auto t3 = std::chrono::steady_clock::now();
    const auto ms = [](std::chrono::steady_clock::duration d) {
      return std::chrono::duration<double, std::milli>(d).count();
    };
    // WB and front are one streaming stage; report the fused time under post
    // rather than perturbing the hot row loop with additional timestamps.
    IspProfiler::Add(name, 0.0, 0.0, ms(t3 - t0));
    return;
  }
  if (use_bayer_nr) {
    wb.ApplyWithBayerNr(raw, raw_wb, nr_gain, bayer);
  } else if (FastBalancedFusedWbCopyEnabled()) {
    wb.ApplyTo(raw, raw_wb, bayer);
  } else {
    raw.copyTo(raw_wb);
    wb.RepairExistingRawCopy(raw, raw_wb);
    wb.Apply(raw_wb, bayer);
  }
  const auto t1 = std::chrono::steady_clock::now();
  if (!fused_demosaic) cv::cvtColor(raw_wb, color, bayer_code);
  const auto t2 = std::chrono::steady_clock::now();
  if (fused_demosaic)
    SuppressFalseColorImpl(&raw_wb, color, nr_gain, true, apply_tone,
                           bayer, nullptr, nullptr, false, output_format,
                           wb.DisplayExposure(), nv12, luma_eps_factor,
                           half_front);
  else
    SuppressFalseColorImpl(nullptr, color, nr_gain, true, apply_tone,
                           bayer, nullptr, nullptr, false, output_format,
                           wb.DisplayExposure(), nv12, luma_eps_factor);
  const auto t3 = std::chrono::steady_clock::now();
  const auto ms = [](std::chrono::steady_clock::duration d) {
    return std::chrono::duration<double, std::milli>(d).count();
  };
  IspProfiler::Add(name, ms(t1 - t0), ms(t2 - t1), ms(t3 - t2));
}

// Existing BGR API: retained verbatim at the public boundary so current
// source and binary-build call sites keep their display-tone behaviour.
inline void ApplyFastBalancedISP(
    cv::Mat &raw, cv::Mat &color, WhiteBalance &wb, const char *name,
    double sensor_gain = 1.0,
    BayerConversion bayer = BayerConversion::kColorBayerRg2Bgr,
    bool raw_bayer_nr_done = false) {
  ApplyFastBalancedISPImpl(raw, color, wb, name, sensor_gain, bayer,
                           IspPixelFormat::kBgr888, raw_bayer_nr_done);
}

// Direct processed UYVY422 output.  `uyvy` is created as CV_8UC2 with the
// same width/height as raw.  Bytes are Cb,Y0,Cr,Y1, using BT.601 full-range
// values after the same digital exposure and RGB tone as BGR. Width must be
// even; arbitrary row strides are supported by the output kernels.
inline void ApplyFastBalancedISPUyvy422(
    cv::Mat &raw, cv::Mat &uyvy, WhiteBalance &wb, const char *name,
    double sensor_gain = 1.0,
    BayerConversion bayer = BayerConversion::kColorBayerRg2Bgr,
    bool raw_bayer_nr_done = false) {
  CV_Assert(raw.cols >= 2 && (raw.cols & 1) == 0);
  ApplyFastBalancedISPImpl(
      raw, uyvy, wb, name, sensor_gain, bayer,
      IspPixelFormat::kUyvy422Bt601FullRange, raw_bayer_nr_done);
  CV_Assert(uyvy.type() == CV_8UC2 && uyvy.size() == raw.size());
}

// One long-lived ISP worker thread. Prefer this over per-frame
// std::thread spawn/join (~0.3-0.5 ms) so RT priority / core affinity
// set inside ApplyISP stick across frames.
class IspWorker {
 public:
  IspWorker() {
    thr_ = std::thread([this] {
      for (;;) {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_go_.wait(lk, [this] { return has_job_; });
        Job j = job_;
        lk.unlock();
        ApplyISP(*j.raw, *j.color, *j.wb, j.name, j.bayer);
        lk.lock();
        has_job_ = false;
        lk.unlock();
        cv_done_.notify_one();
      }
    });
    thr_.detach();
  }

  void Submit(cv::Mat &raw, cv::Mat &color, WhiteBalance &wb,
              const char *name, BayerConversion bayer) {
    std::lock_guard<std::mutex> lk(mtx_);
    job_ = Job{&raw, &color, &wb, name, bayer};
    has_job_ = true;
    cv_go_.notify_one();
  }

  void Wait() {
    std::unique_lock<std::mutex> lk(mtx_);
    cv_done_.wait(lk, [this] { return !has_job_; });
  }

 private:
  struct Job {
    cv::Mat *raw;
    cv::Mat *color;
    WhiteBalance *wb;
    const char *name;
    BayerConversion bayer;
  };
  std::mutex mtx_;
  std::condition_variable cv_go_, cv_done_;
  Job job_{};
  bool has_job_ = false;
  std::thread thr_;
};

struct IspJob {
  cv::Mat *raw;
  cv::Mat *color;
  WhiteBalance *wb;
  const char *name;
  BayerConversion bayer;

  IspJob(cv::Mat &r, cv::Mat &c, WhiteBalance &w, const char *n,
         BayerConversion b = BayerConversion::kColorBayerRg2Bgr)
      : raw(&r), color(&c), wb(&w), name(n), bayer(b) {}
};

// jobs[0] runs on the calling thread; jobs[1..] on persistent workers.
inline void ApplyISPParallel(const IspJob *jobs, int n) {
  constexpr int kMaxWorkers = 7;
  static IspWorker workers[kMaxWorkers];
  if (n <= 0) return;
  if (n > kMaxWorkers + 1) n = kMaxWorkers + 1;
  for (int i = 1; i < n; ++i)
    workers[i - 1].Submit(*jobs[i].raw, *jobs[i].color, *jobs[i].wb,
                           jobs[i].name, jobs[i].bayer);
  ApplyISP(*jobs[0].raw, *jobs[0].color, *jobs[0].wb, jobs[0].name,
           jobs[0].bayer);
  for (int i = 1; i < n; ++i) workers[i - 1].Wait();
}

inline void ApplyISPParallel(std::initializer_list<IspJob> jobs) {
  ApplyISPParallel(jobs.begin(), static_cast<int>(jobs.size()));
}

class FastBalancedIspWorker {
 public:
  explicit FastBalancedIspWorker(int cpu = -1)
      : cpu_(cpu), thread_([this] { Run(); }) {}
  ~FastBalancedIspWorker() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    go_.notify_one();
    if (thread_.joinable()) thread_.join();
  }

  FastBalancedIspWorker(const FastBalancedIspWorker &) = delete;
  FastBalancedIspWorker &operator=(const FastBalancedIspWorker &) = delete;

  void Submit(cv::Mat &raw, cv::Mat &color, WhiteBalance &wb,
              const char *name, double sensor_gain,
              BayerConversion bayer, int big_little_lane = -1,
              IspPixelFormat output_format = IspPixelFormat::kBgr888,
              bool raw_bayer_nr_done = false, RawMetadataRegion metadata_region = {},
              bool half_height = false) {
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this] { return !has_job_; });
    job_ = Job{&raw, &color, &wb, name, sensor_gain, bayer,
               big_little_lane, output_format, raw_bayer_nr_done, metadata_region,
               half_height};
    error_ = nullptr;
    has_job_ = true;
    lock.unlock();
    go_.notify_one();
  }

  void Wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [this] { return !has_job_; });
    std::exception_ptr error = error_;
    lock.unlock();
    if (error) std::rethrow_exception(error);
  }

 private:
  struct Job {
    cv::Mat *raw;
    cv::Mat *color;
    WhiteBalance *wb;
    const char *name;
    double sensor_gain;
    BayerConversion bayer;
    int big_little_lane;
    IspPixelFormat output_format;
    bool raw_bayer_nr_done;
    RawMetadataRegion metadata_region;
    bool half_height;
  };

  void Run() {
    if (cpu_ >= 0) PinThreadToCpu(cpu_);
    for (;;) {
      std::unique_lock<std::mutex> lock(mutex_);
      go_.wait(lock, [this] { return stop_ || has_job_; });
      if (stop_) return;
      const Job job = job_;
      lock.unlock();
      std::exception_ptr error;
      try {
        FastIspBigLittleLaneGuard lane_guard(job.big_little_lane);
        ApplyFastBalancedISPImpl(*job.raw, *job.color, *job.wb, job.name,
                                 job.sensor_gain, job.bayer,
                                 job.output_format, job.raw_bayer_nr_done, job.metadata_region,
                                 nullptr, job.half_height);
      } catch (...) {
        error = std::current_exception();
      }
      lock.lock();
      error_ = error;
      has_job_ = false;
      lock.unlock();
      done_.notify_all();
    }
  }

  std::mutex mutex_;
  std::condition_variable go_, done_;
  Job job_{};
  bool has_job_ = false;
  bool stop_ = false;
  std::exception_ptr error_;
  int cpu_ = -1;
  std::thread thread_;
};

struct FastBalancedIspJob {
  cv::Mat *raw;
  cv::Mat *color;
  WhiteBalance *wb;
  const char *name;
  double sensor_gain;
  BayerConversion bayer;
  bool raw_bayer_nr_done;

  FastBalancedIspJob(
      cv::Mat &r, cv::Mat &c, WhiteBalance &w, const char *n,
      double gain = 1.0,
      BayerConversion b = BayerConversion::kColorBayerRg2Bgr,
      bool nr_done = false)
      : raw(&r), color(&c), wb(&w), name(n), sensor_gain(gain), bayer(b),
        raw_bayer_nr_done(nr_done) {}
};

struct FastBalancedIspUyvyJob {
  cv::Mat *raw;
  cv::Mat *uyvy;
  WhiteBalance *wb;
  const char *name;
  double sensor_gain;
  BayerConversion bayer;
  bool raw_bayer_nr_done;

  FastBalancedIspUyvyJob(
      cv::Mat &r, cv::Mat &u, WhiteBalance &w, const char *n,
      double gain = 1.0,
      BayerConversion b = BayerConversion::kColorBayerRg2Bgr,
      bool nr_done = false)
      : raw(&r), uyvy(&u), wb(&w), name(n), sensor_gain(gain), bayer(b),
        raw_bayer_nr_done(nr_done) {}
};

namespace detail {
struct FastBalancedIspDispatchJob {
  cv::Mat *raw = nullptr;
  cv::Mat *output = nullptr;
  WhiteBalance *wb = nullptr;
  const char *name = nullptr;
  double sensor_gain = 1.0;
  BayerConversion bayer = BayerConversion::kColorBayerRg2Bgr;
  IspPixelFormat output_format = IspPixelFormat::kBgr888;
  bool raw_bayer_nr_done = false;
  RawMetadataRegion metadata_region;
  bool half_height = false;
};

#if (defined(CYPERSTEREO_RK3576) || defined(CYPERSTEREO_RK3588)) && \
    defined(__linux__)
#define CYPERSTEREO_RK_HW_ISP 1
#endif

#if defined(CYPERSTEREO_RK_HW_ISP)
// Rockchip ISP hardware backend (rk_hw_isp.cc: ISP39 on RK3576, ISP30 on
// RK3588), the default in those builds; CYPERSTEREO_ISP_BACKEND=sw disables
// it. Returns false when it cannot take the batch; the software ISP then
// runs it.
bool RkHwIspBackendRequested();
bool ApplyRkHwIspParallel(const FastBalancedIspDispatchJob *jobs, int n);
// Runtime override of the environment choice, e.g. for a live A/B preview.
void SetRkHwIspBackendRequested(bool on);
// Whether the most recent batch actually ran on the ISP.
bool RkHwIspLastBatchOnHardware();
#endif

inline void ApplyFastBalancedISPParallelImpl(
    const FastBalancedIspDispatchJob *jobs, int n) {
  constexpr int kMaxWorkers = 3;
  if (n <= 0) return;
  CV_Assert(jobs != nullptr);
#if defined(CYPERSTEREO_RK_HW_ISP)
  if (RkHwIspBackendRequested() && ApplyRkHwIspParallel(jobs, n)) return;
#endif
#if defined(CYPERSTEREO_RK3588) || defined(CYPERSTEREO_RK3576)
  // jobs[0] runs on the caller at CPU4. The three persistent workers process
  // jobs[1..3] on CPU5..7 (Cortex-A76 on RK3588, Cortex-A72 on RK3576).
  static FastBalancedIspWorker worker1(5);
  static FastBalancedIspWorker worker2(6);
  static FastBalancedIspWorker worker3(7);
#else
  static FastBalancedIspWorker worker1;
  static FastBalancedIspWorker worker2;
  static FastBalancedIspWorker worker3;
#endif
  FastBalancedIspWorker *const workers[kMaxWorkers] = {
      &worker1, &worker2, &worker3};
  static std::mutex batch_mutex;
  std::lock_guard<std::mutex> batch_lock(batch_mutex);
  if (n > kMaxWorkers + 1) n = kMaxWorkers + 1;
  const bool big_little_batch = n == 4 && FastIspBigLittleBatchEnabled();
  struct BatchModeGuard {
    explicit BatchModeGuard(bool enabled)
        : enabled_(enabled && FastIspSingleFrameParallelEnabled()) {
      if (enabled_) GetFastIspStagePool().BeginMultiCameraBatch();
    }
    ~BatchModeGuard() {
      if (enabled_) GetFastIspStagePool().EndMultiCameraBatch();
    }
    bool enabled_;
  } multi_camera_guard(n > 1);
#if defined(CYPERSTEREO_RK3588) || defined(CYPERSTEREO_RK3576)
  ScopedThreadAffinity caller_affinity(n > 1 ? 4 : -1);
#endif
  for (int i = 1; i < n; ++i)
    workers[i - 1]->Submit(*jobs[i].raw, *jobs[i].output, *jobs[i].wb,
                           jobs[i].name, jobs[i].sensor_gain, jobs[i].bayer,
                           big_little_batch ? i : -1,
                           jobs[i].output_format,
                           jobs[i].raw_bayer_nr_done, jobs[i].metadata_region,
                           jobs[i].half_height);
  std::exception_ptr caller_error;
  try {
    FastIspBigLittleLaneGuard lane_guard(big_little_batch ? 0 : -1);
    ApplyFastBalancedISPImpl(
        *jobs[0].raw, *jobs[0].output, *jobs[0].wb, jobs[0].name,
        jobs[0].sensor_gain, jobs[0].bayer, jobs[0].output_format,
        jobs[0].raw_bayer_nr_done, jobs[0].metadata_region, nullptr,
        jobs[0].half_height);
  } catch (...) {
    caller_error = std::current_exception();
  }
  std::exception_ptr worker_error;
  for (int i = 1; i < n; ++i) {
    try {
      workers[i - 1]->Wait();
    } catch (...) {
      if (!worker_error) worker_error = std::current_exception();
    }
  }
  if (caller_error) std::rethrow_exception(caller_error);
  if (worker_error) std::rethrow_exception(worker_error);
}
}  // namespace detail

inline void ApplyFastBalancedISPParallel(const FastBalancedIspJob *jobs,
                                         int n) {
  if (n <= 0) return;
  CV_Assert(jobs != nullptr);
  n = std::min(n, 4);
  std::array<detail::FastBalancedIspDispatchJob, 4> dispatch{};
  for (int i = 0; i < n; ++i) {
    dispatch[i].raw = jobs[i].raw;
    dispatch[i].output = jobs[i].color;
    dispatch[i].wb = jobs[i].wb;
    dispatch[i].name = jobs[i].name;
    dispatch[i].sensor_gain = jobs[i].sensor_gain;
    dispatch[i].bayer = jobs[i].bayer;
    dispatch[i].output_format = IspPixelFormat::kBgr888;
    dispatch[i].raw_bayer_nr_done = jobs[i].raw_bayer_nr_done;
  }
  detail::ApplyFastBalancedISPParallelImpl(dispatch.data(), n);
}

inline void ApplyFastBalancedISPParallel(
    std::initializer_list<FastBalancedIspJob> jobs) {
  ApplyFastBalancedISPParallel(jobs.begin(), static_cast<int>(jobs.size()));
}

inline void ApplyFastBalancedISPUyvy422Parallel(
    const FastBalancedIspUyvyJob *jobs, int n) {
  if (n <= 0) return;
  CV_Assert(jobs != nullptr);
  n = std::min(n, 4);
  std::array<detail::FastBalancedIspDispatchJob, 4> dispatch{};
  for (int i = 0; i < n; ++i) {
    dispatch[i].raw = jobs[i].raw;
    dispatch[i].output = jobs[i].uyvy;
    dispatch[i].wb = jobs[i].wb;
    dispatch[i].name = jobs[i].name;
    dispatch[i].sensor_gain = jobs[i].sensor_gain;
    dispatch[i].bayer = jobs[i].bayer;
    dispatch[i].output_format =
        IspPixelFormat::kUyvy422Bt601FullRange;
    dispatch[i].raw_bayer_nr_done = jobs[i].raw_bayer_nr_done;
  }
  detail::ApplyFastBalancedISPParallelImpl(dispatch.data(), n);
}

inline void ApplyFastBalancedISPUyvy422Parallel(
    std::initializer_list<FastBalancedIspUyvyJob> jobs) {
  ApplyFastBalancedISPUyvy422Parallel(
      jobs.begin(), static_cast<int>(jobs.size()));
}

// Unified public ISP facade.  Applications select the pipeline once and then
// submit the same job type for every frame.  IspProcessor owns the independent
// per-camera fast white-balance histories; the quality-reference backend keeps
// its existing per-camera state keyed by IspFrameJob::name.
enum class IspMode : uint8_t {
  kFastBalancedUyvy422Bt601FullRange,
  kFastBalancedBgr888,
  kQualityReferenceBgr888,
};

inline bool IspModeUsesFastBalanced(IspMode mode) {
  return mode != IspMode::kQualityReferenceBgr888;
}

inline bool IspModeUsesUyvy422(IspMode mode) {
  return mode == IspMode::kFastBalancedUyvy422Bt601FullRange;
}

inline int IspModeOutputCvType(IspMode mode) {
  return IspModeUsesUyvy422(mode) ? CV_8UC2 : CV_8UC3;
}

struct IspFrameJob {
  cv::Mat *raw;
  cv::Mat *output;
  const char *name;
  double sensor_gain;
  BayerConversion bayer;
  // Fast modes only: the RAW already carries the FPGA BayerNR.
  bool raw_bayer_nr_done;
  RawMetadataRegion metadata_region;
  // Fast modes only: RAW noise relative to an unbinned frame, see
  // WhiteBalance::SetNrGainScale (kHalfResNrGainScale for half images).
  double nr_gain_scale;
  // Output has raw.rows / 2 rows: demosaic at full height, then average
  // row pairs (HalfResIspPlanes demosaic-first halves).
  bool half_height;

  IspFrameJob(
      cv::Mat &r, cv::Mat &o, const char *n, double gain = 1.0,
      BayerConversion b = BayerConversion::kColorBayerRg2Bgr,
      bool nr_done = false, RawMetadataRegion region = {},
      double nr_scale = 1.0, bool half = false)
      : raw(&r), output(&o), name(n), sensor_gain(gain), bayer(b),
        raw_bayer_nr_done(nr_done), metadata_region(region),
        nr_gain_scale(nr_scale), half_height(half) {}
};

namespace detail {
// Implemented by the quality pipeline object inside libCyperlib.a.  Primitive
// parallel arrays keep its private HdrIspJob type out of this public header.
void ApplyQualityReferenceISPParallel(
    const cv::Mat *const *raws, cv::Mat *const *outputs,
    const char *const *names, const double *sensor_gains,
    const BayerConversion *bayers, int n,
    const RawMetadataRegion *regions = nullptr);
}  // namespace detail

class IspProcessor {
 public:
  explicit IspProcessor(IspMode mode) : mode_(mode) {}

  IspProcessor(const IspProcessor &) = delete;
  IspProcessor &operator=(const IspProcessor &) = delete;

  IspMode mode() const { return mode_; }
  bool UsesFastBalanced() const { return IspModeUsesFastBalanced(mode_); }
  bool UsesUyvy422() const { return IspModeUsesUyvy422(mode_); }
  int OutputCvType() const { return IspModeOutputCvType(mode_); }

  void ApplyParallel(const IspFrameJob *jobs, int n) {
    if (n <= 0) return;
    CV_Assert(jobs != nullptr);
    n = std::min(n, 4);
    for (int i = 0; i < n; ++i)
      CV_Assert(jobs[i].raw && jobs[i].output && jobs[i].name);

    if (UsesFastBalanced()) {
      std::array<detail::FastBalancedIspDispatchJob, 4> dispatch{};
      FillDispatch(jobs, n, dispatch.data());
      detail::ApplyFastBalancedISPParallelImpl(dispatch.data(), n);
      return;
    }

    const cv::Mat *raws[4]{};
    cv::Mat *outputs[4]{};
    const char *names[4]{};
    double sensor_gains[4]{};
    BayerConversion bayers[4]{};
    RawMetadataRegion regions[4]{};
    for (int i = 0; i < n; ++i) {
      CV_Assert(jobs[i].raw != nullptr && jobs[i].output != nullptr &&
                jobs[i].name != nullptr);
      raws[i] = jobs[i].raw;
      regions[i] = jobs[i].metadata_region;
      // The quality pipeline has no half-height mode: finish at full
      // height, then average row pairs.
      outputs[i] = jobs[i].half_height ? &quality_tall_[i] : jobs[i].output;
      names[i] = jobs[i].name;
      sensor_gains[i] = jobs[i].sensor_gain;
      bayers[i] = jobs[i].bayer;
    }
    detail::ApplyQualityReferenceISPParallel(
        raws, outputs, names, sensor_gains, bayers, n, regions);
    for (int i = 0; i < n; ++i)
      if (jobs[i].half_height)
        VerticalHalveRows(quality_tall_[i], *jobs[i].output);
  }
  void ApplyParallel(std::initializer_list<IspFrameJob> jobs) {
    ApplyParallel(jobs.begin(), static_cast<int>(jobs.size()));
  }

  // ApplyParallel(jobs) here and ApplyParallel(other_jobs) on `other` (e.g.
  // the SC136HGS six-image full planes and half images, which keep separate
  // WB histories). On the RK3576 ISP39 both run as one hardware batch.
  void ApplyParallelWith(const IspFrameJob *jobs, int n, IspProcessor &other,
                         const IspFrameJob *other_jobs, int other_n) {
    if (ApplyHardwareWith(jobs, n, other, other_jobs, other_n)) return;
    ApplyParallel(jobs, n);
    other.ApplyParallel(other_jobs, other_n);
  }

  // The hardware half of ApplyParallelWith: false, with nothing processed,
  // when there is no hardware ISP or it does not take the batch.
  bool ApplyHardwareWith(const IspFrameJob *jobs, int n, IspProcessor &other,
                         const IspFrameJob *other_jobs, int other_n) {
#if defined(CYPERSTEREO_RK_HW_ISP)
    if (UsesFastBalanced() && other.mode_ == mode_ && n > 0 && n <= 4 &&
        other_n > 0 && other_n <= 4 && detail::RkHwIspBackendRequested()) {
      std::array<detail::FastBalancedIspDispatchJob, 8> dispatch{};
      FillDispatch(jobs, n, dispatch.data());
      other.FillDispatch(other_jobs, other_n, dispatch.data() + n);
      return detail::ApplyRkHwIspParallel(dispatch.data(), n + other_n);
    }
#else
    (void)jobs; (void)n; (void)other; (void)other_jobs; (void)other_n;
#endif
    return false;
  }

  // Digital exposure the fast-balanced path applied to job slot `i` in the
  // last ApplyParallel call (BGR or UYVY); 1 when disabled (quality path,
  // Gamma off, CYPERSTEREO_FAST_EXPOSURE=off). Read it between calls only.
  double DigitalGain(int i) const {
    if (!UsesFastBalanced() || i < 0 || i >= 4) return 1.0;
    return fast_wb_[i].DisplayExposure();
  }

 private:
  void FillDispatch(const IspFrameJob *jobs, int n,
                    detail::FastBalancedIspDispatchJob *dispatch) {
    const IspPixelFormat output_format =
        UsesUyvy422() ? IspPixelFormat::kUyvy422Bt601FullRange
                      : IspPixelFormat::kBgr888;
    for (int i = 0; i < n; ++i) {
      CV_Assert(jobs[i].raw != nullptr && jobs[i].output != nullptr);
      dispatch[i].raw = jobs[i].raw;
      dispatch[i].output = jobs[i].output;
      fast_wb_[i].SetNrGainScale(jobs[i].nr_gain_scale);
      dispatch[i].wb = &fast_wb_[i];
      dispatch[i].name = jobs[i].name;
      dispatch[i].sensor_gain = jobs[i].sensor_gain;
      dispatch[i].bayer = jobs[i].bayer;
      dispatch[i].output_format = output_format;
      dispatch[i].raw_bayer_nr_done = jobs[i].raw_bayer_nr_done;
      dispatch[i].metadata_region = jobs[i].metadata_region;
      dispatch[i].half_height = jobs[i].half_height;
    }
  }

  IspMode mode_;
  std::array<WhiteBalance, 4> fast_wb_{};
  std::array<cv::Mat, 4> quality_tall_;
};

inline bool FastBalancedIspEnabled() {
  const char *mode = std::getenv("CYPERSTEREO_ISP_MODE");
  // Fast-balanced is the production default.  Setting any explicit non-fast
  // mode (for example "quality") selects the HDR-ISP reference path; the
  // capture sample also exposes --isp-quality as a command-line override.
  if (!mode) return true;
  return std::strcmp(mode, "fast") == 0 ||
         std::strcmp(mode, "fast-balanced") == 0;
}

inline cv::Mat FastGuidedfilter(cv::Mat &I, int r, float eps, int size) {
    r = r / size;
    int wsize = 2 * r + 1;
    I.convertTo(I, CV_32FC1, 1/255.0);

    cv::Mat small_I, small_p;
    cv::resize(I, small_I, I.size()/size, 0, 0, cv::INTER_AREA);
    small_p = small_I;

    cv::Mat mean_I, mean_p;
    cv::boxFilter(small_I, mean_I, -1, cv::Size(wsize, wsize), cv::Point(-1, -1), true, cv::BORDER_REFLECT);
    mean_p = mean_I;

    cv::Mat mean_II, mean_Ip;
    mean_II = small_I.mul(small_I);
    cv::boxFilter(mean_II, mean_II, -1, cv::Size(wsize, wsize), cv::Point(-1, -1), true, cv::BORDER_REFLECT);
    mean_Ip = mean_II;

    cv::Mat var_I, cov_Ip, mean_mul_I;
    mean_mul_I=mean_I.mul(mean_I);
    cv::subtract(mean_II, mean_mul_I, var_I);
    cov_Ip = var_I;
    
    cv::Mat a, b;
    cv::divide(cov_Ip, (var_I+eps),a);
    cv::subtract(mean_p, a.mul(mean_I), b);

    cv::Mat mean_a, mean_b;
    cv::boxFilter(a, mean_a, -1, cv::Size(wsize, wsize), cv::Point(-1, -1), true, cv::BORDER_REFLECT);
    cv::boxFilter(b, mean_b, -1, cv::Size(wsize, wsize), cv::Point(-1, -1), true, cv::BORDER_REFLECT);

    cv::resize(mean_a, mean_a, I.size());
    cv::resize(mean_b, mean_b, I.size());

    cv::Mat out = mean_a.mul(I) + mean_b;
    out.convertTo(out, CV_8UC1, 255);
    return out;
}


inline bool FindCyperstereoDevices(
    std::shared_ptr<uvc::device>& cyperstereo_device) {
  std::vector<std::shared_ptr<uvc::device>> cyperstereo_devices;

  auto context = uvc::create_context();
  auto devices = uvc::query_devices(context);
  if (devices.size() <= 0) {
    std::cout << "No devices :(" << std::endl;
    return false;
  }

  for (auto &&device : devices) {
    auto vid = uvc::get_vendor_id(*device);
    if (vid == Cyperstereo_VID) {
      cyperstereo_devices.push_back(device);
    }
  }

  size_t n = cyperstereo_devices.size();
  if (n <= 0) {
    std::cout << "No Cyperstereo devices :(" << std::endl;
    return false;
  }

  std::cout  << "usb devices: " << std::endl;
  for (size_t i = 0; i < n; i++) {
    auto device = cyperstereo_devices[i];
    auto name = uvc::get_video_name(*device);
    auto vid = uvc::get_vendor_id(*device);
    auto pid = uvc::get_product_id(*device);
    auto rawname = uvc::get_name(*device);
    auto serial_num = uvc::get_serial_number(*device);
    std::cout << "  index: " << i << ", rawname: " << rawname << ", name: " << name << ", vid: 0x"
              << std::hex << vid << ", pid: 0x" << std::hex << pid
              << std::dec << ", serial_num: " << serial_num << std::endl;
  }

  if (n <= 1) {
    cyperstereo_device = cyperstereo_devices[0];
    std::cout << "Only one Cyperstereo device, select index: 0" << std::endl;
  } else {
    while (true) {
      size_t i;
      std::cout << "There are " << n << " Cyperstereo devices, select index: " << std::endl;
      std::cin >> i;
      if (i >= n) {
        std::cout << "Index out of range :(" << std::endl;
        continue;
      }
      cyperstereo_device = cyperstereo_devices[i];
      break;
    }
  }
  return true;
}

// Starts the asynchronous IMU path (imu_async.h) for this camera; call it
// before streaming.  SetStreamData then checks it against the metadata row
// and, once they agree, stops parsing the metadata-row IMU.  Returns false
// and keeps the metadata-row IMU when the camera has no such path or the
// environment sets CYPERSTEREO_ASYNC_IMU=0.  The device must outlive
// frame_info.
inline bool EnableAsyncImu(FrameInfo &frame_info, const uvc::device &device) {
  const char *env = std::getenv("CYPERSTEREO_ASYNC_IMU");
  if (env != nullptr && std::string(env) == "0") {
    std::cout << "[imu] CYPERSTEREO_ASYNC_IMU=0: metadata-row IMU" << std::endl;
    return false;
  }
  auto feed = std::make_shared<AsyncImuFeed>(device);
  std::string error;
  if (!feed->Start(&error)) {
    std::cout << "[imu] metadata-row IMU: " << error << std::endl;
    return false;
  }
  std::lock_guard<std::mutex> lock(frame_info.mtx);
  frame_info.async_imu = std::move(feed);
  std::cout << "[imu] asynchronous IMU found; checking it against the "
               "metadata row" << std::endl;
  return true;
}

// Replace the metadata span with the same-phase donor row, then rotate
// image1 and image2 by 180 degrees. Telemetry words are already copied.
// image3/image4 are left in transport orientation.
inline void OrientAr0234Image12(FrameStreamData &fs) {
  auto repair = [](cv::Mat &raw, int row, int end_col) {
    if (raw.empty() || row < 2 || row >= raw.rows || end_col <= 0) return;
    end_col = (std::min)(end_col, raw.cols);
    raw.row(row - 2).colRange(0, end_col)
        .copyTo(raw.row(row).colRange(0, end_col));
  };
  if (fs.raw_telemetry.valid) {
    repair(fs.left_image, fs.raw_telemetry.row, fs.raw_telemetry.word_count);
    repair(fs.right_image, fs.raw_telemetry.row, fs.raw_telemetry.word_count);
    fs.raw_telemetry.image12_metadata_baked = true;
  }
  if (!fs.left_image.empty()) cv::flip(fs.left_image, fs.left_image, -1);
  if (!fs.right_image.empty()) cv::flip(fs.right_image, fs.right_image, -1);
  static int announced = 0;
  if (announced == 0) {
    announced = 1;
    std::cout << "[api] AR0234 image1/image2 mirrored up-down and left-right"
              << std::endl;
  }
}

inline void WaitForStream(FrameInfo& frame_info) {
  std::unique_lock<std::mutex> lock(frame_info.mtx);
  const auto frame_ready = [&frame_info]() { return frame_info.frame != nullptr; };
  // Never throw on timeout: the capture layer restarts the stream (and, if
  // the driver is wedged, reopens the device node) on its own.  Throwing
  // here turned a recoverable multi-second USB outage into a process abort
  // (observed on Orange Pi 5: EPROTO burst -> storm restart -> uncaught
  // "Timeout waiting for frame").  Warn periodically instead.
  int waited_s = 0;
  while (!frame_info.con.wait_for(lock, std::chrono::seconds(5), frame_ready)) {
    waited_s += 5;
    std::cout << "[api] WARN no frame for " << waited_s
              << " s, capture layer is retrying"
              << "  (check USB link / dmesg if this persists)" << std::endl;
  }
  frame_info.frame = nullptr;
  frame_info.con.notify_all();
}

// CYPERSTEREO_FRAME_WAIT_MS > 0: when the consumer has not taken the previous
// frame yet, the poll thread waits up to this long instead of overwriting it.
// The kernel keeps filling the other V4L2 buffers meanwhile, so a consumer
// that is late by a frame or two loses nothing. 0 (default) overwrites.
inline int FrameConsumerWaitMs() {
  static const int ms = [] {
    const char *v = std::getenv("CYPERSTEREO_FRAME_WAIT_MS");
    return v ? std::max(0, std::atoi(v)) : 0;
  }();
  return ms;
}

// A consumer may take shallow references to the published planes instead of
// copying them under the lock. Before writing the next frame, a plane set
// that is still referenced elsewhere is retired to FrameInfo::plane_pool and
// an unreferenced set is reused (or allocated). Consumers that copy, or read
// framestream without holding a reference, keep the single original set.
#define CYPERSTEREO_RECYCLES_REFERENCED_PLANES 1

inline void RecycleFramePlanes(FrameInfo &frame_info) {
  constexpr size_t kMaxPooledSets = 24;
  FrameStreamData &fs = frame_info.framestream;
  const CameraProfile &prof = frame_info.profile;
  cv::Mat *const planes[4] = {&fs.left_image, &fs.right_image,
                              &fs.left_front_image, &fs.right_front_image};
  const int count = prof.num_cameras >= 4 ? 4 : (prof.num_cameras == 3 ? 3 : 2);
  const auto referenced = [](const cv::Mat &m) {
    return m.u != nullptr && CV_XADD(&m.u->refcount, 0) > 1;
  };
  bool busy = false;
  for (int i = 0; i < count; ++i) busy = busy || referenced(*planes[i]);
  if (!busy) return;

  auto &pool = frame_info.plane_pool;
  std::array<cv::Mat, 4> retired;
  for (int i = 0; i < count; ++i) retired[i] = std::move(*planes[i]);
  pool.push_back(std::move(retired));

  const auto reusable = [&](const std::array<cv::Mat, 4> &set) {
    for (int i = 0; i < count; ++i) {
      const cv::Mat &m = set[i];
      if (m.rows != prof.frame_height || m.cols != prof.cam_width ||
          m.type() != CV_8U || referenced(m))
        return false;
    }
    return true;
  };
  for (auto it = pool.begin(); it != pool.end(); ++it) {
    if (!reusable(*it)) continue;
    for (int i = 0; i < count; ++i) *planes[i] = std::move((*it)[i]);
    pool.erase(it);
    return;
  }
  for (int i = 0; i < count; ++i)
    planes[i]->create(prof.frame_height, prof.cam_width, CV_8U);
  if (pool.size() > kMaxPooledSets) pool.erase(pool.begin());
}

inline void SetStreamData(FrameInfo& frame_info, const void *data,
                          std::function<void()> continuation) {
  const auto t_cb_start = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock(frame_info.mtx);
  if (frame_info.frame != nullptr && FrameConsumerWaitMs() > 0)
    frame_info.con.wait_for(lock, std::chrono::milliseconds(FrameConsumerWaitMs()),
                            [&frame_info] { return frame_info.frame == nullptr; });
  frame_info.host_gap_ms =
      frame_info.last_arrival.time_since_epoch().count() == 0
          ? -1.0
          : std::chrono::duration<double, std::milli>(
                t_cb_start - frame_info.last_arrival).count();
  frame_info.last_arrival = t_cb_start;

        const CameraProfile &prof = frame_info.profile;
        FrameStreamData &fs = frame_info.framestream;
        fs.raw_telemetry = RawTelemetrySnapshot{};
        fs.ar0234_fpga_oriented = false;
        for (int p = 0; p < 4; ++p) {
          if (IsAr0234FamilyHardware(static_cast<int>(fs.hardware_version)))
            fs.camera_temperature[p] = Ar0234TemperatureState::Unavailable();
          fs.camera_temperature_valid[p] = false;
          fs.camera_temperature_age_s[p] = Ar0234TemperatureState::Unavailable();
          fs.camera_temperature_adc[p] = 0;
          fs.camera_temperature_calibration[p] = 0;
        }

        RecycleFramePlanes(frame_info);
        cv::Mat img(prof.frame_height, prof.frame_width, CV_8UC2,
                    const_cast<void *>(data));

        cv::Mat *lo_plane;
        cv::Mat *hi_plane;
        if (prof.num_cameras >= 4) {
          DeinterleaveFourPlanes(
              img.ptr<unsigned char>(0, 0), static_cast<int>(img.step),
              fs.left_image.ptr<unsigned char>(0, 0),
              fs.right_image.ptr<unsigned char>(0, 0),
              fs.left_front_image.ptr<unsigned char>(0, 0),
              fs.right_front_image.ptr<unsigned char>(0, 0),
              static_cast<int>(fs.left_image.step),
              prof.cam_width, prof.frame_height);
          lo_plane = &fs.left_image;
          hi_plane = &fs.right_image;
        } else if (prof.num_cameras == 3) {
          DeinterleaveThreePlanes(
              img.ptr<unsigned char>(0, 0), static_cast<int>(img.step),
              fs.left_image.ptr<unsigned char>(0, 0),
              fs.right_image.ptr<unsigned char>(0, 0),
              fs.left_front_image.ptr<unsigned char>(0, 0),
              static_cast<int>(fs.left_image.step),
              prof.cam_width, prof.frame_height);
          lo_plane = &fs.left_image;
          hi_plane = &fs.right_image;
        } else if (IsSmartSensProfile(prof)) {
          // S2 transport byte order is C1,C2 for every pixel. Keep C1 as the
          // low metadata byte/left image and C2 as the high byte/right image.
          DeinterleaveTwoPlanes(
              img.ptr<unsigned char>(0, 0), static_cast<int>(img.step),
              fs.left_image.ptr<unsigned char>(0, 0),
              fs.right_image.ptr<unsigned char>(0, 0),
              static_cast<int>(fs.left_image.step),
              prof.cam_width, prof.frame_height);
          lo_plane = &fs.left_image;
          hi_plane = &fs.right_image;
        } else {
          // MT9V034 uses the opposite logical left/right assignment.
          DeinterleaveTwoPlanes(
              img.ptr<unsigned char>(0, 0), static_cast<int>(img.step),
              fs.right_image.ptr<unsigned char>(0, 0),
              fs.left_image.ptr<unsigned char>(0, 0),
              static_cast<int>(fs.right_image.step),
              prof.cam_width, prof.frame_height);
          lo_plane = &fs.right_image;
          hi_plane = &fs.left_image;
        }

        const int imu_end_col =
            kMetaImuBaseCol + prof.imu_samples_per_frame * kImuWordsPerSample;
        const int gnss_end_col = prof.gnss_base_col + 23;
        int mt9_ext_slots = 0, mt9_pps_entries = -1;
        fs.mt9_ae = {};
        if (!IsSmartSensProfile(prof)) {
          for (int p=0; p<4; ++p) {
            fs.exposure_lines[p]=0;
            fs.exposure_time[p]=fs.camera_gain[p]=fs.isp_camera_gain[p]=0;
          }
        }
        // The SmartSens marker itself selects either the 81-column legacy
        // layout or the 135-column v5 layout, so validate against the largest
        // supported layout before reading the marker. MT9 keeps its GNSS bound.
        const int needed_cols =
            IsSmartSensProfile(prof)
                ? kSmartSensMaxMetadataCols
                : (imu_end_col > gnss_end_col ? imu_end_col : gnss_end_col);
        if (prof.meta_row < lo_plane->rows && lo_plane->cols >= needed_cols) {
          const uchar *hi = hi_plane->ptr<uchar>(prof.meta_row);
          const uchar *lo = lo_plane->ptr<uchar>(prof.meta_row);
          auto meta_u = [&](int col) -> int {
            return (static_cast<int>(hi[col]) << 8) | static_cast<int>(lo[col]);
          };
          auto meta_s = [&](int col) -> int {
            return static_cast<int16_t>((hi[col] << 8) | lo[col]);
          };

          const int ver0 = meta_u(0);
          const int ver1 = meta_u(1);
          const SmartSensMetadataLayout smartsens_layout =
              GetSmartSensMetadataLayout(ver0, ver1);
          bool marker_ok =
              (ver0 == prof.hardware_version) && (ver1 == prof.software_version);

          // SmartSens hardware 02 supports software 03/04/06 with the
          // seven-slot metadata layout and software 05 with the 13-slot layout.
          // Version 03 uses the legacy Bayer phase; versions 04/05/06 use the
          // mirror+flip phase for C1/C4. Accept the marker, then latch both the
          // live version and its matching slot count for all parsing below.
          // The hardware family fixes the plane size negotiated at open, so
          // only the software version and the board code of the same sensor
          // family (02<->04, 03<->05) may change at run time. Quad versus
          // six-image is fixed by the serial (S0/A0 vs S5/S6/A6).
          if (IsSmartSensProfile(prof) &&
              SensorFamilyHardwareVersion(ver0) ==
                  SensorFamilyHardwareVersion(prof.hardware_version) &&
              IsSupportedSmartSensFirmware(ver0, ver1)) {
            if (ver0 != frame_info.profile.hardware_version ||
                ver1 != frame_info.profile.software_version) {
              const bool hardware_changed =
                  ver0 != frame_info.profile.hardware_version;
              frame_info.profile.hardware_version = ver0;
              frame_info.profile.software_version = ver1;
              // Leave an S2/S1 name alone; quad and six-image SKUs take the
              // board from column 0.
              const int serial_cameras = (std::max)(
                  SmartSensCameraCountFromSerial(fs.serial_num),
                  Ar0234CameraCountFromSerial(fs.serial_num));
              // A3 keeps the triple name. Column 0 only names the board; the
              // serial already limits the display to C1/C2/C4.
              const bool uxga = IsAr0234UxgaProfile(frame_info.profile);
              const bool triple =
                  serial_cameras == 3 ||
                  frame_info.profile.name == kProfileAr0234Triple.name ||
                  frame_info.profile.name == kProfileAr0234UxgaTriple.name;
              const bool lane_sku =
                  !triple && serial_cameras != 1 && serial_cameras != 2;
              if (lane_sku &&
                  (hardware_changed ||
                   frame_info.profile.name == kProfileSmartSensFive.name ||
                   frame_info.profile.name == kProfileSmartSensSix.name ||
                   frame_info.profile.name == kProfileAr0234Six.name ||
                   frame_info.profile.name == kProfileAr0234UxgaSix.name)) {
                if (const char *mode = CameraModeNameForSerial(ver0, fs.serial_num, uxga))
                  frame_info.profile.name = mode;
              }
              std::cout << "[api] SmartSens firmware from metadata: "
                        << ver0 << "/" << ver1 << " ";
              if (triple)
                std::cout << frame_info.profile.name;
              else if (const char *mode =
                           CameraModeNameForSerial(ver0, fs.serial_num, uxga))
                std::cout << mode;
              std::cout << std::endl;
            }
            frame_info.profile.imu_samples_per_frame =
                smartsens_layout.imu_samples_per_frame;
            marker_ok = true;
          }

          // MT9V034 family (2-cam, 752x480): hardware 0=M150 / 1=M60, and
          // software 1 (older FX3 image) or 2 (current). Layout is the same;
          // accept any of these markers and latch onto the live profile so
          // subsequent frames are not rejected (no-SN units often report
          // 0/1 which matches neither of the baked-in 0/2 or 1/2 expects).
          if (!marker_ok && !IsSmartSensProfile(prof) &&
              (ver0 == kProfileM150.hardware_version ||
               ver0 == kProfileM60.hardware_version) &&
              (ver1 == 1 || ver1 == kProfileM60.software_version)) {
            if (ver0 != frame_info.profile.hardware_version ||
                ver1 != frame_info.profile.software_version) {
              frame_info.profile.hardware_version = ver0;
              frame_info.profile.software_version = ver1;
              frame_info.profile.name = (ver0 == kProfileM150.hardware_version)
                                            ? kProfileM150.name
                                            : kProfileM60.name;
              std::cout << "[api] MT9V034 variant from metadata: "
                        << frame_info.profile.name << " marker=" << ver0 << "/"
                        << ver1 << std::endl;
            }
            marker_ok = true;
          }

          // Reject the entire set before publishing any image or IMU.
          // bit 0 = incomplete/misaligned lanes, bit 1 = parameter write
          // failure. Reserved bits are fail-closed as well.
          const bool sc133 = IsSc133FamilyHardware(ver0);
          if (sc133 && !ValidSc133Frame(meta_u)) marker_ok = false;
          {
            static int dbg = 0;
            if (dbg < 5) {
              std::cout << "[meta] profile=" << prof.name
                        << " serial=" << fs.serial_num
                        << " res=" << prof.frame_width << "x" << prof.frame_height
                        << " ver0=" << ver0 << " ver1=" << ver1
                        << " (expect " << prof.hardware_version << "/"
                        << prof.software_version << ")"
                        << (marker_ok ? " OK" : " MISMATCH") << std::endl;
            }
            ++dbg;
          }

          if (!marker_ok) {
            // Full-length transfer whose content is misaligned stream data
            // (FX3 framing offset): the metadata row is garbage and the
            // pixels belong to two different frames.  Reject the frame here
            // so consumers never receive image_timestamp=0 / corrupt images.
            // Raw metadata is still recorded in the replay ring for ts-diag.
            ++frame_info.meta_bad_count;
            FrameDiagRec &bad_rec =
                frame_info.diag_ring[frame_info.frame_seq % FrameInfo::kDiagRingLen];
            bad_rec = FrameDiagRec{};
            bad_rec.seq = frame_info.frame_seq;
            bad_rec.host_ms = frame_info.host_gap_ms;
            bad_rec.img_hour = meta_u(2);
            bad_rec.img_ms = meta_u(3);
            bad_rec.img_s = meta_u(4);
            bad_rec.image_ts = 0.0;
            bad_rec.imu_n = prof.imu_samples_per_frame;
            for (int i = 0; i < prof.imu_samples_per_frame; ++i) {
              const int base = kMetaImuBaseCol + i * kImuWordsPerSample;
              bad_rec.imu_ms[i] = meta_u(base + 0);
              bad_rec.imu_s[i] = meta_u(base + 1);
            }
            ++frame_info.frame_seq;

            // Throttled logging: first 3 per 5 s window, then a summary count.
            const auto now = std::chrono::steady_clock::now();
            if (frame_info.meta_bad_window_start.time_since_epoch().count() == 0 ||
                now - frame_info.meta_bad_window_start > std::chrono::seconds(5)) {
              if (frame_info.meta_bad_suppressed > 0) {
                std::cout << "[api] meta-bad burst: "
                          << frame_info.meta_bad_suppressed
                          << " further marker-mismatch frames suppressed"
                          << "  (total=" << frame_info.meta_bad_count << ")"
                          << std::endl;
              }
              frame_info.meta_bad_window_start = now;
              frame_info.meta_bad_logged_in_window = 0;
              frame_info.meta_bad_suppressed = 0;
            }
            if (frame_info.meta_bad_logged_in_window < 3) {
              ++frame_info.meta_bad_logged_in_window;
              if (sc133) {
                std::cout << "[api] SC133HGS rejected frame, marker=" << meta_u(kSc133MarkerCol)
                          << " line_ns=" << meta_u(kSc133LineNsCol)
                          << " faults=" << meta_u(kSc133FaultCol)
                          << " diag=" << meta_u(kSc133DiagnosticCol) << std::endl;
              }
              std::cout << "[api] BAD FRAME skipped (metadata marker mismatch):"
                        << " ver0=" << ver0 << " ver1=" << ver1
                        << " (expect " << prof.hardware_version << "/"
                        << prof.software_version << ")"
                        << "  total=" << frame_info.meta_bad_count << std::endl;
            } else {
              ++frame_info.meta_bad_suppressed;
            }

            // Deinterleaving above has already overwritten the published
            // planes. Retire any older ready marker as well, otherwise a
            // waiting consumer can receive these rejected pixels paired
            // with metadata from the last valid frame.
            frame_info.frame = nullptr;
            frame_info.con.notify_all();
            if (continuation) continuation();
            return;
          }

          fs.hardware_version = static_cast<uint32_t>(ver0);
          fs.software_version = static_cast<uint32_t>(ver1);
          // Host-selectable-rate SC136HGS and AR0234 bitstreams report the
          // rate and the extension IMU slots that follow the seven legacy ones.
          fs.frame_rate = 0;
          int imu_ext_slots = 0;
          if (IsSmartSensProfile(prof) && HasFrameRateMarkerLayout(ver0, ver1) &&
              lo_plane->cols >= kImuExtEndCol) {
            fs.frame_rate = FrameRateFromMarker(meta_u(kFrameRateMarkerCol));
            if (fs.frame_rate != 0)
              imu_ext_slots = ImuExtSlotsFromInfo(meta_u(kImuExtInfoCol));
          } else if (!IsSmartSensProfile(prof) &&
                     prof.imu_samples_per_frame == kMt9LegacyImuSamplesPerFrame &&
                     lo_plane->cols >= kImuExtEndCol) {
            fs.frame_rate = Mt9FrameRateFromMarkers(
                meta_u(kFrameRateMarkerCol), meta_u(kImuExtInfoCol),
                &imu_ext_slots);
            if (ImuExtEndColForSlots(imu_ext_slots) > lo_plane->cols) {
              fs.frame_rate = 0;
              imu_ext_slots = 0;
            }
          }
          // A rate switch spans one period of the slower rate.
          const int gap_frame_rate =
              frame_info.reported_frame_rate != 0 && fs.frame_rate != 0
                  ? (std::min)(fs.frame_rate, frame_info.reported_frame_rate)
                  : fs.frame_rate;
          if (fs.frame_rate != frame_info.reported_frame_rate) {
            if (fs.frame_rate != 0)
              std::cout << "[api] camera frame rate " << fs.frame_rate
                        << " Hz (" << imu_ext_slots << " extension IMU slots)"
                        << std::endl;
            frame_info.reported_frame_rate = fs.frame_rate;
          }
          const double exposure_line_time_sec =
              sc133 ? meta_u(kSc133LineNsCol) * 1e-9 :
              SmartSensLineTimeSec(smartsens_layout, ver0, fs.frame_rate);
          // Legacy slots are contiguous from column 5 (7 SmartSens, 13 for
          // SmartSens software 05/08, 4 MT9V034); extension slots follow at
          // column 162.
          const int imu_legacy_slots = prof.imu_samples_per_frame;
          const int imu_slots =
              imu_legacy_slots +
              (imu_legacy_slots == kSmartSensLegacyImuSamplesPerFrame ||
                       imu_legacy_slots == kMt9LegacyImuSamplesPerFrame
                   ? imu_ext_slots
                   : 0);
          // Capture original telemetry after marker validation and before any
          // consumer can create an ISP copy. AR0234 image1/image2 are oriented
          // only after this snapshot; image3/image4 stay untouched.
          fs.raw_telemetry = DecodeRawTelemetrySnapshot(
              lo, hi, lo_plane->cols, prof.meta_row, ver0, ver1);
          fs.ar0234_fpga_oriented =
              IsAr0234FpgaOriented(fs.raw_telemetry);

          double image_count_hour = meta_u(2);
          double image_count_ms = meta_u(3);
          double image_count_s = meta_u(4);

          fs.image_timestamp =
              image_count_hour * 12 * 3600 + image_count_s + image_count_ms / 10000.0;

          // Per-camera AE telemetry (SmartSens SC136HGS family). The FPGA
          // metadata row packs a full 16-bit value per column into the two low
          // byte lanes, so meta_u(col) returns it directly. Software 03 has no
          // telemetry; software 04/06 use marker/exp/temp/gain columns
          // 68/69/73/77; software 05 moves those bases to 122/123/127/131.
          // Values are forwarded directly from the controller state; no
          // exposure/gain sensor-register readback is performed.
          // FPGA byte-lane wiring is DQ[7:0]=C1, DQ[15:8]=C2,
          // DQ[23:16]=C4, DQ[31:24]=C3.  DeinterleaveFourPlanes therefore maps
          // image1..4 to C1,C2,C4,C3 respectively.  All metadata arrays below
          // use that display-plane order so each print follows its own image.
          if (IsSmartSensProfile(prof) &&
              smartsens_layout.has_ae_telemetry) {
            // FX3 image-plane order is C1,C2,C4,C3.  Metadata columns remain
            // in physical-sensor order C1,C2,C3,C4, so map each active plane.
            // S2 uses only the first two entries, which are C1 and C2.
            static const int kSensorByPlane[4] = {0, 1, 3, 2};
            for (int p = 0; p < 4; ++p) {
              fs.exposure_lines[p] = 0;
              fs.exposure_time[p] = 0.0;
              fs.camera_temperature[p] = 0.0;
              fs.camera_gain[p] = 0.0;
              fs.fpga_bayer_nr[p] = false;
              fs.image_midpoint_timestamp[p] = fs.image_timestamp;
            }
            const int ae_marker = meta_u(smartsens_layout.ae_marker_col);
            const bool ae_marker_ok =
                (ae_marker >> 8) == kSmartSensAeMarkerHigh;
            const int active_cameras = std::min(prof.num_cameras, 4);
            for (int p = 0; p < active_cameras; ++p) {
              const int sensor = kSensorByPlane[p];
              fs.fpga_bayer_nr[p] =
                  ae_marker_ok &&
                  ((ae_marker >> (kSmartSensFpgaBayerNrShift + sensor)) & 1);
              const int lines =
                  meta_u(smartsens_layout.exposure_base_col + sensor);
              fs.exposure_lines[p] = static_cast<uint16_t>(lines);
              fs.exposure_time[p] = lines * exposure_line_time_sec;
              const int traw =
                  meta_u(smartsens_layout.temperature_base_col + sensor);
              fs.camera_temperature[p] = sc133 ? 0.0 :
                  ((traw >> 8) * 8 + (traw & 0x7)) / 4.0 - 273.15;
              fs.camera_temperature_valid[p] = !sc133 && ae_marker_ok && traw != 0 && traw != 0xFFFF;
              fs.camera_gain[p] =
                  meta_u(smartsens_layout.gain_base_col + sensor) / 64.0;
              // Estimated capture midpoint from the target exposure.
              fs.image_midpoint_timestamp[p] =
                  fs.image_timestamp - fs.exposure_time[p] / 2.0;
            }
          } else if (IsSmartSensProfile(prof)) {
            // Software 03 resumes image pixels immediately after its seven IMU
            // slots, and AR0234 03/07 carries no FPGA AEC values. Do not
            // reinterpret those columns as telemetry, and clear any values
            // retained if a FrameInfo is reused across firmware.
            for (int p = 0; p < 4; ++p) {
              fs.exposure_lines[p] = 0;
              fs.exposure_time[p] = 0.0;
              fs.camera_temperature[p] = 0.0;
              fs.camera_gain[p] = 0.0;
              fs.fpga_bayer_nr[p] = false;
              fs.image_midpoint_timestamp[p] = fs.image_timestamp;
            }
            if (IsAr0234FamilyHardware(static_cast<int>(fs.hardware_version))) {
              FastExposureSensorAnalogMax().store(kAr0234AnalogGainMax);
              if (!FastIspAr0234Profile().exchange(true)) {
                std::cout << "[api] AR0234 ISP on: isolated bright DPC off, LSC off, meter "
                             "1280x812, tone SC136 base (gamma 2.0 / lift cap 1.85x), "
                             "green " << FastAr0234GreenGain()
                          << ", digital exposure ceiling 3, knee 112 RAW8_BLC="
                          << (Ar0234BlackLevelOverride() >= 0.0
                                  ? std::to_string(Ar0234BlackLevelOverride())
                                  : std::string("fisheye corners"))
                          << std::endl;
              }
              const int active_cameras = std::min(prof.num_cameras, 4);
              const int ae_marker = meta_u(kAr0234AeMarkerCol);
              if ((ae_marker >> 8) == kSmartSensAeMarkerHigh) {
                // Plane order C1,C2,C4,C3; marker bits are physical C1..C4.
                static const int kSensorByPlane[4] = {0, 1, 3, 2};
                for (int p = 0; p < active_cameras; ++p)
                  fs.fpga_bayer_nr[p] =
                      ((ae_marker >> (kSmartSensFpgaBayerNrShift +
                                      kSensorByPlane[p])) & 1) != 0;
              }
              const int flash_us = meta_u(kAr0234FlashWidthUsCol);
              if (lo_plane->cols >= 101 && meta_u(81) == 0xB1C1 &&
                  (meta_u(82) == 0x1002 || meta_u(82) == 0x1003) &&
                  meta_u(99) != frame_info.ar0234_experiment_phase) {
                frame_info.ar0234_experiment_phase = meta_u(99);
                std::cout << "[ar0234-phase] step=" << meta_u(99)
                          << " status=" << meta_u(100)
                          << " ts=" << fs.image_timestamp << std::endl;
              }
              const double temperature_now = std::chrono::duration<double>(
                  t_cb_start.time_since_epoch()).count();
              for (int p = 0; p < active_cameras; ++p) {
                Ar0234Readback rb;
                auto &temperature = frame_info.ar0234_temperature[p];
                if (DecodeAr0234Readback(lo, hi, lo_plane->cols, p, rb))
                  temperature.Observe(rb, temperature_now);
                fs.camera_temperature[p] = temperature.Celsius(temperature_now);
                fs.camera_temperature_valid[p] = temperature.Valid(temperature_now);
                fs.camera_temperature_age_s[p] = temperature.AgeSeconds(temperature_now);
                fs.camera_temperature_adc[p] = temperature.Adc();
                fs.camera_temperature_calibration[p] = temperature.Calibration();
              }
              const double ar0234_line_s = Ar0234LineTimeSec(prof.frame_height);
              const int ar0234_cap_lines = IsAr0234UxgaProfile(prof)
                                               ? kAr0234UxgaFixedExposureLines
                                               : kAr0234FixedExposureLines;
              for (int p = 0; p < active_cameras; ++p) {
                const int lines = meta_u(kAr0234AeExpBaseCol + p);
                const double exposure_s =
                    (lines >= 2 && lines <= 4000)
                        ? lines * ar0234_line_s
                        : ((flash_us >= 100 && flash_us <= 20000)
                               ? flash_us * 1e-6
                               : ar0234_cap_lines * ar0234_line_s);
                fs.exposure_lines[p] = static_cast<uint16_t>(
                    exposure_s / ar0234_line_s + 0.5);
                fs.exposure_time[p] = exposure_s;
                const int gain_raw = meta_u(kAr0234AeGainBaseCol + p);
                fs.camera_gain[p] = Ar0234AnalogGainFromReadback(gain_raw);
                fs.image_midpoint_timestamp[p] =
                    fs.image_timestamp - fs.exposure_time[p] / 2.0;
              }
              if (frame_info.frame_seq % 60 == 0) {
                const int period_us = meta_u(kAr0234FlashPeriod16UsCol) * 16;
                std::cout << "[api] AR0234 FLASH high=" << flash_us
                          << " us period=" << period_us << " us C2 302A=0x"
                          << std::hex << meta_u(kAr0234C2PixDivCol) << " 300A=0x"
                          << meta_u(kAr0234C2FllCol) << std::dec << std::endl;
                std::cout << "[api] AR0234 AE";
                for (int p = 0; p < active_cameras; ++p) {
                  std::cout << " cam" << (p + 1) << " lines=0x" << std::hex
                            << meta_u(kAr0234AeExpBaseCol + p) << " gain=0x"
                            << meta_u(kAr0234AeGainBaseCol + p) << std::dec;
                }
                std::cout << " fpga_nr=";
                for (int p = 0; p < active_cameras; ++p)
                  std::cout << (fs.fpga_bayer_nr[p] ? '1' : '0');
                std::cout << std::endl;
              }
            }
          }

          fs.c56_telemetry_valid = false;
          for (int c = 0; c < 2; ++c) {
            fs.c56_present[c] = false;
            fs.c56_exposure_lines[c] = 0;
            fs.c56_exposure_time[c] = 0.0;
            fs.c56_camera_temperature[c] = 0.0;
            fs.c56_camera_gain[c] = 0.0;
          }
          // C5/C6 exist only on V1.6 six-image units; V1.6 quad carries
          // pixels in these columns under the same column-0 value.
          const bool v16_six_image =
              IsV16BoardHardware(ver0) && IsSixImageSerial(fs.serial_num);
          if (v16_six_image && (ver0 == kSc136V16HardwareVersion || sc133) &&
              smartsens_layout.has_ae_telemetry &&
              lo_plane->cols >= kSixCamC56EndCol &&
              (meta_u(kSixCamC56MarkerCol) >> 8) == kSixCamC56MarkerHigh) {
            const int marker = meta_u(kSixCamC56MarkerCol);
            fs.c56_telemetry_valid = true;
            const int extra_cameras = CameraOutputCount(fs.serial_num, 4) - 4;
            for (int c = 0; c < extra_cameras; ++c) {
              fs.c56_present[c] = ((marker >> c) & 1) != 0;
              const int lines = meta_u(kSixCamC56ExposureCol + c);
              fs.c56_exposure_lines[c] = static_cast<uint16_t>(lines);
              fs.c56_exposure_time[c] = lines * exposure_line_time_sec;
              const int traw = meta_u(kSixCamC56TemperatureCol + c);
              fs.c56_camera_temperature[c] = sc133 ? 0.0 :
                  ((traw >> 8) * 8 + (traw & 0x7)) / 4.0 - 273.15;
              fs.c56_camera_gain[c] = meta_u(kSixCamC56GainCol + c) / 64.0;
            }
          } else if (v16_six_image && ver0 == kAr0234V16HardwareVersion &&
                     lo_plane->cols >= kAr0234SixCamC56EndCol &&
                     (meta_u(kSixCamC56MarkerCol) >> 8) == kSixCamC56MarkerHigh) {
            const int marker = meta_u(kSixCamC56MarkerCol);
            const double temperature_now = std::chrono::duration<double>(
                t_cb_start.time_since_epoch()).count();
            fs.c56_telemetry_valid = true;
            for (int c = 0; c < 2; ++c) {
              fs.c56_present[c] = ((marker >> c) & 1) != 0;
              const int lines = meta_u(kSixCamC56ExposureCol + c);
              const bool lines_ok = lines >= 2 && lines <= 4000;
              fs.c56_exposure_lines[c] =
                  static_cast<uint16_t>(lines_ok ? lines : 0);
              fs.c56_exposure_time[c] =
                  lines_ok ? lines * Ar0234LineTimeSec(prof.frame_height) : 0.0;
              fs.c56_camera_gain[c] =
                  Ar0234AnalogGainFromReadback(meta_u(kSixCamC56GainCol + c));
              Ar0234Readback rb;
              auto &temperature = frame_info.ar0234_c56_temperature[c];
              if (DecodeAr0234C56Readback(lo, hi, lo_plane->cols, c, rb))
                temperature.Observe(rb, temperature_now);
              fs.c56_camera_temperature[c] = temperature.Celsius(temperature_now);
            }
          }

          if (!IsSmartSensProfile(prof) && fs.frame_rate && lo_plane->cols>=48) {
            fs.mt9_ae = DecodeMt9Ae(meta_u);
            for (int p=0; p<2; ++p) {
              fs.exposure_lines[p]=static_cast<uint16_t>(fs.mt9_ae.rows[p]);
              fs.exposure_time[p]=fs.mt9_ae.seconds(p);
              fs.camera_gain[p]=fs.mt9_ae.gain(p);
            }
          }
          fs.aec_diagnostics = DecodeSc136Aec(ver0, ver1, meta_u);
          for (int p = 0; p < 4; ++p) {
            fs.isp_camera_gain[p] = fs.camera_gain[p];
            if (IsSc136FamilyHardware(ver0))
              fs.isp_camera_gain[p] = frame_info.sc136_gain_alignment[p].Update(
                  fs.camera_gain[p], fs.aec_diagnostics[p]);
            else frame_info.sc136_gain_alignment[p].Reset();
          }
          if (fs.aec_diagnostics[0].valid) {
            double raw_mean[4]{};
            const cv::Mat *planes[4] = {&fs.left_image, &fs.right_image,
                &fs.left_front_image, &fs.right_front_image};
            for (int p = 0; p < prof.num_cameras && p < 4; ++p) {
              uint64_t sum = 0; unsigned samples = 0;
              for (int y = 0; y < planes[p]->rows; y += 16) {
                const uchar *row = planes[p]->ptr<uchar>(y);
                for (int x = 0; x < planes[p]->cols; x += 16) {
                  sum += row[x]; ++samples;
                }
              }
              raw_mean[p] = samples ? double(sum) / samples : 0.0;
            }
            frame_info.sc136_aec_trace.Record(fs.image_timestamp,
                fs.aec_diagnostics.data(), fs.exposure_lines, fs.camera_gain,
                fs.isp_camera_gain, raw_mean, (std::min)(4, prof.num_cameras));
          }

          // Record this frame's raw metadata into the replay ring (image
          // timestamp fields now; per-sample IMU fields added just below,
          // before any anomaly can fire on them).
          FrameDiagRec &rec =
              frame_info.diag_ring[frame_info.frame_seq % FrameInfo::kDiagRingLen];
          rec = FrameDiagRec{};
          rec.seq = frame_info.frame_seq;
          rec.host_ms = frame_info.host_gap_ms;
          rec.img_hour = static_cast<int>(image_count_hour);
          rec.img_ms = static_cast<int>(image_count_ms);
          rec.img_s = static_cast<int>(image_count_s);
          rec.image_ts = fs.image_timestamp;
          AsyncImuFeed *const async_imu = frame_info.async_imu.get();
          const bool parse_row_imu = !async_imu || async_imu->RowImuNeeded();
          rec.imu_n = parse_row_imu ? imu_slots : 0;
          for (int i = 0; i < rec.imu_n; ++i) {
            const int base = ImuSlotBaseCol(i, imu_legacy_slots);
            rec.imu_ms[i] = meta_u(base + 0);
            rec.imu_s[i] = meta_u(base + 1);
          }

          auto print_diag_rec = [](const FrameDiagRec &r) {
            std::cout << "[ts-diag] seq=" << r.seq << std::fixed
                      << std::setprecision(1) << "  sdk_callback_gap=" << r.host_ms
                      << "ms  img(h/s/sub)=" << r.img_hour << "/" << r.img_s
                      << "/" << r.img_ms << std::setprecision(4)
                      << "  img_ts=" << r.image_ts << "  imu(s/sub):";
            for (int i = 0; i < r.imu_n; ++i)
              std::cout << " " << r.imu_s[i] << "/" << r.imu_ms[i];
            std::cout << std::endl;
          };
          bool anomaly = false;

          if (frame_info.last_image_timestamp > 0.0) {
            const double image_gap =
                fs.image_timestamp - frame_info.last_image_timestamp;
            if (async_imu && IsSmartSensProfile(prof) &&
                image_gap > kImuTsToImageWindowSec)
              frame_info.async_imu_rejoining = true;
            const double image_gap_threshold =
                gap_frame_rate != 0
                    ? ImageGapThresholdForFps(gap_frame_rate)
                : IsSmartSensProfile(prof)
                    ? smartsens_layout.image_gap_threshold_sec
                    : kImageGapThresholdSec;
            // Flag BOTH directions: a backward step (negative gap) was
            // previously silent, hiding the "stale timestamps then snap
            // forward" failure mode (the forward snap alone looks identical
            // to a genuine counter jump).
            if (std::fabs(image_gap) > image_gap_threshold) {
              anomaly = true;
              ++frame_info.image_drop_count;
              std::cout << "[drop] image gap=" << std::fixed
                        << std::setprecision(3) << image_gap * 1000.0
                        << " ms (threshold " << image_gap_threshold * 1000.0
                        << " ms)  prev_ts=" << frame_info.last_image_timestamp
                        << "  cur_ts=" << fs.image_timestamp
                        << "  sdk_callback_gap=" << frame_info.host_gap_ms << " ms"
                        << (image_gap < 0 ? "  [BACKWARD timestamp]" : "")
                        << std::endl;
              const uint64_t discarded =
                  frame_info.meta_bad_count - frame_info.meta_bad_at_last_good;
              if (image_gap < 0 && fs.image_timestamp < 60.0 &&
                  frame_info.last_image_timestamp > 120.0) {
                // A near-zero value can come from a reset or an old/corrupt
                // buffer tail; the timestamp alone does not prove a reboot.
                std::cout << "[drop] note: image timestamp moved near zero; "
                             "possible clock reset or stale/corrupt metadata"
                          << std::endl;
              } else if (discarded > 0) {
                // These are rejections observed here. Frames filtered by a
                // backend before SetStreamData are counted only by that backend.
                std::cout << "[drop] note: gap spans " << discarded
                          << " frames rejected by SDK metadata validation; "
                             "backend rejections are counted separately"
                          << std::endl;
              } else if (frame_info.host_gap_ms >= 0.0 &&
                  frame_info.host_gap_ms < std::fabs(image_gap) * 1000.0 * 0.5) {
                std::cout << "[drop] note: embedded timestamp gap exceeds "
                             "SDK callback gap; possible stale/corrupt metadata, "
                             "queued delivery or device timestamp discontinuity"
                          << std::endl;
              } else if (frame_info.host_gap_ms >= 0.0) {
                std::cout << "[drop] note: SDK callback gap is also elevated; "
                             "upstream frame rejection, scheduling delay or "
                             "transport/device interruption may contribute"
                          << std::endl;
              }
            }
          }
          frame_info.last_image_count_s = image_count_s;
          frame_info.last_image_timestamp = fs.image_timestamp;
          frame_info.meta_bad_at_last_good = frame_info.meta_bad_count;

          // IMU (and GNSS) metadata samples carry only second+subsecond; the
          // 12-hour period counter is borrowed from the IMAGE metadata.  At
          // the 43200s rollover a frame can straddle the wrap: e.g. image
          // fields still hour=0/s=43199 while a later IMU sample in the same
          // frame has already wrapped to s=0 (or the reverse).  Blindly using
          // the image hour then mis-places that sample by a full 43200s.
          // Correct it by snapping the reconstructed timestamp to within half
          // a period (21600s) of the image timestamp.
          constexpr double kHalfDaySec = 12 * 3600;  // one hour-counter period
          auto wrap_fix = [&](double ts) {
            if (ts - fs.image_timestamp > kHalfDaySec / 2) return ts - kHalfDaySec;
            if (fs.image_timestamp - ts > kHalfDaySec / 2) return ts + kHalfDaySec;
            return ts;
          };

          // pps_sensor_time (FPGA PPS_GPRMC_IN); see kPpsImageCol.
          fs.pps = PpsTimeStreamData{};
          PpsMetaBlock pps_block{};
          bool pps_row = false;
          // The MT9 transport has 752 columns. Require its valid rate pair
          // as well as B5/B6 so legacy pixel data cannot enable PPS alone.
          const bool mt9_pps = !IsSmartSensProfile(prof) && fs.frame_rate != 0 &&
                               lo_plane->cols >= kMt9PpsMetadataCols;
          const int pps_header = mt9_pps ? kMt9PpsImuHeaderCol : kPpsImuHeaderCol;
          if (mt9_pps || (IsSmartSensProfile(prof) &&
                          lo_plane->cols >= kPpsMaxMetadataCols)) {
            uint16_t w[8];
            for (int c = 0; c < 8; ++c)
              w[c] = static_cast<uint16_t>(meta_u(kPpsImageCol + c));
            pps_row = DecodePpsMetaBlock(
                          w, static_cast<uint16_t>(meta_u(pps_header)),
                          &pps_block) &&
                      pps_block.imu_entries <= imu_slots;
          }
          if (!IsSmartSensProfile(prof)) {
            mt9_ext_slots = imu_ext_slots;
            if (pps_row) mt9_pps_entries = pps_block.imu_entries;
          }
          frame_info.pps_confirm =
              pps_row ? (std::min)(frame_info.pps_confirm + 1, kPpsConfirmFrames)
                      : 0;
          const bool pps_ok = frame_info.pps_confirm >= kPpsConfirmFrames;
          if (!pps_ok) frame_info.pps_have_sec = false;
          if (pps_ok) {
            PpsTimeStreamData &p = fs.pps;
            p.valid = true;
            p.has_image_time = pps_block.has_image_time;
            p.status = pps_block.status;
            p.synced = (pps_block.status & kPpsStatusSynced) != 0;
            p.locked = (pps_block.status & kPpsStatusLocked) != 0;
            if (p.has_image_time) {
              p.image_sec = pps_block.sec;
              p.image_sub = pps_block.sub;
              p.image_time_ns = PpsTimeNs(pps_block.sec, pps_block.sub);
              frame_info.pps_last_sec = pps_block.sec;
              frame_info.pps_have_sec = true;
            }
            p.phase_error_ns = pps_block.phase_error_ticks * 100;
            p.rate_correction_ppm = pps_block.rate_raw * kPpsRateLsbPpm;
            p.steps = pps_block.steps;
            p.rmc_fixes = pps_block.rmc_fixes;
            p.imu_entries = pps_block.imu_entries;
            p.imu_underrun = pps_block.imu_underrun;
          }
          // pps_sensor_time of the sample in IMU slot i, 0 when absent.
          auto pps_slot_ns = [&](int i) -> int64_t {
            if (!pps_ok || !frame_info.pps_have_sec || i >= pps_block.imu_entries)
              return 0;
            const int c = pps_header + 1 + 2 * i;
            const int w0 = meta_u(c);
            const uint32_t sub = (static_cast<uint32_t>(w0 & 0xff) << 16) |
                                 static_cast<uint32_t>(meta_u(c + 1));
            if (sub >= kPpsTicksPerSec) return 0;
            return PpsTimeNs(PpsSecondsNear(frame_info.pps_last_sec, w0 >> 8), sub);
          };
          auto pps_async_ns = [&](const AsyncImuSample &s) -> int64_t {
            if (!pps_ok || !frame_info.pps_have_sec || !s.has_pps) return 0;
            return PpsTimeNs(PpsSecondsNear(frame_info.pps_last_sec, s.pps_sec_lo),
                             s.pps_sub);
          };

          // prof.imu_samples_per_frame is the MAX slots the layout reserves;
          // the genuine count varies per frame. Walk the slots and accept a
          // sample only while both the timestamp and the temperature stay
          // continuous; the first slot that breaks continuity ends the run
          // (stale/held-over slots only ever trail the genuine samples).
          int valid_samples = 0;
          double prev_ts = -1.0;
          double prev_temp = frame_info.last_imu_temperature;
          for (int i = 0; parse_row_imu && i < imu_slots; ++i) {
            const int base = ImuSlotBaseCol(i, imu_legacy_slots);
            // Software 05 explicitly zero-fills an unused 13th slot and all
            // slots on an unprefilled startup frame; the extension slots are
            // zero-filled after the last sample, and MT9V034 bitstreams that
            // report the rate zero-fill every slot after the last sample.
            // Stop before timestamp / temperature heuristics can mistake an
            // all-zero slot as valid.
            const bool zero_slot_ends_run =
                IsSmartSensProfile(prof)
                    ? (smartsens_layout.zero_fills_unused_imu ||
                       i >= kSmartSensLegacyImuSamplesPerFrame)
                    : fs.frame_rate != 0;
            if (zero_slot_ends_run) {
              bool all_zero = true;
              for (int word = 0; word < kImuWordsPerSample; ++word) {
                if (meta_u(base + word) != 0) {
                  all_zero = false;
                  break;
                }
              }
              if (all_zero) break;
            }
            const double imu_count_ms = meta_u(base + 0);
            const double imu_count_s = meta_u(base + 1);
            const double ts = wrap_fix(
                image_count_hour * 12 * 3600 + imu_count_s + imu_count_ms / 10000.0);
            double t = meta_s(base + 8);
            if (t > 1023) t -= 2048;
            const double temp = t * 0.125 + 23;

            // (a) timestamp continuity: near the image timestamp, and a small
            //     forward step from the previous accepted sample.
            bool ts_ok =
                std::fabs(ts - fs.image_timestamp) <= kImuTsToImageWindowSec;
            if (ts_ok && prev_ts > 0.0) {
              const double d = ts - prev_ts;
              ts_ok = (d > 0.0) && (d <= kImuSampleStepMaxSec);
            }
            // (b) temperature plausibility + slow-change constraint.
            bool temp_ok = (temp >= kImuTempMinC && temp <= kImuTempMaxC);
            if (temp_ok && prev_temp > -900.0)
              temp_ok = std::fabs(temp - prev_temp) <= kImuTempStepC;

            if (!(ts_ok && temp_ok)) break;

            const int k = valid_samples;
            fs.imu.imu_timestamp[k] = ts;
            fs.imu.acc_x[k] = meta_s(base + 2) * BMI088_ACCEL_SEN;
            fs.imu.acc_y[k] = meta_s(base + 3) * BMI088_ACCEL_SEN;
            fs.imu.acc_z[k] = meta_s(base + 4) * BMI088_ACCEL_SEN;
            fs.imu.gyro_x[k] = meta_s(base + 5) * BMI088_GYRO_SEN;
            fs.imu.gyro_y[k] = meta_s(base + 6) * BMI088_GYRO_SEN;
            fs.imu.gyro_z[k] = meta_s(base + 7) * BMI088_GYRO_SEN;
            fs.imu.temperature[k] = temp;
            // Accepted samples are slots 0..k: slot i has pps entry i.
            fs.imu.pps_time_ns[k] = pps_slot_ns(i);
            if (async_imu) {
              uint16_t words[7];
              for (int w = 0; w < 7; ++w)
                words[w] = static_cast<uint16_t>(meta_u(base + 2 + w));
              async_imu->CheckRowSample(ts, words);
            }
            prev_ts = ts;
            prev_temp = temp;
            ++valid_samples;
          }
          if (async_imu) {
            async_imu->EndFrame(fs.image_timestamp);
            if (!parse_row_imu) {
              AsyncImuSample s[kImuMaxSamplesPerFrame];
              // After a trigger pause the XU queue may span many seconds.
              // Limit only image-associated samples. If XU is late, advance
              // this cutoff with each new frame until a fresh sample arrives.
              double after = frame_info.last_imu_timestamp;
              if (frame_info.async_imu_rejoining && IsSmartSensProfile(prof)) {
                const int fps = fs.frame_rate > 0 ? fs.frame_rate : 30;
                after = (std::max)(after, fs.image_timestamp - 1.0 / fps);
              }
              valid_samples = async_imu->Take(after, fs.image_timestamp, s,
                                              kImuMaxSamplesPerFrame);
              if (valid_samples > 0) frame_info.async_imu_rejoining = false;
              for (int k = 0; k < valid_samples; ++k) {
                fs.imu.imu_timestamp[k] = s[k].timestamp;
                fs.imu.acc_x[k] = s[k].acc[0];
                fs.imu.acc_y[k] = s[k].acc[1];
                fs.imu.acc_z[k] = s[k].acc[2];
                fs.imu.gyro_x[k] = s[k].gyro[0];
                fs.imu.gyro_y[k] = s[k].gyro[1];
                fs.imu.gyro_z[k] = s[k].gyro[2];
                fs.imu.temperature[k] = s[k].temperature;
                fs.imu.pps_time_ns[k] = pps_async_ns(s[k]);
              }
            }
          }
          // IMU starts after the first frame: drop the samples up to it.
          if (frame_info.imu_start_timestamp < 0.0)
            frame_info.imu_start_timestamp = fs.image_timestamp;
          if (frame_info.last_imu_timestamp <= frame_info.imu_start_timestamp) {
            int kept = 0;
            for (int k = 0; k < valid_samples; ++k) {
              if (fs.imu.imu_timestamp[k] <= frame_info.imu_start_timestamp)
                continue;
              fs.imu.imu_timestamp[kept] = fs.imu.imu_timestamp[k];
              fs.imu.acc_x[kept] = fs.imu.acc_x[k];
              fs.imu.acc_y[kept] = fs.imu.acc_y[k];
              fs.imu.acc_z[kept] = fs.imu.acc_z[k];
              fs.imu.gyro_x[kept] = fs.imu.gyro_x[k];
              fs.imu.gyro_y[kept] = fs.imu.gyro_y[k];
              fs.imu.gyro_z[kept] = fs.imu.gyro_z[k];
              fs.imu.temperature[kept] = fs.imu.temperature[k];
              fs.imu.pps_time_ns[kept] = fs.imu.pps_time_ns[k];
              ++kept;
            }
            valid_samples = kept;
          }
          if (parse_row_imu && valid_samples == 0 && imu_slots > 0 &&
              frame_info.last_imu_timestamp > 0.0) {
            static int imu_empty_logs = 0;
            if (imu_empty_logs < 5 || imu_empty_logs % 300 == 0) {
              double t0 = meta_s(kMetaImuBaseCol + 8);
              if (t0 > 1023) t0 -= 2048;
              const double ts0 = wrap_fix(image_count_hour * 12 * 3600 +
                                          meta_u(kMetaImuBaseCol + 1) +
                                          meta_u(kMetaImuBaseCol + 0) / 10000.0);
              std::ostringstream os;
              os << "[imu] empty frame #" << imu_empty_logs << std::fixed
                 << std::setprecision(4) << " image_ts=" << fs.image_timestamp
                 << " slot0_ts=" << ts0 << " dt=" << ts0 - fs.image_timestamp
                 << " slot0_temp=" << t0 * 0.125 + 23 << " last_temp="
                 << frame_info.last_imu_temperature << " raw:" << std::hex;
              for (int w = 0; w < 2 * kImuWordsPerSample; ++w)
                os << ' ' << std::setw(4) << std::setfill('0')
                   << meta_u(kMetaImuBaseCol + w);
              std::cout << os.str() << std::endl;
            }
            ++imu_empty_logs;
          }
          fs.imu.imu_count = valid_samples;
          // CYPERSTEREO_IMU_CSV=path: every published IMU sample, per frame
          // (source 0 = metadata row, 1 = asynchronous path).
          static FILE *const imu_csv = [] {
            const char *path = std::getenv("CYPERSTEREO_IMU_CSV");
            FILE *f = path ? std::fopen(path, "w") : nullptr;
            if (f)
              std::fprintf(f, "frame,image_ts,source,imu_ts,acc_x,acc_y,acc_z,"
                              "gyro_x,gyro_y,gyro_z,temperature\n");
            return f;
          }();
          if (imu_csv) {
            for (int k = 0; k < valid_samples; ++k)
              std::fprintf(imu_csv,
                           "%llu,%.4f,%d,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f\n",
                           static_cast<unsigned long long>(frame_info.frame_seq),
                           fs.image_timestamp, parse_row_imu ? 0 : 1,
                           fs.imu.imu_timestamp[k], fs.imu.acc_x[k],
                           fs.imu.acc_y[k], fs.imu.acc_z[k], fs.imu.gyro_x[k],
                           fs.imu.gyro_y[k], fs.imu.gyro_z[k],
                           fs.imu.temperature[k]);
            if (valid_samples == 0)
              std::fprintf(imu_csv, "%llu,%.4f,%d,,,,,,,,\n",
                           static_cast<unsigned long long>(frame_info.frame_seq),
                           fs.image_timestamp, parse_row_imu ? 0 : 1);
            std::fflush(imu_csv);
          }
          // CYPERSTEREO_PPS_CSV=path: the pps_sensor_time of every frame
          // (kind img) and published IMU sample (kind imu), with the device
          // timestamp it belongs to.
          static FILE *const pps_csv = [] {
            const char *path = std::getenv("CYPERSTEREO_PPS_CSV");
            FILE *f = path ? std::fopen(path, "w") : nullptr;
            if (f)
              std::fprintf(f, "kind,frame,device_ts,pps_time_ns,status,"
                              "phase_error_ns,rate_ppm,steps,rmc_fixes\n");
            return f;
          }();
          if (pps_csv && fs.pps.valid) {
            const unsigned long long seq = frame_info.frame_seq;
            std::fprintf(pps_csv, "img,%llu,%.4f,%lld,%d,%d,%.4f,%d,%d\n", seq,
                         fs.image_timestamp,
                         static_cast<long long>(fs.pps.image_time_ns),
                         fs.pps.status, fs.pps.phase_error_ns,
                         fs.pps.rate_correction_ppm, fs.pps.steps,
                         fs.pps.rmc_fixes);
            for (int k = 0; k < valid_samples; ++k)
              std::fprintf(pps_csv, "imu,%llu,%.4f,%lld,,,,,\n", seq,
                           fs.imu.imu_timestamp[k],
                           static_cast<long long>(fs.imu.pps_time_ns[k]));
            std::fflush(pps_csv);
          }
          if (valid_samples > 0) frame_info.last_imu_temperature = prev_temp;
          rec.imu_n = valid_samples;

          if (valid_samples >= 3) {
            const double period =
                (fs.imu.imu_timestamp[valid_samples - 1] -
                 fs.imu.imu_timestamp[0]) /
                (valid_samples - 1);
            const int rate = ImuRateForPeriod(period, frame_info.imu_rate_hz);
            if (rate != frame_info.imu_rate_hz) {
              std::cout << "[api] IMU rate " << rate << " Hz (mean spacing "
                        << std::fixed << std::setprecision(3) << period * 1000.0
                        << " ms)" << std::endl;
              frame_info.imu_rate_hz = rate;
            }
            if (async_imu && parse_row_imu) async_imu->SetRowImuRate(rate);
          }
          fs.imu_rate_hz = frame_info.imu_rate_hz;
          const double imu_gap_threshold_sec =
              frame_info.imu_rate_hz == 800   ? kImuGapThreshold800HzSec
              : frame_info.imu_rate_hz == 400 ? kImuGapThreshold400HzSec
                                              : kImuGapThresholdSec;

          for (int i = 0; i < fs.imu.imu_count; ++i) {
            const double ts = fs.imu.imu_timestamp[i];
            if (frame_info.last_imu_timestamp > 0.0) {
              const double imu_gap = ts - frame_info.last_imu_timestamp;
              if (std::fabs(imu_gap) > imu_gap_threshold_sec) {
                anomaly = true;
                ++frame_info.imu_drop_count;
                std::cout << "[drop] imu gap=" << std::fixed
                          << std::setprecision(3) << imu_gap * 1000.0
                          << " ms (threshold " << imu_gap_threshold_sec * 1000.0
                          << " ms)  prev_ts=" << frame_info.last_imu_timestamp
                          << "  cur_ts=" << ts << "  sample_idx=" << i
                          << "  sdk_callback_gap=" << frame_info.host_gap_ms << " ms"
                          << (imu_gap < 0 ? "  [BACKWARD timestamp]" : "")
                          << std::endl;
              }
            }
            frame_info.last_imu_timestamp = ts;
          }

          // On any timestamp anomaly: replay the raw metadata of the frames
          // BEFORE it (from the ring) and keep dumping the frames AFTER it,
          // so the log exposes single-step discontinuities, repeated values
          // followed by recovery, or inconsistent fields. Identifying their
          // cause requires backend/device evidence as well as timestamps.
          if (anomaly) {
            std::cout << "[ts-diag] ---- anomaly at seq=" << frame_info.frame_seq
                      << ", replaying last frames ----" << std::endl;
            const uint64_t cur = frame_info.frame_seq;
            const uint64_t first =
                cur >= FrameInfo::kDiagRingLen - 1 ? cur - (FrameInfo::kDiagRingLen - 1) : 0;
            for (uint64_t s = first; s <= cur; ++s) {
              const FrameDiagRec &r =
                  frame_info.diag_ring[s % FrameInfo::kDiagRingLen];
              if (r.seq == s) print_diag_rec(r);
            }
            frame_info.dump_frames_left = 6;
          } else if (frame_info.dump_frames_left > 0) {
            print_diag_rec(rec);
            if (--frame_info.dump_frames_left == 0)
              std::cout << "[ts-diag] ---- post-anomaly dump end ----" << std::endl;
          }
          ++frame_info.frame_seq;

          // SmartSens v7 appends GNSS after IMU/AE. Older versions keep
          // their original layouts and must never interpret pixels as GNSS.
          // AR0234 03/07 and 05/07 use the same columns 81..105; firmware
          // with the 1004 readback layout sends 0xB1C1 in column 81, which
          // never matches the 0x47xx GNSS status below.
          const bool gnss_v7 = IsSmartSensProfile(prof) &&
              (sc133 || IsSc136FamilyHardware(ver0) || IsAr0234FamilyHardware(ver0)) &&
              ver1 == kSmartSensSoftwareVersion7;
          const int gnss_status = gnss_v7 ? meta_u(81) : 0;
          if (IsSmartSensProfile(prof) &&
              (!gnss_v7 || (gnss_status & 0xff01) != 0x4701)) {
            fs.gnss.valid = false;
          } else {
            const int gnss_shift = (gnss_v7 ? 82 : prof.gnss_base_col) * 2 - 96;
            auto g8 = [&](int ref_byte) -> int {
              const int b = ref_byte + gnss_shift;
              return (b & 1) ? hi[b >> 1] : lo[b >> 1];
            };

            double gnss_count_ms = ((g8(97) << 8) | g8(96));
            double gnss_count_s = ((g8(99) << 8) | g8(98));
            // Same 43200s-rollover correction as the IMU samples above.
            double gnss_timestamp = wrap_fix(
                (gnss_v7 ? meta_u(105) : image_count_hour) * 12 * 3600 +
                gnss_count_s + gnss_count_ms / 10000.0);

            uint16_t gnss_utc_hour = (g8(101) >> 3);
            uint16_t gps_utc_minute = (g8(100) >> 2);
            uint16_t gps_utc_second = (g8(103) >> 2);
            uint16_t gps_utc_second_ms = (g8(102) >> 1) * 10;
            std::ostringstream gnss_utc_stream;
            gnss_utc_stream << std::setfill('0') << std::setw(2) << gnss_utc_hour << ":"
                            << std::setw(2) << gps_utc_minute << ":"
                            << std::setw(2) << gps_utc_second << "."
                            << std::setw(3) << gps_utc_second_ms;
            std::string gnss_utc_time = gnss_utc_stream.str();
            bool gnss_time_unchanged = (gnss_utc_time == fs.gnss.gnss_utc_time);
            fs.gnss.valid = false;

            double gps_lat_degree = (g8(105) >> 1);
            double gps_lat_minute = (g8(104) >> 2);
            double gps_lat_fraction =
                ((g8(107) << 9) | (g8(106) << 1) | ((g8(104) & 0x02) >> 1));
            uint16_t gps_lat_is_north = (g8(104) & 0x01);
            double latitude =
                gps_lat_degree + (gps_lat_minute + gps_lat_fraction / 100000.0) / 60.0;
            if (gps_lat_is_north == 0) latitude = -latitude;
            double gps_lon_degree = (g8(109));
            double gps_lon_minute = (g8(108) >> 2);
            double gps_lon_fraction =
                ((g8(111) << 9) | (g8(110) << 1) | ((g8(108) & 0x02) >> 1));
            uint16_t gps_lon_is_east = (g8(108) & 0x01);
            double longitude =
                gps_lon_degree + (gps_lon_minute + gps_lon_fraction / 100000.0) / 60.0;
            if (gps_lon_is_east == 0) longitude = -longitude;
            double gps_alt_integer = (g8(113) << 6 | g8(112) >> 2);
            double gps_alt_fraction = ((g8(115) << 8) | g8(114));
            double altitude = gps_alt_integer + gps_alt_fraction / 10000.0;
            if (gnss_v7 && (g8(112) & 1)) altitude = -altitude;
            uint16_t gps_fix_quality = (g8(117) >> 5);
            uint16_t gps_satellites = (g8(116) >> 1);
            double gps_geoid_integer = ((g8(119) << 6) | (g8(118) >> 2));
            double gps_geoid_fraction = gnss_v7
                ? ((g8(121) << 8) | g8(120))
                : ((g8(121) << 4) | (g8(120) >> 4));
            uint16_t gps_geoid_negative = (g8(118) & 0x01);
            double gps_geoid_height = gps_geoid_integer + gps_geoid_fraction / 10000.0;
            if (gps_geoid_negative == 1) gps_geoid_height = -gps_geoid_height;
            double gps_lat_err_integer = ((g8(123) << 8) | g8(122));
            double gps_lat_err_fraction = ((g8(125) << 2) | g8(124) >> 6);
            double gps_lat_err = gps_lat_err_integer + gps_lat_err_fraction / 1000.0;
            double gps_lon_err_integer = ((g8(127) << 8) | g8(126));
            double gps_lon_err_fraction = ((g8(129) << 2) | g8(128) >> 6);
            double gps_lon_err = gps_lon_err_integer + gps_lon_err_fraction / 1000.0;
            double gps_alt_err_integer = ((g8(131) << 8) | g8(130));
            double gps_alt_err_fraction = ((g8(133) << 2) | g8(132) >> 6);
            double gps_alt_err = gps_alt_err_integer + gps_alt_err_fraction / 1000.0;
            double hdop = sqrt(gps_lat_err * gps_lat_err + gps_lon_err * gps_lon_err);
            double vdop = gps_alt_err;
            double pdop = sqrt(hdop * hdop + vdop * vdop);
            double gps_speed_kmh_integer = ((g8(135) << 8) | g8(134));
            double gps_speed_kmh_fraction = ((g8(137) << 2) | g8(136) >> 6);
            double gps_speed_kmh = gps_speed_kmh_integer + gps_speed_kmh_fraction / 1000.0;
            double gps_angle_integer = ((g8(139) << 8) | g8(138));
            double gps_angle_fraction = ((g8(141) << 2) | g8(140) >> 6);
            double gps_angle = gps_angle_integer + gps_angle_fraction / 1000.0;

            if (!gnss_time_unchanged && gps_fix_quality >= 1 &&
                (!gnss_v7 || (gnss_status & 6) == 6) && hdop < 50 &&
                vdop < 50 && pdop < 50) {
              fs.gnss.valid = true;
              fs.gnss.gnss_timestamp = gnss_timestamp;
              fs.gnss.gnss_utc_time = gnss_utc_time;
              fs.gnss.latitude = latitude;
              fs.gnss.longitude = longitude;
              fs.gnss.altitude = altitude;
              fs.gnss.fix_type = gps_fix_quality;
              fs.gnss.satellites_used = gps_satellites;
              fs.gnss.gps_geoid_height = gps_geoid_height;
              fs.gnss.hdop = hdop;
              fs.gnss.vdop = vdop;
              fs.gnss.pdop = pdop;
              fs.gnss.velocity = gps_speed_kmh;
              fs.gnss.heading = gps_angle;
            }
          }
        }

        if (!IsSmartSensProfile(prof) &&
            prof.imu_samples_per_frame == kMt9LegacyImuSamplesPerFrame) {
          // frame_rate is non-zero only after the column-160/161 markers match.
          // meta_u is out of scope here; the images still hold the original bytes.
          // GNSS columns 48..70 are present on both M150 and M60.
          RepairMt9MetadataRows(fs.left_image, prof.meta_row, fs.frame_rate != 0,
                                mt9_ext_slots, mt9_pps_entries, fs.mt9_ae.present);
          RepairMt9MetadataRows(fs.right_image, prof.meta_row, fs.frame_rate != 0,
                                mt9_ext_slots, mt9_pps_entries, fs.mt9_ae.present);
        }

        {
          const int orient_hw = fs.hardware_version != 0
                                    ? static_cast<int>(fs.hardware_version)
                                    : prof.hardware_version;
          if (IsAr0234FamilyHardware(orient_hw) && !fs.ar0234_fpga_oriented)
            OrientAr0234Image12(fs);
        }

        // Publish only after validation: marker-mismatch frames returned
        // above and were requeued without ever becoming visible here.
        if (frame_info.frame == nullptr) {
          frame_info.frame = std::make_shared<struct Frame>();
        } else {
          if (frame_info.frame->continuation) {
            frame_info.frame->continuation();
          }
        }
        frame_info.frame->data = data;
        frame_info.frame->continuation = continuation;

        const double cb_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t_cb_start)
                                 .count();
        static int cb_calls = 0;
        static int cb_slow = 0;
        static double cb_ms_sum = 0.0;
        static double cb_ms_max = 0.0;
        ++cb_calls;
        cb_ms_sum += cb_ms;
        if (cb_ms > cb_ms_max) cb_ms_max = cb_ms;
        if (cb_ms > 33.0) {
          ++cb_slow;
          std::cout << "[cb] SetStreamData took " << std::dec << std::fixed
                    << std::setprecision(2) << cb_ms << " ms (>33ms)"
                    << std::endl;
        }
        frame_info.con.notify_one();
}

CYPERSTEREO_END_NAMESPACE
#endif
