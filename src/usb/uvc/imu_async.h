#ifndef CYPERSTEREO_IMU_ASYNC_H_
#define CYPERSTEREO_IMU_ASYNC_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "uvc.h"

#ifdef _WIN32
// winmm, declared here so that this header does not pull in <windows.h>.
extern "C" __declspec(dllimport) unsigned int __stdcall timeBeginPeriod(unsigned int);
extern "C" __declspec(dllimport) unsigned int __stdcall timeEndPeriod(unsigned int);
#ifdef _MSC_VER
#pragma comment(lib, "winmm.lib")
#endif
#endif

// IMU samples independent of the video frames (FPGA `define IMU_SPI_ASYNC
// with FX3 firmware that has XU selector 10).  The FPGA queues every BMI088
// sample for the FX3, which reads it over SPI about 1 ms after capture; each
// 288-byte GET_CUR on XU selector 10 drains up to 13 samples.  The FX3 only
// queues samples while a stream runs, starting after its first frame reached
// USB; earlier samples are dropped.  The metadata row still carries the same
// samples for older hosts.
//
// GET_CUR reply (little-endian counters):
//   [0..1] 'I','M'  [2] version  [3] n (version 1: 0..13, version 2: 0..11)
//   [4..7]   sequence number of sample 0
//   [8..11]  FX3 polls that found its ring full
//   [12..13] samples the FPGA dropped (its FIFO full; wraps)
//   [14..15] bad SPI headers   [16] samples still queued (max 255)
//   [17] flags: bit0 FPGA answered, bit1 paused for an FX3 Flash upgrade,
//        bit2 the stream's first frame was sent (samples are being queued)
//   [18] FX3 GPIO read time, ns / 4 (0: older firmware)
//   [19] FX3 SPI padding reads per bit: bits 0..3 SCK low, 4..7 SCK high
//   [20 + 20 i] sample i: 10 big-endian words
//     {hour, 0.1 ms, second, acc x/y/z, gyro x/y/z, temperature}
//   version 2 (FPGA PPS_GPRMC_IN): [20 + 24 i], the same 10 words followed by
//     the sample's pps_sensor_time {sec[7:0], sub[23:16]}, sub[15:0]
//     (smartsens_metadata.h kPpsImageCol)
// SET_CUR byte 0 = 'R' drops every queued sample and zeroes [8..11], [14..15].
// Timestamps use the image clock: hour * 43200 + second + 0.1 ms / 10000,
// the same as FrameStream::image_timestamp.
CYPERSTEREO_BEGIN_NAMESPACE

struct AsyncImuSample {
  uint32_t sequence = 0;     // consecutive unless samples were lost
  double timestamp = 0.0;    // seconds, image clock
  double acc[3] = {};        // g
  double gyro[3] = {};       // rad/s
  double temperature = 0.0;  // deg C
  uint16_t raw[12] = {};
  // Version 2: pps_sensor_time sec[7:0] and sub (0.1 us); see PpsSecondsNear.
  bool has_pps = false;
  uint8_t pps_sec_lo = 0;
  uint32_t pps_sub = 0;
};

struct AsyncImuStatus {
  uint32_t ring_full = 0;    // FX3 ring overflow events (host too slow)
  uint16_t fpga_drops = 0;   // FPGA FIFO overflows (wraps at 65536)
  uint16_t bad_headers = 0;  // SPI frames without the FPGA magic
  int queued = 0;            // samples left in the FX3 after this read
  bool link_up = false;      // the FPGA answered the last FX3 poll
  bool paused = false;       // FX3 is rewriting its boot Flash
  bool open = false;         // FX3 queues samples (stream past its first frame)
  int spi_read_ns = 0;       // FX3 GPIO read time measured at start-up
  int spi_pad_low = 0;       // FX3 padding reads per SPI bit, SCK low / high
  int spi_pad_high = 0;
  uint64_t lost = 0;         // sequence gaps seen by this reader
  uint64_t polls = 0;        // successful GET_CUR transfers
};

namespace imu_async_detail {

static constexpr uint8_t kXuUnit = 3;
static constexpr uint8_t kXuSelector = 10;
static constexpr int kPacketSize = 288;
static constexpr int kSampleBytes = 20;
static constexpr int kMaxSamples = 13;
static constexpr int kSampleBytesV2 = 24;
static constexpr int kMaxSamplesV2 = 11;
// Same scale as the metadata-row decoder (cyperstereo_api.h BMI088_ACCEL_SEN,
// BMI088_GYRO_SEN): +-6 g, +-2000 deg/s in rad/s.
static constexpr double kAccelSen = 0.00018310546875;
static constexpr double kGyroSen = 0.0010652644178602;

inline uint8_t Selector() {
  static const uint8_t s = [] {
    const char *v = std::getenv("CYPERSTEREO_ASYNC_IMU_SELECTOR");
    return static_cast<uint8_t>(v && std::atoi(v) > 0 ? std::atoi(v) : kXuSelector);
  }();
  return s;
}

inline bool Transfer(const uvc::device &device, const uvc::xu &xu, bool write,
                     uint8_t *data) {
  try {
    return uvc::xu_control_query(
        device, xu, Selector(),
        write ? uvc::XU_QUERY_SET : uvc::XU_QUERY_GET, kPacketSize, data);
  } catch (const std::exception &) {
    return false;
  }
}

inline uint32_t Le32(const uint8_t *p) {
  return p[0] | (p[1] << 8) | (p[2] << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline uint16_t Le16(const uint8_t *p) {
  return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

inline void Decode(const uint8_t *p, uint32_t sequence, bool v2,
                   AsyncImuSample *s) {
  for (int i = 0; i < (v2 ? 12 : 10); ++i)
    s->raw[i] = static_cast<uint16_t>((p[2 * i] << 8) | p[2 * i + 1]);
  if (v2) {
    s->pps_sec_lo = static_cast<uint8_t>(s->raw[10] >> 8);
    s->pps_sub = (static_cast<uint32_t>(s->raw[10] & 0xff) << 16) | s->raw[11];
    s->has_pps = s->pps_sub < 10000000;
  }
  s->sequence = sequence;
  s->timestamp = s->raw[0] * 43200.0 + s->raw[2] + s->raw[1] / 10000.0;
  for (int i = 0; i < 3; ++i) {
    s->acc[i] = static_cast<int16_t>(s->raw[3 + i]) * kAccelSen;
    s->gyro[i] = static_cast<int16_t>(s->raw[6 + i]) * kGyroSen;
  }
  double t = static_cast<int16_t>(s->raw[9]);
  if (t > 1023) t -= 2048;
  s->temperature = t * 0.125 + 23;
}

}  // namespace imu_async_detail

// Polls XU selector 10.  Poll() may be called directly, or Start() runs a
// background thread that invokes the callback once per sample, in order.
class AsyncImuReader {
 public:
  using Callback = std::function<void(const AsyncImuSample &)>;

  explicit AsyncImuReader(const uvc::device &device) : device_(device) {}
  ~AsyncImuReader() { Stop(); }
  AsyncImuReader(const AsyncImuReader &) = delete;
  AsyncImuReader &operator=(const AsyncImuReader &) = delete;

  // Finds the control and drops samples queued before this call.
  bool Open(std::string *error = nullptr) {
    using namespace imu_async_detail;
    xu_ = uvc::xu{kXuUnit, 0, {0xffffffff, 0xffff, 0xffff,
                               {0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}}};
    uint8_t probe[kPacketSize];
    bool found = false;
#ifdef _WIN32
    // Windows addresses the XU by topology node.
    for (int node = 0; node < 32 && !found; ++node) {
      xu_.node = node;
      found = Transfer(device_, xu_, false, probe) && probe[0] == 'I' &&
              probe[1] == 'M';
    }
#else
    found = Transfer(device_, xu_, false, probe) && probe[0] == 'I' &&
            probe[1] == 'M';
#endif
    if (!found) {
      if (error)
        *error = "camera has no asynchronous IMU control (XU selector 10: "
                 "needs FX3 firmware and FPGA bitstream with IMU_SPI_ASYNC)";
      return false;
    }
    if (probe[2] != 1 && probe[2] != 2) {
      if (error) *error = "unsupported asynchronous IMU version";
      return false;
    }
    std::memset(probe, 0, sizeof(probe));
    probe[0] = 'R';
    if (!Transfer(device_, xu_, true, probe)) {
      if (error) *error = "asynchronous IMU reset failed";
      return false;
    }
    have_sequence_ = false;
    open_ = true;
    return true;
  }

  // One GET_CUR: appends 0..13 samples.  false on a transfer error.
  bool Poll(std::vector<AsyncImuSample> *out, AsyncImuStatus *status = nullptr) {
    using namespace imu_async_detail;
    if (!open_) return false;
    uint8_t b[kPacketSize];
    std::lock_guard<std::mutex> lock(mutex_);
    if (!Transfer(device_, xu_, false, b) || b[0] != 'I' || b[1] != 'M')
      return false;
    ++status_.polls;
    const bool v2 = b[2] == 2;
    const int max_n = v2 ? kMaxSamplesV2 : kMaxSamples;
    const int n = b[3] > max_n ? max_n : b[3];
    const uint32_t first = Le32(b + 4);
    if (n > 0) {
      if (have_sequence_ && first != next_sequence_)
        status_.lost += static_cast<uint32_t>(first - next_sequence_);
      have_sequence_ = true;
      next_sequence_ = first + n;
    }
    status_.ring_full = Le32(b + 8);
    status_.fpga_drops = Le16(b + 12);
    status_.bad_headers = Le16(b + 14);
    status_.queued = b[16];
    status_.link_up = (b[17] & 1) != 0;
    status_.paused = (b[17] & 2) != 0;
    status_.open = (b[17] & 4) != 0;
    status_.spi_read_ns = b[18] * 4;
    status_.spi_pad_low = b[19] & 15;
    status_.spi_pad_high = b[19] >> 4;
    if (out) {
      for (int i = 0; i < n; ++i) {
        AsyncImuSample s;
        Decode(b + 20 + i * (v2 ? kSampleBytesV2 : kSampleBytes), first + i,
               v2, &s);
        out->push_back(s);
      }
    }
    if (status) *status = status_;
    return true;
  }

  // Polls every period_ms (2 ms keeps up with 800 Hz: <= 13 per read), and
  // immediately again while the FX3 reports more queued samples.
  bool Start(Callback callback, int period_ms = 2, std::string *error = nullptr) {
    Stop();
    if (!open_ && !Open(error)) return false;
    running_ = true;
    thread_ = std::thread([this, callback, period_ms]() {
#ifdef _WIN32
      // The default 15.6 ms timer would stretch every sleep to one tick.
      timeBeginPeriod(1);
#endif
      std::vector<AsyncImuSample> samples;
      AsyncImuStatus st;
      int failures = 0;
      while (running_) {
        samples.clear();
        if (Poll(&samples, &st)) {
          failures = 0;
          for (const auto &s : samples) callback(s);
          if (st.queued > 0) continue;
        } else if (++failures > 500) {
          running_ = false;  // camera unplugged
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(period_ms));
      }
#ifdef _WIN32
      timeEndPeriod(1);
#endif
    });
    return true;
  }

  void Stop() {
    running_ = false;
    if (thread_.joinable()) thread_.join();
  }

  bool Running() const { return running_; }

  AsyncImuStatus Status() {
    std::lock_guard<std::mutex> lock(mutex_);
    return status_;
  }

 private:
  const uvc::device &device_;
  uvc::xu xu_{};
  bool open_ = false;
  std::mutex mutex_;
  AsyncImuStatus status_;
  bool have_sequence_ = false;
  uint32_t next_sequence_ = 0;
  std::atomic<bool> running_{false};
  std::thread thread_;
};

// Supplies FrameStreamData::imu from the asynchronous path (SetStreamData,
// after EnableAsyncImu).  Frames first keep their metadata-row samples while
// each one is compared with the asynchronous sample of the same timestamp.
// After kVerifySamples identical samples the metadata-row IMU is no longer
// parsed: each frame carries the asynchronous samples up to its image
// timestamp.  A differing or missing sample, any sample dropped by the FPGA
// FIFO or lost on the way to the host after the stream's first frame, an
// asynchronous path that delivers nothing, or an 800 Hz IMU (the FPGA sends
// only 200 and 400 Hz asynchronously), keeps (or puts back) the metadata row
// as the source.
class AsyncImuFeed {
 public:
  enum class Source { kVerifying, kAsync, kMetadata };
  // Identical samples needed; CYPERSTEREO_ASYNC_IMU_VERIFY overrides it.
  static constexpr int kVerifySamples = 400;
  // Frames without a verdict before giving up (10 s at 60 Hz, 40 s at 15 Hz)
  // unless some samples matched; then until the verdict.
  static constexpr int kVerifyMaxFrames = 600;
  // Consecutive frames whose image time is this far past the newest sample.
  static constexpr double kStallSec = 0.5;
  static constexpr int kStallFrames = 30;
  static constexpr size_t kMaxQueued = 8192;

  explicit AsyncImuFeed(const uvc::device &device) : reader_(device) {
    const char *v = std::getenv("CYPERSTEREO_ASYNC_IMU_VERIFY");
    if (v != nullptr && std::atoi(v) > 0) verify_samples_ = std::atoi(v);
  }
  ~AsyncImuFeed() { reader_.Stop(); }
  AsyncImuFeed(const AsyncImuFeed &) = delete;
  AsyncImuFeed &operator=(const AsyncImuFeed &) = delete;

  bool Start(std::string *error = nullptr) {
    return reader_.Start([this](const AsyncImuSample &s) { Push(s); }, 2,
                         error);
  }
  Source source() const { return source_; }
  bool RowImuNeeded() const { return source_ != Source::kAsync; }
  AsyncImuStatus Status() { return reader_.Status(); }
  uint64_t matched() const { return matched_; }

  // While verifying: one accepted metadata-row sample, words = raw acc x/y/z,
  // gyro x/y/z, temperature.  It is compared in a later EndFrame once the
  // asynchronous path has reached its timestamp; samples older than the
  // first asynchronous one are skipped.
  void CheckRowSample(double ts, const uint16_t words[7]) {
    if (source_ != Source::kVerifying) return;
    RowSample r;
    r.ts = ts;
    std::memcpy(r.words, words, sizeof(r.words));
    pending_.push_back(r);
    if (pending_.size() > kMaxQueued) pending_.pop_front();
  }

  // IMU rate told from the metadata-row spacing; at 800 Hz the FPGA leaves
  // the asynchronous path empty, so the next EndFrame falls back at once.
  void SetRowImuRate(int hz) { row_imu_800_ = hz == 800; }

  // Once per frame, after its metadata-row samples; may change the source.
  void EndFrame(double image_ts) {
    if (source_ == Source::kMetadata) return;
    std::string reason = LossSinceOpen();
    if (row_imu_800_ && source_ == Source::kVerifying) {
      reason = "800 Hz IMU is carried by the metadata row only";
    } else if (!reason.empty()) {
      // Falls back below.
    } else if (source_ == Source::kVerifying) {
      if (++frames_ % 300 == 0)
        std::cout << "[imu] checking: matched " << matched_ << ", differing "
                  << mismatched_ << ", missing " << missing_ << ", skipped "
                  << skipped_ << std::endl;
      if (mismatched_ > 0)
        reason = "a sample differs from the metadata row";
      else if (missing_ > 0)
        reason = "a metadata-row sample is missing";
      else if (frames_ > kVerifyMaxFrames && matched_ == 0)
        reason = "no samples (FPGA without IMU_SPI_ASYNC?)";
      if (reason.empty()) {
        std::lock_guard<std::mutex> lock(mutex_);
        ComparePending();
        while (!queue_.empty() && queue_.front().timestamp < image_ts - 2.0)
          queue_.pop_front();
        if (matched_ >= static_cast<uint64_t>(verify_samples_))
          source_ = Source::kAsync;
      }
      if (source_ == Source::kAsync)
        std::cout << "[imu] asynchronous IMU matches the metadata row ("
                  << matched_ << " samples); metadata-row IMU no longer parsed"
                  << std::endl;
    } else if (source_ == Source::kAsync) {
      bool stalled;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stalled = !have_any_ || newest_ < image_ts - kStallSec;
      }
      stall_frames_ = stalled ? stall_frames_ + 1 : 0;
      if (++frames_ % 600 == 0) {
        const AsyncImuStatus st = reader_.Status();
        double lag;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          lag = image_ts - newest_;
        }
        std::cout << "[imu] async: polls " << st.polls - status_polls_
                  << " in 600 frames, FX3 queued " << st.queued << ", lost "
                  << st.lost << ", ring_full " << st.ring_full
                  << ", fpga_drops " << st.fpga_drops << ", image-newest "
                  << lag * 1000.0 << " ms" << std::endl;
        status_polls_ = st.polls;
      }
      if (!reader_.Running())
        reason = "asynchronous IMU reader stopped";
      else if (stall_frames_ >= kStallFrames)
        reason = "asynchronous IMU stalled";
    }
    if (reason.empty()) return;
    std::cout << "[imu] using the metadata-row IMU: " << reason << " (matched "
              << matched_ << ", differing " << mismatched_ << ", missing "
              << missing_ << ")" << std::endl;
    source_ = Source::kMetadata;
    reader_.Stop();
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.clear();
  }

  // kAsync: queued samples with after < timestamp <= image_ts, oldest first.
  int Take(double after, double image_ts, AsyncImuSample *out, int max) {
    std::lock_guard<std::mutex> lock(mutex_);
    while (!queue_.empty() && queue_.front().timestamp <= after + kTsEps)
      queue_.pop_front();
    int n = 0;
    while (n < max && !queue_.empty() &&
           queue_.front().timestamp <= image_ts + kTsEps) {
      out[n++] = queue_.front();
      queue_.pop_front();
    }
    return n;
  }

 private:
  static constexpr double kTsEps = 0.00005;  // half a 0.1 ms count

  struct RowSample {
    double ts;
    uint16_t words[7];
  };

  // Samples dropped by the FPGA FIFO or missing between the FX3 and this host
  // since the FX3 began queueing for this stream; the counters seen in the
  // first reply after that are the baseline.
  std::string LossSinceOpen() {
    const AsyncImuStatus st = reader_.Status();
    if (!st.open) return std::string();
    if (!have_loss_base_) {
      have_loss_base_ = true;
      drops_base_ = st.fpga_drops;
      lost_base_ = st.lost;
      return std::string();
    }
    const uint16_t drops = static_cast<uint16_t>(st.fpga_drops - drops_base_);
    if (drops != 0)
      return "the FPGA IMU FIFO overflowed (" + std::to_string(drops) +
             " samples dropped; the FX3 cannot read this IMU rate)";
    if (st.lost != lost_base_)
      return std::to_string(st.lost - lost_base_) +
             " samples lost between the FX3 and this host";
    return std::string();
  }

  // mutex_ held.
  void ComparePending() {
    while (!pending_.empty() && have_any_ &&
           pending_.front().ts <= newest_ + kTsEps) {
      const RowSample &r = pending_.front();
      if (r.ts < first_ + kTsEps) {
        ++skipped_;
      } else {
        bool found = false;
        for (auto it = queue_.rbegin(); it != queue_.rend(); ++it) {
          if (it->timestamp > r.ts + kTsEps) continue;
          if (it->timestamp >= r.ts - kTsEps) {
            found = true;
            if (std::memcmp(it->raw + 3, r.words, sizeof(r.words)) == 0)
              ++matched_;
            else
              ++mismatched_;
          }
          break;
        }
        if (!found) ++missing_;
      }
      pending_.pop_front();
    }
  }

  void Push(const AsyncImuSample &s) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!have_any_) first_ = s.timestamp;
    have_any_ = true;
    newest_ = s.timestamp;
    queue_.push_back(s);
    if (queue_.size() > kMaxQueued) queue_.pop_front();
  }

  AsyncImuReader reader_;
  std::mutex mutex_;
  std::deque<AsyncImuSample> queue_;
  bool have_any_ = false;
  double first_ = 0.0, newest_ = 0.0;
  // Frame thread only.
  std::deque<RowSample> pending_;
  Source source_ = Source::kVerifying;
  int verify_samples_ = kVerifySamples;
  bool row_imu_800_ = false;
  uint64_t matched_ = 0, mismatched_ = 0, missing_ = 0, skipped_ = 0;
  int frames_ = 0, stall_frames_ = 0;
  uint64_t status_polls_ = 0;
  bool have_loss_base_ = false;
  uint16_t drops_base_ = 0;
  uint64_t lost_base_ = 0;
};

CYPERSTEREO_END_NAMESPACE

#endif  // CYPERSTEREO_IMU_ASYNC_H_
