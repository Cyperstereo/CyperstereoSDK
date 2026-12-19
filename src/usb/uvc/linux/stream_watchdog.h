#ifndef CYPERSTEREO_UVC_LINUX_STREAM_WATCHDOG_H_
#define CYPERSTEREO_UVC_LINUX_STREAM_WATCHDOG_H_

#include "../cyperstereo.h"

CYPERSTEREO_BEGIN_NAMESPACE
namespace uvc {

// Per-stream policy. The ordinary watchdog and retry ladder stay independent.
class FastStreamWatchdog {
 public:
  void reset() {
    armed_ = false;
    empty_ = 0;
  }

  // Called only after all error, short-frame and payload-order checks.
  // Return true once per transition so the caller can log it.
  bool on_good_frame(int fps, double since_streamon_ms) {
    empty_ = 0;
    const bool was_armed = armed_;
    armed_ = fps == 30 && since_streamon_ms >= 1000.0;
    return armed_ && !was_armed;
  }

  // select() can modify its timeval. Use the requested duration, not the
  // remaining time. A readable fd breaks the streak even if DQBUF fails.
  bool on_poll(int ready, long requested_us, bool can_restart) {
    if (!armed_ || !can_restart || ready != 0 || requested_us != 100000) {
      empty_ = 0;
      return false;
    }
    if (++empty_ < 2) return false;
    reset();
    return true;
  }

 private:
  bool armed_ = false;
  unsigned empty_ = 0;
};

}  // namespace uvc
CYPERSTEREO_END_NAMESPACE
#endif  // CYPERSTEREO_UVC_LINUX_STREAM_WATCHDOG_H_
