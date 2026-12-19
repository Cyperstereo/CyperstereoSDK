#include "../src/usb/uvc/linux/stream_watchdog.h"

#include <iostream>

#define CHECK(expr) do { if (!(expr)) { \
  std::cerr << "Watchdog check failed at " << __LINE__ << ": " #expr "\n"; \
  return 1; } } while (false)

int main() {
  cyperstereo::uvc::FastStreamWatchdog w;
  const auto timeout = [&] { return w.on_poll(0, 100000, true); };
  for (int fps : {10, 15, 20, 25, 60}) {
    CHECK(!w.on_good_frame(fps, 3000));
    CHECK(!timeout() && !timeout());
  }
  CHECK(!w.on_good_frame(30, 999.99));
  CHECK(!timeout() && !timeout());
  CHECK(w.on_good_frame(30, 1000));
  CHECK(!w.on_good_frame(30, 1033));
  CHECK(!timeout());
  CHECK(!w.on_poll(1, 100000, true));   // fd ready, even if DQBUF fails
  CHECK(!timeout());
  CHECK(!w.on_poll(-1, 100000, true));  // EINTR
  CHECK(!timeout());
  CHECK(!w.on_poll(0, 10000, true));    // short EPROTO wait
  CHECK(!timeout());
  CHECK(!w.on_poll(0, 100000, false));  // stopping or retrying
  CHECK(!timeout() && timeout());
  CHECK(!timeout() && !timeout());      // no repeat without fresh data
  CHECK(w.on_good_frame(30, 2000));
  CHECK(!timeout());
  w.reset();                           // rejected frame or new STREAMON
  CHECK(!timeout() && !timeout());
  CHECK(!w.on_good_frame(30, 500));
  CHECK(w.on_good_frame(30, 1100));
  CHECK(!timeout() && timeout());
  return 0;
}
