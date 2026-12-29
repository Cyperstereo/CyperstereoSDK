// Offline SC136HGS regression for the 12bc779 API. No camera, no output images.
#include <opencv2/imgcodecs.hpp>
#include "cyperstereo_api.h"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#define CHECK(test) do { if (!(test)) throw std::runtime_error(#test); } while (0)
using namespace cyperstereo;
static constexpr int kPayload = 28656;

static void Word(cv::Mat& img, int column, int value) {
  auto* p = img.ptr<uchar>(1023) + column * img.channels();
  p[0] = value & 255;
  p[1] = (value >> 8) & 255;
}

static void Metadata(cv::Mat& frame, int i) {
  const int ticks = 1000 + 333 * i;
  Word(frame, 0, 2);
  Word(frame, 1, 7);
  Word(frame, 3, ticks);
  Word(frame, 4, 10);
  for (int s = 0; s < 7; ++s) {
    Word(frame, 5 + s * 9, ticks - 300 + 50 * s);
    Word(frame, 6 + s * 9, 10);
  }
  Word(frame, 68, 0xaeff);
  Word(frame, 69, 168);
  Word(frame, 70, 168);
}

static cv::Mat Damage(const cv::Mat& normal, int start, bool stale) {
  cv::Mat bad = normal.clone();
  CHECK(bad.isContinuous() && (start + 12) * kPayload < 1023 * int(bad.step));
  for (int i = start; i < start + 12; i += 2) {
    uchar* p = bad.data + i * kPayload;
    if (stale)
      std::copy_n(normal.data + (i - 2) * kPayload, kPayload, p);
    else
      std::swap_ranges(p, p + kPayload, p + kPayload);
  }
  CHECK(std::memcmp(bad.ptr(1023), normal.ptr(1023), bad.step) == 0);
  return bad;
}

static void Submit(FrameInfo& f, const cv::Mat& frame, bool expected) {
  int release = 0;
  const auto dropped = f.torn_image_count;
  SetStreamData(f, frame.data, [&] { ++release; });
  CHECK(f.frame && f.framestream.hardware_version == 2 && f.framestream.software_version == 7);
  CHECK(f.framestream.image_valid == expected);
  CHECK(f.torn_image_count == dropped + (expected ? 0 : 1));
  CHECK(!f.meta_bad_count && f.framestream.imu.imu_count > 0);
  CHECK(release == 0);
  f.frame.reset();
  CHECK(release == 1);
}

static void Synthetic(int n, bool drop) {
  FrameInfo f(n == 2 ? kProfileSmartSensStereo : kProfileSmartSensQuad);
  cv::Mat stripes = cv::Mat::zeros(1024, 1280, CV_MAKETYPE(CV_8U, n));
  for (int y = 0; y < 1023; ++y)
    std::fill_n(stripes.ptr(y), stripes.step, 16 + 110 * (y >= 540 && y % 4 == 1));
  Metadata(stripes, 0);
  Submit(f, stripes, true);

  // A short burst can affect just one complete payload. Require
  // concordant edges at the two exact cuts. An offset stripe must pass.
  cv::Mat brief = stripes.clone();
  for (int offset : {128 * n, 0}) {
    std::fill_n(brief.data, 1023 * brief.step, 15);
    std::fill_n(brief.data + 6 * kPayload + offset, kPayload, 132);
    FrameInfo single(n == 2 ? kProfileSmartSensStereo : kProfileSmartSensQuad);
    Submit(single, brief, offset != 0 || !drop);
  }

  cv::Mat scene = stripes.clone();
  for (int y = 0; y < 1023; ++y) {
    for (int x = 0; x < 1280; ++x) {
      for (int p = 0; p < n; ++p)
        scene.ptr(y)[x * n + p] =
            12 + (x / 8 + y / 10 + 7 * p) % 71 + 9 * ((x ^ y) & 1);
    }
  }
  for (int i = 1; i <= 4; ++i) {
    Metadata(scene, i);
    auto bad = Damage(scene, i % 2 ? 0 : 28, i % 2 == 0);
    CHECK(sc136_integrity::CheckPacked(bad.data, bad.total() * n, bad.step).torn);
    Submit(f, bad, !drop);
    CHECK(f.framestream.imu.imu_count == 7);
  }
  Metadata(scene, 5);
  Submit(f, scene, true);
  // A bad marker must be rejected before the optional image heuristic.
  Word(scene, 0, 0xffff);
  int released = 0;
  SetStreamData(f, scene.data, [&] { ++released; });
  CHECK(!f.frame && f.meta_bad_count == 1 && released == 1);

  // An ROI with padding, a missing plane and an invalid row range.
  cv::Mat backing(1024, 1297, CV_8UC1, cv::Scalar(17));
  cv::Mat roi = backing(cv::Rect(3, 0, 1280, 1024));
  const cv::Mat* planes[] = {&roi, &roi};
  int count = -1;
  CHECK(!DetectTornImage(planes, 2, 1023, &count) && count == 0);
  CHECK(!DetectTornImage(planes, 2, 1025, &count));
  planes[1] = nullptr;
  CHECK(!DetectTornImage(planes, 2, 1023, &count));
  CHECK(!DetectTornImage(nullptr, 2, 1023, &count));
  CHECK(!DetectTornImage(planes, 2, 1023, nullptr));
}

static void Replay(const char* left, const char* right, bool drop) {
  const auto l = cv::imread(left, cv::IMREAD_UNCHANGED);
  const auto r = cv::imread(right, cv::IMREAD_UNCHANGED);
  CHECK(l.type() == CV_8UC1 && r.type() == CV_8UC1);
  CHECK(l.size() == cv::Size(1280, 1024) && r.size() == l.size());
  cv::Mat packed;
  cv::merge(std::vector<cv::Mat>{l, r}, packed);
  FrameInfo clean(kProfileSmartSensStereo);
  Submit(clean, packed, true);
  const auto& sample = clean.framestream;
  CHECK(cv::norm(sample.left_image, l, cv::NORM_INF) == 0);
  CHECK(cv::norm(sample.right_image, r, cv::NORM_INF) == 0);
  for (bool stale : {false, true}) {
    FrameInfo damaged(kProfileSmartSensStereo);
    Submit(damaged, Damage(packed, stale ? 2 : 0, stale), !drop);
    const auto& s = damaged.framestream;
    CHECK(s.image_timestamp == sample.image_timestamp);
    CHECK(s.imu.imu_count == sample.imu.imu_count);
    CHECK(s.gnss.valid == sample.gnss.valid);
    for (int k = 0; k < s.imu.imu_count; ++k) {
      CHECK(s.imu.imu_timestamp[k] == sample.imu.imu_timestamp[k]);
      CHECK(s.imu.acc_x[k] == sample.imu.acc_x[k]);
      CHECK(s.imu.gyro_z[k] == sample.imu.gyro_z[k]);
    }
    for (int k = 0; k < 2; ++k) {
      CHECK(s.exposure_lines[k] == sample.exposure_lines[k]);
      CHECK(s.camera_gain[k] == sample.camera_gain[k]);
    }
  }
}

int main(int argc, char** argv) {
  if (argc < 2 || argc % 2 || (std::strcmp(argv[1], "drop") &&
                              std::strcmp(argv[1], "keep"))) {
    std::cerr << "usage: sc136_test drop|keep [L.png R.png ...]\n";
    return 2;
  }
  cv::setNumThreads(1);
  const bool drop = !std::strcmp(argv[1], "drop");
  Synthetic(2, drop);
  Synthetic(4, drop);
  for (int i = 2; i < argc; i += 2) Replay(argv[i], argv[i + 1], drop);
  std::cout << "PASS SC136 API + " << (argc - 2) / 2
            << " stereo pairs, swapped/stale payloads, IMU and recovery\n";
}
