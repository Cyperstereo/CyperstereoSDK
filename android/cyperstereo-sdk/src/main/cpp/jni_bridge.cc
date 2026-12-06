// JNI surface of com.cyperstereo.sdk.CyperCamera. The usbfs descriptor stays
// owned by the Java UsbDeviceConnection; close the connection only after
// nativeClose returned.
#include <android/log.h>
#include <android/native_window_jni.h>
#include <jni.h>

#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cyper_session.h"

using cyperstereo::client::Session;

namespace {

constexpr const char *kTag = "CyperCamera";

struct Handle {
  std::shared_ptr<cyperstereo::uvc::context> context;
  std::shared_ptr<cyperstereo::uvc::device> device;
  std::unique_ptr<Session> session;
  std::mutex window_mtx;
  ANativeWindow *window = nullptr;
  int window_w = 0, window_h = 0;
  std::thread render;
  std::atomic<bool> rendering{false};
};

Handle *FromLong(jlong value) { return reinterpret_cast<Handle *>(value); }

void Throw(JNIEnv *env, const char *klass, const std::string &message) {
  jclass c = env->FindClass(klass);
  if (c) env->ThrowNew(c, message.c_str());
}

void SetWindow(Handle *h, ANativeWindow *window) {
  std::lock_guard<std::mutex> lock(h->window_mtx);
  if (h->window) ANativeWindow_release(h->window);
  h->window = window;
  h->window_w = h->window_h = 0;
}

void RenderLoop(Handle *h) {
  cyperstereo::client::PreviewFrame frame;
  while (h->rendering) {
    if (!h->session->WaitPreview(&frame, frame.sequence, 200)) continue;
    std::lock_guard<std::mutex> lock(h->window_mtx);
    ANativeWindow *window = h->window;
    if (!window) continue;
    if (frame.width != h->window_w || frame.height != h->window_h) {
      ANativeWindow_setBuffersGeometry(window, frame.width, frame.height,
                                       WINDOW_FORMAT_RGBA_8888);
      h->window_w = frame.width;
      h->window_h = frame.height;
    }
    ANativeWindow_Buffer buffer;
    if (ANativeWindow_lock(window, &buffer, nullptr) != 0) continue;
    if (buffer.width == frame.width && buffer.height == frame.height) {
      const size_t row = static_cast<size_t>(frame.width) * 4;
      auto *dst = static_cast<uint8_t *>(buffer.bits);
      for (int y = 0; y < frame.height; ++y)
        std::memcpy(dst + static_cast<size_t>(y) * buffer.stride * 4,
                    frame.rgba.data() + y * row, row);
    }
    ANativeWindow_unlockAndPost(window);
  }
}

void StopRender(Handle *h) {
  h->rendering = false;
  if (h->render.joinable()) h->render.join();
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeOpen(JNIEnv *env, jclass, jint fd) {
  std::unique_ptr<Handle> h(new Handle);
  try {
    h->context = cyperstereo::uvc::create_context();
    h->device = cyperstereo::uvc::open_device_from_fd(h->context, fd);
    if (!h->device) {
      Throw(env, "java/io/IOException", "USB device is not a UVC camera");
      return 0;
    }
    h->session.reset(new Session(h->device));
  } catch (const std::exception &e) {
    Throw(env, "java/io/IOException", e.what());
    return 0;
  }
  const auto info = h->session->info();
  __android_log_print(ANDROID_LOG_INFO, kTag, "opened %s (%s %dx%d@%d)", info.serial.c_str(),
                      info.profile.c_str(), info.frame_width, info.frame_height, info.fps);
  return reinterpret_cast<jlong>(h.release());
}

JNIEXPORT void JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeClose(JNIEnv *, jclass, jlong handle) {
  Handle *h = FromLong(handle);
  if (!h) return;
  StopRender(h);
  h->session.reset();
  h->device.reset();
  h->context.reset();
  SetWindow(h, nullptr);
  delete h;
}

JNIEXPORT jobjectArray JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeInfoStrings(JNIEnv *env, jclass, jlong handle) {
  const auto info = FromLong(handle)->session->info();
  jobjectArray out = env->NewObjectArray(3, env->FindClass("java/lang/String"), nullptr);
  env->SetObjectArrayElement(out, 0, env->NewStringUTF(info.serial.c_str()));
  env->SetObjectArrayElement(out, 1, env->NewStringUTF(info.profile.c_str()));
  env->SetObjectArrayElement(out, 2, env->NewStringUTF(info.name.c_str()));
  return out;
}

JNIEXPORT jintArray JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeInfoInts(JNIEnv *env, jclass, jlong handle) {
  const auto info = FromLong(handle)->session->info();
  const jint values[] = {info.frame_width, info.frame_height, info.fps, info.cam_width,
                         info.images};
  jintArray out = env->NewIntArray(5);
  env->SetIntArrayRegion(out, 0, 5, values);
  return out;
}

JNIEXPORT void JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeStart(JNIEnv *env, jclass, jlong handle) {
  Handle *h = FromLong(handle);
  try {
    h->session->Start();
  } catch (const std::exception &e) {
    Throw(env, "java/io/IOException", e.what());
    return;
  }
  if (!h->rendering.exchange(true)) h->render = std::thread(RenderLoop, h);
}

JNIEXPORT void JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeStop(JNIEnv *, jclass, jlong handle) {
  Handle *h = FromLong(handle);
  StopRender(h);
  h->session->Stop();
}

JNIEXPORT jstring JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeError(JNIEnv *env, jclass, jlong handle) {
  const std::string error = FromLong(handle)->session->error();
  return error.empty() ? nullptr : env->NewStringUTF(error.c_str());
}

JNIEXPORT void JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeSetSurface(JNIEnv *env, jclass, jlong handle,
                                                      jobject surface) {
  SetWindow(FromLong(handle), surface ? ANativeWindow_fromSurface(env, surface) : nullptr);
}

JNIEXPORT void JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeSetPreview(JNIEnv *, jclass, jlong handle,
                                                      jdouble fps, jint max_width) {
  FromLong(handle)->session->SetPreview(fps, max_width);
}

JNIEXPORT void JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeSetZoom(JNIEnv *, jclass, jlong handle, jint slot) {
  FromLong(handle)->session->SetZoom(slot);
}

// 8 doubles per sample: t, ax, ay, az, gx, gy, gz, temperature.
JNIEXPORT jdoubleArray JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeDrainImu(JNIEnv *env, jclass, jlong handle) {
  std::vector<cyperstereo::client::ImuSample> samples;
  FromLong(handle)->session->DrainImu(&samples);
  static_assert(sizeof(cyperstereo::client::ImuSample) == 8 * sizeof(double), "packed sample");
  const jsize n = static_cast<jsize>(samples.size() * 8);
  jdoubleArray out = env->NewDoubleArray(n);
  if (n) env->SetDoubleArrayRegion(out, 0, n, reinterpret_cast<const jdouble *>(samples.data()));
  return out;
}

// Layout documented in CyperCamera.Status.
JNIEXPORT jdoubleArray JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeStatus(JNIEnv *env, jclass, jlong handle) {
  const auto s = FromLong(handle)->session->Status();
  std::vector<jdouble> v = {static_cast<double>(s.frames), s.host_fps,
                            static_cast<double>(s.camera_fps),
                            static_cast<double>(s.imu_rate_hz),
                            static_cast<double>(s.image_drops),
                            static_cast<double>(s.imu_drops),
                            static_cast<double>(s.meta_bad), s.image_timestamp,
                            static_cast<double>(s.hardware_version),
                            static_cast<double>(s.software_version)};
  for (double x : s.exposure_s) v.push_back(x);
  for (double x : s.gain) v.push_back(x);
  for (double x : s.temperature_c) v.push_back(x);
  jdoubleArray out = env->NewDoubleArray(static_cast<jsize>(v.size()));
  env->SetDoubleArrayRegion(out, 0, static_cast<jsize>(v.size()), v.data());
  return out;
}

// null without a fix; otherwise
// {timestamp, latitude, longitude, altitude, velocity, heading, hdop, fix_type, satellites}.
JNIEXPORT jdoubleArray JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeGnss(JNIEnv *env, jclass, jlong handle) {
  const auto g = FromLong(handle)->session->LatestGnss();
  if (!g.valid) return nullptr;
  const jdouble v[] = {g.timestamp, g.latitude, g.longitude, g.altitude, g.velocity,
                       g.heading, g.hdop, static_cast<double>(g.fix_type),
                       static_cast<double>(g.satellites)};
  jdoubleArray out = env->NewDoubleArray(9);
  env->SetDoubleArrayRegion(out, 0, 9, v);
  return out;
}

JNIEXPORT jstring JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeGnssUtc(JNIEnv *env, jclass, jlong handle) {
  const auto g = FromLong(handle)->session->LatestGnss();
  return g.valid ? env->NewStringUTF(g.utc_time.c_str()) : nullptr;
}

static std::string ToString(JNIEnv *env, jstring s) {
  const char *chars = env->GetStringUTFChars(s, nullptr);
  std::string out(chars);
  env->ReleaseStringUTFChars(s, chars);
  return out;
}

JNIEXPORT void JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeSnapshot(JNIEnv *env, jclass, jlong handle,
                                                    jstring dir, jstring format) {
  FromLong(handle)->session->RequestSnapshot(ToString(env, dir), ToString(env, format));
}

// null while pending; "1<stamp>" once queued, "0<error>" on failure.
JNIEXPORT jstring JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeSnapshotResult(JNIEnv *env, jclass, jlong handle) {
  bool ok = false;
  std::string result;
  if (!FromLong(handle)->session->TakeSnapshotResult(&ok, &result)) return nullptr;
  return env->NewStringUTF(((ok ? "1" : "0") + result).c_str());
}

JNIEXPORT void JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeStartRecording(JNIEnv *env, jclass, jlong handle,
                                                          jstring dir, jdouble rate_hz,
                                                          jstring format) {
  std::string error;
  if (!FromLong(handle)->session->StartRecording(ToString(env, dir), rate_hz,
                                                 ToString(env, format), &error))
    Throw(env, "java/io/IOException", error);
}

JNIEXPORT void JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeStopRecording(JNIEnv *, jclass, jlong handle) {
  FromLong(handle)->session->StopRecording();
}

// {active, sets, written, dropped, failed, pending, imu_rows}.
JNIEXPORT jlongArray JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeRecordingCounts(JNIEnv *env, jclass, jlong handle) {
  const auto r = FromLong(handle)->session->Recording();
  const jlong v[] = {r.active ? 1 : 0,
                     static_cast<jlong>(r.sets),
                     static_cast<jlong>(r.written),
                     static_cast<jlong>(r.dropped),
                     static_cast<jlong>(r.failed),
                     static_cast<jlong>(r.pending),
                     static_cast<jlong>(r.imu_rows)};
  jlongArray out = env->NewLongArray(7);
  env->SetLongArrayRegion(out, 0, 7, v);
  return out;
}

// {dir, error}; error is empty unless the recording stopped early.
JNIEXPORT jobjectArray JNICALL
Java_com_cyperstereo_sdk_CyperCamera_nativeRecordingStrings(JNIEnv *env, jclass, jlong handle) {
  const auto r = FromLong(handle)->session->Recording();
  jobjectArray out = env->NewObjectArray(2, env->FindClass("java/lang/String"), nullptr);
  env->SetObjectArrayElement(out, 0, env->NewStringUTF(r.dir.c_str()));
  env->SetObjectArrayElement(out, 1, env->NewStringUTF(r.error.c_str()));
  return out;
}

}  // extern "C"

