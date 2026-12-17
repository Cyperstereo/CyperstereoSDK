# Cyperstereo Android (capture + recording)

`cyperstereo-sdk` is an AAR containing the libusb UVC backend, the SDK fast ISP and `CyperCamera.kt`. The SDK covers capture and recording only: preview, IMU, GNSS, temperature/exposure, snapshots and recording. Camera parameters, frame-rate switching and firmware upgrades stay in the desktop client. `app` is a sample app. Design: `../ANDROID_MACOS_DESIGN.md` §5 and §9.

## Dependencies

| Item | Version | Location (one of) |
|---|---|---|
| Android SDK / NDK | compileSdk 34, NDK 26.3.11579264, CMake 3.22.1 | Android Studio SDK Manager |
| OpenCV Android SDK | 4.x (contains `sdk/native/jni`) | `opencv.dir` in `local.properties`, env `OPENCV_ANDROID_SDK`, or `android/third_party/OpenCV-android-sdk` |
| libusb source | ≥ 1.0.23 (needs `libusb_wrap_sys_device`); 1.0.27 recommended | `libusb.dir`, env `LIBUSB_SOURCE_DIR`, or `android/third_party/libusb` |

```bash
cd android
git clone --depth 1 -b v1.0.27 https://github.com/libusb/libusb.git third_party/libusb
# OpenCV: download opencv-4.x-android-sdk.zip from https://opencv.org/releases/ and unzip to third_party/
gradle wrapper --gradle-version 8.7      # first time only; or open the project in Android Studio
./gradlew :app:assembleDebug
```

Only `arm64-v8a` is built. `minSdk 26`.

## Connecting

1. Plug in the camera (USB 3; for quad AR0234, use a powered USB 3 hub or OTG with power input). Android offers to open Cyperstereo View; accepting grants USB access.
2. On first run the app asks for the camera permission (and the notification permission on Android 13+). Since Android 10, apps without the camera permission cannot access UVC devices.
3. `CyperCamera.open(connection)` passes the connection's file descriptor to native code. Native code calls `libusb_wrap_sys_device`, then runs the same `SelectProfile` / `SetStreamData` as desktop.

## API

```kotlin
val cam = CyperCamera.open(connection)    // UsbDeviceConnection; the caller keeps ownership
cam.start(); cam.setSurface(holder.surface)
cam.snapshot(dir, "png")                 // poll cam.snapshotResult()
cam.startRecording(dir, rateHz = 0.0, format = "jpg")
cam.recording()                          // sets / written / dropped / failed / pending / imuRows / error
cam.stopRecording()                      // flushes images and closes the CSV files
cam.close()
```

`rateHz = 0` uses the SDK's rate (every 2nd frame on SmartSens boards, otherwise every 3rd frame with two or more cameras). Any other value records at that rate.

## Output

Snapshots and recordings use the `cyper_stream` layout:

```
<dir>/cam1..N/<int64(timestamp*10000)>.png|jpg   ISP output; gray for mono units
<dir>/pps_sensor_time.csv                         image and IMU timestamps in integer nanoseconds
<dir>/imu/imu.csv                                 t,gx,gy,gz,ax,ay,az (every IMU sample while recording)
<dir>/gnss/gnss.csv                               one row per new UTC fix
```

The PPS file links each successfully written image set to its filename stem. Snapshot rows also include that frame's IMU samples. Recordings include all recorded IMU samples even when the image rate is reduced. Match IMU data by device timestamp. Missing PPS times have an empty field and `valid=0`. Check `synced` before interpreting a value as UTC and `locked` for current PPS tracking.

The sample app writes recordings to `Android/data/com.cyperstereo.view/files/recordings/yyyyMMdd_HHmmss/` and snapshots to `.../files/snapshots/`. Recording runs in a foreground service (`foregroundServiceType="camera"`), so it continues when the activity is closed or the screen turns off.

## Desktop verification

`android/cyperstereo-sdk/src/main/cpp/cyper_session.cc` does not depend on Android and can run against a real camera on desktop:

```bash
cmake -S android/tools -B build-probe                                    # native backend
cmake -S android/tools -B build-probe-usb -DCYPERSTEREO_UVC_BACKEND=libusb   # Linux: same path as Android
cmake --build build-probe --config Release
build-probe/session_probe --seconds 7 --record-seconds 4 --out /tmp/probe            # SDK rate, jpg
build-probe/session_probe --seconds 7 --record-seconds 4 --rate 5 --format png --out /tmp/probe
```

It prints `PASS` only if frames, IMU, preview, the snapshot and the recording all arrived. For the recording, every set must be written with no failures, and the `imu.csv` row count must match. Close other apps that use the camera first.

## Not done yet

- S5 preview, snapshots and recording use the first five images of the six-image layout (V1.6: C1, C2, C3h, C4h, C5h). S6/A6 retain the C1/C2-only Android preview.
- No CI yet. Native code and Kotlin have not been built with the NDK / Gradle, and nothing has run on a phone.
