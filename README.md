English | [简体中文](README.zh-CN.md)

[USB capture and recording for USB-C iPad](ios/README.md) · Requires native packed camera frames.

# Documentations
guide doc and data spec.
* zh-Hans: [![](https://img.shields.io/badge/Download-HTML-blue.svg?style=flat)](https://readthedocs.org/projects/cyperstereo-sdk-docs-zh-cn/downloads/htmlzip/latest/) [![](https://img.shields.io/badge/Online-HTML-blue.svg?style=flat)](https://cyperstereo-sdk-docs-zh-cn.readthedocs.io/zh-cn/latest/)



# 1.Linux Compile
```c
cd ~
git clone https://github.com/Cyperstereo/CyperstereoSDK.git

cd ~/CyperstereoSDK/samples
mkdir build
cd build
cmake ..
make
```

# 2.Win Compile
```c
Before compiling the SDK, please ensure that you install Visual Studio on your own first.

git clone https://github.com/Cyperstereo/CyperstereoSDK.git
cd ~/CyperstereoSDK/samples
mkdir build
cd build

cmake -G "Visual Studio 15 2017 Win64" ..
msbuild ALL_BUILD.vcxproj /property:Configuration=Release
```

# 3.Arm Compile
The build auto-detects the CPU and enables NEON/SIMD. A native build is enough
for generic ARM processing, and a native build on an RK3576 or RK3588 also
recognizes the board and uses the hardware ISP. The board can also be named
explicitly:
```c
cd ~/CyperstereoSDK
cmake -S samples -B samples/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DTARGET_BOARD=rk3588
cmake --build samples/build --parallel 4
```

When **cross-compiling** (or to force a specific tuning), pass `-DTARGET_BOARD`:
```c
# --- Rockchip / Horizon / Raspberry Pi ---
cmake -DTARGET_BOARD=rk3576 ..         # RK3576 (Cortex-A72 + A53), hardware ISP by default
cmake -DTARGET_BOARD=rk3588 ..         # RK3588 (Cortex-A76 + A55), hardware ISP by default
cmake -DTARGET_BOARD=sunrise-x5 ..     # Horizon Sunrise/Journey X5 (Cortex-A55)
cmake -DTARGET_BOARD=pi5 ..            # Raspberry Pi 5 (Cortex-A76)
cmake -DTARGET_BOARD=pi4 ..            # Raspberry Pi 4 (Cortex-A72)
cmake -DTARGET_BOARD=pi3 ..            # Raspberry Pi 3 (Cortex-A53)

# --- NVIDIA Jetson ---
cmake -DTARGET_BOARD=jetson-xavier ..  # Jetson AGX/NX Xavier (NVIDIA Carmel, ARMv8.2)
cmake -DTARGET_BOARD=jetson-orin ..    # Jetson AGX Orin / Orin NX / Orin Nano (Cortex-A78AE)
cmake -DTARGET_BOARD=jetson-thor ..    # Jetson Thor (Neoverse-V3AE, ARMv9)

# --- Fallbacks ---
cmake -DTARGET_BOARD=native ..         # tune for the build host CPU (-mcpu=native)
cmake -DTARGET_BOARD=generic ..        # portable ARMv8-A + NEON, no CPU-specific tuning

make
```

## AR0234 software ISP

`CYPERSTEREO_AR0234_HIGH_PRECISION_ISP` is **OFF by default** to preserve the original FastBalanced output and processing cost. To enable extra denoising and edge enhancement, build a separate configuration from the SDK root.

```sh
cmake -S samples -B samples/build/ar0234_high_precision -DCMAKE_BUILD_TYPE=Release -DCYPERSTEREO_AR0234_HIGH_PRECISION_ISP=ON
cmake --build samples/build/ar0234_high_precision --config Release --target capture_image_imu save_image_imu
```

ROS1 and ROS2 accept the same CMake option. On Android, set `ar0234.highPrecisionIsp=ON` in `android/local.properties` and rebuild. For custom builds, define `CYPERSTEREO_AR0234_HIGH_PRECISION_ISP=1` consistently in every translation unit using SDK headers. To restore the original build, reconfigure with `OFF` and rebuild.

This option applies to AR0234 FastBalanced software ISP for 1920×1080 and 1600×1200 planes and their six-camera half images. Bayer denoising retains same-color differences until a single symmetric rounding step. Channels already filtered by the FPGA skip software Bayer denoising. Gain and display exposure guide luma smoothing. Two spatial scales enhance weak contours while limiting overshoot. Processing uses only the current frame and preserves RAW data, timestamps, output size and bit depth. The quality reference and Rockchip hardware ISP have separate pipelines.

The high-precision output interpolates guided filter coefficients and chroma at their respective sample positions and applies tone per pixel. This reduces 4×4 luma blocks and 2×2 color blocks in gradients. BGR and UYVY share this reconstruction, which increases processing time.

Compare color PNGs at 100% with the same lighting, exposure and gain. In the high-precision build, set `CYPERSTEREO_AR0234_LUMA=0` before starting the application to bypass all these enhancements. Unset it and restart to re-enable them. Legacy tone mode and the explicit luma NR bypass also disable these enhancements. The environment variable cannot enable the feature in a default build.

Run the offline regression tests from the SDK root. The suite builds both modes, measures two- and four-pixel grid artifacts on synthetic 1080p Bayer ramps, and checks packed UYVY against a byte-for-byte conversion of the BGR output.

```sh
cmake -S tests -B tests/build-ar0234 -DCMAKE_BUILD_TYPE=Release -DCYPERSTEREO_TEST_AR0234_LUMA=ON
cmake --build tests/build-ar0234 --config Release --target ar0234_stock_test ar0234_luma_test
ctest --test-dir tests/build-ar0234 -C Release -R "^ar0234_" --output-on-failure
```

## Rockchip hardware ISP

On RK3576 and RK3588 the samples (`capture_image_imu`, `save_image_imu`), ROS and ROS 2 use the hardware ISP by default, six-image included. Build on the board, or pass `-DTARGET_BOARD=rk3576` or `-DTARGET_BOARD=rk3588` when cross-compiling. Other boards, and x86 Linux, Windows and macOS, stay on the software ISP.

RK3576 needs no extra setup:

```c
cd ~/CyperstereoSDK
cmake -S samples -B samples/build -DCMAKE_BUILD_TYPE=Release -DTARGET_BOARD=rk3576
cmake --build samples/build --parallel 4
./samples/build/capture_image_imu
```

RK3588 images leave the ISP off when the device tree describes no camera. Enable it once and reboot:

```c
sudo apt install device-tree-compiler           # dtc, if it is missing
sudo ./scripts/setup_rk3588_hw_isp.sh           # then reboot
sudo ./scripts/setup_rk3588_hw_isp.sh --remove  # undo, then reboot
```

The script adds an overlay to `/boot/orangepiEnv.txt` or `/boot/armbianEnv.txt`. For another boot loader, add the source printed by `--print`. Without the overlay the program prints `[rkisp] ...; using the software ISP from now on` once and stays on the software ISP. `CYPERSTEREO_ISP_BACKEND=sw` forces the software ISP on either board.

ROS and ROS 2 use the same builds: `catkin_make` or `colcon build` on the board.

## SmartSens firmware 2/3, 2/4, 2/5, 2/6, 2/7 and 2/8

Windows, Linux/V4L2, ROS, ROS 2 and ARM builds all use the same versioned
metadata description in `src/usb/uvc/smartsens_metadata.h`:

- 2/3: 7 IMU slots, no AE telemetry;
- 2/4: 7 IMU slots, AE telemetry in columns 68..80;
- 2/5: 13 IMU slots, AE telemetry in columns 122..134 and an 80 ms image-gap
  threshold for the 16 Hz camera trigger;
- 2/6: 7 IMU slots and the 2/4 AE columns, with HTS=452 exposure conversion
  (`29.761316872 us/line`) for the 30 Hz camera trigger;
- 2/7 (v0207): the 2/6 layout plus USB online upgrade and GNSS. IMU, AE
  columns 68..80 and the HTS=452 line time stay the same. GNSS occupies
  columns 81..105 and is parsed only for this version. The receiver is FPGA
  pin L10, UART 115200 8N1. Column 81 is `0x4700` plus fresh flags for GGA,
  GST and a valid RMC. `gnss.valid` requires all three fresh, a fix, a new
  UTC time, and GST-derived hdop/vdop/pdop below 50. Image bytes resume at
  column 106;
- 2/8 (v0208): USB online upgrade added to 2/5, with no GNSS. It keeps the
  2/5 13 IMU slots, AE columns 122..134, 16 Hz line time, 80 ms image-gap
  threshold and Bayer phase. Columns after the AE block are not read as
  GNSS.

The public IMU arrays are now sized for 13 samples. This changes the C++ object
layout, so Linux/ARM deployments must clean-rebuild the SDK and every consumer;
do not combine an old `Cyperlib` or application object with the new headers.

The version/Bayer/column mapping can be checked without OpenCV or a camera:

```c
cmake -S tests -B tests/build -DCMAKE_BUILD_TYPE=Release
cmake --build tests/build --parallel
ctest --test-dir tests/build --output-on-failure
```

For ARM cross-compilation, pass the deployment toolchain to both the portable
test and the samples build. The toolchain selects hard-float versus softfp ABI;
the SDK only selects the CPU/NEON instruction set:

```c
cmake -S tests -B tests/build-arm \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/arm-linux-toolchain.cmake
cmake --build tests/build-arm --parallel

cmake -S samples -B samples/build-arm \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/arm-linux-toolchain.cmake \
  -DTARGET_BOARD=rk3588
cmake --build samples/build-arm --parallel
```


# 4.ROS Compile
```c
cd ~/CyperstereoSDK/ros
catkin_make
source ./devel/setup.bash
rosrun CyperstereoRos capture_image_imu
```

# 5.ROS2 Compile
```c
cd ~/CyperstereoSDK/ros2
source /opt/ros/humble/setup.sh
colcon build --symlink-install
source install/setup.sh
ros2 run data_cap capture_image_imu
```

# Livox Mid-360
The samples and both ROS nodes receive a Livox Mid-360 when [Livox-SDK2](https://github.com/Livox-SDK/Livox-SDK2) is installed. Without the SDK the same binaries still build, with lidar disabled.

```c
git clone https://github.com/Livox-SDK/Livox-SDK2.git
cd Livox-SDK2
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
sudo make install
```

A source tree next to this repository is picked up automatically. Otherwise pass `-DLIVOX_SDK2_DIR=/path/to/Livox-SDK2` (the tree must contain `include/` and `build/sdk_core/`).

The host NIC facing the lidar must be on `192.168.1.x`. PPS and GPRMC from the camera board make the lidar report GPS time, which is 2020-01-01 plus the camera timestamp. Saved and published stamps have `1577836800` subtracted, so they share the camera time base. `CYPERSTEREO_LIVOX=0` disables lidar. `CYPERSTEREO_LIVOX_HOST_IP` overrides the host address (default: the first local `192.168.1.x`).

`save_image_imu` writes `./lidar/points/*.pcd`, `./lidar/imu.csv`, `./lidar/frames.csv` and `./lidar/sync.csv` when a lidar is found. `capture_image_imu` prints lidar status and does not save.

ROS 1 and ROS 2 publish the same time base on `/lidar/points` (`sensor_msgs/PointCloud2`, frame `lidar`, fields `x y z intensity tag timestamp`) and `/lidar/imu` (`sensor_msgs/Imu`, frame `lidar_imu`, acceleration in m/s²). Camera IMU stays on `imu0`. Saving from the ROS node is off unless requested:

```c
rosrun CyperstereoRos capture_image_imu _save_lidar:=true
ros2 run data_cap capture_image_imu --ros-args -p save_lidar:=true
```

# 6.Run Samples
```c
#save image and imu samples  
mkdir left
mkdir right
mkdir imu
./save_image_imu

#capture image and imu samples  
./capture_image_imu
```

### Recording PPS sensor time

- Saving a color snapshot in `capture_image_imu` (S, `--save-at`, or `--save-every`) appends to `pps_sensor_time.csv`. Use `./capture_image_imu --no-display --pps-csv run.csv` to log every processed frame and its IMU samples to that path instead.
- `save_image_imu` appends to `pps_sensor_time.csv` in the working directory. Android uses the snapshot or recording directory. Image filenames and the seven-column IMU CSV stay unchanged.
- Both ROS nodes publish `/pps_sensor_time/image` and `/pps_sensor_time/imu`. Set `_pps_csv:=run.csv` (ROS 1) or `--ros-args -p pps_csv:=run.csv` (ROS 2) to also write a file.

Each `img` row identifies one image set by capture index, filename stem (save and Android), or ROS frame counter. Join independent `imu` rows by `device_ts` in seconds when `image_key` is empty. Asynchronous writers can finish out of order. Use a fresh directory per run and a separate path for the SDK diagnostic variable `CYPERSTEREO_PPS_CSV`.

Read `pps_sensor_time_ns` as integer nanoseconds at the image timestamp or individual IMU sample. Missing times are blank with `valid=0`. Before GNSS synchronization (`synced=0`), valid values are device time, not UTC. The frame flags indicate prior synchronization (`synced`), current PPS tracking (`locked`) and the raw FPGA bit field (`status`).


`capture_image_imu`, `save_image_imu` and the ROS 1 / ROS 2 nodes output
BGR888 by default. On RK3576 and RK3588 this comes from the hardware ISP.
`./capture_image_imu --output-yuv422` selects packed full-range UYVY422
instead (`CV_8UC2`, bytes `Cb,Y0,Cr,Y1`). Do not decode it as limited-range
YUV. On RK3588 the sample runs without a preview window unless `--display`
is given.

```c
./capture_image_imu --display        # show the preview
./capture_image_imu --output-yuv422  # UYVY422 instead of BGR888
./capture_image_imu --verbose        # log every frame (RK3588 defaults to once a second)
```

# 7. macOS Compile and Run

Apple Silicon has been validated with macOS 15.7.7, Apple Clang 17, OpenCV 5.1
and libusb 1.0.30, including capture and preview with the camera running at
60 Hz. This is the tested configuration, not a guarantee for every camera,
USB connection or dependency version. Intel Macs have not been hardware-tested
in this configuration.

## Dependencies and build

Run the following from the repository root. Install Apple's
[Command Line Tools](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools/)
if Xcode or its tools are not already installed. With Homebrew installed, the
dependencies are [CMake](https://formulae.brew.sh/formula/cmake),
[OpenCV](https://formulae.brew.sh/formula/opencv),
[libusb](https://formulae.brew.sh/formula/libusb) and
[pkgconf](https://formulae.brew.sh/formula/pkgconf):

```sh
xcode-select --install  # skip if the developer tools are already installed
brew install cmake opencv libusb pkgconf

cmake -S samples -B samples/build-macos \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DTARGET_BOARD=apple-m1 \
  -DCMAKE_PREFIX_PATH="$(brew --prefix opencv)" \
  -DLIBUSB_INCLUDE_DIR="$(brew --prefix libusb)/include/libusb-1.0" \
  -DLIBUSB_LIBRARY="$(brew --prefix libusb)/lib/libusb-1.0.dylib"
cmake --build samples/build-macos --parallel
```

`TARGET_BOARD=apple-m1` is ARM/Apple Silicon tuning; omit it on Intel Macs.
Use dependencies of the same architecture as the build, without mixing arm64
and x86_64/Rosetta packages. `CMAKE_POLICY_VERSION_MINIMUM=3.5` allows CMake 4
to configure the older bundled CMake projects. The default
`CYPERSTEREO_UVC_BACKEND=auto` selects `avfoundation` on macOS; it can also be
selected explicitly with `-DCYPERSTEREO_UVC_BACKEND=avfoundation`.

Alternatively, reuse an existing Conda prefix containing CMake, OpenCV and
libusb. Replace the example path below with that environment's prefix (or use
`$CONDA_PREFIX` after activating it):

```sh
CYPER_DEPS_PREFIX="/path/to/conda/env"
"$CYPER_DEPS_PREFIX/bin/cmake" -S samples -B samples/build-macos-conda \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DTARGET_BOARD=apple-m1 \
  -DCMAKE_PREFIX_PATH="$CYPER_DEPS_PREFIX" \
  -DLIBUSB_INCLUDE_DIR="$CYPER_DEPS_PREFIX/include/libusb-1.0" \
  -DLIBUSB_LIBRARY="$CYPER_DEPS_PREFIX/lib/libusb-1.0.dylib"
"$CYPER_DEPS_PREFIX/bin/cmake" --build samples/build-macos-conda --parallel
```

## Preview and capture behavior

Close other applications using the camera, connect it, and run:

```sh
./samples/build-macos/capture_image_imu --display
# Bounded capture without preview; this still opens the camera:
./samples/build-macos/capture_image_imu --no-display --frames 600
```

For the Conda build, use `samples/build-macos-conda` instead. Allow camera
access for the launching Terminal/IDE/application when macOS asks. If denied,
enable it in **System Settings > Privacy & Security > Camera**, then restart
the launching application. Native macOS preview does not require `DISPLAY`,
XQuartz or `sudo`.

AVFoundation captures native YUY2 (`yuvs`) buffers. These carry the camera's
interleaved raw image lanes, so transport-level color conversion must not be
inserted before the SDK unpacks them. At startup the backend reads the active
camera frame rate and matches the host rate when the device advertises that
mode. This query does not write Flash; if it fails, the log reports the
fallback host request.

Do not use `--fps` as an ordinary host capture-rate option: on supported
firmware it **writes the camera's Flash setting**, applied after a power cycle;
`--fps default` clears that stored override. Normal preview needs no `--fps`.

The macOS backend rejects known corrupt-frame patterns and invalid or
nonmonotonic metadata, and by default restarts capture after three consecutive
rejections. Late frames may also be discarded to keep preview responsive.
These are mitigation and recovery measures: they lose frames and do not
guarantee detection of all corruption or fix the underlying USB/OS/device
cause. Logs distinguish `received`, `delivered`, `rejected`, `avf_dropped` and
`restarts`; `observed_hz` measures callback arrivals, not guaranteed usable
output throughput.

### Linux V4L2 recovery at 30 fps

Set `CYPERSTEREO_UVC_FAST_WATCHDOG=1` before starting capture to opt in.
The default remains off. With light restart enabled, the first valid 30 fps
frame at least one second after STREAMON arms the watchdog. Two consecutive
100 ms select timeouts then request a light restart. The ordinary watchdog
fires on the sixth timeout. Interrupted polls and short EPROTO waits break
the streak. Bad, short or out-of-order buffers disarm it until a valid frame.
Retry backoff and the existing fallback paths still apply.

This shortens the wait during a persistent stall. A transient stall that
would recover on its own after 200 ms may now trigger a restart. Missing
frames cannot be recovered. The setting does not change USB firmware,
thread priorities or system writeback limits.

## Tests

The portable tests do not require OpenCV or camera access:

```sh
cmake -S tests -B tests/build -DCMAKE_BUILD_TYPE=Release
cmake --build tests/build --parallel
ctest --test-dir tests/build --output-on-failure
```

To also build the macOS-only AVFoundation verifier, enable the option below.
CTest still runs only offline checks and never opens the camera:

```sh
cmake -S tests -B tests/build-macos \
  -DCMAKE_BUILD_TYPE=Release \
  -DCYPERSTEREO_TEST_AVFOUNDATION=ON \
  -DLIBUSB_INCLUDE_DIR="$(brew --prefix libusb)/include/libusb-1.0" \
  -DLIBUSB_LIBRARY="$(brew --prefix libusb)/lib/libusb-1.0.dylib"
cmake --build tests/build-macos --parallel
ctest --test-dir tests/build-macos --output-on-failure
```

With Conda, use its CMake and replace `$(brew --prefix libusb)` with
`$CYPER_DEPS_PREFIX` in both libusb paths. Live tests must be requested
explicitly, with no other capture process running. They currently target the
2560x1024 SmartSens quad-camera stream, inject recovery events and exercise
start/stop behavior; they do not change the camera's Flash frame-rate setting:

```sh
./tests/build-macos/macos_backend_test --live
./tests/build-macos/macos_backend_test --live-stop-race
```
