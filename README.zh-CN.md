[English](README.md) | 简体中文

[iPadOS USB 直连采集与保存](ios/README.md) · 适用于 USB-C iPad，需验证原始帧格式。

# 文档
使用指南与数据说明。
* 简体中文：[![](https://img.shields.io/badge/Download-HTML-blue.svg?style=flat)](https://readthedocs.org/projects/cyperstereo-sdk-docs-zh-cn/downloads/htmlzip/latest/) [![](https://img.shields.io/badge/Online-HTML-blue.svg?style=flat)](https://cyperstereo-sdk-docs-zh-cn.readthedocs.io/zh-cn/latest/)



# 1. Linux 编译
```c
cd ~
git clone https://github.com/Cyperstereo/CyperstereoSDK.git

cd ~/CyperstereoSDK/samples
mkdir build
cd build
cmake ..
make
```

# 2. Windows 编译
```c
编译 SDK 前请先自行安装 Visual Studio。

git clone https://github.com/Cyperstereo/CyperstereoSDK.git
cd ~/CyperstereoSDK/samples
mkdir build
cd build

cmake -G "Visual Studio 15 2017 Win64" ..
msbuild ALL_BUILD.vcxproj /property:Configuration=Release
```

# 3. ARM 编译
构建会自动识别 CPU 并启用 NEON/SIMD。通用 ARM 处理直接本机编译即可；在 RK3576 或 RK3588 上
本机编译也会识别出板子并使用硬件 ISP。也可以显式指定板子：
```c
cd ~/CyperstereoSDK
cmake -S samples -B samples/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DTARGET_BOARD=rk3588
cmake --build samples/build --parallel 4
```

**交叉编译**（或强制指定调优目标）时传入 `-DTARGET_BOARD`：
```c
# --- Rockchip / 地平线 / 树莓派 ---
cmake -DTARGET_BOARD=rk3576 ..         # RK3576（Cortex-A72 + A53），默认使用硬件 ISP
cmake -DTARGET_BOARD=rk3588 ..         # RK3588（Cortex-A76 + A55），默认使用硬件 ISP
cmake -DTARGET_BOARD=sunrise-x5 ..     # 地平线 Sunrise/Journey X5（Cortex-A55）
cmake -DTARGET_BOARD=pi5 ..            # 树莓派 5（Cortex-A76）
cmake -DTARGET_BOARD=pi4 ..            # 树莓派 4（Cortex-A72）
cmake -DTARGET_BOARD=pi3 ..            # 树莓派 3（Cortex-A53）

# --- NVIDIA Jetson ---
cmake -DTARGET_BOARD=jetson-xavier ..  # Jetson AGX/NX Xavier（NVIDIA Carmel，ARMv8.2）
cmake -DTARGET_BOARD=jetson-orin ..    # Jetson AGX Orin / Orin NX / Orin Nano（Cortex-A78AE）
cmake -DTARGET_BOARD=jetson-thor ..    # Jetson Thor（Neoverse-V3AE，ARMv9）

# --- 兜底选项 ---
cmake -DTARGET_BOARD=native ..         # 针对编译主机 CPU 调优（-mcpu=native）
cmake -DTARGET_BOARD=generic ..        # 通用 ARMv8-A + NEON，不做特定 CPU 调优

make
```

## AR0234 软件 ISP

`CYPERSTEREO_AR0234_HIGH_PRECISION_ISP` **默认关闭**，保留原版 FastBalanced 的画面和计算量。需要更强的降噪和边缘增强时，在 SDK 根目录单独编译高精度版。

```sh
cmake -S samples -B samples/build/ar0234_high_precision -DCMAKE_BUILD_TYPE=Release -DCYPERSTEREO_AR0234_HIGH_PRECISION_ISP=ON
cmake --build samples/build/ar0234_high_precision --config Release --target capture_image_imu save_image_imu
```

ROS1 和 ROS2 可传入同一项 CMake 参数。Android 在 `android/local.properties` 中设置 `ar0234.highPrecisionIsp=ON` 后重新编译。自行集成时，所有包含 SDK 头文件的编译单元应统一定义 `CYPERSTEREO_AR0234_HIGH_PRECISION_ISP=1`。同一构建目录可重新配置为 `OFF` 并编译以恢复默认版。

此选项适用于 AR0234 的 FastBalanced 软件 ISP，包括 1920×1080、1600×1200 和对应的六目半幅图。Bayer 降噪时保留同色像素差值，最后一次对称舍入。FPGA 已降噪的通道跳过软件 Bayer 降噪。亮度处理根据增益和显示曝光平滑平坦区域，用两个尺度的局部对比度增强弱轮廓并限制过冲。只使用当前帧，RAW、时间戳、输出尺寸和位深保持不变。质量参考模式和 Rockchip 硬件 ISP 使用各自的处理流程。

高精度版在输出时按实际采样位置插值亮度引导系数和色度，逐像素计算色调，减少渐变区域的 4×4 亮度块和 2×2 色块。BGR 与 UYVY 使用同一套重建算法，额外计算会增加处理耗时。

对比时请固定照明、曝光和增益，以 100% 尺寸查看彩色 PNG。高精度版启动前可设置 `CYPERSTEREO_AR0234_LUMA=0` 临时关闭整套增强，移除变量后重启恢复。旧版色调模式和显式跳过亮度降噪时也会关闭增强。默认版无法通过环境变量打开增强。

可在 SDK 根目录运行离线回归测试。测试会同时构建默认版和高精度版，用合成的 1080p Bayer 渐变图检查 2 像素和 4 像素周期的网格跳变，并逐字节核对 UYVY 与 BGR 转码结果。

```sh
cmake -S tests -B tests/build-ar0234 -DCMAKE_BUILD_TYPE=Release -DCYPERSTEREO_TEST_AR0234_LUMA=ON
cmake --build tests/build-ar0234 --config Release --target ar0234_stock_test ar0234_luma_test
ctest --test-dir tests/build-ar0234 -C Release -R "^ar0234_" --output-on-failure
```

## Rockchip 硬件 ISP

在 RK3576 和 RK3588 上，samples（`capture_image_imu`、`save_image_imu`）、ROS 和 ROS 2 默认使用硬件 ISP，六目同样适用。在板子上直接编译即可；交叉编译时传入 `-DTARGET_BOARD=rk3576` 或 `-DTARGET_BOARD=rk3588`。其他板子以及 x86 Linux、Windows、macOS 使用软件 ISP。

RK3576 不需要额外配置：

```c
cd ~/CyperstereoSDK
cmake -S samples -B samples/build -DCMAKE_BUILD_TYPE=Release -DTARGET_BOARD=rk3576
cmake --build samples/build --parallel 4
./samples/build/capture_image_imu
```

RK3588 的系统镜像在设备树里没有摄像头时默认关闭 ISP，需要启用一次并重启：

```c
sudo apt install device-tree-compiler           # 缺少 dtc 时安装
sudo ./scripts/setup_rk3588_hw_isp.sh           # 然后重启
sudo ./scripts/setup_rk3588_hw_isp.sh --remove  # 撤销，然后重启
```

脚本把 overlay 加到 `/boot/orangepiEnv.txt` 或 `/boot/armbianEnv.txt`。其他引导程序把 `--print` 打印的内容手动加进去。没有 overlay 时，程序会打印一次 `[rkisp] ...; using the software ISP from now on`，之后一直使用软件 ISP。`CYPERSTEREO_ISP_BACKEND=sw` 可在两块板子上强制使用软件 ISP。

ROS 和 ROS 2 同样：在板子上执行 `catkin_make` 或 `colcon build`。

## SmartSens 固件 2/3、2/4、2/5、2/6、2/7 和 2/8

Windows、Linux/V4L2、ROS、ROS 2 和 ARM 构建都使用 `src/usb/uvc/smartsens_metadata.h` 中
同一份带版本的元数据描述：

- 2/3：7 个 IMU 槽位，无 AE 遥测；
- 2/4：7 个 IMU 槽位，AE 遥测位于第 68..80 列；
- 2/5：13 个 IMU 槽位，AE 遥测位于第 122..134 列，16 Hz 相机触发对应 80 ms 的图像间隔阈值；
- 2/6：7 个 IMU 槽位和 2/4 的 AE 列，30 Hz 相机触发使用 HTS=452 的曝光换算
  （`29.761316872 us/line`）；
- 2/7（v0207）：在 2/6 布局基础上增加 USB 在线升级和 GNSS。IMU、第 68..80 列 AE 和 HTS=452
  行时间不变。GNSS 占第 81..105 列，只在该版本解析。接收机接 FPGA 管脚 L10，UART 115200 8N1。
  第 81 列为 `0x4700` 加上 GGA、GST 新鲜标志和 RMC 有效标志。`gnss.valid` 要求三者都新鲜、
  已定位、UTC 时间更新，且由 GST 推出的 hdop/vdop/pdop 都低于 50。图像字节从第 106 列继续；
- 2/8（v0208）：在 2/5 基础上增加 USB 在线升级，没有 GNSS。保留 2/5 的 13 个 IMU 槽位、
  第 122..134 列 AE、16 Hz 行时间、80 ms 图像间隔阈值和 Bayer 相位。AE 块之后的列不按 GNSS
  解析。

公开的 IMU 数组现在按 13 个样本定义。这改变了 C++ 对象布局，所以 Linux/ARM 部署必须彻底重新
编译 SDK 和所有使用方；不要把旧的 `Cyperlib` 或应用目标文件和新头文件混用。

版本/Bayer/列映射可以在没有 OpenCV 和相机的情况下检查：

```c
cmake -S tests -B tests/build -DCMAKE_BUILD_TYPE=Release
cmake --build tests/build --parallel
ctest --test-dir tests/build --output-on-failure
```

ARM 交叉编译时，可移植测试和 samples 构建都要传入目标平台的工具链。硬浮点与 softfp ABI 由
工具链决定；SDK 只选择 CPU/NEON 指令集：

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


# 4. ROS 编译
```c
cd ~/CyperstereoSDK/ros
catkin_make
source ./devel/setup.bash
rosrun CyperstereoRos capture_image_imu
```

# 5. ROS2 编译
```c
cd ~/CyperstereoSDK/ros2
source /opt/ros/humble/setup.sh
colcon build --symlink-install
source install/setup.sh
ros2 run data_cap capture_image_imu
```

# Livox Mid-360
示例程序和 ROS 1、ROS 2 节点在安装 [Livox-SDK2](https://github.com/Livox-SDK/Livox-SDK2) 后接收 Livox Mid-360。没有该 SDK 时，同样的程序仍可编译，只是雷达功能关闭。

```c
git clone https://github.com/Livox-SDK/Livox-SDK2.git
cd Livox-SDK2
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
sudo make install
```

本仓库旁边的源码目录会被自动找到。否则在配置时传入 `-DLIVOX_SDK2_DIR=/path/to/Livox-SDK2`（目录中需要有 `include/` 和 `build/sdk_core/`）。

连接雷达的网卡必须是 `192.168.1.x`。相机板的 PPS 和 GPRMC 接到雷达后，雷达上报 GPS 时间，等于 2020-01-01 加上相机时间戳。保存和发布的时间戳已减去 `1577836800`，与相机时间同一基准。`CYPERSTEREO_LIVOX=0` 关闭雷达。`CYPERSTEREO_LIVOX_HOST_IP` 指定主机地址（默认取本机第一个 `192.168.1.x`）。

检测到雷达时，`save_image_imu` 写入 `./lidar/points/*.pcd`、`./lidar/imu.csv`、`./lidar/frames.csv` 和 `./lidar/sync.csv`。`capture_image_imu` 只打印雷达状态，不保存。

ROS 1 和 ROS 2 用同一时间基准发布 `/lidar/points`（`sensor_msgs/PointCloud2`，坐标系 `lidar`，字段 `x y z intensity tag timestamp`）和 `/lidar/imu`（`sensor_msgs/Imu`，坐标系 `lidar_imu`，加速度单位 m/s²）。相机 IMU 仍在 `imu0`。ROS 节点默认不落盘，需要时打开：

```c
rosrun CyperstereoRos capture_image_imu _save_lidar:=true
ros2 run data_cap capture_image_imu --ros-args -p save_lidar:=true
```

# 6. 运行示例
```c
# 保存图像和 IMU 示例
mkdir left
mkdir right
mkdir imu
./save_image_imu

# 采集图像和 IMU 示例
./capture_image_imu
```

### 保存 PPS 传感器时间

- `capture_image_imu` 按 S、使用 `--save-at` 或 `--save-every` 保存彩色图像时，在工作目录追加 `pps_sensor_time.csv`。要连续记录每帧及帧内 IMU，运行 `./capture_image_imu --no-display --pps-csv run.csv`。指定路径后只写该文件。
- `save_image_imu` 在工作目录自动追加 `pps_sensor_time.csv`，原图像文件名及七列 `imu/imu.csv` 保持不变。Android 在拍照和录制目录中生成同名文件。
- ROS 1 和 ROS 2 发布 `/pps_sensor_time/image` 和 `/pps_sensor_time/imu`。通过 `_pps_csv:=run.csv` 或 `--ros-args -p pps_csv:=run.csv` 另存文件。

每个同步图像组写一行 `img`，每个 IMU 样本写一行 `imu`。`image_key` 对应 capture 的图片编号、save 和 Android 的图像文件名去掉扩展名、ROS 的帧计数。独立保存的 IMU 行用 `device_ts`（设备秒）关联原始数据，`image_key` 留空。异步写入时按键关联，不要依赖行顺序。每次采集建议使用新目录。SDK 诊断变量 `CYPERSTEREO_PPS_CSV` 采用另一种格式，必须指定不同路径。

`pps_sensor_time_ns` 是传感器的整数纳秒时间，图像对应 SDK 的 `image_timestamp` 采样时刻。无有效时间时该列留空且 `valid=0`。有值但 `synced=0` 表示尚未校准到 UTC。`synced=1` 表示已对时，`locked=1` 表示当前跟踪 PPS。`status` 保存 FPGA 原始状态位。图像与每个 IMU 样本使用各自的时间，状态位来自所属帧。


`capture_image_imu`、`save_image_imu` 以及 ROS 1 / ROS 2 节点默认输出 BGR888。在 RK3576 和
RK3588 上由硬件 ISP 生成。`./capture_image_imu --output-yuv422` 改为输出全范围 UYVY422
（`CV_8UC2`，字节顺序 `Cb,Y0,Cr,Y1`）。不要把它当作 limited 范围的 YUV 解码。RK3588 上示例
默认不打开预览窗口，需要时加 `--display`。

```c
./capture_image_imu --display        # 打开预览
./capture_image_imu --output-yuv422  # 输出 UYVY422 而不是 BGR888
./capture_image_imu --verbose        # 逐帧日志（RK3588 默认每秒一条）
```

# 7. macOS 编译与运行

已在 Apple Silicon 上使用 macOS 15.7.7、Apple Clang 17、OpenCV 5.1 和 libusb 1.0.30
完成实测，包括相机以 60 Hz 运行时的采集与预览。这是已验证的配置，不代表对所有相机、USB
连接或依赖版本的保证。此配置尚未在 Intel Mac 上完成硬件实测。

## 依赖与编译

以下命令均从仓库根目录执行。尚未安装 Xcode 或其开发工具时，先安装 Apple 的
[Command Line Tools](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools/)。
已安装 Homebrew 时，可安装 [CMake](https://formulae.brew.sh/formula/cmake)、
[OpenCV](https://formulae.brew.sh/formula/opencv)、[libusb](https://formulae.brew.sh/formula/libusb)
和 [pkgconf](https://formulae.brew.sh/formula/pkgconf)：

```sh
xcode-select --install  # 已安装开发工具时跳过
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

`TARGET_BOARD=apple-m1` 仅用于 ARM/Apple Silicon 调优，Intel Mac 请省略。依赖与编译目标
必须采用同一架构，不要混用 arm64 和 x86_64/Rosetta 软件包。
`CMAKE_POLICY_VERSION_MINIMUM=3.5` 用于让 CMake 4 兼容仓库内较旧的 CMake 工程。
默认的 `CYPERSTEREO_UVC_BACKEND=auto` 在 macOS 上自动选择 `avfoundation`，也可以显式传入
`-DCYPERSTEREO_UVC_BACKEND=avfoundation`。

也可复用已有的、包含 CMake、OpenCV 和 libusb 的 Conda 环境。将下方示例路径替换为该环境
的 prefix（或者激活环境后使用 `$CONDA_PREFIX`）：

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

## 预览与采集行为

关闭其他占用相机的程序，连接相机后运行：

```sh
./samples/build-macos/capture_image_imu --display
# 不显示预览的有限帧数采集，仍然会打开相机：
./samples/build-macos/capture_image_imu --no-display --frames 600
```

Conda 构建请改用 `samples/build-macos-conda`。macOS 弹出提示时，允许启动程序的
终端/IDE/应用访问相机。如果此前拒绝过，请在**系统设置 > 隐私与安全性 > 相机**中打开权限，
然后重新启动该终端/IDE/应用。macOS 原生预览无需设置 `DISPLAY`，也不需要 XQuartz 或 `sudo`。

AVFoundation 获取原生 YUY2（`yuvs`）缓冲区。其中承载的是相机交织的原始图像通道，不能在
SDK 解包之前插入传输层颜色转换。启动时后端只读查询相机当前生效的帧率，在设备声明支持该
模式时同步主机帧率。此查询不写 Flash；查询失败时，日志会说明回退使用的主机请求值。

不要把 `--fps` 当作普通的主机采集帧率参数：在支持的固件上，它会**写入相机 Flash 设置**，
相机断电重启后生效；`--fps default` 会清除已保存的覆盖值。正常预览不需要传入 `--fps`。

macOS 后端会过滤已知坏帧模式以及无效或非单调的元数据，默认在连续三帧被拒绝后重启采集。
为保持预览及时，也可能丢弃迟到帧。这些是过滤与恢复措施，会丢帧，既不保证识别所有损坏，
也不代表已经根治底层 USB、系统或设备问题。日志分别统计 `received`、`delivered`、
`rejected`、`avf_dropped` 和 `restarts`；`observed_hz` 是回调到达频率，不保证等于可用
图像的输出吞吐率。

### Linux V4L2 在 30 fps 下的停流恢复

采集前设置 `CYPERSTEREO_UVC_FAST_WATCHDOG=1` 启用快速恢复，默认关闭。
启用轻量重启时，启动或重启满一秒后收到首个有效的 30 fps 帧，快速检测才会生效。
此后连续两次 100 ms 等待超时即请求轻量重启，原有检测在第六次超时时触发。
信号中断和 EPROTO 短轮询会打断连续计数。遇到坏帧、短帧或载荷错序后，
需重新收到有效帧才会启用快速检测。重试限流和失败回退逻辑保持不变。

持续停流时可缩短等待时间，原本能在 200 ms 后自行恢复的短暂停顿也可能触发重启。
已丢失的数据无法找回。此开关不改变 USB 固件、线程优先级或系统回写阈值。

## 测试

可移植测试不依赖 OpenCV，也不访问相机：

```sh
cmake -S tests -B tests/build -DCMAKE_BUILD_TYPE=Release
cmake --build tests/build --parallel
ctest --test-dir tests/build --output-on-failure
```

如需同时编译仅支持 macOS 的 AVFoundation 验证程序，启用以下选项。
CTest 仍然只执行离线检查，不会打开相机：

```sh
cmake -S tests -B tests/build-macos \
  -DCMAKE_BUILD_TYPE=Release \
  -DCYPERSTEREO_TEST_AVFOUNDATION=ON \
  -DLIBUSB_INCLUDE_DIR="$(brew --prefix libusb)/include/libusb-1.0" \
  -DLIBUSB_LIBRARY="$(brew --prefix libusb)/lib/libusb-1.0.dylib"
cmake --build tests/build-macos --parallel
ctest --test-dir tests/build-macos --output-on-failure
```

使用 Conda 时，改用其 CMake，并将两处 libusb 路径中的 `$(brew --prefix libusb)` 替换为
`$CYPER_DEPS_PREFIX`。实机测试需要显式运行，并确保没有其他采集进程占用相机。目前它们针对
2560x1024 的 SmartSens 四目数据流，通过注入恢复事件检查恢复与启停行为，不会修改相机
Flash 中的帧率设置：

```sh
./tests/build-macos/macos_backend_test --live
./tests/build-macos/macos_backend_test --live-stop-race
```
