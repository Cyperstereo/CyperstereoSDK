# Cyperstereo iPad USB 直连测试版

工程面向 iPadOS 17 及以上的 USB-C iPad。支持 SC136HGS 1280×1024 和 AR0234 1920×1080、1600×1200 数据布局。每次连接一台设备。预览按 2×2 Bayer 单元显示半分辨率彩色图，每秒最多刷新 8 次。采集与保存独立于预览刷新率。此版不包含桌面完整 ISP、六图、MT9V034、异步 XU IMU、参数写入或升级。

## 安装和测试

1. 在 Mac 上解压完整工程，使用含 iPad 对应 SDK 的 Xcode 15 或更新版本打开 ios/Cyperstereo.xcodeproj。项目只依赖系统框架和随包提供的 SDK 头文件。
2. 选择 Cyperstereo target，在 Signing & Capabilities 选择自己的 Team 和唯一的 Bundle Identifier。将 iPad 接到 Mac，按系统提示信任设备、启用开发者模式，选择该 iPad 并按 ⌘R 安装。
3. 安装后断开 Mac，使用支持高速数据的 USB-C 线连接相机，必要时使用带供电的 USB 3 集线器。从机需要外触发。重新打开应用，选择相机数量，点 Capture 并允许相机访问。
4. 四目按 C1、C2、C4、C3 显示。自动模式依据传输宽度选择双目或四目。S1 和 A3 选单目或三目。A300001 若实际为四目固件，选自动或四目。六图共用四目传输尺寸，不能自动区分，请勿使用六图固件。
5. 首次先录制几秒。四目 1920×1080 在 30 Hz 下，每秒原始数据约 249 MB。保存过慢时系统可能丢帧，拒收数只统计进入解码器的无效帧。

## USB 诊断

使用 AVFoundation 外接设备接口。仅接受原生 yuvs 或 2vuy，需保持传感器每个字节和末行元数据。iPadOS 可能只提供 NV12 或其他经过转换的格式，此时应用无法解码。若未出图，请记录设备名称、分辨率、格式和错误提示。没有帧时检查 USB 带宽、供电和外触发。metadata-marker 表示帧尾标记不匹配，timestamp-nonmonotonic 表示时间戳未递增。断电重连后重新点 Capture。

## 保存

收到有效帧后点击 Save 开始连续保存，再点一次停止。应用进入后台会停止采集。打开系统“文件”中的 Cyperstereo 目录，每次录制生成独立的 capture-UUID 子目录。

| 文件 | 内容 |
|---|---|
| cam1 至 cam4 下的 PGM | 原分辨率 8 位 Bayer。四目为 C1、C2、C4、C3，三目取前三路。前两路末行用同相位行修补，旧 AR0234 前两路按方向标记旋转 |
| frames.csv | 写完的图像组索引，文件名为设备时间纳秒，时间基准精度为 100 μs |
| imu/imu.csv | 与 save_image_imu 一致的设备秒、角速度 XYZ（rad/s）、加速度 XYZ（m/s²） |
| pps_sensor_time.csv | 图像与 IMU 样本的 PPS 纳秒和状态。连续三帧确认后才有效，缺失时留空。判断授时还需检查 synced 和 locked |

PGM 在普通查看器中显示为灰度马赛克。需要彩色图时按 SDK 的 SelectDeliveredPlaneBayer 和 frames.csv 中的硬件、软件版本、方向标记解码。存储中断时以 frames.csv 完成索引为准。

## 无相机回归

~~~sh
cmake -S ios -B tests/build-ios
cmake --build tests/build-ios --config Release
ctest --test-dir tests/build-ios -C Release --output-on-failure
~~~
