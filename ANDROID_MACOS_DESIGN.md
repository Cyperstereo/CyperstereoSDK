# Cyperstereo Android / macOS 客户端兼容设计（基于 develop11）

本文基于 `CyperstereoSDK-develop11`（HEAD `02de09a`）和配套上位机 `camera_param_tool`
（Cyperstereo View 3.0）的现状，给出在 **Android** 和 **macOS** 上运行 SDK 与客户端的设计。
目标是：不改变 FPGA / FX3 固件和 USB 协议，不影响现有 Windows / Linux 行为，新平台只新增
后端与外壳。

---

## 1. 现状结论

### 1.1 SDK 已经有一层干净的平台抽象

所有平台相关代码都在 `src/usb/uvc/uvc.h` 声明的 `cyperstereo::uvc::` 接口后面：

| 接口 | 用途 | Windows | Linux |
|---|---|---|---|
| `create_context` / `query_devices` | 枚举 | WMF | sysfs + V4L2 |
| `get_vendor_id` / `get_serial_number` / `has_frame_size` | 识别 profile | 有 | 有 |
| `xu_control_query` / `xu_control_range` | unit 3 selector 5/6/7（参数、帧率、升级、FX3 链路统计） | IKsControl | `UVCIOC_CTRL_QUERY` |
| `set_device_mode` / `start_streaming` / `stop_streaming` | 取 YUYV 原始帧，回调 `video_channel_callback` | IMFSourceReader | V4L2 mmap |

`cyperstereo_api.h` 中的 `SetStreamData()` 只需要拿到一整帧连续的
`frame_width × frame_height × 2` 字节；IMU、GNSS、时间戳、固件版本、AE 遥测全部在图像的
metadata 行中**带内传输**。因此新平台只要能拿到**未经转换的原始 YUYV 字节**，上层的解交织、
metadata 解析、ISP、录制逻辑可以原样复用。

### 1.2 现有 macOS 后端不可用

`src/usb/uvc/macosx/uvc-vvuvckit.cc` 是 MYNT-EYE SDK 的遗留代码：

- 引用 `mynteye/logger.h`、`mynteye/uvc/uvc.h`、`libuvc/libuvc.h`，命名空间是 `MYNTEYE_*`，无法编译；
- 只按设备名 `MYNT-EYE-S` 识别，不读序列号，`has_frame_size` 恒为 `false`；
- XU 控制直接返回失败，帧率切换、参数、升级都不能用；
- `samples/CMakeLists.txt` 的 `Darwin` 分支没有建 `Cyperlib`。

结论：macOS 需要**重写**后端，旧目录（含 `USBBusProber`、`VVUVCKit`、`UVC Test App`）不再使用。

### 1.3 Android 当前完全不支持

- `CMakeLists.txt` 只认 Windows / Darwin / Linux。NDK 的 `CMAKE_SYSTEM_NAME` 是 `Android`，会直接 `FATAL_ERROR`；
- Android 应用无权访问 `/dev/video*`（SELinux），V4L2 后端不可用，只能通过 `UsbManager` 拿到 usbfs 文件描述符后在用户态实现 UVC；
- NDK 同时定义 `__linux__` 和 `__ANDROID__`。`thread_priority.h` 在 `__linux__` 下调用
  `pthread_setaffinity_np` / `pthread_getaffinity_np`，bionic 没有这两个函数，**会编译失败**；
  `SCHED_FIFO` 对普通 App 也会被拒绝。

### 1.4 有利条件

- FX3 固件视频端点是 **Bulk**（`cyfxuvcdscr.c`：`CY_U3P_USB_EP_BULK`，1024 B × burst 8），
  不依赖 ISO 传输，libusb 在 Android / macOS 上处理 Bulk 都很成熟；
- ISP 已有 NEON 路径（`CYPERSTEREO_HAVE_NEON && __aarch64__`），Apple Silicon 和 Android arm64 可以直接用上；
- 客户端已经把平台相关部分隔离成三块：取流子进程 `cyper_stream`、XU 传输（Windows `xu_transport.exe` /
  Linux `linux_uvc.py`）、设备枚举。GUI（PySide6）本身跨平台。

### 1.5 带宽与供电约束

| 型号 / profile | UVC 帧尺寸 | 帧率 | USB 带宽 |
|---|---|---|---|
| MT9V034 | 752×480 YUYV | 60 | ≈ 43 MB/s |
| SC136HGS S2 | 1280×1024 | 30 | ≈ 79 MB/s |
| SC136HGS S0（四目） | 2560×1024 | 30 | ≈ 157 MB/s |
| AR0234 双目 | 1920×1080 | 30 | ≈ 124 MB/s |
| AR0234 四目 | 3840×1080 | 30 | ≈ 249 MB/s |

所有 profile 都超过 USB 2.0 Bulk 的实际吞吐（约 35–40 MB/s）。**Android 设备必须有 USB 3.x 接口**
（很多中端手机的 Type-C 只有 USB 2.0），并且手机 OTG 供电通常带不动多目模组，需要**带外部供电的
USB 3 Hub 或 Y 型线**。Mac 的 USB-C / 雷雳口没有这个问题。

---

## 2. 总体架构

```mermaid
flowchart TB
  subgraph Clients["客户端"]
    WinGUI["Windows / Linux / macOS<br/>Cyperstereo View (PySide6)"]
    AndroidApp["Android App (Kotlin)"]
  end
  subgraph Helpers["平台外壳"]
    Stream["cyper_stream 子进程<br/>(CYP1 协议, stdin 命令)"]
    XuHelper["xu_transport<br/>(READY / hex 行协议)"]
    JNI["libcyperstereo_jni.so<br/>(JNI + Kotlin API)"]
  end
  subgraph Core["SDK 核心（不改）"]
    Api["cyperstereo_api.h<br/>SelectProfile / SetStreamData / ISP / 录制"]
    Ctrl["camera_frame_rate.h 等 XU 协议"]
  end
  subgraph Backends["uvc:: 后端（按平台选择）"]
    WMF["win/uvc-wmf.cc"]
    V4L2["linux/uvc-v4l2.cc"]
    AVF["macos/uvc-avfoundation.mm（新）"]
    LIBUSB["libusb/uvc-libusb.cc（新）"]
  end
  WinGUI --> Stream & XuHelper
  AndroidApp --> JNI
  Stream --> Api
  JNI --> Api
  Api --> Backends
  Ctrl --> Backends
  XuHelper --> LIBUSB
```

后端选择：

| 平台 | 取流 | XU 控制 | 序列号 / 枚举 |
|---|---|---|---|
| Windows | WMF（不变） | IKsControl（不变） | 不变 |
| Linux | V4L2（不变）；可选 libusb 用于对比测试 | V4L2（不变） | 不变 |
| macOS | **AVFoundation**（默认，无需 root） | **libusb 控制传输**（不 claim 接口） | IORegistry + AVCaptureDevice |
| macOS 诊断模式 | libusb 全接管（需 `sudo` 解绑系统 UVC 驱动） | libusb | libusb |
| Android | **libusb + 自实现 UVC 收帧**（包装 `UsbDeviceConnection` 的 fd） | libusb | Java `UsbManager` 传入 |

关键决策：**新写一个通用的 `uvc-libusb.cc` 后端**，Android 用它取流和控制，macOS 用它的控制部分，
Linux 桌面也能编译它。这样最难的用户态 UVC 收帧代码可以先在手头的 Linux / RK 板子上与 V4L2
逐帧对比调通，再上手机，不必一开始就在 Android 上调试。

---

## 3. SDK 层改动

### 3.1 CMake：显式后端选项

`samples/CMakeLists.txt`（以及 `ros*/` 若需要）改为：

```cmake
set(CYPERSTEREO_UVC_BACKEND "auto" CACHE STRING "auto|wmf|v4l2|avfoundation|libusb")
# auto: Windows->wmf, Linux->v4l2, Darwin->avfoundation, Android->libusb
```

- `Cyperlib` 源文件按后端选择；`avfoundation` 额外编译 `uvc-libusb.cc` 中的控制部分并链接
  `AVFoundation`、`CoreMedia`、`CoreVideo`、`IOKit`、`CoreFoundation`、`libusb-1.0`；
- `Android` 不再 `FATAL_ERROR`，`CYPERSTEREO_WITH_LIVOX` 在 Android 默认 `OFF`，样例程序不在 Android 上构建；
- `TARGET_BOARD` 增加：
  - `apple-m1`：`-mcpu=apple-m1`（发行包基线，不用 `-mcpu=native`）；
  - `android-arm64`：`-march=armv8-a+simd`（与 `generic` 相同，单独列出便于以后加 `+dotprod`）。
- macOS 通用二进制（universal2）**分别构建** arm64 和 x86_64 再 `lipo` 合并。当前脚本按
  `CMAKE_SYSTEM_PROCESSOR` 选一组 ISA 参数，若直接设 `CMAKE_OSX_ARCHITECTURES="arm64;x86_64"`
  会把同一组参数用到两个切片上。

### 3.2 `uvc.h` 的最小扩展

现有接口全部保留。仅新增（只在 libusb 后端实现，其余后端不声明）：

```cpp
#if defined(CYPERSTEREO_UVC_LIBUSB)
// Android: wrap a usbfs fd obtained from UsbDeviceConnection.getFileDescriptor().
// The fd stays owned by the Java side and must outlive the device.
std::shared_ptr<device> open_device_from_fd(std::shared_ptr<context> ctx,
                                            intptr_t sys_fd);
#endif
```

`cyperstereo_api.h` 中 `FindCyperstereoDevices()` 在多台设备时会用 `std::cin` 交互选择，GUI 和
Android 都不能用。新增一个非交互版本（`cyper_stream` 现有 `--serial` 也可以复用它）：

```cpp
bool FindCyperstereoDeviceBySerial(const std::string &serial,
                                   std::shared_ptr<uvc::device> &out);
```

### 3.3 `thread_priority.h` 可移植性修正

| 平台 | 处理 |
|---|---|
| Android | `#if defined(__linux__) && !defined(__ANDROID__)` 隔离 `pthread_*affinity_np`；Android 改用 `sched_setaffinity(gettid(), ...)`；不用 `SCHED_FIFO`，改为 `setpriority(PRIO_PROCESS, gettid(), -8)`（相当于 `THREAD_PRIORITY_URGENT_DISPLAY`），失败只打印一次 |
| macOS | 非 Linux 分支目前是空操作；增加 `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)`；不做 CPU 绑定（macOS 不支持） |

`cyperstereo_api.h:2189` 的 `pthread_setschedparam(..., SCHED_OTHER, ...)` 在 Android 可以保留（bionic 有此函数）。

### 3.4 新后端一：`src/usb/uvc/libusb/uvc-libusb.cc`

依赖 libusb ≥ 1.0.27（LGPL-2.1，以动态库形式随包发布）。

**打开设备**

- 桌面：`libusb_get_device_list`，按 VID `0x04B4`、PID `0x00F8/0x00F9` 过滤；
- Android：`libusb_set_option(nullptr, LIBUSB_OPTION_NO_DEVICE_DISCOVERY)` 后
  `libusb_wrap_sys_device(ctx, fd, &handle)`；
- 解析配置描述符：VideoControl 接口（class 0x0E / subclass 1）、VideoStreaming 接口（subclass 2）、
  Uncompressed Format（YUY2 GUID）与各 Frame 描述符（宽、高、帧间隔）。`has_frame_size()` 直接查这张表，
  不需要打开流，`SelectProfile()` 的逻辑不变；
- 序列号：`libusb_get_string_descriptor_ascii(iSerialNumber)`。

**开流（`set_device_mode` + `start_streaming`）**

1. 按宽高和 YUY2 找到 `bFormatIndex` / `bFrameIndex`，按 fps 选最接近的 `dwFrameInterval`；
2. `SET_CUR VS_PROBE_CONTROL` → `GET_CUR VS_PROBE_CONTROL`（长度按 `bcdUVC`：1.0 为 26 字节，1.1 为 34 字节，1.5 为 48 字节）
   → `SET_CUR VS_COMMIT_CONTROL`，记录 `dwMaxVideoFrameSize` 和 `dwMaxPayloadTransferSize`；
3. `claim` VS 接口（`libusb_set_auto_detach_kernel_driver(handle, 1)`；Android 上会把内核 uvcvideo 解绑），alt setting 0（Bulk）；
4. 提交 N 个异步 Bulk IN 传输，每个长度 = `dwMaxPayloadTransferSize`，一次完成对应一个 UVC payload；
   N 取 32–64，**总在途内存 < 16 MB**（Linux / Android 的 `usbfs_memory_mb` 默认 16 MB，Android 无 root 改不了）；
5. 单独的事件线程跑 `libusb_handle_events_timeout_completed`，用 `ThreadRole::kPoll` 提优先级。

**组帧**

- 解析 payload 头：`bHeaderLength`、`FID`（bit0）、`EOF`（bit1）、`ERR`（bit6）；
- 数据拷入帧缓冲；遇到 `EOF` 或 `FID` 翻转时结束一帧：
  - 字节数 == `frame_width × frame_height × 2` 且无 `ERR` → 调用 `callback(buffer, continuation)`；
  - 否则计入 short / error 计数并丢弃，日志格式与 `uvc-wmf.cc` 的传输完整性检查保持一致，方便对比；
- 帧缓冲用 3–4 个的池，`continuation()` 归还缓冲，和 WMF / V4L2 的回调语义一致。
  错位帧由上层 metadata marker 校验兜底（`SetStreamData` 已有 `BAD FRAME skipped` 逻辑）。

**XU / PU 控制**

```text
SET: bmRequestType 0x21, bRequest 0x01 (SET_CUR)
GET: bmRequestType 0xA1, bRequest 0x81/0x82/0x83/0x84/0x85/0x86 (CUR/MIN/MAX/RES/LEN/INFO), 0x87 (DEF)
wValue = selector << 8, wIndex = (unit << 8) | vc_interface_number   // unit = 3
```

这样 `camera_frame_rate.h`、参数读写、FPGA / FX3 升级、FX3 链路统计（V4L2 后端的
`poll_fx3_link_stats` 可以按需移植）都能工作。`FindXu()` 中只有 `_WIN32` 需要探测节点，其余平台直接返回 unit 3，无需修改。

**恢复**

- `LIBUSB_ERROR_NO_DEVICE` → 停流，上报“设备已断开”；
- 连续超时 / `STALL` → `libusb_clear_halt`，重新 probe/commit 并重启流，策略参照 V4L2 后端的重启逻辑；
- 与 Linux 规则一致：写类 XU 命令（擦写、编程）**失败不自动重试**。

### 3.5 新后端二：`src/usb/uvc/macos/uvc-avfoundation.mm`

**枚举与识别**

- `AVCaptureDeviceDiscoverySession`：macOS 14+ 用 `AVCaptureDeviceTypeExternal`，更早版本用 `AVCaptureDeviceTypeExternalUnknown`；
- UVC 设备的 `uniqueID` 形如 `0x<locationID><VID 4 位><PID 4 位>`，解析出 VID/PID 并过滤 `0x04B4`；
- 用 `locationID` 在 IORegistry 中找到对应 USB 设备，读 `USB Serial Number`，不需要打开设备；
- `has_frame_size()`：遍历 `device.formats`，比较 `CMVideoFormatDescriptionGetDimensions` 与媒体子类型。

**取流**

- `lockForConfiguration` 后设置与宽高匹配的 `activeFormat`，`activeVideoMin/MaxFrameDuration = 1/fps`；
- `AVCaptureVideoDataOutput.videoSettings` 指定 `kCVPixelFormatType_422YpCbCr8_yuvs`
  （CoreVideo 中的 YUY2，字节序 Y0 U Y1 V）。**不能用 `2vuy`（UYVY）**：那会让系统做字节交换，
  导致 C1/C2 平面对调、metadata 行解析失败；
- 回调在专用串行队列（QoS `USER_INTERACTIVE`）上执行：`CVPixelBufferLockBaseAddress(readOnly)`；
  `bytesPerRow == width*2` 时零拷贝直接把指针交给 `callback`，在 `continuation` 中解锁并释放 sample buffer；
  有行填充时按行拷到连续缓冲；
- 首帧做一次自检：metadata 版本号与 `SelectProfile()` 的期望不一致时报“系统做了像素格式转换”，
  不静默接受。

**XU 控制**

AVFoundation 不提供 XU 接口。复用 `uvc-libusb.cc` 的控制路径：`libusb_open` 后只发默认端点上的
控制传输，**不 claim 视频接口**，与系统 UVC 驱动共存。macOS 上 libusb 打开时若拿不到独占访问，
仍可以在默认端点上发控制请求；这一点要在 Apple Silicon + 当前 macOS 版本上实机验证（见第 7 节）。
备选方案是直接用 IOKit 的 `IOUSBDeviceInterface::DeviceRequest`。

**诊断模式**

`CYPERSTEREO_UVC_BACKEND=libusb` 在 macOS 上也能编译：接管整个设备，可以拿到 short frame /
`ERR` 位等传输层统计。macOS 12 起解绑系统 UVC 驱动需要 root，因此只作为工程诊断工具，不进发行包。

---

## 4. macOS 客户端（复用 Cyperstereo View）

PySide6 界面原生支持 macOS，大部分代码可以直接复用。需要的改动：

1. **`cyper_stream`**：用新后端编译 macOS 版（arm64 + x86_64 → universal2）。`cyper_stream.cc` 中的
   `#ifdef _WIN32`（`_setmode` 等）分支已有 POSIX 的 else 分支，预计不需要改；
2. **`xu_transport`**：新增 `xu_transport_libusb.cc`，命令行和行协议与 Windows 版完全一致
   （`--list` / `--list-json` / `--device-link` / `--serial-link`，启动后输出 `READY`，
   stdin 每行一条 hex 命令）。设备地址用 `mac:<locationID>`；
3. **`fpga_upgrade.py`**：`list_devices()` 和 `Transport.__init__()` 增加 `sys.platform == 'darwin'` 分支，
   走与 `win:` 相同的子进程路径；去掉 `Supported platforms: Windows / Linux` 的限制；
4. **`cyperstereo_gui.py`**：检查第 2869 行附近 `sys.platform == 'win32'` 的分支，补 darwin 处理
   （字体、文件管理器打开目录用 `open`）；
5. **打包**：PyInstaller 生成 `.app`，`Info.plist` 加 `NSCameraUsageDescription`；
   启用 Hardened Runtime，entitlements 加 `com.apple.security.device.camera`
   （如启用 App Sandbox，还要 `com.apple.security.device.usb`）；Developer ID 签名并公证，
   否则 Gatekeeper 会拦截；
6. **说明文档**：`使用说明.txt` 增加 macOS 一节（首次运行授权摄像头、推荐的 USB 口）。

“取流时参数命令经由 `cyper_stream` 转发（`HelperTransport`）”的规则保持不变。macOS 上 AVFoundation
与 libusb 控制传输虽然可以同时存在，但为了与其他平台行为一致，不额外放开。

---

## 5. Android 客户端

### 5.1 工程结构

```text
android/
  cyperstereo-sdk/            AAR 模块
    src/main/cpp/
      CMakeLists.txt          引用 ../../../../src 的 SDK 源码 + libusb + OpenCV Android SDK
      jni_bridge.cc           JNI：open(fd) / start / stop / preview / record / xu
    src/main/java/.../CyperCamera.kt   Kotlin API
  app/                        Kotlin 应用
    res/xml/device_filter.xml VID 1204 (0x04B4), PID 248/249 (0x00F8/0x00F9)
```

- ABI 只发 `arm64-v8a`（NEON 路径要求 `__aarch64__`）；
- `minSdk 26`（需要 `AHardwareBuffer`；`libusb_wrap_sys_device` 本身要求 Android 7+）；
- OpenCV 用官方 Android SDK 4.x。SDK 使用的 `cv::Mat::u->refcount` 和 `CV_XADD` 在 4.x 中仍然存在，
  Linux 构建也已经在用 opencv4。

### 5.2 连接流程

1. `AndroidManifest` 声明 `USB_DEVICE_ATTACHED` intent-filter + `device_filter.xml`，插入相机时可以直接拉起 App；
2. 申请 `CAMERA` 运行时权限：Android 10 起访问 USB Video Class 设备必须持有它；
3. `UsbManager.requestPermission` → `openDevice` → `connection.fileDescriptor` 传给
   `nativeOpen(fd, serial)`；
4. native 层用 `open_device_from_fd()` → `SelectProfile(serial, device)` → `set_device_mode` → `start_streaming`，
   之后与桌面完全相同；
5. 监听 `USB_DEVICE_DETACHED`：先停 native 流，再 `connection.close()`。fd 的所有权始终在 Java 侧。

### 5.3 功能与数据通路

| 功能 | 实现 |
|---|---|
| 预览 | native：`SetStreamData` → NEON 快速 ISP → 按 `preview fps max_width` 限流降采样（默认 15 fps，宽 ≤ 1280）→ RGBA 写入 `ANativeWindow`（`SurfaceView`）；2/3/4/6 宫格与点击放大对应 `cyper_stream` 的 `zoom` 命令 |
| 拍照 / 录制 | 复用 `save_image_imu` 的目录结构（`cam1..6/`、`imu/`、`gnss/`），写入 App 专属目录，通过 SAF / 分享导出。录制走前台服务（`foregroundServiceType="camera"`），熄屏时不中断 |
| IMU / GNSS / 温度 / 曝光 | 直接读 `FrameStreamData` 字段，经 JNI 以结构体数组批量回调，不逐字段跨 JNI |
| 帧率测量 | 对应 `measure N` |
| 参数读写（最大曝光、最大增益） | XU selector 5，协议逻辑见 5.4 |
| 帧率切换 | `camera_frame_rate.h` 直接可用 |
| 固件升级 | 第二阶段再做，见 5.4 |

性能：四目 AR0234 全分辨率全 ISP 在手机上会触发温控降频。默认只对预览缩略图跑 ISP，录制保存原始
Bayer；全分辨率 ISP 作为可选项。

### 5.4 控制协议的复用

桌面端的参数与升级逻辑在 Python 中（`camera_param.py`、`fpga_upgrade.py`、`fx3_upgrade.py`），
Android 无法直接运行。方案：

- 新建 C++ 库 `src/control/`：包格式、CRC16-CCITT-FALSE、参数读写、FPGA V2 升级状态机、
  FX3 selector 7 升级状态机，全部只依赖一个抽象的 `XuTransport`；
- 用现有 Python 单元测试（`test_camera_param.py`、`test_fpga_upgrade.py`、`test_fx3_upgrade.py`）的内存
  Flash 模型导出 golden 向量，C++ 实现必须逐字节一致；
- 第一阶段 Android 只开放参数读写；升级需要额外确认电量 > 50%、外部供电、屏幕常亮，
  并沿用“擦写失败不自动重试、不可取消”的规则；
- 桌面端暂不替换 Python 实现，等 C++ 库稳定后再考虑统一。

---

## 6. 分阶段计划与验收

| 阶段 | 内容 | 验收标准 |
|---|---|---|
| P0 SDK 可移植性 | CMake 后端选项、`thread_priority.h` 修正、`FindCyperstereoDeviceBySerial`、NDK 与 macOS 编译通过 | Windows / Linux 行为不变（现有样例对比）；NDK arm64 和 macOS arm64/x86_64 都能编译 `Cyperlib` |
| P1 libusb 后端（Linux 上调） | `uvc-libusb.cc` 取流 + XU；在 x86 Linux 与 RK3588 上用 `CYPERSTEREO_UVC_BACKEND=libusb` 与 V4L2 对比 | 每个 profile 连续 10 分钟：帧率偏差 ≤ 1%，`meta-bad` 比例不高于 V4L2 基线，稳态无 short frame；XU 读写结果与 Windows 一致；帧率切换可用 |
| P2 macOS | AVFoundation 后端、libusb 控制、`xu_transport` mac 版、GUI darwin 分支、签名公证 `.app` | Apple Silicon 与 Intel Mac 上预览、拍照、录制、参数读写、FPGA/FX3 检查连接全部通过；首帧 metadata 自检通过 |
| P3 Android MVP | AAR + App：连接、预览、拍照、录制、IMU/GNSS、参数读写 | 至少 2 款 USB 3 手机/平板 + 1 块 Android 开发板，带供电 Hub 连续录制 10 分钟不丢帧（以 metadata 时间戳连续性判定） |
| P4 Android 升级 | `src/control/` C++ 协议库 + 升级界面 | golden 向量 100% 一致；实机完成 FPGA 和 FX3 升级各 3 次 |

P0、P1 不需要新硬件，可以立即开始；P1 完成后 Android 的主要技术风险就基本排除了。

---

## 7. 需要实机验证的风险

1. **macOS 控制传输与系统驱动共存**：在 Apple Silicon、macOS 14/15 上确认 libusb（或 IOKit `DeviceRequest`）
   不独占打开时 XU GET/SET 可用，并且不影响正在进行的 AVFoundation 流；
2. **macOS 像素格式**：确认 `yuvs` 输出确实是原始字节直通、没有缩放或色彩处理；非标准尺寸
   （2560×1024、3840×1080）能出现在 `device.formats` 中；
3. **AVFoundation 静默丢帧**：系统驱动不报告 short frame。依靠 metadata 时间戳连续性统计丢帧，并在 UI 中显示；
4. **Android 厂商内核**：部分 ROM 的 usbfs 有更小的内存上限或不支持 `USBDEVFS_DISCONNECT`；
   个别设备的 External Camera HAL 会先占用 UVC 设备，需要 `claim` 时强制解绑；
5. **手机 USB 3 与供电**：USB 2.0 口一律提示“不支持”（读取 `libusb_get_device_speed`），
   不尝试降帧凑合；
6. **温控**：长时间四目全分辨率 ISP 会降频，录制模式默认只存原始数据。

---

## 8. 涉及文件一览

新增：

- `src/usb/uvc/libusb/uvc-libusb.cc`、`src/usb/uvc/libusb/uvc_descriptors.h`
- `src/usb/uvc/macos/uvc-avfoundation.mm`、`src/usb/uvc/macos/iokit_usb_info.{h,mm}`
- `src/control/`（P4）
- `android/`（P3）
- `camera_param_tool/xu_transport_libusb.cc`（P2）

修改：

- `samples/CMakeLists.txt`：后端选项、Android / Darwin 分支、`TARGET_BOARD` 新值
- `src/usb/uvc/uvc.h`：`open_device_from_fd`（仅 libusb）
- `src/usb/uvc/thread_priority.h`：Android / macOS 分支
- `src/usb/uvc/cyperstereo_api.h`：`FindCyperstereoDeviceBySerial`
- `camera_param_tool/fpga_upgrade.py`、`cyperstereo_gui.py`、打包脚本、`使用说明.txt`

删除（P2 完成后）：

- `src/usb/uvc/macosx/` 整个旧目录（MYNT-EYE 遗留，无法编译）

---

## 9. 实现状态

实际落地的文件与上表略有出入：描述符解析在 `libusb/uvc_libusb_common.h`；macOS 的 IORegistry 读序列号
合并进了 `uvc-avfoundation.mm`；`FindCyperstereoDeviceBySerial` 放在新头文件 `device_select.h`，
`cyperstereo_api.h` 未改。

| 阶段 | 已完成 | 已验证 | 未验证 |
|---|---|---|---|
| P0 | `cmake/CyperstereoUvcBackend.cmake`、`thread_priority.h`、`uvc.h`、`device_select.h`、`samples/CMakeLists.txt` | Windows 下 `Cyperlib`、`cyper_stream`、`session_probe` 用新模块编译通过；`cyper_stream --list` 正常枚举相机 | NDK、macOS 编译 |
| P1 | `libusb/uvc-libusb.cc` | g++ `-Wall -Wextra` 编译无告警；描述符解析对真实相机核对过 | 实机取流（Linux/RK 上 `-DCYPERSTEREO_UVC_BACKEND=libusb` 对比 V4L2） |
| P2 | `macos/uvc-avfoundation.mm`、`xu_transport_libusb.cc`、客户端 darwin 分支（`fpga_upgrade.py`、`fx3_serial.py`、`calib.py`、`calib_openmvis.py`、`cyperstereo_cli.py`）、`stream/CMakeLists.txt`、`macos/build_macos.sh`、`README_MACOS.md` | Windows 下客户端单元测试 114 项通过；`xu_transport_libusb` 在 Windows 编译运行 | `.mm` 未编译；未上 Mac 实机 |
| P3 | `android/`：`cyper_session.{h,cc}`（平台无关的取流/ISP/预览/拍照/录制）、`jni_bridge.cc`、`CyperCamera.kt`、示例 App（`CameraHolder` + 前台服务 `RecordingService`）、Gradle 工程、`android/tools/session_probe` | `session_probe` 在 Windows（WMF 后端）实测 PASS。A000008（AR0234 四目，3840×1080@30）：10 s 约 30 fps、丢帧 0、meta-bad 0、IMU 800 Hz、4 路预览与拍照，拍照各路亮度与 `cyper_stream` 同场景一致。S200127（SC136 双目）录制：SDK 默认节奏 jpg 4 s 58 组全部写盘；5 Hz png/jpg 每 4 s 18～20 组、丢弃 0；`imu.csv` 行数与计数一致。`jni_bridge.cc` 语法检查通过 | NDK/Gradle 构建；Android 上的 libusb 取流；六目半幅布局；手机上 10 分钟录制 |
| P4 | 不做：Android SDK 范围已收窄为采集 + 录制，参数读写、帧率切换和升级仍只在桌面客户端提供 | — | — |

范围调整：Android SDK 只提供采集（预览、IMU/GNSS/温度/曝光、拍照）和录制，已去掉 XU 访问和帧率接口，
5.3 表中的“参数读写”“帧率切换”“固件升级”与 5.4 不再适用于 Android。录制与 `cyper_stream` 一致：
每组先跑 SDK ISP 再存 png/jpg（不是 5.3 末尾设想的原始 Bayer），目录结构 `camN/<ts×10000>.<ext>`、
`imu/imu.csv`、`gnss/gnss.csv`。
