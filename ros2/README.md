#ROS2 Build and Run 
```
cd ~/CyperstereoSDK/ros2
source /opt/ros/humble/setup.sh
colcon build --symlink-install
source install/setup.sh
ros2 run data_cap capture_image_imu
```

安装 Livox-SDK2 后，同一节点发布 Mid-360：`/lidar/points`（`sensor_msgs/PointCloud2`，坐标系 `lidar`，字段 `x y z intensity tag timestamp`）和 `/lidar/imu`（坐标系 `lidar_imu`，加速度 m/s²）。时间戳与图像、`/imu0` 同为相机时间。默认不保存；需要落盘时：

```
ros2 run data_cap capture_image_imu --ros-args -p save_lidar:=true
```

未找到 SDK 时节点照常编译，雷达话题没有数据。见仓库根目录 README 的 Livox Mid-360 一节。

## PPS 传感器时间

```bash
ros2 run data_cap capture_image_imu --ros-args -p pps_csv:=/tmp/pps_sensor_time.csv
```

省略参数时不写 CSV。有效的图像组与 IMU 样本会分别发布到 `/pps_sensor_time/image`、`/pps_sensor_time/imu`（`sensor_msgs/msg/TimeReference`），可随原话题录包。`header.stamp` 保持原图像或 IMU 设备时间，`time_ref` 为对应 PPS 时间。`source` 的后缀 `unsynced`、`synced`、`locked` 分别表示未对时、已对时但未锁定、已对时并锁定。无有效时间时不发布对应消息，CSV 仍记录 `valid=0`。
ROS 2 时间字段的秒数超过有符号 32 位范围时仅写入已启用的 CSV。
