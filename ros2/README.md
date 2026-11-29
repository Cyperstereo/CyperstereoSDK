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


