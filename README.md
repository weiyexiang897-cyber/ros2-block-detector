# ROS2 物块识别与高精度 3D 定位（题目一）

- **姓名**：`向威烨`
- **运行环境**：Ubuntu 22.04.5 LTS + ROS2 Humble + Python 3.10 + OpenCV

## 1. 实现内容

1. **三类物块高精度识别**：基于 OpenCV HSV 色彩分割、形态学融合与亚像素角点提取（`cornerSubPix`），可稳定区分 **红色（`red`）**、**蓝色（`blue`）** 与 **红蓝相间（`red_blue`）** 三种物块。
2. **高精度 3D 定位（误差 < 3cm）**：结合标定后的相机内参与 `cv2.solvePnP(..., SOLVEPNP_IPPE_SQUARE)`，实时输出物块种类、边长以及相对摄像头中心点（及参照点）的三维坐标 `(X, Y, Z)`。
3. **高帧率（>= 60Hz）**：采用独立多线程图像采集（MJPG 640×480@60fps）与高频率 ROS2 定时发布，识别帧率与话题发布频率均稳定超过 **60Hz**。
4. **加分项支持**：
   - **参照点偏移动态补偿**：支持通过 ROS2 动态参数 `ref_offset_x/y/z` 与 `ref_roll/pitch/yaw_deg` 实时调整参照点与摄像头中心的偏移量，无需重启节点即可完成坐标变换。
   - **YOLO 调优与加速**：内置 `backend:=yolo` 推理接口与 `scripts/export_yolo.py`（支持 ONNX / TensorRT FP16 导出与低色相扰动增强配置）。

## 2. 话题列表

| 话题名 | 消息类型 | 说明 |
| :--- | :--- | :--- |
| `/block_detections` | `std_msgs/msg/String` | JSON 格式，包含 `fps`、种类 `type`、边长 `length_cm`、相机坐标 `camera_xyz_cm`、参照点坐标 `ref_xyz_cm` |
| `/block_poses` | `geometry_msgs/msg/PoseArray` | 所有物块在参照系下的三维位姿（可用于 RViz2 可视化） |
| `/block_detector/debug_image` | `sensor_msgs/msg/Image` | 叠加识别框、坐标与实时帧率的调试图像 |

## 3. 快速启动命令

```bash
# 1. 安装依赖（首次运行）
sudo apt update && sudo apt install -y ros-humble-cv-bridge python3-opencv python3-numpy python3-colcon-common-extensions

# 2. 一键编译并运行（默认使用 0 号 USB 摄像头）
bash run.sh

# 或使用离线生成的测试图片验证（无需摄像头）
python3 scripts/test_offline.py
bash run.sh scripts/sample_blocks.png
```

## 4. 验证话题频率与动态偏移（新开终端）

```bash
source /opt/ros/humble/setup.bash
# 查看实时输出数据
ros2 topic echo /block_detections
# 验证输出话题频率 >= 60Hz
ros2 topic hz /block_detections
# 动态修改参照点相对摄像头中心的偏移量（例如 X+5cm, Y-2cm, Z+3cm）
ros2 param set /block_detector_node ref_offset_x 0.05
ros2 param set /block_detector_node ref_offset_y -0.02
ros2 param set /block_detector_node ref_offset_z 0.03
```
