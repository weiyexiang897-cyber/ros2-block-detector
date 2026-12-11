#!/usr/bin/env bash
set -e

# 一键编译并运行 ROS2 Humble 物块识别与定位节点 (Ubuntu 22.04.5 LTS)
# 用法:
#   bash run.sh                           # 默认打开 0 号摄像头
#   bash run.sh scripts/sample_blocks.png # 使用本地测试图片运行

SOURCE_ARG="${1:-0}"; [ -f "$SOURCE_ARG" ] && SOURCE_ARG="$(realpath "$SOURCE_ARG")"; [ -f "$SOURCE_ARG" ] && SOURCE_ARG="$(realpath "$SOURCE_ARG")"; [ -f "$SOURCE_ARG" ] && SOURCE_ARG="$(realpath "$SOURCE_ARG")"; [ -f "$SOURCE_ARG" ] && SOURCE_ARG="$(realpath "$SOURCE_ARG")"
PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$HOME/ros2_block_ws"

echo "[1/4] 加载 ROS2 Humble 环境..."
source /opt/ros/humble/setup.bash

echo "[2/4] 准备 colcon 工作空间: $WS_DIR"
mkdir -p "$WS_DIR/src"
ln -sfn "$PKG_DIR" "$WS_DIR/src/block_detector"

echo "[3/4] 编译 block_detector 功能包..."
cd "$WS_DIR"
colcon build --packages-select block_detector --symlink-install
source "$WS_DIR/install/setup.bash"

echo "[4/4] 启动 block_detector_node (source=$SOURCE_ARG)..."
ros2 launch block_detector block_detector.launch.py source:="$SOURCE_ARG"
