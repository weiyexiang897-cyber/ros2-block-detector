#!/usr/bin/env python3
"""ROS2 Humble node: >=60Hz red/blue/red_blue block detection & 3D localization."""
import json
import os
import threading
import time
from typing import Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from block_detector.detector_core import BlockDetectorCore


class ThreadedFrameGrabber:
    """Dedicated capture thread so camera I/O never blocks the >=60Hz ROS2 loop."""

    def __init__(self, source: str, width: int, height: int, fps: float):
        self.source = source
        self.is_static_image = False
        self.static_frame: Optional[np.ndarray] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        if os.path.isfile(source) and source.lower().endswith(
            (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        ):
            img = cv2.imread(source)
            if img is None:
                raise RuntimeError(f"Failed to read image file: {source}")
            self.is_static_image = True
            self.static_frame = img
            return

        cam_src = int(source) if source.isdigit() else source
        backend = cv2.CAP_V4L2 if isinstance(cam_src, int) else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(cam_src, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(cam_src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source}")

        if isinstance(cam_src, int):
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running and self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                # Loop video files automatically
                if not str(self.source).isdigit() and os.path.isfile(str(self.source)):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                else:
                    time.sleep(0.002)
                continue
            with self._lock:
                self._latest_frame = frame

    def get_frame(self) -> Optional[np.ndarray]:
        if self.is_static_image:
            return self.static_frame
        with self._lock:
            return self._latest_frame

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()


class BlockDetectorNode(Node):
    """Publishes block class, length, and 3D coordinates at >=60Hz."""

    def __init__(self):
        super().__init__("block_detector_node")

        # Declare parameters
        self.declare_parameter("source", "0")
        self.declare_parameter("frame_width", 640)
        self.declare_parameter("frame_height", 480)
        self.declare_parameter("target_fps", 60.0)
        self.declare_parameter("publish_debug_image", True)
        self.declare_parameter("show_window", True)

        self.declare_parameter("backend", "opencv")
        self.declare_parameter("yolo_model", "")
        self.declare_parameter("yolo_conf", 0.5)

        self.declare_parameter("camera_fx", 615.0)
        self.declare_parameter("camera_fy", 615.0)
        self.declare_parameter("camera_cx", 320.0)
        self.declare_parameter("camera_cy", 240.0)
        self.declare_parameter("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0])

        self.declare_parameter("red_size_m", 0.10)
        self.declare_parameter("blue_size_m", 0.10)
        self.declare_parameter("red_blue_size_m", 0.05)
        self.declare_parameter("min_area_px", 400)

        # Reference offset parameters (bonus requirement, dynamically updatable)
        self.declare_parameter("ref_offset_x", 0.0)
        self.declare_parameter("ref_offset_y", 0.0)
        self.declare_parameter("ref_offset_z", 0.0)
        self.declare_parameter("ref_roll_deg", 0.0)
        self.declare_parameter("ref_pitch_deg", 0.0)
        self.declare_parameter("ref_yaw_deg", 0.0)

        # HSV thresholds
        self.declare_parameter("red1_lower", [0, 110, 70])
        self.declare_parameter("red1_upper", [10, 255, 255])
        self.declare_parameter("red2_lower", [170, 110, 70])
        self.declare_parameter("red2_upper", [180, 255, 255])
        self.declare_parameter("blue_lower", [100, 110, 70])
        self.declare_parameter("blue_upper", [130, 255, 255])

        K = np.array(
            [
                [self.get_parameter("camera_fx").value, 0.0, self.get_parameter("camera_cx").value],
                [0.0, self.get_parameter("camera_fy").value, self.get_parameter("camera_cy").value],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        D = np.array(self.get_parameter("dist_coeffs").value, dtype=np.float64)
        sizes = {
            "red": float(self.get_parameter("red_size_m").value),
            "blue": float(self.get_parameter("blue_size_m").value),
            "red_blue": float(self.get_parameter("red_blue_size_m").value),
        }
        hsv_ranges = {
            "red1": (
                np.array(self.get_parameter("red1_lower").value, np.uint8),
                np.array(self.get_parameter("red1_upper").value, np.uint8),
            ),
            "red2": (
                np.array(self.get_parameter("red2_lower").value, np.uint8),
                np.array(self.get_parameter("red2_upper").value, np.uint8),
            ),
            "blue": (
                np.array(self.get_parameter("blue_lower").value, np.uint8),
                np.array(self.get_parameter("blue_upper").value, np.uint8),
            ),
        }

        self.detector = BlockDetectorCore(
            camera_matrix=K,
            dist_coeffs=D,
            block_sizes_m=sizes,
            hsv_ranges=hsv_ranges,
            min_area_px=int(self.get_parameter("min_area_px").value),
            ref_offset_m=(
                float(self.get_parameter("ref_offset_x").value),
                float(self.get_parameter("ref_offset_y").value),
                float(self.get_parameter("ref_offset_z").value),
            ),
            ref_rpy_deg=(
                float(self.get_parameter("ref_roll_deg").value),
                float(self.get_parameter("ref_pitch_deg").value),
                float(self.get_parameter("ref_yaw_deg").value),
            ),
            backend=str(self.get_parameter("backend").value),
            yolo_model_path=str(self.get_parameter("yolo_model").value),
            yolo_conf=float(self.get_parameter("yolo_conf").value),
        )

        self.add_on_set_parameters_callback(self._on_param_change)

        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pub_json = self.create_publisher(String, "/block_detections", 10)
        self.pub_poses = self.create_publisher(PoseArray, "/block_poses", 10)
        self.pub_debug = self.create_publisher(Image, "/block_detector/debug_image", qos)
        self.bridge = CvBridge()

        self.publish_debug = bool(self.get_parameter("publish_debug_image").value)
        self.show_window = bool(self.get_parameter("show_window").value)

        source = str(self.get_parameter("source").value)
        width = int(self.get_parameter("frame_width").value)
        height = int(self.get_parameter("frame_height").value)
        target_fps = float(self.get_parameter("target_fps").value)
        self.grabber = ThreadedFrameGrabber(source, width, height, target_fps)

        self._fps = 0.0
        self._last_t = time.perf_counter()
        # Run timer slightly above target_fps (e.g., 65Hz) so published topic stays >= 60Hz
        period = 1.0 / max(target_fps + 5.0, 65.0)
        self.timer = self.create_timer(period, self._tick)
        self.get_logger().info(
            f"BlockDetectorNode started | source={source} | backend={self.detector.backend} | target>={target_fps:.0f}Hz"
        )

    def _on_param_change(self, params) -> SetParametersResult:
        ox, oy, oz = self.detector.ref_offset_m.tolist()
        rr, rp, ry = self.detector.ref_rpy_deg
        for p in params:
            if p.name == "ref_offset_x":
                ox = float(p.value)
            elif p.name == "ref_offset_y":
                oy = float(p.value)
            elif p.name == "ref_offset_z":
                oz = float(p.value)
            elif p.name == "ref_roll_deg":
                rr = float(p.value)
            elif p.name == "ref_pitch_deg":
                rp = float(p.value)
            elif p.name == "ref_yaw_deg":
                ry = float(p.value)
            elif p.name == "red_size_m":
                self.detector.block_sizes_m["red"] = float(p.value)
            elif p.name == "blue_size_m":
                self.detector.block_sizes_m["blue"] = float(p.value)
            elif p.name == "red_blue_size_m":
                self.detector.block_sizes_m["red_blue"] = float(p.value)
        self.detector.set_reference_offset((ox, oy, oz), (rr, rp, ry))
        self.get_logger().info(
            f"Updated reference offset: xyz=({ox:.4f}, {oy:.4f}, {oz:.4f})m, rpy=({rr:.1f}, {rp:.1f}, {ry:.1f})deg"
        )
        return SetParametersResult(successful=True)

    def _tick(self) -> None:
        frame = self.grabber.get_frame()
        if frame is None:
            return

        now = time.perf_counter()
        dt = max(now - self._last_t, 1e-6)
        self._last_t = now
        self._fps = 0.85 * self._fps + 0.15 * (1.0 / dt) if self._fps > 0 else (1.0 / dt)

        detections = self.detector.detect(frame)
        stamp = self.get_clock().now().to_msg()

        # 1. Publish structured JSON on /block_detections
        payload = {
            "fps": round(self._fps, 1),
            "reference_offset_m": [round(v, 4) for v in self.detector.ref_offset_m.tolist()],
            "reference_rpy_deg": [round(v, 2) for v in self.detector.ref_rpy_deg],
            "count": len(detections),
            "blocks": [
                {
                    "type": d.block_type,
                    "length_m": round(d.side_length_m, 4),
                    "length_cm": round(d.side_length_m * 100.0, 2),
                    "estimated_length_cm": round(d.estimated_length_m * 100.0, 2),
                    "camera_xyz_m": [round(v, 4) for v in d.camera_xyz_m],
                    "camera_xyz_cm": [round(v * 100.0, 2) for v in d.camera_xyz_m],
                    "ref_xyz_m": [round(v, 4) for v in d.ref_xyz_m],
                    "ref_xyz_cm": [round(v * 100.0, 2) for v in d.ref_xyz_m],
                    "distance_ref_cm": round(d.distance_ref_m * 100.0, 2),
                    "confidence": round(d.confidence, 3),
                }
                for d in detections
            ],
        }
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self.pub_json.publish(msg)

        # 2. Publish PoseArray on /block_poses (in reference frame)
        pa = PoseArray()
        pa.header.stamp = stamp
        pa.header.frame_id = "camera_optical_frame"
        for d in detections:
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = d.ref_xyz_m
            pose.orientation.w = 1.0
            pa.poses.append(pose)
        self.pub_poses.publish(pa)

        # 3. Optional visualization (throttle GUI refresh to every 3rd frame so topic stays >=60Hz in VM)
        self._vis_cnt = getattr(self, "_vis_cnt", 0) + 1
        if (self.publish_debug or self.show_window) and (self._vis_cnt % 3 == 0):
            vis = self.detector.draw_overlay(frame, detections, self._fps)
            if self.publish_debug and self.pub_debug.get_subscription_count() > 0:
                img_msg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
                img_msg.header.stamp = stamp
                img_msg.header.frame_id = "camera_optical_frame"
                self.pub_debug.publish(img_msg)
            if self.show_window:
                cv2.imshow("Block Detector (>=60Hz)", vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    rclpy.shutdown()

    def destroy_node(self) -> None:
        self.grabber.stop()
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = BlockDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
