"""Core OpenCV / optional YOLO block detection + IPPE_SQUARE 3D localization."""
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class BlockDetection:
    """Single detected block with 3D coordinates in camera and reference frames."""
    block_type: str                 # "red", "blue", "red_blue"
    side_length_m: float            # Known physical side length (meters)
    estimated_length_m: float       # Optically estimated side length from Z (meters)
    camera_xyz_m: Tuple[float, float, float]   # (X, Y, Z) in camera optical frame (m)
    ref_xyz_m: Tuple[float, float, float]      # (X, Y, Z) in shifted reference frame (m)
    distance_cam_m: float
    distance_ref_m: float
    corners_px: np.ndarray          # (4, 2) float32 ordered TL, TR, BR, BL
    bbox_xywh: Tuple[int, int, int, int]
    confidence: float


def order_quad_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points consistently as [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def euler_deg_to_rot_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Build 3x3 rotation matrix from ZYX Euler angles (degrees)."""
    rx, ry, rz = map(math.radians, (roll_deg, pitch_deg, yaw_deg))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


class BlockDetectorCore:
    """High-speed (>=60Hz) detector and PnP 3D localizer for red/blue/red_blue blocks."""

    def __init__(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        block_sizes_m: Dict[str, float],
        hsv_ranges: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
        min_area_px: int = 400,
        ref_offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        ref_rpy_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        backend: str = "opencv",
        yolo_model_path: str = "",
        yolo_conf: float = 0.5,
    ):
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        self.block_sizes_m = dict(block_sizes_m)
        self.min_area_px = int(min_area_px)
        self.backend = backend.lower()
        self.yolo_conf = float(yolo_conf)
        self.yolo_model = None

        if hsv_ranges is None:
            self.hsv_ranges = {
                "red1": (np.array([0, 110, 70], np.uint8), np.array([10, 255, 255], np.uint8)),
                "red2": (np.array([170, 110, 70], np.uint8), np.array([180, 255, 255], np.uint8)),
                "blue": (np.array([100, 110, 70], np.uint8), np.array([130, 255, 255], np.uint8)),
            }
        else:
            self.hsv_ranges = hsv_ranges

        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        self.set_reference_offset(ref_offset_m, ref_rpy_deg)
        self._ema_xyz = {}
        self._ema_alpha = 0.35

        if self.backend == "yolo" and yolo_model_path:
            from ultralytics import YOLO  # Lazy import so OpenCV-only mode needs no torch
            self.yolo_model = YOLO(yolo_model_path)

    def set_reference_offset(
        self,
        offset_m: Tuple[float, float, float],
        rpy_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Update reference point offset dynamically (bonus requirement)."""
        self.ref_offset_m = np.asarray(offset_m, dtype=np.float64).reshape(3)
        self.ref_rpy_deg = tuple(float(v) for v in rpy_deg)
        self.ref_rot = euler_deg_to_rot_matrix(*self.ref_rpy_deg)

    def _transform_to_ref(self, cam_xyz: np.ndarray) -> np.ndarray:
        return self.ref_rot @ cam_xyz + self.ref_offset_m

    def _solve_square_pnp(
        self, corners_px: np.ndarray, side_length_m: float
    ) -> Tuple[np.ndarray, float]:
        """Solve 3D center position of a square face using IPPE_SQUARE."""
        half = side_length_m * 0.5
        # OpenCV SOLVEPNP_IPPE_SQUARE requires corners ordered TL(-h,+h), TR(+h,+h), BR(+h,-h), BL(-h,-h)
        obj_pts = np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float64,
        )
        img_pts = corners_px.astype(np.float64).reshape(4, 1, 2)
        ok, _, tvec = cv2.solvePnP(
            obj_pts,
            img_pts,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if (not ok) or float(tvec[2, 0]) <= 0.01:
            # Fallback to pinhole depth approximation if PnP fails
            edge_px = float(
                np.mean(
                    [
                        np.linalg.norm(corners_px[1] - corners_px[0]),
                        np.linalg.norm(corners_px[2] - corners_px[1]),
                        np.linalg.norm(corners_px[3] - corners_px[2]),
                        np.linalg.norm(corners_px[0] - corners_px[3]),
                    ]
                )
            )
            f_avg = 0.5 * (self.camera_matrix[0, 0] + self.camera_matrix[1, 1])
            z = (side_length_m * f_avg) / max(edge_px, 1e-6)
            cx_px, cy_px = corners_px.mean(axis=0)
            x = (cx_px - self.camera_matrix[0, 2]) * z / self.camera_matrix[0, 0]
            y = (cy_px - self.camera_matrix[1, 2]) * z / self.camera_matrix[1, 1]
            tvec = np.array([[x], [y], [z]], dtype=np.float64)

        cam_xyz = tvec.reshape(3)
        # Estimate apparent side length from average pixel edge and solved Z
        edge_px = float(
            np.mean(
                [
                    np.linalg.norm(corners_px[1] - corners_px[0]),
                    np.linalg.norm(corners_px[2] - corners_px[1]),
                    np.linalg.norm(corners_px[3] - corners_px[2]),
                    np.linalg.norm(corners_px[0] - corners_px[3]),
                ]
            )
        )
        f_avg = 0.5 * (self.camera_matrix[0, 0] + self.camera_matrix[1, 1])
        est_len_m = float(edge_px * cam_xyz[2] / max(f_avg, 1e-6))
        return cam_xyz, est_len_m

    def _extract_corners(self, contour: np.ndarray, gray: Optional[np.ndarray]) -> np.ndarray:
        """Extract 4 ordered corners from a contour, with optional sub-pixel refinement."""
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2).astype(np.float32)
        else:
            rect = cv2.minAreaRect(contour)
            pts = cv2.boxPoints(rect).astype(np.float32)

        pts = order_quad_corners(pts)
        if gray is not None:
            h, w = gray.shape[:2]
            if np.all(pts[:, 0] > 4) and np.all(pts[:, 0] < w - 5) and np.all(pts[:, 1] > 4) and np.all(pts[:, 1] < h - 5):
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.05)
                cv2.cornerSubPix(gray, pts.reshape(-1, 1, 2), (5, 5), (-1, -1), criteria)
        return pts

    def detect(self, frame_bgr: np.ndarray) -> List[BlockDetection]:
        """Run detection and 3D localization on a single BGR frame."""
        if self.backend == "yolo" and self.yolo_model is not None:
            return self._detect_yolo(frame_bgr)
        return self._detect_opencv(frame_bgr)

    def _detect_opencv(self, frame_bgr: np.ndarray) -> List[BlockDetection]:
        h_in, w_in = frame_bgr.shape[:2]
        if w_in > 640:
            frame_bgr = cv2.resize(frame_bgr, (640, int(h_in * 640 / w_in)), interpolation=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        mask_r1 = cv2.inRange(hsv, *self.hsv_ranges["red1"])
        mask_r2 = cv2.inRange(hsv, *self.hsv_ranges["red2"])
        mask_red = cv2.bitwise_or(mask_r1, mask_r2)
        mask_blue = cv2.inRange(hsv, *self.hsv_ranges["blue"])

        # Denoise individual masks
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, self._kernel_open)
        mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, self._kernel_open)

        # Merge red + blue and close narrow seams so red_blue blocks form one contour
        mask_all = cv2.bitwise_or(mask_red, mask_blue)
        mask_all = cv2.morphologyEx(mask_all, cv2.MORPH_CLOSE, self._kernel_close)

        contours, _ = cv2.findContours(mask_all, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[BlockDetection] = []

        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:6]
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area_px:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / max(float(h), 1.0)
            if aspect < 0.45 or aspect > 2.2:
                continue

            # Measure red and blue pixel ratios inside this contour ROI
            roi_mask = np.zeros((h, w), dtype=np.uint8)
            shifted = cnt - np.array([[[x, y]]], dtype=np.int32)
            cv2.drawContours(roi_mask, [shifted], -1, 255, thickness=-1)
            total_px = float(cv2.countNonZero(roi_mask))
            if total_px < self.min_area_px:
                continue

            red_px = float(cv2.countNonZero(cv2.bitwise_and(mask_red[y : y + h, x : x + w], roi_mask)))
            blue_px = float(cv2.countNonZero(cv2.bitwise_and(mask_blue[y : y + h, x : x + w], roi_mask)))
            r_ratio = red_px / total_px
            b_ratio = blue_px / total_px

            if r_ratio >= 0.22 and b_ratio >= 0.22:
                block_type = "red_blue"
                conf = min(1.0, r_ratio + b_ratio)
            elif r_ratio >= 0.55:
                block_type = "red"
                conf = r_ratio
            elif b_ratio >= 0.55:
                block_type = "blue"
                conf = b_ratio
            else:
                continue

            corners = self._extract_corners(cnt, gray)
            side_m = float(self.block_sizes_m.get(block_type, 0.10))
            cam_xyz, est_len_m = self._solve_square_pnp(corners, side_m)
            prev = self._ema_xyz.get(block_type)
            if prev is not None and np.linalg.norm(cam_xyz - prev) < 0.25:
                cam_xyz = self._ema_alpha * cam_xyz + (1.0 - self._ema_alpha) * prev
            self._ema_xyz[block_type] = cam_xyz.copy()
            ref_xyz = self._transform_to_ref(cam_xyz)

            detections.append(
                BlockDetection(
                    block_type=block_type,
                    side_length_m=side_m,
                    estimated_length_m=est_len_m,
                    camera_xyz_m=(float(cam_xyz[0]), float(cam_xyz[1]), float(cam_xyz[2])),
                    ref_xyz_m=(float(ref_xyz[0]), float(ref_xyz[1]), float(ref_xyz[2])),
                    distance_cam_m=float(np.linalg.norm(cam_xyz)),
                    distance_ref_m=float(np.linalg.norm(ref_xyz)),
                    corners_px=corners,
                    bbox_xywh=(int(x), int(y), int(w), int(h)),
                    confidence=float(conf),
                )
            )

        return detections

    def _detect_yolo(self, frame_bgr: np.ndarray) -> List[BlockDetection]:
        """Optional YOLO backend (supports .pt / .onnx / TensorRT .engine)."""
        results = self.yolo_model.predict(
            frame_bgr, conf=self.yolo_conf, imgsz=640, verbose=False
        )
        detections: List[BlockDetection] = []
        if not results:
            return detections

        names = results[0].names
        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            block_type = str(names.get(cls_id, "red")).lower()
            if block_type not in ("red", "blue", "red_blue"):
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            corners = np.array(
                [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
            )
            side_m = float(self.block_sizes_m.get(block_type, 0.10))
            cam_xyz, est_len_m = self._solve_square_pnp(corners, side_m)
            prev = self._ema_xyz.get(block_type)
            if prev is not None and np.linalg.norm(cam_xyz - prev) < 0.25:
                cam_xyz = self._ema_alpha * cam_xyz + (1.0 - self._ema_alpha) * prev
            self._ema_xyz[block_type] = cam_xyz.copy()
            ref_xyz = self._transform_to_ref(cam_xyz)
            detections.append(
                BlockDetection(
                    block_type=block_type,
                    side_length_m=side_m,
                    estimated_length_m=est_len_m,
                    camera_xyz_m=(float(cam_xyz[0]), float(cam_xyz[1]), float(cam_xyz[2])),
                    ref_xyz_m=(float(ref_xyz[0]), float(ref_xyz[1]), float(ref_xyz[2])),
                    distance_cam_m=float(np.linalg.norm(cam_xyz)),
                    distance_ref_m=float(np.linalg.norm(ref_xyz)),
                    corners_px=corners,
                    bbox_xywh=(int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                    confidence=float(box.conf[0].item()),
                )
            )
        return detections

    @staticmethod
    def draw_overlay(frame_bgr: np.ndarray, detections: List[BlockDetection], fps: float) -> np.ndarray:
        """Draw detection boxes, class labels, lengths, and 3D coordinates."""
        vis = frame_bgr.copy()
        color_map = {
            "red": (0, 0, 255),
            "blue": (255, 80, 0),
            "red_blue": (200, 0, 200),
        }
        for det in detections:
            col = color_map.get(det.block_type, (0, 255, 0))
            pts = det.corners_px.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, col, 2)
            cx, cy = det.corners_px.mean(axis=0).astype(int)
            cv2.circle(vis, (int(cx), int(cy)), 4, (0, 255, 255), -1)

            rx, ry, rz = det.ref_xyz_m
            label1 = f"{det.block_type} L={det.side_length_m*100:.1f}cm"
            label2 = f"({rx*100:+.1f}, {ry*100:+.1f}, {rz*100:.1f})cm"
            x, y, _, _ = det.bbox_xywh
            cv2.putText(vis, label1, (x, max(18, y - 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
            cv2.putText(vis, label2, (x, max(36, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)

        cv2.putText(vis, f"FPS: {fps:.1f} Hz", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
        return vis
