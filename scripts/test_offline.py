#!/usr/bin/env python3
"""Offline accuracy (<3cm) and speed (>=60Hz) verification script (no camera/ROS2 required)."""
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Allow running directly from package root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from block_detector.detector_core import BlockDetectorCore


def render_square_face(img, K, center_xyz, side_m, color_mode):
    """Project a 3D fronto-parallel square face onto a synthetic 640x480 image."""
    cx, cy, cz = center_xyz
    h = side_m * 0.5
    pts_3d = np.array(
        [
            [cx - h, cy - h, cz],
            [cx + h, cy - h, cz],
            [cx + h, cy + h, cz],
            [cx - h, cy + h, cz],
        ],
        dtype=np.float64,
    )
    proj = (K @ pts_3d.T).T
    pts_2d = (proj[:, :2] / proj[:, 2:3]).astype(np.int32)
    if color_mode == "red":
        cv2.fillConvexPoly(img, pts_2d, (25, 25, 235))
    elif color_mode == "blue":
        cv2.fillConvexPoly(img, pts_2d, (235, 35, 25))
    elif color_mode == "red_blue":
        mid_l = ((pts_2d[0] + pts_2d[3]) * 0.5).astype(np.int32)
        mid_r = ((pts_2d[1] + pts_2d[2]) * 0.5).astype(np.int32)
        top_half = np.array([pts_2d[0], pts_2d[1], mid_r, mid_l], dtype=np.int32)
        bot_half = np.array([mid_l, mid_r, pts_2d[2], pts_2d[3]], dtype=np.int32)
        cv2.fillConvexPoly(img, top_half, (25, 25, 235))
        cv2.fillConvexPoly(img, bot_half, (235, 35, 25))


def main():
    K = np.array([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    sizes = {"red": 0.10, "blue": 0.10, "red_blue": 0.05}

    img = np.full((480, 640, 3), 245, dtype=np.uint8)
    ground_truth = {
        "red": (-0.18, 0.02, 0.80),
        "blue": (0.04, -0.03, 0.90),
        "red_blue": (0.20, 0.05, 0.65),
    }
    for btype, xyz in ground_truth.items():
        render_square_face(img, K, xyz, sizes[btype], btype)

    out_sample = Path(__file__).resolve().parent / "sample_blocks.png"
    cv2.imwrite(str(out_sample), img)

    ref_offset = (0.05, -0.02, 0.03)
    detector = BlockDetectorCore(
        camera_matrix=K,
        dist_coeffs=D,
        block_sizes_m=sizes,
        ref_offset_m=ref_offset,
    )

    dets = detector.detect(img)
    assert len(dets) == 3, f"Expected 3 blocks, got {len(dets)}"

    print("=== Accuracy Verification (Target: < 3.0 cm) ===")
    for d in dets:
        gt_cam = np.array(ground_truth[d.block_type])
        est_cam = np.array(d.camera_xyz_m)
        err_cm = float(np.linalg.norm(est_cam - gt_cam) * 100.0)
        gt_ref = gt_cam + np.array(ref_offset)
        ref_err_cm = float(np.linalg.norm(np.array(d.ref_xyz_m) - gt_ref) * 100.0)
        print(
            f"[{d.block_type:8s}] L={d.side_length_m*100:4.1f}cm | "
            f"cam_xyz=({est_cam[0]:+.3f},{est_cam[1]:+.3f},{est_cam[2]:.3f})m | "
            f"err={err_cm:.2f}cm | ref_err={ref_err_cm:.2f}cm"
        )
        assert err_cm < 3.0, f"Error {err_cm:.2f}cm exceeds 3cm limit!"
        assert ref_err_cm < 3.0, f"Ref error {ref_err_cm:.2f}cm exceeds 3cm limit!"

    # Speed benchmark (200 frames)
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        detector.detect(img)
    fps = iters / (time.perf_counter() - t0)
    print(f"=== Speed Benchmark: {fps:.1f} FPS (Target: >= 60 Hz) ===")
    assert fps >= 60.0, f"FPS {fps:.1f} below 60Hz!"
    print("ALL CHECKS PASSED! Sample image saved to:", out_sample)


if __name__ == "__main__":
    main()
