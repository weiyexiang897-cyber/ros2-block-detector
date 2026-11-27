#!/usr/bin/env python3
"""Chessboard camera calibration tool for <3cm 3D PnP accuracy.

Usage:
    python3 scripts/calibrate_camera.py --camera 0 --cols 9 --rows 6 --square 0.025
Press SPACE to capture a calibration frame (collect 15-25 varied angles), then press C to calibrate.
"""
import argparse
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="0", help="Camera index or video path")
    parser.add_argument("--cols", type=int, default=9, help="Inner chessboard columns")
    parser.add_argument("--rows", type=int, default=6, help="Inner chessboard rows")
    parser.add_argument("--square", type=float, default=0.025, help="Square side length in meters")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    src = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2 if isinstance(src, int) else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    objp = np.zeros((args.rows * args.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0 : args.cols, 0 : args.rows].T.reshape(-1, 2) * args.square
    objpoints, imgpoints = [], []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    print("[INFO] Press SPACE to save frame, 'c' to run calibration, 'q' to quit.")
    img_shape = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img_shape = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, (args.cols, args.rows), None)
        vis = frame.copy()
        if found:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            cv2.drawChessboardCorners(vis, (args.cols, args.rows), corners2, found)
        cv2.putText(vis, f"Saved: {len(objpoints)} (SPACE=save, C=calibrate)", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.imshow("Camera Calibration", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and found:
            objpoints.append(objp)
            imgpoints.append(corners2)
            print(f"[INFO] Captured frame #{len(objpoints)}")
        elif key == ord("c") and len(objpoints) >= 10:
            rms, K, D, _, _ = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
            print("\n========== Calibration Result ==========")
            print(f"Reprojection RMS error: {rms:.4f} px")
            print("Copy these into config/params.yaml:")
            print(f"    camera_fx: {K[0, 0]:.4f}")
            print(f"    camera_fy: {K[1, 1]:.4f}")
            print(f"    camera_cx: {K[0, 2]:.4f}")
            print(f"    camera_cy: {K[1, 2]:.4f}")
            print(f"    dist_coeffs: {[round(float(x), 6) for x in D.ravel()]}")
            break
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
