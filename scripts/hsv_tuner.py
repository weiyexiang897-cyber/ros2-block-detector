#!/usr/bin/env python3
"""Interactive HSV threshold tuner for site-specific lighting conditions."""
import argparse
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="Camera index or image path")
    args = parser.parse_args()

    is_img = not args.source.isdigit() and args.source.lower().endswith((".png", ".jpg", ".jpeg"))
    cap = None if is_img else cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    static_img = cv2.imread(args.source) if is_img else None

    cv2.namedWindow("HSV Tuner")
    for name, val, mx in [
        ("H_min", 100, 180), ("H_max", 130, 180),
        ("S_min", 110, 255), ("S_max", 255, 255),
        ("V_min", 70, 255), ("V_max", 255, 255),
    ]:
        cv2.createTrackbar(name, "HSV Tuner", val, mx, lambda _: None)

    print("[INFO] Adjust sliders until target block is solid white. Press 'q' to print values & quit.")
    while True:
        frame = static_img.copy() if is_img else cap.read()[1]
        if frame is None:
            break
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lo = np.array([cv2.getTrackbarPos(k, "HSV Tuner") for k in ("H_min", "S_min", "V_min")], np.uint8)
        hi = np.array([cv2.getTrackbarPos(k, "HSV Tuner") for k in ("H_max", "S_max", "V_max")], np.uint8)
        mask = cv2.inRange(hsv, lo, hi)
        cv2.imshow("HSV Tuner", np.hstack([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
        if (cv2.waitKey(10) & 0xFF) == ord("q"):
            print(f"Lower: {lo.tolist()} | Upper: {hi.tolist()}")
            break

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
