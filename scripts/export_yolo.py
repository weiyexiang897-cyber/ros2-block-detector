#!/usr/bin/env python3
"""Optional YOLO training & FP16 TensorRT/ONNX export helper (bonus requirement).

Dataset structure (data.yaml):
  names:
    0: red
    1: blue
    2: red_blue
"""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "export"], required=True)
    parser.add_argument("--data", default="dataset/data.yaml", help="YOLO dataset YAML")
    parser.add_argument("--weights", default="yolov8n.pt", help="Base or trained .pt weights")
    parser.add_argument("--format", default="onnx", choices=["onnx", "engine"], help="Export format (engine=TensorRT FP16)")
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    if args.mode == "train":
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=640,
            batch=16,
            hsv_h=0.015,  # Keep hue augmentation tight so red/blue don't shift
            hsv_s=0.4,
            hsv_v=0.4,
            mosaic=0.8,
        )
    else:
        model.export(format=args.format, imgsz=640, half=(args.format == "engine"), simplify=True)


if __name__ == "__main__":
    main()
