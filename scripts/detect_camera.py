# -*- coding: utf-8 -*-
"""
摄像头实时推理脚本（电力巡检绝缘子缺陷检测 / YOLOv8 + OpenCV）
------------------------------------------------
打开本机摄像头（或巡检机器人搭载的 USB 摄像头），实时检测并显示结果，
按键盘 q 退出。可直接用于机器人视觉模块的实时演示。

运行方式：
  python scripts/detect_camera.py
  python scripts/detect_camera.py --camera 0
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 摄像头实时推理")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    parser.add_argument("--weights", default=str(PROJECT_ROOT / "weights" / "best.pt"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="实时演示建议用 0(GPU)，无显卡可用 cpu")
    return parser.parse_args()


def main():
    args = parse_args()

    # 打开摄像头
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("无法打开摄像头，请检查设备编号或摄像头占用情况。")

    model = YOLO(args.weights)

    print("实时检测已启动，按 q 键退出...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                                device=args.device, verbose=False)
        annotated = results[0].plot()

        cv2.imshow("Power Inspection - YOLOv8 (press q to quit)", annotated)

        # waitKey 等待 1 毫秒，检测到 q 键则退出（& 0xFF 兼容不同平台）
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
