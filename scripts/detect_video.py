# -*- coding: utf-8 -*-
"""
视频推理脚本（电力巡检绝缘子缺陷检测 / YOLOv8 + OpenCV）
------------------------------------------------
用 OpenCV 逐帧读取视频，YOLOv8 对每帧检测后绘制检测框并写出新视频，
模拟无人机/巡检机器人沿线路飞行时的连续检测过程。

运行方式：
  python scripts/detect_video.py --source assets/demo.mp4
"""

import argparse
from pathlib import Path

import cv2                       # OpenCV，负责视频读取、绘制与写出
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 视频推理")
    parser.add_argument("--source", required=True, help="输入视频路径")
    parser.add_argument("--weights", default=str(PROJECT_ROOT / "weights" / "best.pt"))
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "runs" / "detect_video"),
                        help="结果视频保存目录")
    parser.add_argument("--device", default="0")
    return parser.parse_args()


def main():
    args = parse_args()

    # 1) 打开视频文件
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频：{args.source}")

    # 读取视频基本参数：帧率、宽、高、总帧数
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频信息：{width}x{height}，{fps:.1f} FPS，共 {total} 帧")

    # 2) 准备视频写出对象，mp4v 编码
    Path(args.output).mkdir(parents=True, exist_ok=True)
    out_path = str(Path(args.output) / "result.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    # 3) 加载模型
    model = YOLO(args.weights)

    frame_idx = 0
    while True:
        ret, frame = cap.read()          # 读取一帧，ret 为 False 表示视频结束
        if not ret:
            break

        # 对当前帧推理；verbose=False 关闭逐帧日志
        results = model.predict(frame, conf=args.conf, imgsz=args.imgsz,
                                device=args.device, verbose=False)
        # result.plot() 直接返回画好检测框、类别和置信度的帧
        annotated = results[0].plot()

        writer.write(annotated)          # 写出标注帧
        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"已处理 {frame_idx}/{total} 帧")

    # 4) 释放资源
    cap.release()
    writer.release()
    print(f"处理完成，结果视频：{out_path}")


if __name__ == "__main__":
    main()
