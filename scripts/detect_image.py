# -*- coding: utf-8 -*-
"""
图片推理脚本（电力巡检绝缘子缺陷检测 / YOLOv8）
------------------------------------------------
对单张图片或整个文件夹进行检测，输出画好检测框的结果图片，
并在控制台打印每个目标的类别、置信度和坐标。

运行方式：
  python scripts/detect_image.py --source assets/demo.jpg
  python scripts/detect_image.py --source data/test_images
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 图片推理")
    parser.add_argument("--source", required=True, help="图片路径或图片文件夹")
    parser.add_argument("--weights", default=str(PROJECT_ROOT / "weights" / "best.pt"),
                        help="模型权重路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="推理输入尺寸")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "runs" / "detect_image"),
                        help="结果保存目录")
    parser.add_argument("--device", default="0", help="推理设备，cpu 或 0")
    return parser.parse_args()


def main():
    args = parse_args()
    source = Path(args.source)
    if not source.exists():
        raise FileNotFoundError(f"输入路径不存在：{source}")

    model = YOLO(args.weights)

    # model.predict 执行推理；stream=True 适合批量图片，节省内存
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=True,                 # 自动保存画好框的图片
        project=args.output,
        name="results",
        exist_ok=True,
        stream=True,
    )

    # 逐张结果打印检测信息
    for result in results:
        print(f"\n图片：{Path(result.path).name}")
        # result.boxes 包含所有检测框
        for box in result.boxes:
            cls_id = int(box.cls[0])                       # 类别 ID
            cls_name = model.names[cls_id]                 # 类别名
            conf = float(box.conf[0])                      # 置信度
            x1, y1, x2, y2 = box.xyxy[0].tolist()         # 左上角、右下角坐标
            print(f"  {cls_name:9s} 置信度 {conf:.2f}  "
                  f"框 [{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]")

    print(f"\n结果图片已保存到：{Path(args.output) / 'results'}")


if __name__ == "__main__":
    main()
