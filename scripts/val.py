# -*- coding: utf-8 -*-
"""
模型评估脚本（电力巡检绝缘子缺陷检测 / YOLOv8）
------------------------------------------------
在验证集上评估训练好的模型，输出精确率、召回率、mAP50、mAP50-95 等指标。

运行方式：
  python scripts/val.py
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 模型评估")
    parser.add_argument("--weights", default=str(PROJECT_ROOT / "weights" / "best.pt"),
                        help="待评估的模型权重路径")
    parser.add_argument("--data", default=str(PROJECT_ROOT / "configs" / "cplid.yaml"),
                        help="数据集配置文件")
    parser.add_argument("--imgsz", type=int, default=640, help="评估输入尺寸")
    parser.add_argument("--batch", type=int, default=8, help="评估批大小")
    parser.add_argument("--device", default="0", help="评估设备")
    return parser.parse_args()


def main():
    args = parse_args()

    # 加载训练好的权重
    model = YOLO(args.weights)

    # 调用 model.val 进行评估，返回包含各项指标的结果对象
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(PROJECT_ROOT / "runs"),
        name="val_results",
        exist_ok=True,
    )

    # 打印核心指标，便于快速查看
    print("================ 评估结果 ================")
    print(f"mAP50      : {metrics.box.map50:.4f}")
    print(f"mAP50-95   : {metrics.box.map:.4f}")
    print(f"精确率 P   : {metrics.box.mp:.4f}")
    print(f"召回率 R   : {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
