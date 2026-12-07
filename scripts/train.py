# -*- coding: utf-8 -*-
"""
模型训练脚本（电力巡检绝缘子缺陷检测 / YOLOv8）
------------------------------------------------
在 CPLID 数据集上微调 YOLOv8n，自动定位并识别正常绝缘子与缺陷绝缘子。
针对 4GB 显存（RTX 3050 系列）做了保守的 batch / 多进程配置。

运行方式：
  python scripts/train.py
  也可通过命令行参数覆盖默认值，例如：
  python scripts/train.py --epochs 50 --batch 4
"""

import argparse          # 用于解析命令行参数
import shutil            # 训练后复制最优权重
from pathlib import Path

from ultralytics import YOLO    # Ultralytics 提供的 YOLO 模型接口

# 项目根目录（脚本位于 scripts/ 下，向上一级即根目录）
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    """定义并解析命令行参数，给出适合本机的默认值。"""
    parser = argparse.ArgumentParser(description="YOLOv8 绝缘子缺陷检测训练")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="预训练模型：yolov8n.pt 体积最小，适合 4GB 显存")
    parser.add_argument("--data", default=str(PROJECT_ROOT / "configs" / "cplid.yaml"),
                        help="数据集配置文件路径")
    parser.add_argument("--epochs", type=int, default=100,
                        help="训练总轮数")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="训练输入图片尺寸（像素），会自动缩放填充")
    parser.add_argument("--batch", type=int, default=8,
                        help="批大小，显存不足时调小到 4 或 2")
    parser.add_argument("--workers", type=int, default=2,
                        help="数据加载进程数，Windows 下建议 0~2")
    parser.add_argument("--device", default="0",
                        help="训练设备：0 表示第一块 GPU，cpu 表示用 CPU")
    parser.add_argument("--patience", type=int, default=30,
                        help="早停耐心值，连续多少轮无提升就停止，防止过拟合")
    parser.add_argument("--name", default="cplid_yolov8n",
                        help="本次训练结果的保存名称")
    return parser.parse_args()


def main():
    args = parse_args()

    # 加载预训练模型；首次运行会自动下载 yolov8n.pt（约 6MB）
    model = YOLO(args.model)

    # 调用 model.train 开始训练，Ultralytics 会自动完成数据增强、损失计算、
    # 验证、AMP 混合精度（默认开启，可显著节省显存）等流程
    results = model.train(
        data=args.data,           # 数据集配置
        epochs=args.epochs,       # 训练轮数
        imgsz=args.imgsz,         # 输入尺寸
        batch=args.batch,         # 批大小
        workers=args.workers,     # 数据加载进程数
        device=args.device,       # 训练设备
        patience=args.patience,   # 早停
        project=str(PROJECT_ROOT / "runs"),   # 结果保存根目录
        name=args.name,           # 本次实验子目录名
        exist_ok=True,            # 允许覆盖同名目录
        amp=True,                 # 开启混合精度，降低显存占用
        verbose=True,             # 打印详细训练信息
    )

    # 训练结束后，最优权重默认保存在 runs/<name>/weights/best.pt
    best_pt = PROJECT_ROOT / "runs" / args.name / "weights" / "best.pt"
    if best_pt.exists():
        # 统一复制一份到 weights/ 目录，方便后续推理与仓库管理
        target = PROJECT_ROOT / "weights" / "best.pt"
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(best_pt, target)
        print(f"最优权重已复制到：{target}")
    else:
        print("警告：未找到 best.pt，请检查训练是否成功。")


if __name__ == "__main__":
    main()
