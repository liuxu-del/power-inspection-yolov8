# -*- coding: utf: utf-8 -*-
"""
数据准备脚本（电力巡检绝缘子缺陷检测）
------------------------------------------------
功能：
  1. 读取 CPLID 原始数据集（VOC 格式，标注为 .xml）
  2. 把 VOC 绝对坐标标注转换为 YOLO 归一化标注（.txt）
  3. 按比例随机划分训练集 / 验证集（固定随机种子，保证可复现）
  4. 复制图片、生成标签，并自动生成训练用 cplid.yaml

运行方式：
  python scripts/prepare_dataset.py
"""

import random          # 用于随机打乱与划分数据集
import shutil          # 用于复制图片文件
import xml.etree.ElementTree as ET   # 解析 VOC 的 XML 标注文件
from pathlib import Path

# ============================================================
# 一、路径与超参数配置
# ============================================================
# Path(__file__) 拿到当前脚本路径，.parents[1] 向上两级回到项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 原始数据集目录（解压后的 master 目录）
RAW_DIR = PROJECT_ROOT / "data" / "CPLID_raw" / "InsulatorDataSet-master"

# 处理后数据集的输出根目录
OUT_DIR = PROJECT_ROOT / "data" / "datasets" / "CPLID"

# 类别名 -> 类别 ID 的映射（YOLO 标签里只存数字 ID）
# 0：正常绝缘子  1：缺陷绝缘子（破损/自爆）
CLASS_MAP = {"insulator": 0, "defect": 1}

VAL_RATIO = 0.2        # 验证集占比 20%，其余 80% 用于训练
RANDOM_SEED = 42       # 固定随机种子，保证每次划分结果一致（实验可复现）


def voc_to_yolo(xml_path, img_w, img_h):
    """
    解析单个 VOC(xml) 标注，返回该文件内所有目标的 YOLO 行列表。
    YOLO 每行格式： class_id  center_x  center_y  width  height
    其中后 4 个数值都用图片宽高归一化到 0~1 之间。
    """
    tree = ET.parse(xml_path)          # 解析 XML 文件
    root = tree.getroot()              # 拿到根节点 <annotation>
    lines = []                         # 收集该 XML 中所有目标的 YOLO 文本

    # 遍历所有 <object> 节点（一个 XML 里可能有多个目标）
    for obj in root.findall("object"):
        class_name = obj.find("name").text.strip()   # 读取类别名
        if class_name not in CLASS_MAP:              # 遇到未定义类别则跳过
            continue
        class_id = CLASS_MAP[class_name]

        # 找到边界框节点，读取 VOC 的左上角/右下角绝对像素坐标
        box = obj.find("bndbox")
        xmin = float(box.find("xmin").text)
        ymin = float(box.find("ymin").text)
        xmax = float(box.find("xmax").text)
        ymax = float(box.find("ymax").text)

        # VOC 绝对坐标 -> YOLO 中心点 + 宽高，并除以图片尺寸做归一化
        center_x = (xmin + xmax) / 2.0 / img_w
        center_y = (ymin + ymax) / 2.0 / img_h
        width = (xmax - xmin) / img_w
        height = (ymax - ymin) / img_h

        # 把坐标限制在 [0,1]，防止标注越界导致训练报错
        center_x = min(max(center_x, 0.0), 1.0)
        center_y = min(max(center_y, 0.0), 1.0)
        width = min(max(width, 0.0), 1.0)
        height = min(max(height, 0.0), 1.0)

        # 拼成一行文本，保留 6 位小数
        lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} "
                     f"{width:.6f} {height:.6f}")
    return lines


def collect_samples():
    """
    收集全部样本。
    每个样本是一个三元组：(图片路径, 输出文件名, 该样本所有 XML 路径)
    """
    samples = []

    # ---------- 1) 正常绝缘子（只有一个 insulator 标注） ----------
    normal_img_dir = RAW_DIR / "Normal_Insulators" / "images"
    normal_lbl_dir = RAW_DIR / "Normal_Insulators" / "labels"
    for img_path in sorted(normal_img_dir.glob("*.jpg")):
        stem = img_path.stem                       # 文件名（不含扩展名），如 0049
        xml_path = normal_lbl_dir / f"{stem}.xml"  # 同名 XML
        if not xml_path.exists():                  # 缺少标注则跳过该图片
            continue
        # 加 normal_ 前缀，避免与缺陷图片文件名冲突
        out_name = f"normal_{stem}"
        samples.append((img_path, out_name, [xml_path]))

    # ---------- 2) 缺陷绝缘子（insulator + defect 两个标注） ----------
    defect_img_dir = RAW_DIR / "Defective_Insulators" / "images"
    defect_insulator_xml = RAW_DIR / "Defective_Insulators" / "labels" / "insulator"
    defect_defect_xml = RAW_DIR / "Defective_Insulators" / "labels" / "defect"
    for img_path in sorted(defect_img_dir.glob("*.jpg")):
        stem = img_path.stem
        xml_insulator = defect_insulator_xml / f"{stem}.xml"   # 整串绝缘子框
        xml_defect = defect_defect_xml / f"{stem}.xml"         # 缺陷部位框
        # 两个 XML 都存在才纳入
        if not (xml_insulator.exists() and xml_defect.exists()):
            continue
        out_name = f"defective_{stem}"
        samples.append((img_path, out_name, [xml_insulator, xml_defect]))

    return samples


def main():
    # 校验原始数据是否存在
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"未找到原始数据集：{RAW_DIR}，请先下载并解压。")

    # 如果输出目录已存在则先删除，保证脚本可重复运行
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    # 一次性创建 4 个输出目录：images/labels × train/val
    for split in ("train", "val"):
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 收集样本并随机打乱
    samples = collect_samples()
    random.seed(RANDOM_SEED)          # 固定随机种子
    random.shuffle(samples)           # 打乱顺序，避免数据按类别聚集

    # 计算验证集数量并切分
    n_val = int(len(samples) * VAL_RATIO)
    val_set = samples[:n_val]
    train_set = samples[n_val:]
    print(f"样本总数：{len(samples)}，训练集：{len(train_set)}，验证集：{len(val_set)}")

    # 分别处理训练集和验证集
    for split, split_samples in (("train", train_set), ("val", val_set)):
        for img_path, out_name, xml_paths in split_samples:
            # 图片尺寸统一为 1152×864；这里直接从 XML 的 <size> 读取更通用
            first_root = ET.parse(xml_paths[0]).getroot()
            img_w = int(first_root.find("size").find("width").text)
            img_h = int(first_root.find("size").find("height").text)

            # 合并该样本所有 XML 中的目标，转换成 YOLO 行
            yolo_lines = []
            for xml_path in xml_paths:
                yolo_lines.extend(voc_to_yolo(xml_path, img_w, img_h))

            # 复制图片到 images/<split>，标签写入 labels/<split>
            shutil.copy2(img_path, OUT_DIR / "images" / split / f"{out_name}.jpg")
            label_path = OUT_DIR / "labels" / split / f"{out_name}.txt"
            label_path.write_text("\n".join(yolo_lines), encoding="utf-8")

    # ============================================================
    # 生成训练用 YAML 配置文件（Ultralytics 读取）
    # ============================================================
    yaml_path = PROJECT_ROOT / "configs" / "cplid.yaml"
    yaml_text = (
        f"path: {OUT_DIR.as_posix()}\n"        # 数据集根目录（as_posix 用正斜杠，跨平台兼容）
        "train: images/train\n"                # 训练图片相对路径
        "val: images/val\n"                    # 验证图片相对路径
        "names:\n"
        "  0: insulator\n"                     # 类别 0
        "  1: defect\n"                        # 类别 1
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"数据准备完成，配置文件已生成：{yaml_path}")


# Python 程序入口：直接运行本文件时执行 main()
if __name__ == "__main__":
    main()
