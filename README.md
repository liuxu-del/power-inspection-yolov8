# 电力巡检绝缘子缺陷检测系统（YOLOv8）

> 基于 **YOLOv8** 的输电线路绝缘子目标检测与缺陷识别 Demo，面向无人机 / 机器人电力巡检场景，可对航拍图像中的**正常绝缘子**与**缺陷绝缘子**进行实时定位与分类。

[![Python](https://img.shields.io/badge/Python-3.11-blue)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-red)]()
[![YOLOv8](https://img.shields.io/badge/Ultralytics-8.4.228-green)]()
[![License](https://img.shields.io/badge/License-MIT-yellow)]()

---

## 一、项目简介

在电力系统巡检中，绝缘子承担电气绝缘与机械固定作用，其破损、自爆等缺陷会直接威胁输电线路安全。传统人工巡检效率低、风险高，本项目使用 YOLOv8 对无人机航拍图像进行自动检测，实现绝缘子缺陷的快速识别，可作为智能巡检机器人的视觉感知模块。

**检测类别：**

| 类别 ID | 英文标签 | 中文含义 |
|---|---|---|
| 0 | `insulator` | 绝缘子（整串定位框，正常图与缺陷图均标注） |
| 1 | `defect` | 缺陷部位（破损 / 自爆的具体位置，仅缺陷图中标注） |

---

## 二、项目结构

```
power-inspection-yolov8/
├── configs/
│   ├── yolo.yaml             # 数据集配置（路径、类别名）
│   └── val.yaml              # 验证用数据集配置
├── data/                     # 数据集（脚本下载，不入库）
├── scripts/
│   ├── prepare_dataset.py    # 解压 + VOC转YOLO + 划分训练/验证集
│   ├── train.py              # 模型训练
│   ├── val.py                # 模型评估（mAP）
│   ├── detect_image.py       # 单张/文件夹图片推理
│   ├── detect_video.py       # 视频推理
│   └── detect_camera.py      # 摄像头实时推理
├── weights/                  # 训练得到的权重
├── runs/                     # 训练输出（不入库）
├── assets/                   # README 展示图片
├── requirements.txt
└── README.md
```

---

## 三、环境配置

```bash
# 1. 创建并激活虚拟环境（推荐 Python 3.11）
conda create -n yolo python=3.11 -y
conda activate yolo

# 2. 安装 CUDA 版 PyTorch（按本机 CUDA 选择，这里为 cu121）
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 3. 安装其余依赖
pip install -r requirements.txt
```

---

## 四、数据准备

本项目使用公开基准数据集 **CPLID（Chinese Power Line Insulator Dataset）**。

```bash
# 下载并自动完成：解压 → VOC(xml) 转 YOLO(txt) → 划分训练/验证集
python scripts/prepare_dataset.py
```

---

## 五、模型训练

```bash
python scripts/train.py
```

默认配置：预训练权重 `yolov8n.pt`，输入尺寸 `640`，批大小 `batch=8`，
最大轮数 `epochs=100`，早停耐心值 `patience=30`，开启 AMP 混合精度。
可通过命令行参数覆盖，例如显存不足时：`python scripts/train.py --batch 4`。

本项目在 RTX 3050 Ti Laptop（4GB 显存）上完成训练，单轮约 9 秒，
训练过程显存占用约 1.2GB。

---

## 六、模型评估

```bash
python scripts/val.py
```

---

## 七、推理演示

```bash
# 图片（支持单张图片或整个文件夹，仓库内置 4 张演示图于 data/test_images）
python scripts/detect_image.py --source data/test_images

# 视频
python scripts/detect_video.py --source assets/demo.mp4

# 摄像头实时检测（按 q 退出）
python scripts/detect_camera.py
```

---

## 八、检测效果

在 169 张验证集（共 305 个标注目标）上的评估结果：

**整体指标**

| 精确率 P | 召回率 R | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.959 | 0.969 | **0.985** | **0.811** |

**分类别指标**

| 类别 | 精确率 P | 召回率 R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| `insulator` | 0.923 | 0.938 | 0.969 | 0.862 |
| `defect` | 0.995 | 1.000 | 1.000 | 0.760 |

推理速度：单张图片预处理 2.6ms、模型推理 **4.6ms**、后处理 0.9ms（RTX 3050 Ti），满足实时巡检需求。

**缺陷检测示例**（蓝框为绝缘子整体，青框为缺陷部位）：

![缺陷检测示例1](assets/detect_defect_001.jpg)

![缺陷检测示例2](assets/detect_defect_011.jpg)

**正常绝缘子检测示例**：

![正常检测示例1](assets/detect_normal_0071.jpg)

![正常检测示例2](assets/detect_normal_0082.jpg)

---

## 九、参考与致谢

- 数据集：[CPLID - InsulatorDataSet](https://github.com/InsulatorData/InsulatorDataSet)
- 检测框架：[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)

## 许可证

本项目基于 [MIT License](LICENSE) 开源。
