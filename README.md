# 🐾 多类别动物图像分类系统

> 基于 ResNet50 + 通道注意力机制的 10 类动物图像分类系统，提供 Web 端与 PyQt5 桌面端两种交互方式，配套完整训练、评估与自动化测试代码。

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Flask](https://img.shields.io/badge/Flask-2.3+-green.svg)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15+-brightgreen.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 📖 项目简介

本项目是一个基于深度学习的动物图像分类系统，支持识别 **10 种常见动物**：大象、松鼠、牛、狗、猫、羊、蜘蛛、蝴蝶、马、鸡。

系统以 ImageNet 预训练的 ResNet50 为骨干网络，在特征提取后接入**通道注意力机制（Channel Attention）**，以增强模型对关键通道特征的表达能力。为适配不同使用场景，项目同时提供：

- **Web 网页端**：Flask 后端 + Tailwind CSS 前端，支持图片上传、浏览器摄像头拍摄、实时图表、历史记录管理与导出，内置 Web Speech API 语音播报。
- **PyQt5 桌面端**：原生窗口应用，支持本地摄像头实时预览与拍照，集成 Windows SAPI 离线中文语音播报。

项目还包含完整的训练与评估流程（数据增强、余弦退火热重启、早停、混淆矩阵与训练曲线），以及针对 Web 后端的 Pytest 测试用例。

---

## ✨ 核心特性

| 特性 | 说明 |
| --- | --- |
| 高精度骨干网络 | ResNet50（ImageNet 预训练权重）+ 通道注意力模块，兼顾精度与特征判别力 |
| 双端部署 | Web（Flask + Tailwind CSS）与桌面（PyQt5）两套独立入口，共用同一套模型权重 |
| 摄像头支持 | Web 端调用浏览器摄像头，桌面端基于 OpenCV 调用本地摄像头并支持实时预览 |
| 语音播报 | Web 端使用浏览器 Web Speech API；桌面端使用 Windows SAPI 引擎离线播报 |
| 完整训练流水线 | 数据增强、标签平滑、AdamW、余弦退火热重启、Dropout、早停 |
| 可视化评估 | 训练结束后自动输出混淆矩阵（`confusion_matrix.png`）与训练曲线（`training_curves.png`） |
| 工程化规范 | 清晰的目录结构、标准化依赖清单、Pytest 自动化测试 |

---

## 📂 目录结构

```text
Animal-Classification/
├── animal_data/               # 数据集（train/ 与 test/ 两个子目录）
├── model_pth_old_1/           # 训练好的模型权重目录（权重文件因体积超限已移至 Releases）
├── templates/                 # Web 端前端页面
│   └── index.html
├── static/                    # Web 端静态资源
│   └── style.css
├── temp_captures/             # 桌面端拍摄缓存图片（运行时自动生成）
├── uploads/                   # Web 端上传图片（运行时自动生成）
├── logs/                      # 运行日志（运行时自动生成）
├── class_mapping.py           # 中英文类别映射字典
├── train_model.py             # 模型训练与评估脚本
├── flask_backend.py           # Web 后端主程序（Flask，文件底部含 Pytest 用例）
├── pyqt_frontend.py           # 桌面端主程序（PyQt5）
├── requirements.txt           # 依赖清单
├── confusion_matrix.png       # 输出：混淆矩阵
└── training_curves.png        # 输出：训练曲线
```

---

## 🛠️ 环境配置

### 1. 硬件要求

- **训练**：推荐使用支持 CUDA 的 NVIDIA 显卡；推理阶段可直接使用 CPU。
- **桌面端**：需要电脑配备可正常使用的摄像头。

### 2. 安装依赖

建议在 Conda 或 Virtualenv 虚拟环境中运行，并确保当前工作目录位于项目根目录：

```bash
# Conda 示例
conda create -n animal-cls python=3.9 -y
conda activate animal-cls

# 安装依赖
pip install -r requirements.txt
```

> **说明**：为避免与 PyQt5 的 GUI 组件冲突，本项目统一使用 `opencv-python-headless` 处理图像，请勿额外安装完整的 `opencv-python`。

---

## 🚀 运行指南

### 方式一：启动 Web 网页端

```bash
python flask_backend.py
```

终端输出 `Running on http://127.0.0.1:5000` 后，用浏览器访问该地址：

1. 在页面顶部加载模型（选择 `.pth` 权重文件）。
2. 上传图片或使用摄像头拍摄。
3. 点击「开始分类」，查看 Top-3 结果、置信度图表与语音播报。

### 方式二：启动 PyQt5 桌面端

```bash
python pyqt_frontend.py
```

1. 点击「选择模型」，加载 `.pth` 权重文件。
2. 点击「相机拍摄」（支持实时预览与拍照），或直接「上传图片」。
3. 点击「开始分类」，查看 Top-3 结果与置信度图表，并听到语音播报。

### 方式三：重新训练模型

1. 按以下格式准备数据集：

```text
animal_data/
├── train/
│   ├── elephant/
│   ├── squirrel/
│   └── ...            # 每个类别一个子目录
└── test/
    ├── elephant/
    └── ...
```

2. 运行训练脚本：

```bash
python train_model.py
```

训练结束后，最佳权重自动保存，同时生成 `confusion_matrix.png` 与 `training_curves.png`。

---

## 🧪 自动化测试

项目在 `flask_backend.py` 底部内置了针对 Web 后端的 Pytest 测试用例，用于验证接口是否正常：

```bash
python -m pytest flask_backend.py
```

---

## 🧠 模型技术细节

| 模块 | 实现 |
| --- | --- |
| 骨干网络 | ResNet50（ImageNet 预训练权重） |
| 注意力模块 | 通道注意力机制（结合平均池化与最大池化） |
| 损失函数 | CrossEntropyLoss，`label_smoothing=0.1` |
| 优化器 | AdamW（带权重衰减） |
| 学习率调度 | 余弦退火热重启 `CosineAnnealingWarmRestarts` |
| 防过拟合 | Dropout(0.5)、数据增强（随机裁剪、翻转、颜色抖动）、早停（Early Stopping） |

---

## ⚠️ 关于模型权重文件

训练产出的 `best_pretrain.pth` 大小为 **103.83 MB**，超过 GitHub 单文件 100 MB 的限制，因此未随源码仓库提供。可通过以下任一方式获取：

1. **下载现成权重**：前往仓库右侧的 **Releases** 页面下载（推荐）。
2. **自行训练生成**：运行 `python train_model.py` 重新训练。

---

## ❓ 常见问题

**Q：启动时报 `cv2` 相关错误，或与 PyQt5 冲突？**
A：确认环境中安装的是 `opencv-python-headless`，而非 `opencv-python`；如两者共存，先卸载后者再重装依赖。

**Q：Web 端摄像头无法调用？**
A：浏览器摄像头权限通常要求 `https` 或 `localhost` 访问，请通过 `http://127.0.0.1:5000` 打开页面并允许浏览器授权。

**Q：桌面端没有声音？**
A：语音播报依赖 Windows SAPI 引擎，请在 Windows 环境下运行桌面端。

**Q：模型加载失败？**
A：请确认 `.pth` 文件完整下载（约 103.83 MB），且类别数量与 `class_mapping.py` 中的 10 类映射一致。

---

## 📄 License

本项目基于 MIT License 发布。

---

本项目为深度学习与计算机视觉综合实践作品，欢迎 Star 和 Fork！
