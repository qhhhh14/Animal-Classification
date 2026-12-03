# 🐾 多类别动物图像分类系统 (基于 ResNet50 + 通道注意力机制)

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Flask](https://img.shields.io/badge/Flask-2.3+-green.svg)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15+-brightgreen.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 📖 项目简介
本项目是一个基于深度学习（ResNet50 + 通道注意力机制）的动物图像分类系统。系统支持 10 种常见动物的识别（大象、松鼠、牛、狗、猫、羊、蜘蛛、蝴蝶、马、鸡）。

为了满足不同场景的使用需求，项目提供了 **Web 网页端** 和 **PyQt5 桌面端** 两种交互方式，并附带模型训练与评估（混淆矩阵、损失曲线）的完整代码。系统集成了语音播报功能，能够实时播报分类结果。

## ✨ 核心特性
- **高精度模型**：使用预训练的 ResNet50 作为骨干网络，并在特征提取后加入**通道注意力机制 (Channel Attention)**，提升模型对关键特征的提取能力。
- **双端部署**：
  - 🌐 **Web 端**：基于 Flask 框架，界面现代美观（引入 Tailwind CSS），支持图片上传、调用浏览器摄像头、实时图表生成、历史记录管理及导出。内置浏览器 Web Speech API 语音播报。
  - 💻 **桌面端**：基于 PyQt5 开发，原生窗口应用。支持调用本地摄像头（完美兼容 OpenCV），集成 Windows SAPI 引擎实现离线中文语音播报。
- **完整的训练与评估**：提供 `train_model.py`，支持数据增强、余弦退火热重启学习率调度、早停机制（Early Stopping），并自动生成混淆矩阵和训练曲线图。
- **工程化规范**：清晰的目录结构，标准化的依赖清单，包含 Pytest 自动化测试脚本。

## 📂 目录结构
```text
Animal-Classification/
├── animal_data/               # 数据集 (包含 train 和 test 文件夹)
├── model_pth_old_1/           # 存放训练好的模型权重 (注：因超过100MB，模型已移至 Releases)
├── templates/                 # Web 端前端 HTML
│   └── index.html
├── static/                    # Web 端静态资源 (CSS)
│   └── style.css
├── temp_captures/             # 桌面端拍摄缓存的图片 (自动生成)
├── uploads/                   # Web 端上传的图片 (自动生成)
├── logs/                      # 运行日志 (自动生成)
├── class_mapping.py           # 中英文类别映射字典
├── train_model.py             # 模型训练与评估脚本
├── flask_backend.py           # Web 后端主程序 (Flask)
├── pyqt_frontend.py           # 桌面端主程序 (PyQt5)
├── requirements.txt           # 依赖清单
├── confusion_matrix.png       # (输出) 混淆矩阵
└── training_curves.png        # (输出) 训练曲线
🛠️ 环境配置
1. 硬件要求
推荐使用支持 CUDA 的 NVIDIA 显卡进行训练（推理时可使用 CPU）。

如果使用桌面端，请确保电脑配备正常可用的摄像头。

2. 安装依赖
建议在 Conda 或 Virtualenv 虚拟环境中运行。确保当前环境路径在项目根目录下，执行以下命令：

bash
pip install -r requirements.txt
(注：为了避免与 PyQt5 的 GUI 冲突，本项目特意使用 opencv-python-headless 版本处理图像。)

🚀 运行指南
方式一：启动 Web 网页端
终端运行：

bash
python flask_backend.py
看到 Running on http://127.0.0.1:5000 后，打开浏览器访问该地址。

在页面顶部加载模型。

上传图片或使用摄像头拍摄，点击“开始分类”即可体验。

方式二：启动 PyQt5 桌面端
终端运行：

bash
python pyqt_frontend.py
在弹出的桌面应用中，点击“选择模型”加载 .pth 文件。

点击“相机拍摄”（支持实时预览画面和拍照），或直接“上传图片”。

点击“开始分类”，系统会展示 Top-3 结果及置信度图表，并发出语音播报。

方式三：重新训练模型
如果你想使用自己的数据集重新训练模型：

按照 animal_data/train/类别名/图片 和 animal_data/test/类别名/图片 的格式准备数据集。

运行训练脚本：

bash
python train_model.py
训练结束后，最佳权重会自动保存，并自动生成混淆矩阵和训练曲线图。

🧪 自动化测试
项目内置了针对 Web 后端的 Pytest 测试用例（flask_backend.py 底部）。运行以下命令验证后端接口是否正常：

bash
python -m pytest flask_backend.py
🧠 模型技术细节
骨干网络: ResNet50 (ImageNet 预训练权重)

注意力模块: 通道注意力机制 (结合平均池化和最大池化)

损失函数: CrossEntropyLoss (带标签平滑 label_smoothing=0.1)

优化器: AdamW (带权重衰减)

学习率调度: 余弦退火热重启 (CosineAnnealingWarmRestarts)

防止过拟合: Dropout(0.5), 数据增强 (随机裁剪、翻转、颜色抖动), 早停法 (Early Stopping)

⚠️ 重要说明：关于模型权重文件
由于训练好的模型文件 best_pretrain.pth 大小为 103.83MB，超过了 GitHub 单文件 100MB 的限制，因此未包含在源码仓库中。

请通过以下任一方式获取模型权重：

前往本仓库右侧的 [Releases] 页面进行下载。 (推荐)

自行运行 python train_model.py 进行重新训练生成。

本项目为深度学习与计算机视觉综合实践作品，欢迎 Star 和 Fork！
