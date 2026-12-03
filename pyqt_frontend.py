import os
import sys
import datetime
import traceback
import torch
import cv2
import numpy as np
from PIL import Image
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton,
                             QLineEdit, QFileDialog, QVBoxLayout, QHBoxLayout, QListWidget,
                             QListWidgetItem, QMessageBox, QProgressBar, QSplitter, QGroupBox)
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QObject, pyqtSlot, QMutex
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from torchvision import transforms
import torch.nn as nn
import torchvision.models as models

# 新增：使用Windows系统语音接口
try:
    import win32com.client
    import pythoncom

    WINDOWS_SPEECH_AVAILABLE = True
except ImportError:
    WINDOWS_SPEECH_AVAILABLE = False

# 确保中文显示正常
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# -------------------------- 语音合成类（Windows系统优化版） --------------------------
class TsinghuaTTS(QObject):
    speak_finished = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.thread = None
        self.thread_mutex = QMutex()
        self.available = False  # 标记语音引擎是否可用
        self.init_engine()

    def init_engine(self):
        """初始化语音引擎并检测可用性"""
        if not WINDOWS_SPEECH_AVAILABLE:
            print("未安装pywin32，无法使用系统语音")
            if self.parent:
                QMessageBox.warning(self.parent, "语音提示", "未安装pywin32，无法使用系统语音功能")
            self.available = False
            return

        try:
            # 使用Windows系统自带的语音合成引擎
            self.available = True
            print("系统语音引擎初始化成功")
        except Exception as e:
            print(f"语音引擎初始化失败：{e}")
            self.available = False
            if self.parent:
                QMessageBox.warning(self.parent, "语音提示", "语音引擎初始化失败，可能无法播放声音")

    def speak(self, text):
        """使用QThread播放语音，确保线程安全和多次播报"""
        if not self.available:
            QMessageBox.warning(self.parent, "语音提示", "语音引擎不可用，无法播放声音")
            return

        # 使用互斥锁确保线程操作的安全性
        self.thread_mutex.lock()
        try:
            # 确保前一个语音线程已结束
            if self.thread and self.thread.isRunning():
                self.thread.requestInterruption()
                self.thread.wait(1000)  # 等待1秒

            # 创建新的语音线程
            self.thread = SpeakThread(text, self)
            self.thread.finished.connect(self.on_thread_finished)
            self.thread.start()
        finally:
            self.thread_mutex.unlock()

    @pyqtSlot()
    def on_thread_finished(self):
        """线程结束后安全清理"""
        self.thread_mutex.lock()
        try:
            if self.thread and not self.thread.isRunning():
                self.thread.deleteLater()
                self.thread = None

            self.speak_finished.emit()
        finally:
            self.thread_mutex.unlock()


class SpeakThread(QThread):
    def __init__(self, text, parent=None):
        super().__init__(parent)
        self.text = text
        self.setTerminationEnabled(True)

    def run(self):
        try:
            if self.isInterruptionRequested():
                return

            # 初始化COM环境
            pythoncom.CoInitialize()

            # 创建语音对象
            speaker = win32com.client.Dispatch("SAPI.SpVoice")

            # 尝试设置中文语音
            voices = speaker.GetVoices()
            for i in range(voices.Count):
                voice = voices.Item(i)
                if "chinese" in voice.GetDescription().lower():
                    speaker.Voice = voice
                    break

            # 设置语速 (范围: -10到10)
            speaker.Rate = 0

            # 设置音量 (范围: 0到100)
            speaker.Volume = 80

            # 播放文本
            speaker.Speak(self.text)

            # 清理COM环境
            pythoncom.CoUninitialize()

        except Exception as e:
            print(f"语音播放失败：{e}")
        finally:
            # 确保COM环境被清理
            try:
                pythoncom.CoUninitialize()
            except:
                pass

    def requestInterruption(self):
        super().requestInterruption()


# -------------------------- 模型定义 --------------------------
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.avg_pool(x).view(b, c)
        max_out = self.max_pool(x).view(b, c)
        out = self.fc(avg_out + max_out).view(b, c, 1, 1)
        return x * out


class AdvancedCNNWithPretrain(nn.Module):
    def __init__(self, num_class):
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.backbone.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.channel_attention = ChannelAttention(2048)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_class)
        )

    def forward(self, x):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.channel_attention(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# -------------------------- 模型推理工具类 --------------------------
class ModelInferencer:
    def __init__(self, model_path, class_names, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.class_names = class_names
        self.num_class = len(class_names)
        self.model = self._load_model(model_path)
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
        self.class_name_mapping = {cls: cls for cls in class_names}

    def _load_model(self, model_path):
        """加载模型并处理可能的错误"""
        try:
            model = AdvancedCNNWithPretrain(num_class=self.num_class).to(self.device)
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.eval()
            return model
        except Exception as e:
            raise RuntimeError(f"模型加载失败：{str(e)}")

    def get_chinese_name(self, class_name):
        return self.class_name_mapping.get(class_name, class_name)

    def predict(self, image_path):
        """优化的预测方法，包含资源管理"""
        try:
            # 验证图片有效性
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"图片文件不存在：{image_path}")

            # 加载并预处理图片（限制大小以节省资源）
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((512, 512))  # 缩小图片
            input_tensor = self.transform(image).unsqueeze(0).to(self.device)

            # 推理（清理GPU缓存）
            with torch.no_grad():
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                outputs = self.model(input_tensor)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

            # 清理资源
            del input_tensor, outputs
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            # 处理结果
            top_indices = np.argsort(probs)[::-1][:3]
            top_classes = [self.class_names[i] for i in top_indices]
            top_probs = [probs[i] for i in top_indices]

            return {
                "top3": list(zip(top_classes, top_probs)),
                "best_class": top_classes[0],
                "best_prob": top_probs[0],
                "all_probs": probs
            }
        except Exception as e:
            raise RuntimeError(f"预测过程出错：{str(e)}")


# -------------------------- 推理线程 --------------------------
class InferThread(QThread):
    infer_finished = pyqtSignal(dict, str)
    infer_error = pyqtSignal(str)

    def __init__(self, inferencer, image_path):
        super().__init__()
        self.inferencer = inferencer
        self.image_path = image_path
        self.setTerminationEnabled(True)

    def run(self):
        try:
            # 验证图片格式
            try:
                with Image.open(self.image_path) as img:
                    img.verify()  # 验证图片完整性
            except Exception as e:
                self.infer_error.emit(f"图片损坏或格式错误：{str(e)}")
                return

            # 执行推理
            result = self.inferencer.predict(self.image_path)
            self.infer_finished.emit(result, self.image_path)
        except Exception as e:
            # 捕获详细错误信息
            error_detail = traceback.format_exc()
            self.infer_error.emit(f"推理失败：{str(e)}\n详情：{error_detail}")


# -------------------------- 主界面类 --------------------------
class AnimalClassificationUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.class_names = ['大象', '松鼠', '牛', '狗', '猫', '羊', '蜘蛛', '蝴蝶', '马', '鸡']
        self.model_path = ""
        self.inferencer = None
        self.current_image_path = ""
        self.history_records = []
        self.tts = TsinghuaTTS(self)  # 初始化语音合成器
        self.initUI()

    def initUI(self):
        # 窗口基本设置
        self.setWindowTitle("动物图像分类系统（优化版）")
        self.setGeometry(100, 100, 1200, 800)
        self.setMinimumSize(1000, 700)

        # 样式设置
        self.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                padding: 8px 16px;
                border-radius: 4px;
                font-size: 14px;
                border: none;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
                color: #666666;
            }
            QLabel#titleLabel {
                font-size: 18px;
                font-weight: bold;
                color: #2c3e50;
            }
            QGroupBox {
                border: 1px solid #bbbbbb;
                border-radius: 4px;
                margin-top: 10px;
                padding: 10px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 3px 0 3px;
            }
        """)

        # 主布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # 标题
        title_label = QLabel("动物图像分类系统（带语音提示）", self)
        title_label.setObjectName("titleLabel")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setMargin(10)
        main_layout.addWidget(title_label)

        # 1. 模型配置区
        model_group = QGroupBox("模型配置")
        model_layout = QHBoxLayout()

        self.model_label = QLabel("模型路径：", self)
        self.model_edit = QLineEdit(self)
        self.model_edit.setPlaceholderText("请选择训练好的模型文件（.pth）")
        self.model_btn = QPushButton("选择模型", self)
        self.model_btn.clicked.connect(self.select_model)
        self.model_status = QLabel("❌ 未加载模型", self)
        self.model_status.setStyleSheet("color: red; font-weight: bold;")
        self.device_label = QLabel("设备：未初始化", self)

        model_layout.addWidget(self.model_label)
        model_layout.addWidget(self.model_edit, stretch=1)
        model_layout.addWidget(self.model_btn)
        model_layout.addWidget(self.model_status)
        model_layout.addWidget(self.device_label)

        model_group.setLayout(model_layout)
        main_layout.addWidget(model_group)

        # 2. 中间：图像展示与结果区
        mid_splitter = QSplitter(Qt.Horizontal)

        # 左侧：图像展示区
        image_group = QGroupBox("图像展示")
        self.image_layout = QVBoxLayout()

        self.image_label = QLabel("请上传图片或拍摄照片", self)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px dashed #ccc; background: #f8f8f8; min-height: 300px;")

        # 图像操作按钮
        btn_layout = QHBoxLayout()
        self.upload_btn = QPushButton("上传图片", self)
        self.upload_btn.clicked.connect(self.upload_image)
        self.camera_btn = QPushButton("相机拍摄", self)
        self.camera_btn.clicked.connect(self.capture_image)
        self.infer_btn = QPushButton("开始分类", self)
        self.infer_btn.clicked.connect(self.start_infer)
        self.infer_btn.setEnabled(False)
        self.test_tts_btn = QPushButton("测试语音", self)
        self.test_tts_btn.clicked.connect(lambda: self.tts.speak("测试语音播报功能正常"))

        btn_layout.addWidget(self.upload_btn)
        btn_layout.addWidget(self.camera_btn)
        btn_layout.addWidget(self.infer_btn)
        btn_layout.addWidget(self.test_tts_btn)

        self.image_layout.addWidget(self.image_label, stretch=1)
        self.image_layout.addLayout(btn_layout)
        image_group.setLayout(self.image_layout)
        mid_splitter.addWidget(image_group)

        # 右侧：结果展示区
        result_group = QGroupBox("分类结果")
        self.result_layout = QVBoxLayout()

        self.best_result = QLabel("等待分类...", self)
        self.best_result.setFont(QFont("Microsoft YaHei", 12))
        self.best_result.setAlignment(Qt.AlignCenter)
        self.best_result.setStyleSheet("margin: 10px 0; padding: 10px; background: #e8f4f8; border-radius: 5px;")

        self.top3_label = QLabel("top 3 分类结果：", self)
        self.top3_label.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        self.top3_result = QLabel("", self)
        self.top3_result.setFont(QFont("Microsoft YaHei", 10))

        self.fig = Figure(figsize=(5, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvas(self.fig)
        self.ax.set_title("各类别置信度", fontsize=10)
        self.ax.set_xlabel("类别")
        self.ax.set_ylabel("置信度")
        plt.xticks(rotation=45, ha='right')
        self.fig.tight_layout()

        self.result_layout.addWidget(self.best_result)
        self.result_layout.addWidget(self.top3_label)
        self.result_layout.addWidget(self.top3_result)
        self.result_layout.addWidget(self.canvas)
        result_group.setLayout(self.result_layout)
        mid_splitter.addWidget(result_group)

        mid_splitter.setSizes([500, 500])
        main_layout.addWidget(mid_splitter, stretch=2)

        # 3. 底部：历史记录区
        history_group = QGroupBox("分类历史")
        history_layout = QVBoxLayout()

        self.history_list = QListWidget(self)
        self.history_list.setAlternatingRowColors(True)
        self.history_list.itemClicked.connect(self.load_history_item)

        history_btn_layout = QHBoxLayout()
        self.clear_btn = QPushButton("清空历史", self)
        self.clear_btn.clicked.connect(self.clear_history)
        self.export_btn = QPushButton("导出结果", self)
        self.export_btn.clicked.connect(self.export_history)

        history_btn_layout.addWidget(self.clear_btn)
        history_btn_layout.addWidget(self.export_btn)

        history_layout.addWidget(self.history_list)
        history_layout.addLayout(history_btn_layout)
        history_group.setLayout(history_layout)
        main_layout.addWidget(history_group, stretch=1)

        # 4. 进度条
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

    def select_model(self):
        """选择并加载模型"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择模型文件", "", "PyTorch模型 (*.pth *.pt);;所有文件 (*.*)"
        )
        if file_path:
            self.model_path = file_path
            self.model_edit.setText(file_path)
            try:
                self.inferencer = ModelInferencer(
                    model_path=file_path,
                    class_names=self.class_names,
                    device="cuda"
                )
                self.model_status.setText("✅ 模型加载成功")
                self.model_status.setStyleSheet("color: green; font-weight: bold;")
                self.infer_btn.setEnabled(True)
                device_name = "GPU (CUDA)" if self.inferencer.device.type == "cuda" else "CPU"
                self.device_label.setText(f"设备：{device_name}")
                QMessageBox.information(self, "成功", "模型加载成功！")
            except Exception as e:
                self.model_status.setText("❌ 模型加载失败")
                self.model_status.setStyleSheet("color: red; font-weight: bold;")
                QMessageBox.critical(self, "错误", f"模型加载失败：{str(e)}")

    def upload_image(self):
        """上传图片"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp);;所有文件 (*.*)"
        )
        if file_path:
            self.current_image_path = file_path
            self.display_image(file_path)

    def capture_image(self):
        """相机拍摄（纯 PyQt5 实时显示，完美兼容 opencv-python-headless）"""
        try:
            # 尝试打开摄像头，先用 CAP_DSHOW，不行再默认
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(0)

            if not self.cap.isOpened():
                QMessageBox.warning(self, "警告", "无法打开相机！\n请检查摄像头是否被其他软件占用。")
                return

            # 创建一个 PyQt 弹窗来显示画面
            from PyQt5.QtWidgets import QDialog, QVBoxLayout, QLabel, QPushButton, QHBoxLayout
            from PyQt5.QtCore import QTimer
            from PyQt5.QtGui import QImage, QPixmap

            dialog = QDialog(self)
            dialog.setWindowTitle("相机 - 按拍摄键或退出")
            dialog.resize(640, 520)

            layout = QVBoxLayout(dialog)
            video_label = QLabel()
            video_label.setStyleSheet("background: black;")
            video_label.setMinimumSize(640, 480)
            layout.addWidget(video_label)

            btn_layout = QHBoxLayout()
            capture_btn = QPushButton("拍摄照片")
            cancel_btn = QPushButton("退出")
            btn_layout.addWidget(capture_btn)
            btn_layout.addWidget(cancel_btn)
            layout.addLayout(btn_layout)

            timer = QTimer()

            def update_frame():
                ret, frame = self.cap.read()
                if ret:
                    # 将 OpenCV 的 BGR 格式转换为 PyQt 的 RGB 格式
                    rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    h, w, ch = rgb_image.shape
                    bytes_per_line = ch * w
                    qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                    video_label.setPixmap(QPixmap.fromImage(qt_img).scaled(640, 480, Qt.KeepAspectRatio))

            def do_capture():
                ret, frame = self.cap.read()
                if ret:
                    temp_dir = "temp_captures"
                    os.makedirs(temp_dir, exist_ok=True)
                    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    temp_path = os.path.join(temp_dir, f"capture_{timestamp}.jpg")

                    if cv2.imwrite(temp_path, frame):
                        self.current_image_path = temp_path
                        self.display_image(temp_path)
                        QMessageBox.information(self, "成功", f"照片已保存至：{temp_path}")
                        dialog.accept()
                    else:
                        QMessageBox.warning(self, "警告", "照片保存失败！")
                else:
                    QMessageBox.warning(self, "警告", "无法获取画面！")

            capture_btn.clicked.connect(do_capture)
            cancel_btn.clicked.connect(dialog.reject)

            timer.timeout.connect(update_frame)
            timer.start(30)  # 每30毫秒刷新一次

            dialog.exec_()

            # 关闭弹窗后释放摄像头资源
            timer.stop()
            self.cap.release()

        except Exception as e:
            QMessageBox.critical(self, "错误", f"相机操作失败：{str(e)}")
            if hasattr(self, 'cap') and self.cap:
                self.cap.release()

    def display_image(self, image_path):
        """显示图片并重置结果区域"""
        try:
            pixmap = QPixmap(image_path)
            if not pixmap.isNull():
                scaled_pixmap = pixmap.scaled(
                    self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                self.image_label.setPixmap(scaled_pixmap)
                # 重置结果显示
                self.best_result.setText("等待分类...")
                self.top3_result.setText("")
                self.ax.clear()
                self.canvas.draw()
        except Exception as e:
            QMessageBox.warning(self, "警告", f"无法显示图片：{str(e)}")

    def start_infer(self):
        """开始推理"""
        if not self.current_image_path:
            QMessageBox.warning(self, "警告", "请先上传图片或拍摄照片！")
            return
        if not self.inferencer:
            QMessageBox.warning(self, "警告", "请先加载模型！")
            return

        # 显示进度条
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # 无限滚动
        self.infer_btn.setEnabled(False)

        # 启动推理线程
        self.infer_thread = InferThread(self.inferencer, self.current_image_path)
        self.infer_thread.infer_finished.connect(self.handle_infer_result)
        self.infer_thread.infer_error.connect(self.handle_infer_error)
        self.infer_thread.finished.connect(self.infer_thread_finished)
        self.infer_thread.start()

    def handle_infer_result(self, result, image_path):
        """处理推理结果并播报语音"""
        try:
            best_class_zh = self.inferencer.get_chinese_name(result["best_class"])
            best_prob = result["best_prob"]
            top3_classes_zh = [(self.inferencer.get_chinese_name(cls), prob) for cls, prob in result["top3"]]

            # 语音播报结果 - 使用系统语音引擎，支持多次播报
            self.tts.speak(f"分类完成，最佳结果是{best_class_zh}，置信度{best_prob:.2%}")

            # 更新UI显示
            self.best_result.setText(f"最佳分类：{best_class_zh}\n置信度：{best_prob:.4f} ({best_prob:.2%})")

            top3_text = ""
            for i, (cls, prob) in enumerate(top3_classes_zh, 1):
                top3_text += f"{i}. {cls}: {prob:.4f} ({prob:.2%})\n"
            self.top3_result.setText(top3_text)

            # 更新柱状图
            self.ax.clear()
            x = [self.inferencer.get_chinese_name(cls) for cls in self.class_names]
            y = result["all_probs"]
            best_class_idx = self.class_names.index(result["best_class"])
            colors = ['#ff6b6b' if i == best_class_idx else '#4ecdc4' for i in range(len(x))]
            self.ax.bar(x, y, color=colors)
            self.ax.set_title("各类别置信度", fontsize=10)
            self.ax.set_xlabel("类别")
            self.ax.set_ylabel("置信度")
            self.ax.set_ylim(0, 1.0)
            plt.xticks(rotation=45, ha='right')
            self.fig.tight_layout()
            self.canvas.draw()

            # 添加到历史记录
            record_text = f"{os.path.basename(image_path)} -> {best_class_zh} ({best_prob:.2%})"
            self.history_records.append({
                "text": record_text,
                "image_path": image_path,
                "result": result
            })
            self.history_list.addItem(record_text)
        except Exception as e:
            QMessageBox.warning(self, "处理结果失败", f"显示结果时出错：{str(e)}")

    def handle_infer_error(self, error_msg):
        """处理推理错误"""
        QMessageBox.critical(self, "推理错误", error_msg)
        self.infer_thread_finished()  # 确保进度条隐藏

    def infer_thread_finished(self):
        """推理线程结束后清理"""
        self.progress_bar.setVisible(False)
        self.infer_btn.setEnabled(True)
        QApplication.processEvents()

    def load_history_item(self, item):
        """加载历史记录"""
        index = self.history_list.row(item)
        if 0 <= index < len(self.history_records):
            record = self.history_records[index]
            self.display_image(record["image_path"])

            best_class_zh = self.inferencer.get_chinese_name(record["result"]["best_class"])
            best_prob = record["result"]["best_prob"]
            self.best_result.setText(f"最佳分类：{best_class_zh}\n置信度：{best_prob:.4f} ({best_prob:.2%})")

            top3_text = ""
            top3_classes_zh = [(self.inferencer.get_chinese_name(cls), prob) for cls, prob in record["result"]["top3"]]
            for i, (cls, prob) in enumerate(top3_classes_zh, 1):
                top3_text += f"{i}. {cls}: {prob:.4f} ({prob:.2%})\n"
            self.top3_result.setText(top3_text)

            self.ax.clear()
            x = [self.inferencer.get_chinese_name(cls) for cls in self.class_names]
            y = record["result"]["all_probs"]
            best_class_idx = self.class_names.index(record["result"]["best_class"])
            colors = ['#ff6b6b' if i == best_class_idx else '#4ecdc4' for i in range(len(x))]
            self.ax.bar(x, y, color=colors)
            self.ax.set_title("各类别置信度", fontsize=10)
            self.ax.set_xlabel("类别")
            self.ax.set_ylabel("置信度")
            self.ax.set_ylim(0, 1.0)
            plt.xticks(rotation=45, ha='right')
            self.fig.tight_layout()
            self.canvas.draw()

    def clear_history(self):
        """清空历史记录"""
        if self.history_records:
            reply = QMessageBox.question(self, "确认", "确定要清空所有历史记录吗？",
                                         QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply == QMessageBox.Yes:
                self.history_records.clear()
                self.history_list.clear()
        else:
            QMessageBox.information(self, "提示", "历史记录为空，无需清空！")

    def export_history(self):
        """导出历史记录"""
        if not self.history_records:
            QMessageBox.information(self, "提示", "没有历史记录可导出！")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "导出历史记录", "", "文本文件 (*.txt);;所有文件 (*.*)"
        )

        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("动物图像分类历史记录\n")
                    f.write("=" * 50 + "\n\n")

                    for i, record in enumerate(self.history_records, 1):
                        f.write(f"记录 {i}：\n")
                        f.write(f"图片路径：{record['image_path']}\n")

                        best_class_zh = self.inferencer.get_chinese_name(record["result"]["best_class"])
                        best_prob = record["result"]["best_prob"]
                        f.write(f"最佳分类：{best_class_zh}，置信度：{best_prob:.4f} ({best_prob:.2%})\n")

                        f.write("Top 3 分类结果：\n")
                        for j, (cls, prob) in enumerate(record["result"]["top3"], 1):
                            cls_zh = self.inferencer.get_chinese_name(cls)
                            f.write(f"  {j}. {cls_zh}：{prob:.4f} ({prob:.2%})\n")

                        f.write("-" * 50 + "\n")

                QMessageBox.information(self, "成功", f"历史记录已导出至：{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"导出失败：{str(e)}")

    def closeEvent(self, event):
        """窗口关闭时释放资源"""
        # 停止所有线程
        if hasattr(self, 'infer_thread') and self.infer_thread.isRunning():
            self.infer_thread.terminate()
        if hasattr(self.tts, 'thread') and self.tts.thread and self.tts.thread.isRunning():
            self.tts.thread.requestInterruption()
            self.tts.thread.wait()
        # 释放相机资源（如果有）
        cv2.destroyAllWindows()
        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        event.accept()


# -------------------------- 程序入口 --------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    font = QFont("Microsoft YaHei")
    app.setFont(font)

    window = AnimalClassificationUI()
    window.show()
    sys.exit(app.exec_())
