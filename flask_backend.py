import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import io
import base64
import time
import datetime

import torch
import numpy as np
import matplotlib

matplotlib.use('Agg')  # 非交互式后端，适合Flask
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from flask import Flask, render_template, request, redirect, url_for, jsonify, send_from_directory
from flask import session as flask_session
from PIL import Image
from torchvision import transforms
import torch.nn as nn
import torchvision.models as models
import cv2
import tempfile
import uuid
import logging
from logging.handlers import RotatingFileHandler
import os
from flask_session import Session
import tempfile



# 配置中文字体
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

# 初始化Flask应用
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'  # 用于session管理
# 配置会话存储到文件系统
app.config['SESSION_TYPE'] = 'filesystem'
app.config['SESSION_FILE_DIR'] = os.path.join(tempfile.gettempdir(), 'flask_session')
app.config['SESSION_PERMANENT'] = True  # 会话持久化
app.config['PERMANENT_SESSION_LIFETIME'] = 3600  # 会话有效期1小时

# 初始化会话扩展
Session(app)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['TEMP_FOLDER'] = 'temp'
app.config['MAX_CONTENT_LENGTH'] = 150 * 1024 * 1024  # 16MB

# 配置日志
if not os.path.exists('logs'):
    os.mkdir('logs')
file_handler = RotatingFileHandler('logs/app.log', maxBytes=10240, backupCount=10)
file_handler.setFormatter(logging.Formatter(
    '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
))
file_handler.setLevel(logging.INFO)

app.logger.addHandler(file_handler)
app.logger.setLevel(logging.INFO)
app.logger.info('动物图像分类系统启动')
# 创建必要的文件夹
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['TEMP_FOLDER'], exist_ok=True)

# 动物类别名称
class_names = ['大象', '松鼠', '牛', '狗', '猫', '羊', '蜘蛛', '蝴蝶', '马', '鸡']

# 全局变量 - 模型和推理器
model_inferencer = None
model_loaded = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
            app.logger.info(f"尝试加载模型: {model_path}")
            model = AdvancedCNNWithPretrain(num_class=self.num_class).to(self.device)

            # 尝试加载模型状态字典
            checkpoint = torch.load(model_path, map_location=self.device)

            # 检查是否是完整的检查点还是仅状态字典
            if 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
                app.logger.info("从检查点加载状态字典成功")
            else:
                model.load_state_dict(checkpoint)
                app.logger.info("直接加载状态字典成功")

            model.eval()
            app.logger.info("模型加载完成并设置为评估模式")
            return model
        except KeyError as e:
            app.logger.error(f"模型结构不匹配: 缺少键 {str(e)}", exc_info=True)
            raise RuntimeError(f"模型结构不匹配: 缺少必要的网络层 - {str(e)}")
        except RuntimeError as e:
            app.logger.error(f"模型加载运行时错误: {str(e)}", exc_info=True)
            raise RuntimeError(f"模型加载失败: 权重与模型结构不兼容 - {str(e)}")
        except Exception as e:
            app.logger.error(f"模型加载失败: {str(e)}", exc_info=True)
            raise RuntimeError(f"模型加载失败: {str(e)}")

    def get_chinese_name(self, class_name):
        return self.class_name_mapping.get(class_name, class_name)

    def predict(self, image_path):
        """预测方法"""
        try:
            # 验证图片有效性
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"图片文件不存在：{image_path}")

            # 加载并预处理图片
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((512, 512))  # 缩小图片
            input_tensor = self.transform(image).unsqueeze(0).to(self.device)

            # 推理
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


# -------------------------- 辅助函数 --------------------------
def generate_plot(all_probs, best_class_idx):
    """生成置信度柱状图并返回base64编码"""
    fig = Figure(figsize=(8, 4), dpi=100)
    ax = fig.add_subplot(111)

    x = class_names
    y = all_probs
    colors = ['#ff6b6b' if i == best_class_idx else '#4ecdc4' for i in range(len(x))]

    ax.bar(x, y, color=colors)
    ax.set_title("各类别置信度")
    ax.set_xlabel("类别")
    ax.set_ylabel("置信度")
    ax.set_ylim(0, 1.0)
    plt.xticks(rotation=45, ha='right')
    fig.tight_layout()

    # 保存到内存
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)

    # 转换为base64
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    buf.close()

    return img_base64


def init_session():
    """初始化会话数据，确保数据结构正确"""
    if 'history' not in flask_session:
        flask_session['history'] = []
    if 'current_image' not in flask_session:
        flask_session['current_image'] = None
    if 'current_result' not in flask_session:
        flask_session['current_result'] = None
    # 保存会话修改
    flask_session.modified = True


def save_uploaded_image(file):
    """保存上传的图片并返回路径"""
    if file.filename == '':
        return None

    # 生成唯一文件名
    file_ext = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else 'jpg'
    filename = f"{uuid.uuid4()}.{file_ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    # 保存文件
    file.save(filepath)
    return filename  # 返回文件名而非完整路径


def save_captured_image(data_url):
    """保存从摄像头捕获的图片"""
    # 解析base64数据
    header, data = data_url.split(',', 1)
    image_data = base64.b64decode(data)

    # 生成唯一文件名
    filename = f"capture_{uuid.uuid4()}.jpg"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    # 保存文件
    with open(filepath, 'wb') as f:
        f.write(image_data)

    return filename  # 返回文件名而非完整路径


# -------------------------- 路由 --------------------------
@app.route('/')
def index():
    """主页面"""
    init_session()
    current_year = datetime.datetime.now().year  # 在视图函数中获取当前年份
    # 将session数据作为模板变量传递
    return render_template('index.html',
                           model_loaded=model_loaded,
                           device=device.type,
                           history=flask_session['history'],
                           current_image=flask_session['current_image'],
                           current_result=flask_session['current_result'],
                           current_year=current_year,
                           class_names=class_names)  # 传递class_names变量


@app.route('/load_model', methods=['POST'])
def load_model():
    """加载    加载模型文件
    增加详细错误日志输出，帮助定位问题
    """
    global model_inferencer, model_loaded

    try:
        if 'model_file' not in request.files:
            return jsonify({'status': 'error', 'message': '未找到模型文件'})

        model_file = request.files['model_file']
        if model_file.filename == '':
            return jsonify({'status': 'error', 'message': '未选择模型文件'})

        # 保存上传的模型文件
        model_path = os.path.join(app.config['TEMP_FOLDER'], model_file.filename)
        model_file.save(model_path)
        print(f"[DEBUG] 模型文件已保存至: {model_path}")

        # 检查文件是否有效
        if not os.path.exists(model_path):
            return jsonify({'status': 'error', 'message': '模型文件保存失败'})

        file_size = os.path.getsize(model_path)
        print(f"[DEBUG] 模型文件大小: {file_size} 字节")
        if file_size < 1024 * 100:  # 小于100KB可能是无效模型
            return jsonify({'status': 'error', 'message': '模型文件过小，可能损坏或不是有效模型'})

        # 尝试加载模型
        print(f"[DEBUG] 开始加载模型: {model_path}")
        model_inferencer = ModelInferencer(model_path, class_names, device.type)
        model_loaded = True
        print(f"[DEBUG] 模型加载成功，使用设备: {device.type}")

        # 清理临时文件
        if os.path.exists(model_path):
            os.remove(model_path)

        return jsonify({
            'status': 'success',
            'message': '模型加载成功',
            'device': device.type
        })
    except Exception as e:
        # 输出完整错误堆栈到控制台
        import traceback
        error_stack = traceback.format_exc()
        print(f"[ERROR] 模型加载失败:\n{error_stack}")

        # 返回简化的错误信息给前端
        return jsonify({
            'status': 'error',
            'message': f'模型加载失败: {str(e)}'
        }), 500


@app.route('/upload_image', methods=['POST'])
def upload_image():
    """处理上传的图片"""
    init_session()

    if 'image_file' not in request.files:
        return jsonify({'status': 'error', 'message': '未找到图片文件'})

    image_file = request.files['image_file']
    if image_file.filename == '':
        return jsonify({'status': 'error', 'message': '未选择图片文件'})

    try:
        # 保存图片
        image_path = save_uploaded_image(image_file)
        if not image_path:
            return jsonify({'status': 'error', 'message': '图片保存失败'})

        # 更新会话
        flask_session['current_image'] = image_path
        flask_session['current_result'] = None

        return jsonify({
            'status': 'success',
            'message': '图片上传成功',
            'image_path': image_path
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'图片处理失败: {str(e)}'})


@app.route('/capture_image', methods=['POST'])
def capture_image():
    """处理从摄像头捕获的图片"""
    init_session()

    data = request.get_json()
    if not data or 'image_data' not in data:
        return jsonify({'status': 'error', 'message': '未收到图片数据'})

    try:
        # 保存图片
        image_path = save_captured_image(data['image_data'])

        # 更新会话
        flask_session['current_image'] = image_path
        flask_session['current_result'] = None

        return jsonify({
            'status': 'success',
            'message': '照片拍摄成功',
            'image_path': image_path
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'照片处理失败: {str(e)}'})


@app.route('/classify', methods=['POST'])
def classify():
    """对当前图片进行分类"""
    init_session()
    app.logger.info("收到分类请求")  # 添加日志

    if not model_loaded or model_inferencer is None:
        app.logger.warning("模型未加载就尝试分类")  # 添加日志
        return jsonify({'status': 'error', 'message': '请先加载模型'})

    if not flask_session['current_image']:
        app.logger.warning("没有上传图片就尝试分类")  # 添加日志
        return jsonify({'status': 'error', 'message': '请先上传图片'})

    try:
        # 获取完整图片路径
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], flask_session['current_image'])
        app.logger.info(f"开始分类图片: {image_path}")  # 添加日志

        # 进行预测
        result = model_inferencer.predict(image_path)
        app.logger.info(f"分类完成: {result['best_class']}")  # 添加日志

        # 生成置信度图表
        best_class_idx = class_names.index(result['best_class'])
        plot_base64 = generate_plot(result['all_probs'], best_class_idx)

        # 格式化结果
        formatted_top3 = []
        for cls, prob in result['top3']:
            formatted_top3.append({
                'class': cls,
                'percentage': f'{prob * 100:.2f}%'
            })

        # 准备语音文本
        speak_text = f"识别结果为{result['best_class']}，置信度为{result['best_prob'] * 100:.2f}%"

        # 准备返回结果
        response_result = {
            'best_class': result['best_class'],
            'best_percentage': f"{result['best_prob'] * 100:.2f}%",
            'top3': formatted_top3,
            'plot': plot_base64,
            'speak_text': speak_text
        }

        # 更新会话
        flask_session['current_result'] = response_result

        # 添加到历史记录
        history_item = {
            'id': len(flask_session['history']) + 1,
            'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'image_path': flask_session['current_image'],
            'best_class': result['best_class'],
            'best_percentage': f"{result['best_prob'] * 100:.2f}%",
            'top3_classes': [item['class'] for item in formatted_top3],
            'top3_percentages': [item['percentage'] for item in formatted_top3]
        }
        flask_session['history'].append(history_item)
        # 明确标记会话已修改
        flask_session.modified = True

        return jsonify({
            'status': 'success', **response_result
        })
    except Exception as e:
        app.logger.error(f"分类过程出错: {str(e)}", exc_info=True)  # 添加日志
        return jsonify({'status': 'error', 'message': f'分类失败: {str(e)}'})


@app.route('/history/<int:item_id>', methods=['GET'])
def get_history_item(item_id):
    """获取历史记录项"""
    init_session()

    # 查找历史记录项
    for item in flask_session['history']:
        if item['id'] == item_id:
            # 重新生成top3格式（适配新的历史记录结构）
            top3 = []
            for cls, percentage in zip(item['top3_classes'], item['top3_percentages']):
                top3.append({
                    'class': cls,
                    'percentage': percentage
                })

            return jsonify({
                'status': 'success',
                'image_path': item['image_path'],
                'best_class': item['best_class'],
                'best_percentage': item['best_percentage'],
                'top3': top3,
                # 重新生成置信度图表（需要确保generate_plot函数可用）
                'plot': generate_history_plot(item['image_path'])
            })

    return jsonify({'status': 'error', 'message': '未找到历史记录'})


def generate_history_plot(image_path):
    """为历史记录项重新生成置信度图表"""
    try:
        # 获取完整图片路径
        full_path = os.path.join(app.config['UPLOAD_FOLDER'], image_path)

        # 进行预测以获取概率数据
        result = model_inferencer.predict(full_path)

        # 生成图表
        best_class_idx = class_names.index(result['best_class'])
        return generate_plot(result['all_probs'], best_class_idx)
    except Exception as e:
        app.logger.error(f"生成历史记录图表失败: {str(e)}")
        # 返回一个默认图表或空值
        return ""


@app.route('/clear_history', methods=['POST'])
def clear_history():
    """清空历史记录"""
    init_session()
    flask_session['history'] = []
    flask_session['current_image'] = None
    flask_session['current_result'] = None
    # 明确标记会话已修改
    flask_session.modified = True
    return jsonify({'status': 'success', 'message': '历史记录已清空'})


@app.route('/export_history', methods=['GET'])
def export_history():
    """导出历史记录"""
    init_session()

    if not flask_session['history']:
        app.logger.warning("尝试导出空历史记录")
        return jsonify({'status': 'error', 'message': '没有历史记录可导出'})

    try:
        # 生成导出文件
        filename = f"history_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        temp_folder = app.config['TEMP_FOLDER']
        filepath = os.path.join(temp_folder, filename)

        # 确保临时文件夹存在
        os.makedirs(temp_folder, exist_ok=True)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("动物图像分类系统 - 历史记录\n")
            f.write(f"导出时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 50 + "\n\n")

            for i, item in enumerate(flask_session['history'], 1):
                f.write(f"记录 {i}:\n")
                f.write(f"时间: {item['timestamp']}\n")
                f.write(f"图片: {item['image_path']}\n")
                f.write(f"最佳分类: {item['best_class']} ({item['best_percentage']})\n")
                f.write("Top 3 结果:\n")

                # 确保top3数据存在且格式正确
                if 'top3_classes' in item and 'top3_percentages' in item:
                    for j in range(min(len(item['top3_classes']), len(item['top3_percentages']))):
                        f.write(f"  {j + 1}. {item['top3_classes'][j]} ({item['top3_percentages'][j]})\n")
                else:
                    f.write("  无详细分类数据\n")

                f.write("\n" + "-" * 40 + "\n\n")

        # 验证文件是否正确创建
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"导出文件创建失败: {filepath}")

        app.logger.info(f"历史记录导出成功: {filepath}")
        return jsonify({
            'status': 'success',
            'message': '历史记录导出成功',
            'file_path': filename
        })
    except Exception as e:
        app.logger.error(f"导出历史记录失败: {str(e)}", exc_info=True)
        return jsonify({'status': 'error', 'message': f'导出失败: {str(e)}'})


@app.route('/test_tts', methods=['GET'])
def api_test_tts():
    """测试语音合成功能"""
    return jsonify({
        'status': 'success',
        'speak_text': '测试语音播报功能正常'
    })


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """提供上传文件的访问"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/temp/<filename>')
def temp_file(filename):
    """提供临时文件的访问"""
    try:
        temp_folder = app.config['TEMP_FOLDER']
        file_path = os.path.join(temp_folder, filename)

        # 验证文件存在
        if not os.path.exists(file_path):
            app.logger.error(f"临时文件不存在: {file_path}")
            return "文件不存在", 404

        # 验证文件在临时文件夹内（安全检查）
        if not os.path.abspath(file_path).startswith(os.path.abspath(temp_folder)):
            app.logger.warning(f"尝试访问临时文件夹外的文件: {filename}")
            return "访问被拒绝", 403

        app.logger.info(f"提供临时文件下载: {filename}")
        return send_from_directory(temp_folder, filename, as_attachment=True)
    except Exception as e:
        app.logger.error(f"临时文件访问错误: {str(e)}")
        return "文件访问错误", 500


# 测试相关代码
import pytest
from flask.testing import FlaskClient
from io import BytesIO
from PIL import Image as PILImage
from werkzeug.datastructures import FileStorage


@pytest.fixture
def client():
    """创建测试客户端 fixture"""
    app.config['TESTING'] = True
    app.config['SESSION_TYPE'] = 'filesystem'
    app.config['UPLOAD_FOLDER'] = 'test_uploads'  # 测试专用上传文件夹
    app.config['TEMP_FOLDER'] = 'test_temp'  # 测试专用临时文件夹

    # 创建测试文件夹
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['TEMP_FOLDER'], exist_ok=True)

    with app.test_client() as client:
        with app.app_context():
            yield client

    # 清理测试文件
    for folder in [app.config['UPLOAD_FOLDER'], app.config['TEMP_FOLDER']]:
        if os.path.exists(folder):
            for file in os.listdir(folder):
                os.remove(os.path.join(folder, file))
            os.rmdir(folder)


def test_tts(client: FlaskClient):
    """测试语音合成功能"""
    response = client.get('/test_tts')
    assert response.status_code == 200

    data = response.get_json()
    assert data['status'] == 'success'
    assert data['speak_text'] == '测试语音播报功能正常'


def test_index_route(client: FlaskClient):
    """测试首页路由"""
    response = client.get('/')
    assert response.status_code == 200


def test_clear_history(client: FlaskClient):
    """测试清空历史记录功能"""
    response = client.post('/clear_history')
    assert response.status_code == 200

    data = response.get_json()
    assert data['status'] == 'success'


def test_export_history_empty(client: FlaskClient):
    """测试导出空历史记录"""
    # 先清空历史记录
    client.post('/clear_history')

    # 测试导出
    response = client.get('/export_history')
    assert response.status_code == 200

    data = response.get_json()
    assert data['status'] == 'error'
    assert '没有历史记录可导出' in data['message']


def create_test_image():
    """创建测试用的图片文件对象"""
    img = PILImage.new('RGB', (200, 200), color='red')
    img_byte_arr = BytesIO()
    img.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)

    # 创建FileStorage对象
    return FileStorage(
        stream=img_byte_arr,
        filename='test.png',
        content_type='image/png'
    )


def test_upload_image(client: FlaskClient):
    """测试图片上传功能"""
    # 创建测试图片
    img_file = create_test_image()

    # 模拟上传
    response = client.post(
        '/upload_image',
        data={'image_file': img_file},
        content_type='multipart/form-data'
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data['status'] == 'success'
    assert 'image_path' in data


# 防止路由函数被pytest识别为测试用例
#test_tts.__test__ = False

if __name__ == '__main__':
    plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "SimSun"]
    # 添加 use_reloader=False 禁用自动重载
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)


