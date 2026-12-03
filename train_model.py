import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import torchvision.models as models
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# -------------------------- 配置Matplotlib字体支持中文 --------------------------
# 更可靠的中文字体配置，适配不同操作系统
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "SimSun", "WenQuanYi Zen Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


# -------------------------- 1. 通道注意力模块 --------------------------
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


# -------------------------- 2. 迁移学习模型（ResNet50+通道注意力） --------------------------
class AdvancedCNNWithPretrain(nn.Module):
    def __init__(self, num_class):
        super().__init__()
        # 加载预训练ResNet50
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        # 冻结前50%的层
        total_params = list(self.backbone.parameters())
        for param in total_params[:len(total_params) // 2]:
            param.requires_grad = False

        # 替换ResNet的 avgpool 为自适应池化，添加通道注意力
        self.backbone.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.channel_attention = ChannelAttention(2048)  # ResNet50最后一层通道数为2048

        # 自定义分类头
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


# -------------------------- 3. 数据加载与预处理 --------------------------
def get_data_loaders(data_root, batch_size=32):
    """获取训练集和测试集的数据加载器"""
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.RandomGrayscale(p=0.05),
        transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    # 加载数据集
    trainset = datasets.ImageFolder(root=os.path.join(data_root, 'train'), transform=train_transform)
    testset = datasets.ImageFolder(root=os.path.join(data_root, 'test'), transform=test_transform)

    print("=== 训练时的类别顺序 ===")
    print(trainset.classes)
    print("======================")

    # 数据加载器
    train_loader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True,
        num_workers=2 if os.name == 'nt' else 4,
        pin_memory=True, drop_last=True
    )
    test_loader = DataLoader(
        testset, batch_size=batch_size, shuffle=False,
        num_workers=2 if os.name == 'nt' else 4,
        pin_memory=True
    )

    return train_loader, test_loader, trainset, testset


# -------------------------- 4. 训练与评估工具函数 --------------------------
def train(model, train_loader, test_loader, criterion, optimizer, scheduler,
          num_epochs, save_path, device):
    best_acc = 0.0
    patience = 15
    no_improve_epoch = 0
    training_log = []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for inputs, labels in tqdm(
                train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}", unit="batch"
        ):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)

        epoch_train_loss = running_loss / len(train_loader.dataset)
        print(f"\nEpoch [{epoch + 1}/{num_epochs}]，训练损失：{epoch_train_loss:.4f}")

        val_acc, val_loss = evaluate(model, test_loader, criterion, device)
        training_log.append({
            "epoch": epoch + 1, "train_loss": epoch_train_loss,
            "val_loss": val_loss, "val_acc": val_acc
        })

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"当前学习率：{current_lr:.6f}")

        if val_acc > best_acc:
            best_acc = val_acc
            save_model(model, save_path)
            print(f"✅ 模型更新保存，最佳准确率：{best_acc:.2f}%")
            no_improve_epoch = 0
        else:
            no_improve_epoch += 1
            print(f"❌ 连续{no_improve_epoch}个epoch无提升（最佳：{best_acc:.2f}%）")

        if no_improve_epoch >= patience:
            print(f"\n⚠️ 连续{patience}个epoch无提升，提前停止训练")
            break

    print(f"\n训练结束 | 最终最佳测试准确率：{best_acc:.2f}%")
    return best_acc, training_log


def evaluate(model, test_loader, criterion, device):
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            test_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_val_loss = test_loss / total
    val_acc = 100.0 * correct / total
    print(f"📊 验证集：损失{avg_val_loss:.4f}，准确率{val_acc:.2f}%")
    return val_acc, avg_val_loss


def save_model(model, save_path):
    save_dir = os.path.dirname(save_path)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    torch.save(model.state_dict(), save_path)
    print(f"模型保存路径：{save_path}")


def plot_confusion_matrix(model, test_loader, class_names, device, save_path="confusion_matrix.png"):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    cm_percent = cm / cm.sum(axis=1)[:, np.newaxis] * 100

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm_percent, annot=True, fmt='.1f', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        cbar_kws={"label": "准确率(%)"}
    )
    plt.xlabel('预测类别', fontsize=12)
    plt.ylabel('真实类别', fontsize=12)
    plt.title('类别混淆矩阵', fontsize=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"混淆矩阵已保存至：{save_path}")
    plt.show()


def plot_training_curves(training_log, save_path="training_curves.png"):
    """绘制训练过程中的损失和准确率曲线"""
    epochs = [log["epoch"] for log in training_log]
    train_losses = [log["train_loss"] for log in training_log]
    val_losses = [log["val_loss"] for log in training_log]
    val_accs = [log["val_acc"] for log in training_log]

    plt.figure(figsize=(14, 6))

    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="训练损失", marker='o', markersize=4)
    plt.plot(epochs, val_losses, label="验证损失", marker='s', markersize=4)
    plt.xlabel("Epoch")
    plt.ylabel("损失值")
    plt.title("训练与验证损失曲线")
    plt.legend()
    plt.grid(alpha=0.3)

    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_accs, label="验证准确率", color="orange", marker='^', markersize=4)
    plt.xlabel("Epoch")
    plt.ylabel("准确率(%)")
    plt.title("验证准确率曲线")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"训练曲线已保存至：{save_path}")
    plt.show()


# -------------------------- 5. 主训练流程 --------------------------
if __name__ == '__main__':
    # 配置参数
    data_root = r'animal_data'
    num_epochs = 8
    learning_rate = 3e-4
    batch_size = 32
    save_path = r"model_pth_old_1\best_pretrain.pth"

    # 确保保存模型的文件夹存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")

    # 加载数据
    train_loader, test_loader, trainset, testset = get_data_loaders(data_root, batch_size)
    num_class = len(trainset.classes)

    # 打印数据集信息（只打印一次）
    print(f"数据集类别数：{num_class}，类别名称：{trainset.classes}")
    print(f"训练集样本数：{len(trainset)}，测试集样本数：{len(testset)}")

    # 模型初始化
    model = AdvancedCNNWithPretrain(num_class=num_class).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    # 开始训练
    print("\n=== 开始训练（迁移学习模型） ===")
    best_acc, training_log = train(
        model, train_loader, test_loader,
        criterion, optimizer, scheduler,
        num_epochs, save_path, device
    )

    # 绘制训练曲线
    plot_training_curves(training_log)

    # 加载最佳模型评估 (添加 map_location 防止跨设备报错)
    print("\n=== 加载最佳模型评估 ===")
    model.load_state_dict(torch.load(save_path, map_location=device))
    final_acc, final_loss = evaluate(model, test_loader, criterion, device)

    # 绘制混淆矩阵
    plot_confusion_matrix(model, test_loader, trainset.classes, device)