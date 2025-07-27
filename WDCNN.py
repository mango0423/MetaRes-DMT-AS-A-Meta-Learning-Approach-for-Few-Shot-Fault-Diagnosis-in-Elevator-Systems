import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
import numpy as np
import os
from PIL import Image
from collections import defaultdict
import random
import datetime
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 环境配置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
os.environ['TORCH_HOME'] = 'D:\\pretrained'


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(512)
# 数据集类
class FaultDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.samples = []
        self.transform = transform
        self.class_sample_counts = defaultdict(int)
        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            img_names = os.listdir(cls_dir)
            self.class_sample_counts[cls] = len(img_names)
            for img_name in img_names:
                img_path = os.path.join(cls_dir, img_name)
                self.samples.append((img_path, self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('L')
        if self.transform:
            img = self.transform(img)
        return img, label

# 数据集划分
def split_dataset(dataset, train_ratio=0.8):
    class_indices = defaultdict(list)
    for idx, (_, label) in enumerate(dataset.samples):
        class_indices[label].append(idx)
    train_indices, val_indices = [], []
    for label, indices in class_indices.items():
        n_train = int(len(indices) * train_ratio)
        np.random.shuffle(indices)
        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train:])
    return train_indices, val_indices


# 数据增强
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485], std=[0.229])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485], std=[0.229])
])

class WDCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(WDCNN, self).__init__()

        self.layer1 = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=64, stride=16, padding=24),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )

        self.layer2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2))

        self.layer3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )  # 32, 12,12     (24-2) /2 +1

        self.layer4 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )  # 32, 12,12     (24-2) /2 +1

        self.layer5 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
            # nn.AdaptiveMaxPool1d(4)
        )  # 32, 12,12     (24-2) /2 +1

        self.fc = nn.Sequential(
            nn.Linear(6208, 100),
            nn.ReLU(inplace=True),
            nn.Linear(100, num_classes)
        )

    def forward(self, x):
        # print(x.shape)
        x = self.layer1(x)  # [16 64]
        # print(x.shape)
        x = self.layer2(x)  # [32 124]
        # print(x.shape)
        x = self.layer3(x)  # [64 61]
        # print(x.shape)
        x = self.layer4(x)  # [64 29]
        # print(x.shape)
        x = self.layer5(x)  # [64 13]
        # print(x.shape)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

if __name__ == '__main__':
    # 实验配置
    root_dir = "D:\\云同步文件\\data\\end_data2_gaf"
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = f'WDCNN\\experiment_{timestamp}'
    os.makedirs(exp_dir, exist_ok=True)

    # 初始化记录
    best_acc = 0.0
    train_losses = []
    val_losses = []
    val_accuracies = []

    # 日志配置
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(exp_dir, f'training_log_{timestamp}.log')),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger()
    # 加载数据集
    full_dataset = FaultDataset(root_dir)
    train_indices, val_indices = split_dataset(full_dataset, 0.8)
    train_subset = Subset(full_dataset, train_indices)
    val_subset = Subset(full_dataset, val_indices)
    train_subset.dataset.transform = train_transform
    val_subset.dataset.transform = val_transform

    # 模型参数
    num_classes = len(full_dataset.classes)
    lstm_hidden_size = 128
    num_layers = 2
    batch_size = 32
    num_epochs = 100
    learning_rate = 0.0001

    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = WDCNN(num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    # 新增参数统计代码
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型总参数量: {total_params / 1e6:.2f} M")  # 单位：百万参数
    # 创建DataLoader
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=4)

    # 训练循环
    logger.info("开始训练...")
    logger.info(f"训练样本数: {len(train_subset)}, 验证样本数: {len(val_subset)}")
    logger.info(f"设备类型: {device}")
    logger.info(f"模型结构:\n{model}")
    import time

    start_time = time.time()  # 记录训练开始时间
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for i, (images, labels) in enumerate(train_loader):
            images = images.view(images.size(0), 1, -1).to(device)  # 修改输入维度
            labels = labels.to(device)

            # 前向传播保持不变
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 统计信息
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if (i + 1) % 100 == 0:
                logger.info(
                    f'Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {loss.item():.4f}')

        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.view(images.size(0), 1, -1).to(device)  # 修改输入维度
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # 记录指标
        train_loss = running_loss / len(train_loader)
        train_acc = correct / total
        val_loss = val_loss / len(val_loader)
        val_acc = val_correct / val_total

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(exp_dir, 'best_model.pth'))
            logger.info(f'发现新的最佳模型，准确率: {val_acc:.4f}')

        # 记录日志
        logger.info(f'Epoch [{epoch + 1}/{num_epochs}] 完成 | '
                    f'训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.4f} | '
                    f'验证损失: {val_loss:.4f}, 验证准确率: {val_acc:.4f}')

    # 最终结果保存和可视化
    logger.info(f'训练完成，最佳验证准确率: {best_acc:.4f}')
    # 计算训练耗时
    end_time = time.time()
    total_time = end_time - start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)
    logger.info(f"模型训练总耗时: {hours}小时 {minutes}分 {seconds}秒")
    # 绘制训练曲线
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.title('训练和验证损失曲线')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='验证准确率')
    plt.title('验证准确率曲线')
    plt.legend()
    plt.savefig(os.path.join(exp_dir, 'training_metrics.png'))
    plt.close()

    # 绘制混淆矩阵
    best_model = WDCNN(num_classes).to(device)
    best_model.load_state_dict(torch.load(os.path.join(exp_dir, 'best_model.pth')))
    best_model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.view(images.size(0), 1, -1).to(device)
            labels = labels.to(device)
            outputs = best_model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(15, 6))
    plt.subplot(1, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=full_dataset.classes,
                yticklabels=full_dataset.classes)
    plt.title('最佳混淆矩阵（数量）')
    plt.xlabel('预测类别')
    plt.ylabel('真实类别')

    plt.subplot(1, 2, 2)
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=full_dataset.classes,
                yticklabels=full_dataset.classes)
    plt.title('最佳归一化混淆矩阵')
    plt.xlabel('预测类别')
    plt.ylabel('真实类别')

    plt.tight_layout()
    plt.savefig(os.path.join(exp_dir, f'best_confusion_matrix_{timestamp}.png'))
    plt.close()

    logger.info("实验结果和模型已保存至目录: {}".format(exp_dir))