# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
from torchvision.models import resnet18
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
from torchvision.models import ResNet18_Weights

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


# ===== ProtoNet模型定义 =====
class EmbeddingResNet(nn.Module):
    """特征提取器"""

    def __init__(self):
        super().__init__()
        self.resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        # 修改第一层卷积以处理单通道图像
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # 移除最后的全连接层
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-1])

    def forward(self, x):
        x = self.resnet(x)
        x = x.view(x.size(0), -1)
        return x


class ProtoNet(nn.Module):
    """原型网络实现"""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, support_x, support_y, query_x):
        # 提取支持集特征
        support_emb = self.encoder(support_x)
        classes = torch.unique(support_y)

        # 计算每个类别的原型（均值）
        prototypes = []
        for c in classes:
            class_emb = support_emb[support_y == c]
            proto = class_emb.mean(dim=0)
            prototypes.append(proto)
        prototypes = torch.stack(prototypes)

        # 提取查询集特征
        query_emb = self.encoder(query_x)

        # 计算查询特征到每个原型的距离
        dists = torch.cdist(query_emb, prototypes)

        # 返回负距离作为logits（距离越小，概率越大）
        return -dists


if __name__ == '__main__':
    # 实验配置
    root_dir = "D:\\云同步文件\\data\\end_data2_gaf"
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = f'ProtoNet\\experiment_{timestamp}'
    os.makedirs(exp_dir, exist_ok=True)

    # 训练参数
    n_way = 5  # 每次任务中的类别数
    n_support = 3  # 每个类别的支持样本数
    n_query = 3  # 每个类别的查询样本数
    episodes_per_epoch = 30  # 每个epoch的任务数
    epochs = 100
    learning_rate = 0.0001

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

    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 创建ProtoNet模型
    encoder = EmbeddingResNet().to(device)
    model = ProtoNet(encoder).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    # 新增参数统计代码
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型总参数量: {total_params / 1e6:.2f} M")  # 单位：百万参数
    # 创建DataLoader
    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_subset, batch_size=32, shuffle=False, num_workers=4)


    # 元学习任务生成函数
    def get_episode(dataset, n_way, n_support, n_query):
        """生成元学习任务（支持集+查询集）"""
        class_indices = defaultdict(list)
        for idx in dataset.indices:
            _, label = dataset.dataset.samples[idx]
            class_indices[label].append(idx)

        # 随机选择n_way个类别
        classes = list(class_indices.keys())
        selected_classes = np.random.choice(classes, n_way, replace=False)

        support_x, support_y, query_x, query_y = [], [], [], []

        # 为每个选中的类别创建支持集和查询集
        for new_label, cls in enumerate(selected_classes):
            indices = class_indices[cls]
            sampled = np.random.choice(indices, n_support + n_query, replace=False)

            # 支持集
            for i in sampled[:n_support]:
                x, _ = dataset.dataset[i]
                support_x.append(x)
                support_y.append(new_label)

            # 查询集
            for i in sampled[n_support:]:
                x, _ = dataset.dataset[i]
                query_x.append(x)
                query_y.append(new_label)

        return (
            torch.stack(support_x).to(device),
            torch.LongTensor(support_y).to(device),
            torch.stack(query_x).to(device),
            torch.LongTensor(query_y).to(device)
        )


    # 验证函数
    def evaluate(model, dataset, val_loader):
        """评估模型在验证集上的性能"""
        model.eval()
        # 计算每个类别的原型
        prototypes = defaultdict(list)
        with torch.no_grad():
            for x, y in DataLoader(dataset, batch_size=32):
                x = x.to(device)
                emb = model.encoder(x).cpu()
                for label, vec in zip(y, emb):
                    prototypes[label.item()].append(vec)

        # 计算每个类别的平均原型
        proto = {k: torch.stack(v).mean(0) for k, v in prototypes.items()}
        keys = sorted(proto.keys())
        proto_tensor = torch.stack([proto[k] for k in keys]).to(device)

        # 在验证集上评估
        correct, total = 0, 0
        all_preds = []
        all_labels = []
        total_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                emb = model.encoder(x)
                dists = torch.cdist(emb, proto_tensor)
                logits = -dists
                loss = criterion(logits, y)
                total_loss += loss.item() * x.size(0)
                preds = logits.argmax(1)
                correct += (preds == y).sum().item()
                total += y.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        val_loss = total_loss / total if total > 0 else 0
        val_acc = correct / total if total > 0 else 0
        return val_loss, val_acc, all_preds, all_labels

    # 训练循环
    logger.info("开始训练ProtoNet...")
    logger.info(f"训练样本数: {len(train_subset)}, 验证样本数: {len(val_subset)}")
    logger.info(f"设备类型: {device}")
    logger.info(f"训练配置: n_way={n_way}, n_support={n_support}, n_query={n_query}")

    import time
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for _ in range(episodes_per_epoch):
            # 生成一个元学习任务
            s_x, s_y, q_x, q_y = get_episode(train_subset, n_way, n_support, n_query)

            # 前向传播
            logits = model(s_x, s_y, q_x)
            loss = criterion(logits, q_y)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / episodes_per_epoch
        train_losses.append(avg_train_loss)

        # 验证阶段
        val_loss, val_acc, val_preds, val_labels = evaluate(model, train_subset, val_loader)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(exp_dir, 'best_model.pth'))
            logger.info(f'发现新的最佳模型，准确率: {val_acc:.4f}')

        logger.info(f'Epoch [{epoch + 1}/{epochs}] | '
                    f'Train Loss: {avg_train_loss:.4f} | '
                    f'Val Loss: {val_loss:.4f} | '
                    f'Val Acc: {val_acc:.4f}')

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
    best_model = ProtoNet(EmbeddingResNet().to(device)).to(device)
    best_model.load_state_dict(torch.load(os.path.join(exp_dir, 'best_model.pth')))
    best_model.eval()

    # 使用最佳模型进行最终评估
    _, _, all_preds, all_labels = evaluate(best_model, train_subset, val_loader)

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