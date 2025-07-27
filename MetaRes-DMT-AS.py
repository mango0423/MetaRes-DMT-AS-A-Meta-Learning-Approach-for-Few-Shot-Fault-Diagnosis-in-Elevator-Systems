# -*- coding: utf-8 -*-
import datetime
import logging
import os
import random
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.models import ResNet18_Weights, resnet18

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

# 实验配置
root_dir = "D:\\云同步文件\\data\\end_data2_gaf"
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
exp_dir = f'maml\\experiment_{timestamp}'
os.makedirs(exp_dir, exist_ok=True)

# 训练参数配置
n_way = 5
initial_n_support = 5
initial_n_query = 5
episodes_per_epoch = 50
epochs = 30
base_lr = 0.0001
adjust_interval = 5
no_improve_threshold = 2

# 初始化记录
best_acc = 0.0
current_n_support = initial_n_support
current_n_query = initial_n_query
adjust_history = []
best_params = (initial_n_support, initial_n_query)

# 监控指标
train_losses = []
val_losses = []
val_accuracies = []
val_loss_window = []
val_acc_window = []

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
        n_total = len(indices)
        n_train = max(1, int(n_total * train_ratio))
        np.random.shuffle(indices)
        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train:])
    return train_indices, val_indices


# 数据增强
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485], std=[0.229])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485], std=[0.229])
])

# 加载数据集
full_dataset = FaultDataset(root_dir)
train_indices, val_indices = split_dataset(full_dataset, 0.8)
train_subset = Subset(full_dataset, train_indices)
val_subset = Subset(full_dataset, val_indices)
train_subset.dataset.transform = train_transform
val_subset.dataset.transform = val_transform

# 计算最小样本数
train_class_counts = defaultdict(int)
for idx in train_subset.indices:
    _, label = train_subset.dataset.samples[idx]
    train_class_counts[label] += 1
min_train_samples = min(train_class_counts.values())
logger.info(f"各类最小样本数: {min_train_samples}")


# 模型定义
class EmbeddingResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.resnet = nn.Sequential(*list(self.resnet.children())[:-1])

    def forward(self, x):
        x = self.resnet(x)
        return x.view(x.size(0), -1)


class ProtoNet(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, support_x, support_y, query_x):
        support_emb = self.encoder(support_x)
        classes = torch.unique(support_y)
        intra_loss = torch.tensor(0.0).to(support_x.device)
        prototypes = []
        for c in classes:
            class_emb = support_emb[support_y == c]
            proto = class_emb.mean(dim=0)
            prototypes.append(proto)
            dists = torch.norm(class_emb - proto, p=2, dim=1)
            intra_loss += dists.mean()
        prototypes = torch.stack(prototypes)
        query_emb = self.encoder(query_x)
        return -torch.cdist(query_emb, prototypes), intra_loss / len(classes)


# 设备设置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ProtoNet(EmbeddingResNet().to(device)).to(device)
optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=3)
criterion = nn.CrossEntropyLoss()


# 元学习episode生成
def get_episode(dataset, n_way, n_support, n_query):
    class_counts = defaultdict(int)
    for idx in dataset.indices:
        _, label = dataset.dataset.samples[idx]
        class_counts[label] += 1

    valid_labels = [label for label, count in class_counts.items() if count >= n_support + n_query]
    if len(valid_labels) < n_way:
        valid_labels = list(class_counts.keys())

    selected_labels = np.random.choice(valid_labels, n_way, replace=False)
    support_x, support_y, query_x, query_y = [], [], [], []
    for new_label, label in enumerate(selected_labels):
        indices = [idx for idx in dataset.indices if dataset.dataset.samples[idx][1] == label]
        sampled = np.random.choice(indices, n_support + n_query, replace=False)
        for i in sampled[:n_support]:
            x, _ = dataset.dataset[i]
            support_x.append(x)
            support_y.append(new_label)
        for i in sampled[n_support:]:
            x, _ = dataset.dataset[i]
            query_x.append(x)
            query_y.append(new_label)
    return (torch.stack(support_x).to(device),
            torch.LongTensor(support_y).to(device),
            torch.stack(query_x).to(device),
            torch.LongTensor(query_y).to(device))

# 验证函数
def evaluate(model, train_set, val_loader):
    model.eval()
    prototypes = defaultdict(list)
    with torch.no_grad():
        for x, y in DataLoader(train_set, batch_size=32):
            x = x.to(device)
            emb = model.encoder(x).cpu()
            for label, vec in zip(y, emb):
                prototypes[label.item()].append(vec)
    proto = {k: torch.stack(v).mean(0) for k, v in prototypes.items()}
    keys = sorted(proto.keys())
    proto_tensor = torch.stack([proto[k] for k in keys]).to(device)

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


# 自适应调整函数
def adaptive_adjustment(epoch, val_loss, val_acc):
    global current_n_support, current_n_query, best_params, adjust_interval

    # 记录历史数据
    val_loss_window.append(val_loss)
    val_acc_window.append(val_acc)
    if len(val_loss_window) > 10:
        val_loss_window.pop(0)
        val_acc_window.pop(0)

    adjustment_made = False
    if len(val_loss_window) >= 6 and len(val_acc_window) >= 6:
        # 计算趋势指标
        loss_trend = np.mean(val_loss_window[-3:]) - np.mean(val_loss_window[-6:-3])
        acc_trend = np.mean(val_acc_window[-3:]) - np.mean(val_acc_window[-6:-3])

        # 性能显著下降（激进调整）
        if loss_trend > 0.05 or acc_trend < -0.03:
            new_s = min(current_n_support + 2, min_train_samples - 1)
            new_q = min(current_n_query + 1, min_train_samples - new_s)
            if new_s + new_q <= min_train_samples and new_s > current_n_support:
                current_n_support, current_n_query = new_s, new_q
                adjustment_made = True
                logger.info(f"性能下降，激进调整: support+2={new_s}, query+1={new_q}")

        # 性能稳定（探索调整）
        elif -0.02 < acc_trend < 0.02:
            adjust_target = 'support' if random.random() < 0.5 else 'query'
            new_s = current_n_support + (1 if adjust_target == 'support' else 0)
            new_q = current_n_query + (1 if adjust_target == 'query' else 0)
            if new_s + new_q <= min_train_samples:
                current_n_support, current_n_query = new_s, new_q
                adjustment_made = True
                logger.info(f"性能稳定，探索调整: {adjust_target}+1 => support={new_s}, query={new_q}")

        # 性能提升（保守调整）
        else:
            current_total = current_n_support + current_n_query
            candidate_ratios = [(0.6, 0.4), (0.5, 0.5), (0.4, 0.6)]
            for s_ratio, q_ratio in candidate_ratios:
                new_s = min(int(current_total * s_ratio), min_train_samples - 1)
                new_q = min(current_total - new_s, min_train_samples - new_s)
                if new_s >= 1 and new_q >= 1 and (new_s != current_n_support or new_q != current_n_query):
                    current_n_support, current_n_query = new_s, new_q
                    adjustment_made = True
                    logger.info(f"性能提升，比例优化: support={new_s}, query={new_q}")
                    break

    # 边界保护
    current_n_support = max(1, current_n_support)
    current_n_query = max(1, current_n_query)
    while current_n_support + current_n_query > min_train_samples:
        if current_n_support > current_n_query:
            current_n_support -= 1
        else:
            current_n_query -= 1

    # 记录调整历史
    if adjustment_made:
        adjust_history.append({
            'epoch': epoch,
            'support': current_n_support,
            'query': current_n_query,
            'val_acc': val_acc,
            'val_loss': val_loss,
            'direction': 'adaptive'
        })

    # 动态调整验证间隔
    adjust_interval = max(2, min(10, 5 - int(no_improve_count / 2)))

    return adjustment_made


# 训练循环
no_improve_count = 0

for epoch in range(epochs):
    model.train()
    total_train_loss = 0

    # 训练阶段
    for _ in range(episodes_per_epoch):
        s_x, s_y, q_x, q_y = get_episode(train_subset, n_way, current_n_support, current_n_query)
        logits, intra_loss = model(s_x, s_y, q_x)
        loss = criterion(logits, q_y) + 0.1 * intra_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item()
    avg_train_loss = total_train_loss / episodes_per_epoch
    train_losses.append(avg_train_loss)

    # 验证阶段
    val_loss, val_acc, val_preds, val_labels = evaluate(
        model, train_subset, DataLoader(val_subset, batch_size=32)
    )
    val_losses.append(val_loss)
    val_accuracies.append(val_acc)
    scheduler.step(val_acc)  # 更新学习率

    # 更新最佳记录
    if val_acc > best_acc:
        best_acc = val_acc
        best_val_preds = val_preds.copy()
        best_val_labels = val_labels.copy()
        torch.save(model.state_dict(), os.path.join(exp_dir, f'best_protonet_{timestamp}.pth'))
        no_improve_count = 0
    else:
        no_improve_count += 1

    # 动态调整
    if (epoch + 1) % adjust_interval == 0 or no_improve_count >= no_improve_threshold:
        adjustment_made = adaptive_adjustment(epoch + 1, val_loss, val_acc)
        if adjustment_made:
            no_improve_count = 0

    # 日志记录
    logger.info(f'Epoch {epoch + 1}/{epochs} | '
                f'Train Loss: {avg_train_loss:.4f} | '
                f'Val Loss: {val_loss:.4f} | '
                f'Val Acc: {val_acc:.4f} | '
                f'Support/Query: {current_n_support}/{current_n_query} | '
                f'LR: {optimizer.param_groups[0]["lr"]:.2e}')

# 最终保存
torch.save(model.state_dict(), os.path.join(exp_dir, f'final_protonet_{timestamp}.pth'))


def visualize_results():
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies, label='Val Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig(os.path.join(exp_dir, f'training_curves_{timestamp}.png'))
    plt.close()

    if best_val_preds is not None:
        cm = confusion_matrix(best_val_labels, best_val_preds)
        plt.figure(figsize=(15, 6))
        plt.subplot(1, 2, 1)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=full_dataset.classes,
                    yticklabels=full_dataset.classes)
        plt.title('Confusion Matrix')
        plt.subplot(1, 2, 2)
        sns.heatmap(cm / cm.sum(axis=1)[:, None], annot=True, fmt='.2f', cmap='Blues')
        plt.title('Normalized Confusion Matrix')
        plt.savefig(os.path.join(exp_dir, f'confusion_matrix_{timestamp}.png'))
        plt.close()


visualize_results()

