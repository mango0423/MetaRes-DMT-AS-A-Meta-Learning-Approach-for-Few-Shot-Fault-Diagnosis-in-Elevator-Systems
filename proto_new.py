import os
import time
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

os.environ['TORCH_HOME'] = 'D:\\pretrained'


# 配置设置
class Config:
    def __init__(self):
        self.data_dir = "D:\\云同步文件\\data\\end_data2_gaf"  # 数据集路径
        self.result_dir = './results'
        self.log_path = os.path.join(self.result_dir, 'training.log')
        self.model_path = os.path.join(self.result_dir, 'resnet18_protonet.pth')
        self.batch_size = 32
        self.epochs = 100
        self.learning_rate = 0.001
        self.num_classes = 5  # 初始值，后面会根据数据集自动调整
        self.embedding_dim = 512  # ResNet18 输出维度
        self.seed = 42
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 创建结果目录
def setup_directories(config):
    os.makedirs(config.result_dir, exist_ok=True)
    os.makedirs(os.path.join(config.result_dir, 'plots'), exist_ok=True)
    os.makedirs(os.path.join(config.result_dir, 'confusion_matrices'), exist_ok=True)


# 配置日志
def setup_logging(config):
    logging.basicConfig(
        filename=config.log_path,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)


# 原型网络模型
class PrototypicalNetwork(nn.Module):
    def __init__(self, backbone):
        super(PrototypicalNetwork, self).__init__()
        self.backbone = backbone
        self.backbone.fc = nn.Identity()  # 移除原始全连接层

    def forward(self, x):
        return self.backbone(x)

    def compute_prototypes(self, support_features, support_labels):
        unique_labels = torch.unique(support_labels)
        prototypes = torch.zeros(len(unique_labels), self.embedding_dim).to(support_features.device)

        for i, label in enumerate(unique_labels):
            mask = support_labels == label
            prototypes[i] = support_features[mask].mean(dim=0)

        return prototypes, unique_labels

    def predict(self, query_features, prototypes):
        # 计算欧氏距离
        distances = torch.cdist(query_features.unsqueeze(0), prototypes.unsqueeze(0)).squeeze(0)
        # 负距离作为相似度
        return -distances


# 训练函数
def train_model(model, train_loader, test_loader, config):
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }

    best_test_acc = 0.0

    for epoch in range(config.epochs):
        # 训练阶段
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(config.device), labels.to(config.device)

            optimizer.zero_grad()

            # 获取嵌入向量
            embeddings = model(inputs)

            # 计算原型
            prototypes, unique_labels = model.compute_prototypes(embeddings, labels)

            # 预测
            logits = model.predict(embeddings, prototypes)

            # 映射原始标签到0-n的索引
            label_to_index = {label.item(): idx for idx, label in enumerate(unique_labels)}
            mapped_labels = torch.tensor([label_to_index[label.item()] for label in labels]).to(config.device)

            # 计算损失
            loss = criterion(logits, mapped_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total_train += labels.size(0)
            correct_train += (predicted == mapped_labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = correct_train / total_train

        # 记录训练指标
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        model.eval()
        # 测试阶段
        test_loss, test_acc = evaluate_model(model, test_loader, criterion, config)

        # 记录测试指标
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        # 日志记录
        logging.info(f'Epoch {epoch + 1}/{config.epochs}')
        logging.info(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}')
        logging.info(f'Acc Loss: {test_loss:.4f} | Acc Acc: {test_acc:.4f}')

        # 保存最佳模型
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), config.model_path)
            logging.info(f'Saved best model with test acc: {test_acc:.4f}')

    return history


# 评估函数（用于测试集）
def evaluate_model(model, loader, criterion, config):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(config.device), labels.to(config.device)

            embeddings = model(inputs)
            prototypes, unique_labels = model.compute_prototypes(embeddings, labels)
            logits = model.predict(embeddings, prototypes)

            label_to_index = {label.item(): idx for idx, label in enumerate(unique_labels)}
            mapped_labels = torch.tensor([label_to_index[label.item()] for label in labels]).to(config.device)

            loss = criterion(logits, mapped_labels)

            running_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == mapped_labels).sum().item()

    loss = running_loss / len(loader)
    acc = correct / total
    return loss, acc


# 绘制曲线
def plot_curves(history, config):
    plt.figure(figsize=(12, 5))

    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['test_loss'], label='Acc Loss')
    plt.title('Loss Curves')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['test_acc'], label='Acc Accuracy')
    plt.title('Accuracy Curves')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(config.result_dir, 'plots', 'training_curves.png'))
    plt.close()


# 绘制混淆矩阵
def plot_confusion_matrix(model, loader, config, phase='test'):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(config.device), labels.to(config.device)

            embeddings = model(inputs)
            prototypes, unique_labels = model.compute_prototypes(embeddings, labels)
            logits = model.predict(embeddings, prototypes)

            _, predicted = torch.max(logits, 1)

            # 映射回原始标签
            index_to_label = {idx: label.item() for idx, label in enumerate(unique_labels)}
            mapped_preds = torch.tensor([index_to_label[pred.item()] for pred in predicted]).to(config.device)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(mapped_preds.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=range(config.num_classes),
                yticklabels=range(config.num_classes))
    plt.title(f'Confusion Matrix ({phase.capitalize()})')
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.savefig(os.path.join(config.result_dir, 'confusion_matrices', f'cm_{phase}.png'))
    plt.close()

    # 保存分类报告
    report = classification_report(all_labels, all_preds)
    with open(os.path.join(config.result_dir, f'classification_report_{phase}.txt'), 'w') as f:
        f.write(report)


# 主函数
def main():
    # 初始化配置
    config = Config()
    setup_directories(config)
    setup_logging(config)

    # 设置随机种子
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 加载整个数据集
    logging.info("Loading dataset...")
    full_dataset = datasets.ImageFolder(
        root=config.data_dir,
        transform=transform
    )

    # 自动检测类别数量
    config.num_classes = len(full_dataset.classes)
    logging.info(f"Detected {config.num_classes} classes in the dataset")

    # 将数据集划分为训练集和测试集 (8:2)
    train_idx, test_idx = train_test_split(
        list(range(len(full_dataset))),
        test_size=0.2,
        random_state=config.seed,
        stratify=full_dataset.targets
    )

    # 创建子集
    train_dataset = Subset(full_dataset, train_idx)
    test_dataset = Subset(full_dataset, test_idx)

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    logging.info(f"Dataset sizes: Train={len(train_dataset)}, Test={len(test_dataset)}")

    # 初始化模型
    backbone = models.resnet18(pretrained=True)
    model = PrototypicalNetwork(backbone)
    model.embedding_dim = config.embedding_dim
    model = model.to(config.device)

    # 训练模型
    logging.info("Starting training...")
    start_time = time.time()
    history = train_model(model, train_loader, test_loader, config)
    training_time = time.time() - start_time
    logging.info(f"Training completed in {training_time // 60:.0f}m {training_time % 60:.0f}s")

    # 绘制曲线
    plot_curves(history, config)

    # 加载最佳模型
    model.load_state_dict(torch.load(config.model_path))

    # 绘制混淆矩阵
    plot_confusion_matrix(model, test_loader, config, 'test')

    # 保存最终结果
    torch.save({
        'model_state_dict': model.state_dict(),
        'history': history,
        'config': vars(config)
    }, os.path.join(config.result_dir, 'final_model.pth'))

    logging.info("All results saved in {}".format(config.result_dir))


if __name__ == "__main__":
    main()