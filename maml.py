import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet18
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
from tqdm import tqdm
from PIL import Image
import os
import glob
import random


# 配置参数
class Config:
    n_way = 5  # 分类类别数
    k_shot = 5  # 每类样本数
    q_query = 1  # 每类查询样本数
    inner_step = 5  # 内循环更新步数
    inner_lr = 0.01  # 内循环学习率
    meta_lr = 0.001  # 元学习率
    meta_batch = 32  # 元批量大小
    epochs = 100  # 训练轮数
    train_ratio = 0.8  # 训练集比例
    device = 'cuda' if torch.cuda.is_available() else 'cpu'


# 自定义数据集类 - 从单个路径加载所有数据
class SinglePathDataset(Dataset):
    def __init__(self, root_dir, transform=None, mode='train'):
        """
        root_dir: 所有类别图像的根目录
        transform: 数据预处理
        mode: 'train' 或 'test'，用于区分训练和测试
        """
        self.transform = transform
        self.classes = []
        self.images = []

        # 获取所有类别目录
        class_dirs = sorted(os.listdir(root_dir))
        class_dirs = [d for d in class_dirs if os.path.isdir(os.path.join(root_dir, d))]

        # 为每个类别分配ID
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_dirs)}

        # 收集所有图像路径和标签
        for cls_name in class_dirs:
            cls_dir = os.path.join(root_dir, cls_name)
            image_paths = glob.glob(os.path.join(cls_dir, "*.png"))

            # 随机分割训练/测试集
            random.shuffle(image_paths)
            split_idx = int(len(image_paths) * Config.train_ratio)

            if mode == 'train':
                selected_paths = image_paths[:split_idx]
            else:  # test
                selected_paths = image_paths[split_idx:]

            self.images.extend([(path, self.class_to_idx[cls_name]) for path in selected_paths])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path, label = self.images[idx]
        img = Image.open(img_path).convert('L')  # 转换为灰度图
        if self.transform:
            img = self.transform(img)
        return img, label


# 元学习任务生成器
class TaskGenerator:
    def __init__(self, dataset, n_way, k_shot, q_query):
        self.dataset = dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query

        # 创建类别索引映射
        self.class_indices = {}
        for idx in range(len(dataset)):
            _, label = dataset[idx]
            if label not in self.class_indices:
                self.class_indices[label] = []
            self.class_indices[label].append(idx)

        # 获取所有类别
        self.all_classes = list(self.class_indices.keys())

    def __iter__(self):
        return self

    def __next__(self):
        # 随机选择n_way个类别
        selected_classes = random.sample(self.all_classes, self.n_way)
        support_images = []
        support_labels = []
        query_images = []
        query_labels = []

        for class_id in selected_classes:
            # 获取当前类别的所有样本索引
            class_indices = self.class_indices[class_id]

            # 随机打乱当前类别的样本
            random.shuffle(class_indices)

            # 选择支持集和查询集
            support_indices = class_indices[:self.k_shot]
            query_indices = class_indices[self.k_shot:self.k_shot + self.q_query]

            # 获取实际图像和标签
            for idx in support_indices:
                img, label = self.dataset[idx]
                support_images.append(img)
                support_labels.append(label)

            for idx in query_indices:
                img, label = self.dataset[idx]
                query_images.append(img)
                query_labels.append(label)

        # 转换为张量
        support_images = torch.stack(support_images).to(Config.device)
        query_images = torch.stack(query_images).to(Config.device)
        support_labels = torch.LongTensor(support_labels).to(Config.device)
        query_labels = torch.LongTensor(query_labels).to(Config.device)

        # 随机打乱顺序
        perm = torch.randperm(len(support_images))
        support_images = support_images[perm]
        support_labels = support_labels[perm]

        perm = torch.randperm(len(query_images))
        query_images = query_images[perm]
        query_labels = query_labels[perm]

        return (support_images, support_labels), (query_images, query_labels)


# 修改ResNet18用于小样本学习
class ResNetMAML(nn.Module):
    def __init__(self, n_way):
        super().__init__()
        # 加载预训练ResNet18
        backbone = resnet18(pretrained=True)

        # 修改第一层卷积适应单通道输入
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # 移除最后的全连接层
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:-1])

        # 动态分类头
        self.fc = nn.Linear(512, n_way)

    def forward(self, x):
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)
        return self.fc(features)

    def functional_forward(self, x, weights=None):
        # 使用特征提取器的当前权重
        x = self.feature_extractor(x)
        x = x.view(x.size(0), -1)

        if weights is not None:
            # 使用提供的权重作为分类头
            return nn.functional.linear(x, weights[0], weights[1])
        return self.fc(x)


# MAML算法实现 - 修复梯度问题
class MAML:
    def __init__(self, model, inner_lr, meta_lr, inner_step):
        self.model = model.to(Config.device)
        self.inner_lr = inner_lr
        self.meta_optimizer = optim.Adam(self.model.parameters(), lr=meta_lr)
        self.inner_step = inner_step
        self.loss_fn = nn.CrossEntropyLoss()

    def inner_update(self, support_data):
        """在支持集上执行内循环更新 - 修复梯度问题"""
        # 克隆原始模型参数 - 只克隆分类头
        fast_weights = [p.clone() for p in self.model.fc.parameters()]

        # 内循环多次更新 - 只更新分类头
        for _ in range(self.inner_step):
            # 前向传播 - 使用当前特征提取器权重和快速分类头
            outputs = self.model.functional_forward(support_data[0], fast_weights)
            loss = self.loss_fn(outputs, support_data[1])

            # 计算梯度 - 只计算分类头的梯度
            grads = torch.autograd.grad(loss, fast_weights, create_graph=True, allow_unused=True)

            # 手动更新权重
            fast_weights = [w - self.inner_lr * g for w, g in zip(fast_weights, grads)]

        return fast_weights

    def meta_update(self, support_data, query_data):
        """执行元更新 - 修复梯度问题"""
        # 内循环更新 - 只更新分类头
        fast_weights = self.inner_update(support_data)

        # 在查询集上评估 - 使用当前特征提取器和快速分类头
        outputs = self.model.functional_forward(query_data[0], fast_weights)
        loss = self.loss_fn(outputs, query_data[1])

        # 外循环反向传播 - 更新整个模型
        self.meta_optimizer.zero_grad()
        loss.backward()
        self.meta_optimizer.step()

        return loss.item()


# 主训练流程
def main():
    config = Config()
    print(f"Using device: {config.device}")
    print(f"Configuration: {config.__dict__}")
    os.environ['TORCH_HOME'] = 'D:\\pretrained'
    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
    ])

    # 创建训练和测试数据集 - 从同一个路径加载
    data_root = "D:\\云同步文件\\data\\end_data2_gaf" # 所有数据都在这个目录下
    train_dataset = SinglePathDataset(root_dir=data_root, transform=transform, mode='train')
    test_dataset = SinglePathDataset(root_dir=data_root, transform=transform, mode='test')

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    # 创建任务生成器
    train_task_gen = TaskGenerator(train_dataset, config.n_way, config.k_shot, config.q_query)
    test_task_gen = TaskGenerator(test_dataset, config.n_way, config.k_shot, config.q_query)

    # 初始化模型
    model = ResNetMAML(config.n_way)
    maml = MAML(model, config.inner_lr, config.meta_lr, config.inner_step)

    # 训练循环
    best_acc = 0.0
    for epoch in range(config.epochs):
        meta_loss = 0
        train_accuracies = []
        test_accuracies = []

        # 训练阶段
        model.train()
        for _ in tqdm(range(config.meta_batch), desc=f'Epoch {epoch + 1} Training'):
            # 获取一个元任务
            support, query = next(train_task_gen)

            # 执行元更新
            loss = maml.meta_update(support, query)
            meta_loss += loss

            # 在训练查询集上评估
            with torch.no_grad():
                outputs = model.functional_forward(query[0])
                preds = torch.argmax(outputs, dim=1)
                accuracy = (preds == query[1]).float().mean().item()
                train_accuracies.append(accuracy)

        # 测试阶段
        model.eval()
        for _ in range(config.meta_batch // 4):
            # 获取测试任务
            test_support, test_query = next(test_task_gen)

            # 内循环适应
            fast_weights = maml.inner_update(test_support)

            # 在测试查询集上预测
            with torch.no_grad():
                outputs = model.functional_forward(test_query[0], fast_weights)
                preds = torch.argmax(outputs, dim=1)
                accuracy = (preds == test_query[1]).float().mean().item()
                test_accuracies.append(accuracy)

        # 计算平均指标
        avg_meta_loss = meta_loss / config.meta_batch
        avg_train_acc = np.mean(train_accuracies) if train_accuracies else 0.0
        avg_test_acc = np.mean(test_accuracies) if test_accuracies else 0.0

        # 保存最佳模型
        if avg_test_acc > best_acc:
            best_acc = avg_test_acc
            torch.save(model.state_dict(), 'best_resnet_maml.pth')

        print(f'Epoch {epoch + 1}/{config.epochs} | '
              f'Meta Loss: {avg_meta_loss:.4f} | '
              f'Train Acc: {avg_train_acc:.4f} | '
              f'Test Acc: {avg_test_acc:.4f} | '
              f'Best Test Acc: {best_acc:.4f}')

    print("Training complete. Best model saved as 'best_resnet_maml.pth'")


if __name__ == '__main__':
    main()