# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams

# 数据准备
categories_en = [
    'Emergency Stop', 'Normal Operation', 'System Restart',
    'Overspeed', 'Cab Severe Vibration'
]
categories_zh = [
    '急停', '正常运行', '复位运行',
    '超速', '剧烈震荡'
]

# 五组混淆矩阵数据
count_matrices = [
    # 第一组数据
    np.array([[26,0,4,2,0],[1,293,5,1,0],[3,5,292,0,0],[0,2,2,296,0],[1,1,2,3,17]]),
    # 第二组数据
    np.array([[27,1,2,2,0],[0,295,5,0,0],[1,5,294,0,0],[1,2,2,295,0],[2,1,0,2,19]]),
    # 第三组数据
    np.array([[29,0,1,2,0],[0,292,5,3,0],[1,0,297,2,0],[0,5,2,293,0],[3,2,1,2,16]]),
    # 第四组数据
    np.array([[25,1,1,3,2],[1,290,6,2,1],[1,2,296,0,1],[0,5,2,293,0],[0,3,1,2,18]]),
    # 第五组数据
    np.array([[27,1,1,3,0],[0,291,7,1,1],[2,1,295,2,0],[1,3,2,293,1],[1,1,0,4,18]]),
    np.array([[30,0,1,1,0],[0,296,3,0,1],[3,0,295,1,1],[0,3,2,293,2],[0,0,0,1,23]]),
    np.array([[28, 0, 2, 2, 0], [0, 296, 2, 2, 0], [1, 1, 296, 2, 0], [1, 2, 2, 294, 1], [1, 0, 1, 2, 20]]),
    np.array([[30, 0, 1, 0, 1], [4, 254, 38, 1, 3], [26, 0, 265, 1, 8], [15, 3, 2, 267, 15], [3, 0, 0, 3, 18]]),

]

# 创建标题列表
titles = ['WDCNN', 'CCT', 'WDCNN-DLSTM', 'ViT', 'WDCNN-GRU', 'MetaRes-DMT-AS','Prototypical Network','MAML']

# 绘图函数（根据语言切换）
def plot_confusion(language='zh'):
    # 设置字体（中文或英文）
    if language == 'zh':
        rcParams['font.sans-serif'] = ['SimHei']
        rcParams['axes.unicode_minus'] = False
        xlabel = '预测标签'
        ylabel = '真实标签'
        cbar_label = '准确率'
        categories = categories_zh  # 使用中文标签
    else:
        rcParams['font.sans-serif'] = ['DejaVu Sans']
        rcParams['axes.unicode_minus'] = True
        xlabel = 'Predicted Label'
        ylabel = 'True Label'
        cbar_label = 'Accuracy'
        categories = categories_en  # 使用英文标签

    # 创建5个子图
    fig, axes = plt.subplots(4, 2, figsize=(30, 40))
    axes = axes.ravel()

    # 绘制每个混淆矩阵
    for i, count_matrix in enumerate(count_matrices):
        if i >= 8:  # 只绘制前6个矩阵
            break

        # 计算归一化矩阵
        normalized_matrix = count_matrix.astype(float) / count_matrix.sum(axis=1)[:, np.newaxis]

        # 绘制热力图
        sns.heatmap(
            normalized_matrix,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=categories,
            yticklabels=categories,
            ax=axes[i],
            cbar_kws={'label': cbar_label, 'shrink': 0.8},
            annot_kws={"size": 16}  # 调整混淆矩阵中间数字的字体大小
        )

        # 设置标题和标签
        axes[i].set_title(titles[i], fontsize=22, pad=25)  # 标题字号调大
        axes[i].set_xlabel(xlabel, fontsize=18, labelpad=20)  # 坐标轴标签字号调大
        axes[i].set_ylabel(ylabel, fontsize=18, labelpad=20)

        # 调整标签方向和字号
        axes[i].set_xticklabels(
            categories,
            rotation=90,
            ha='center',
            va='top',
            fontsize=18  # 刻度标签字号调大
        )
        axes[i].set_yticklabels(
            categories,
            rotation=0,
            ha='right',
            va='center',
            fontsize=18  # 刻度标签字号调大
        )

        # 调整颜色条标签字体大小
        cbar = axes[i].collections[0].colorbar
        cbar.ax.tick_params(labelsize=14)  # 颜色条刻度字体大小
        cbar.set_label(cbar_label, fontsize=18)  # 颜色条标签字体大小

    # 调整布局
    plt.tight_layout(pad=5.0)

    # 保存图片
    if language == 'zh':
        output_path = r"D:\云同步文件\CWRU\20250313\lift\confusion_matrices_zh.png"
        print(f"[√] 中文版混淆矩阵保存至：{output_path}")
    else:
        output_path = r"D:\云同步文件\CWRU\20250313\lift\confusion_matrices_en.png"
        print(f"[√] 英文版混淆矩阵保存至：{output_path}")

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

# 生成中英文版本
plot_confusion(language='zh')  # 中文版
plot_confusion(language='en')  # 英文版