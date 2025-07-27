# -*- coding: utf-8 -*-
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch  # 自定义图例句柄

# 模拟数据
data = {
    'Model': ['WDCNN', 'WDCNN-DLSTM', 'WDCNN-GRU', 'ViT', 'CCT', 'MetaRes-DMT-AS','Prototypical Network','MAML'],
    'Times': [29, 57, 57, 57, 203, 34, 40,14],
    'Accuracy': [0.9665, 0.9697, 0.9665, 0.9644, 0.9728, 0.9822, 0.9770, 0.  9750],
    'Params(M)': [0.66, 0.86, 0.64, 2.76, 3.75, 11.18, 11.17 ,11.17 ],
    'Family': ['WDCNN', 'WDCNN-DLSTM', 'WDCNN-GRU', 'ViT', 'CCT', 'MetaRes-DMT-AS','Prototypical Network','MAML'],
}

df = pd.DataFrame(data)

# 不同模型类别的颜色映射
family_colors = {
    'WDCNN': '#1f77b4',
    'WDCNN-DLSTM': '#ff7f0e',
    'WDCNN-GRU': '#2ca02c',
    'ViT': '#d62728',
    'CCT': '#9467bd',
    'MetaRes-DMT-AS': '#8c564b',
    'Prototypical Network': '#F07272',
    'MAML': '#E7D68F',
}

# 绘图函数（根据语言切换）
def plot_chart(language='zh'):
    plt.figure(figsize=(12, 8), dpi=300)
    ax = plt.gca()

    # 设置字体（中文或英文）
    if language == 'zh':
        matplotlib.rcParams['font.sans-serif'] = ['SimHei']
        matplotlib.rcParams['axes.unicode_minus'] = False
        xlabel = '运行时间 (分钟)'
        ylabel = '准确率'
        legend_title = '模型类别'
    else:
        matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 英文默认字体
        matplotlib.rcParams['axes.unicode_minus'] = True
        xlabel = 'Running Time (min)'
        ylabel = 'Accuracy'
        legend_title = 'Model Type'

    # 绘制散点图（保留）
    for family, group in df.groupby('Family'):
        ax.scatter(
            x=group['Times'],
            y=group['Accuracy'],
            s=group['Params(M)'] * 500,
            c=family_colors[family],
            alpha=0.8,
            edgecolors='w',
            linewidth=0.8
        )

    # 设置坐标轴标签及字体大小
    ax.set_xlabel(xlabel, fontsize=16, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=16, labelpad=10)
    ax.set_xlim(0, 250)
    ax.set_ylim(0.82, 1.0)
    ax.grid(True, linestyle='--', alpha=0.6)

    # 创建自定义图例句柄（矩形颜色块）
    handles = [
        Patch(facecolor=family_colors[family], edgecolor='black', label=family)
        for family in family_colors.keys()
    ]

    # 添加图例（右下角）
    ax.legend(
        handles=handles,
        loc='lower right',
        fontsize=14,
        title=legend_title,
        title_fontsize=14
    )
    plt.tight_layout()

    if language == 'zh':
        output_path = r"D:\云同步文件\CWRU\20250313\lift\111_zh.png"
        print(f"[√] 中文版图片保存至：{output_path}")
    else:
        output_path = r"D:\云同步文件\CWRU\20250313\lift\111_en.png"
        print(f"[√] 英文版图片保存至：{output_path}")
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()

# 生成中英文版本
plot_chart(language='zh')  # 中文版
plot_chart(language='en')  # 英文版