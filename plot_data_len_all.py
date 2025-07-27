# -*- coding: utf-8 -*-
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.font_manager import FontProperties
import matplotlib
import matplotlib.font_manager

# 数据准备
data = {
    '状态类型': ['Emergency Stop', 'Normal Operation', 'System Restart', 'Overspeed', 'Cab Severe Vibration'],
    '0~100': [15.0, 167.0, 21.0, 0.0, 0.0],
    '100~400': [544.0, 3182.0, 1423.0, 573.0, 151.0],
    '400~600': [203.0, 2266.0, 1157.0, 1162.0, 22.0],
    '600~800': [145.0, 1994.0, 2181.0, 1339.0, 7.0],
    '800+': [184.0, 2050.0, 33102.0, 654.0, 1.0]
}
df = pd.DataFrame(data).set_index('状态类型')

# 转置数据以适应绘图需求
df_plot = df.T.reset_index().rename(columns={'index': '长度分组'})
df_plot = df_plot.melt(id_vars='长度分组', var_name='状态类型', value_name='频次')

# 定义颜色和样式
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFCE54', '#A389D4']

# 绘图函数（根据语言切换）
def plot_length_distribution(language='zh'):
    # 设置字体（中文或英文）
    if language == 'zh':
        plt.rcParams['font.family'] = 'SimHei'
        plt.rcParams['axes.unicode_minus'] = False
        xlabel = '长度分组'
        ylabel = '频次（对数刻度）'
        title = '电梯状态频次分布（按运行长度分组）'
        legend_title = '状态类型'
    else:
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['axes.unicode_minus'] = True
        xlabel = 'Length Group'
        ylabel = 'Frequency (Log Scale)'
        title = 'Elevator Status Frequency Distribution by Length Group'
        legend_title = 'Status Type'

    # 统一设置字体大小
    plt.rcParams['font.size'] = 18  # 基础字体大小
    plt.rcParams['axes.titlesize'] = 18  # 标题字号
    plt.rcParams['axes.labelsize'] = 18  # 坐标轴标签字号
    plt.rcParams['legend.title_fontsize'] = 18  # 图例标题字号
    plt.rcParams['legend.fontsize'] = 18  # 图例字体大小
    plt.rcParams['xtick.labelsize'] = 18  # X轴刻度字号
    plt.rcParams['ytick.labelsize'] = 18  # Y轴刻度字号

    # 创建图表
    plt.figure(figsize=(14, 8))
    sns.set_style("whitegrid")

    # 绘制分组柱状图（对数刻度）
    ax = sns.barplot(
        x='长度分组',
        y='频次',
        hue='状态类型',
        data=df_plot,
        palette=colors,
        estimator=sum
    )

    # 设置对数刻度和标签
    ax.set_yscale('log')
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.set_title(title, fontsize=18, pad=20)

    # 调整图例和布局
    plt.legend(
        title=legend_title,
        bbox_to_anchor=(1.05, 1),
        loc='upper left',
        borderaxespad=0
    )
    plt.xticks(rotation=45, ha='right')  # X轴标签右对齐
    plt.tight_layout()  # 自动调整布局

    # 保存图片
    if language == 'zh':
        output_path = r"D:\云同步文件\CWRU\20250313\0627\length_distribution_zh.png"
        print(f"[√] 中文版分布图保存至：{output_path}")
    else:
        output_path = r"D:\云同步文件\CWRU\20250313\0627\length_distribution_en.png"
        print(f"[√] 英文版分布图保存至：{output_path}")

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

# 生成中英文版本
plot_length_distribution(language='zh')  # 中文版
plot_length_distribution(language='en')  # 英文版