# -*- coding: utf-8 -*-
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib

# 强制使用非GUI后端保证保存成功
matplotlib.use('Agg')

# 设置全局字体大小（Times New Roman）
plt.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 14,               # 基础字体大小
    'axes.titlesize': 18,          # 标题字号
    'axes.labelsize': 16,          # 坐标轴标签字号
    'xtick.labelsize': 14,         # X轴刻度字号
    'ytick.labelsize': 14,         # Y轴刻度字号
    'legend.fontsize': 14,         # 图例字体大小
    'legend.title_fontsize': 14,   # 图例标题字号
    'figure.titlesize': 18         # 图表标题字号
})

# 更新数据（直接使用总频数）
status_data = {
    'Status Type': ['Emergency Stop', 'Normal Operation', 'System Reset', 'Overspeed', 'Cab Severe Vibration'],
    'Total Count': [157, 1500, 1500, 1500, 116]
}
df = pd.DataFrame(status_data)

# 可视化参数
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFCE54', '#A389D4']
plt.figure(figsize=(12, 7))  # 增大图表尺寸以适应大字体
sns.set_style("whitegrid")

# 绘制水平柱状图
ax = sns.barplot(
    x='Total Count',
    y='Status Type',
    data=df,
    palette=colors,
    orient='h',
    saturation=0.8
)

# 添加数据标签（放大字体）
for p in ax.patches:
    width = p.get_width()
    ax.text(
        width + 20,                          # 向右偏移20单位
        p.get_y() + p.get_height()/2,        # 垂直居中
        f'{int(width)}',                     # 显示数值
        ha='left',
        va='center',
        fontsize=16,                         # 放大数据标签字体
        color='black'
    )

# 图表修饰
ax.set_xscale('log')
ax.set_xlabel('Total Frequency (log scale)', fontsize=16)  # 放大X轴标签
ax.set_ylabel('Status Type', fontsize=16)                 # 放大Y轴标签
ax.set_title('Total Frequency Distribution of Status Types', fontsize=18, pad=20)  # 放大标题
ax.set_xlim(10, 10000)  # 设置对数坐标范围

plt.tight_layout()  # 自动调整布局

# 保存设置
try:
    plt.savefig(r'D:\云同步文件\CWRU\20250313\0627\status_frequency.png', dpi=300, bbox_inches='tight')
    print("图表已成功保存至当前目录：status_frequency.png")
except Exception as e:
    print(f"保存失败：{str(e)}")
finally:
    plt.close()