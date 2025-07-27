
# -*- coding: utf-8 -*-import os
import os
import re
import chardet  # 需要安装：pip install chardet
import matplotlib.pyplot as plt


def detect_encoding(file_path):
    """自动检测文件编码"""
    with open(file_path, 'rb') as f:
        result = chardet.detect(f.read())
    return result['encoding']


def parse_accuracy(log_file):
    """改进的日志解析函数"""
    accuracies = []
    # 增强正则表达式，兼容中英文标签和不同分隔符
    pattern = r"(验证准确率|Val[\s_-]Acc|Validation[\s_-]Accuracy)[:：=]\s*(\d+\.\d{4})"

    try:
        encoding = detect_encoding(log_file)

        with open(log_file, 'r', encoding=encoding, errors='replace') as f:
            for line in f:
                # 添加忽略大小写匹配
                match = re.search(pattern, line, flags=re.IGNORECASE)
                if match:
                    try:
                        # 使用第二个捕获组获取准确率数值
                        acc = float(match.group(2))
                        accuracies.append(acc)
                    except (IndexError, ValueError) as e:
                        print(f"解析错误: {line.strip()} - {str(e)}")
    except Exception as e:
        print(f"处理文件时出错 {log_file}: {str(e)}")
        return []

    return accuracies


def plot_accuracies(directory_map, output_file="accuracy_comparison.png"):
    plt.figure(figsize=(14, 7), facecolor='white')
    plt.style.use('classic')
    color_palette = plt.cm.tab10.colors

    for idx, (label, log_path) in enumerate(directory_map.items()):
        if not os.path.exists(log_path):
            print(f"文件不存在: {log_path}")
            continue

        accuracies = parse_accuracy(log_path)
        if not accuracies:
            print(f"跳过无数据文件: {log_path}")
            continue

        # 修复点：添加 accuracies 作为 Y 轴数据
        plt.plot(accuracies,  # 👈 关键修复
                 linewidth=2.5,
                 color=color_palette[idx % len(color_palette)],
                 alpha=0.9,
                 label=f'{label} (Max: {max(accuracies):.2%})')

    plt.title('Model Accuracy Comparison', fontsize=14, pad=20)
    plt.xlabel('Training Epochs', fontsize=12)
    plt.ylabel('Validation Accuracy', fontsize=12)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.grid(False)
    plt.gca().set_facecolor('white')
    plt.legend(loc='lower right', frameon=False, fontsize=10)
    plt.savefig(output_file, dpi=300, bbox_inches='tight', transparent=False)
    plt.close()
    print(f"图表已保存至: {os.path.abspath(output_file)}")

if __name__ == "__main__":
    # 配置要分析的日志路径（标签: 路径）
    # log_config = {
    #     "LSTM": r"D:\云同步文件\CWRU\20250313\LSTM\experiment_20250328_200757\training_log_20250328_200757.log",
    #     "CNN-LSTM": r"D:\云同步文件\CWRU\20250313\CNN-LSTM\experiment_20250328_212006\training_log_20250328_212006.log",
    #     "WDCNN": r"D:\云同步文件\CWRU\20250313\WDCNN\experiment_20250328_214012\training_log_20250328_214012.log",
    #     "1D-CNN": r"D:\云同步文件\CWRU\20250313\CNN1D\experiment_20250328_222802\training_log_20250328_222802.log",
    #     "CNN-LSTM-Attention": r"D:\云同步文件\CWRU\20250313\CNN-LSTM-Attention\experiment_20250331_104826\training_log_20250331_104826.log",
    #     "Meta-ResNet18": r"D:\云同步文件\CWRU\20250313\maml\最棒\training_log_20250331_163826.log",
    # }
    log_config = {
        "CCT": r"D:\云同步文件\CWRU\20250313\CCT\experiment_20250414_204124\training_log_20250414_204124.log",
        "WDCNN-DLSTM": r"D:\云同步文件\CWRU\20250313\WDCNN_DLSTM\experiment_20250414_193700\training_log_20250414_193700.log",
        "WDCNN": r"D:\云同步文件\CWRU\20250313\WDCNN\experiment_20250415_130641\training_log_20250415_130641.log",
        "WDCNN-GRU": r"D:\云同步文件\CWRU\20250313\WDCNN_GRU\experiment_20250414_183616\training_log_20250414_183616.log",
        "ViT": r"D:\云同步文件\CWRU\20250313\ViT_Tiny\experiment_20250414_175713\training_log_20250414_175713.log",
        "MetaRes-DMT-AS": r"D:\云同步文件\CWRU\20250313\maml\experiment_20250415_120754\training_log_20250415_120754.log",
        "Prototypical Network" : r"D:\云同步文件\CWRU\20250313\lift\ProtoNet\experiment_20250629_202821\training_log_20250629_202821.log",
        "MAML" : r"D:\云同步文件\CWRU\20250313\lift\experiments\logs\training_20250629_114621.log",
    }
    # 执行绘制
    plot_accuracies(log_config, output_file="model_comparison.png")