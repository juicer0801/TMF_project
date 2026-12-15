"""
EDA:探索性数据分析

"""

import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from config import Config

# 配置参数
config = Config()
# 训练数据路径
train_path = config.train_path
# 测试数据路径
test_path = config.test_path
# 验证数据路径
val_path = config.val_path
# 类别数据路径
class_path = config.class_path


# 读取数据并查看基本信息
train_data = pd.read_csv(train_path, sep='\t', names=['text', 'label'])
print(f'前5行数据: \n{train_data.head()}')
print(f'形状: {train_data.shape}')
print(f'总行数: {train_data.shape[0]}')   # 或者len(train_data)


# 统计标签分布
label_counts = Counter(train_data['label'])
print(f'标签分布: ')
for label, count in label_counts.items():
    print(f'标签 {label}: {count} 个')
print(f'标签总数: {len(label_counts)}')

# 标签比例
label_proportions = [count / len(train_data) for count in label_counts.values()]
print(f'标签比例: ')
for label, proportion in zip(label_counts.keys(), label_proportions):
    print(f'标签 {label}: {proportion:.4f}')

total_row = train_data.shape[0]
print('标签比例：')
for label, count in label_counts.items():
    precent = (count / total_row)*100
    print(f'标签 {label}: {precent:.2f}%')

# 文本长度
train_data['text_length'] = train_data['text'].apply(len)
print(f'前10行文本长度: \n{train_data.head(10)}')

#文本长度统计
print("文本长度统计:")
print(train_data['text_length'].describe())
print(f'平均文本长度: {train_data["text_length"].mean()}')
print(f'最大文本长度: {train_data["text_length"].max()}')
print(f'最小文本长度: {train_data["text_length"].min()}')
print(f'文本长度标准差: {train_data["text_length"].std()}')

# 绘制文本长度直方图
plt.hist(train_data['text_length'], bins=50)
plt.xlabel('Text Length')
plt.ylabel('Frequency')
plt.title('Text Length Distribution')
plt.show()

# 绘制标签直方图
train_data['label'].hist(bins=len(label_counts))
plt.xlabel('Label')
plt.ylabel('Frequency')
plt.title('Label Distribution')
plt.show()
