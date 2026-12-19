import warnings
warnings.filterwarnings('ignore')

# 导包
import torch
import torch.nn as nn
from torch.optim import AdamW       # 适用于Transformer类模型的优化器, 缓解梯度消失问题.
from sklearn.metrics import f1_score, accuracy_score        # F1值, 准确率
from tqdm import tqdm
from model2dev_utils import model2dev             # 导入自定义验证函数: 封装了模型在验证集的评估过程, 例如: 精确率, 召回率等...
from config import Config                           # 配置文件
from dataloader_utils import create_dataloader       # 构建数据加载器
from bert_classifier_model import BertClassifier    # 自定义的BERT + 全连接层分类模型

# 加载配置文件 和 核心工具类.
config = Config()

# 训练函数
def train_model():
    # 加载数据加载器
    train_dataloader, dev_dataloader, test_dataloader = create_dataloader()
    # 打印数据加载器的批次数量
    print(len(train_dataloader))        # 批次数 = (180000 + 64 - 1) // 64 = 2813
    print(len(dev_dataloader))          # 批次数 = (10000 + 64 - 1) // 64 = 157
    print(len(test_dataloader))        # 批次数 = (10000 + 64 - 1) // 64 = 157

    # 加载模型
    model = BertClassifier().to(config.device)

    # 损失函数
    loss_fn = nn.CrossEntropyLoss()

    # 优化器
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)

    # 5. 初始化最优F1分数, 用于筛选性能最好的模型 -> 初始化值为0, 后续更新.
    best_f1 = 0.0

    # 训练循环
    for epoch in range(config.num_epochs):
        # 6.2 设置模型为: 训练模式 -> 可以启用dropout, batch_norm等.
        model.train()
        # 总损失 预测标签 真实标签
        total_loss = 0.0
        total_preds = []
        total_labels = []
        # 6.4 内层循环, 表示: 本轮(训练的)每个批次(batch), 逐批次更新模型.
        for i, batch in enumerate(tqdm(train_dataloader, desc='训练集训练中...')):

            # 6.4.1 提取批次数据 并移动 到 指定设备.
            input_ids, attention_mask, labels = batch
            input_ids = input_ids.to(config.device)  # tokenID(模型输入)
            attention_mask = attention_mask.to(config.device)  # 注意力掩码(模型输入)
            labels = labels.to(config.device)  # 标签(模型输出)

            # 6.4.2 前向传播, 输入: tokenID 和 注意力掩码张量 -> 获取: 分类得分.
            logits = model(input_ids, attention_mask)  # logits的形状: [batch_size, num_classes]

            # 6.4.3 计算损失.
            loss = loss_fn(logits, labels)

            # 6.4.4 累计损失.
            total_loss += loss.item()  # item() 将标量张量 -> python数值(标量)

            # 6.4.5 获取当前批次的预测标签, 即: logits分类维度(dim=1)最大值.
            y_pred_list = torch.argmax(logits, dim=1)

            # 6.4.6 累计预测标签和真实标签.
            # 需要先转回CPU(避免GPU内存占用), 在转换为列表(便于后续计算)
            total_preds.extend(y_pred_list.cpu().numpy())
            total_labels.extend(labels.cpu().numpy())

            # 6.4.7 反向传播, 优化模型参数.
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 6.5 每10个批次或轮次末尾: 计算并打印训练集指标(目的: 监控训练效果)
            # 条件: 当前批次是10的倍数, 或者当前轮次的最后1批.
            if (i + 1) % 10 == 0 or i == len(train_dataloader) - 1:
                # 6.5.1 计算训练集指标: 准确率, Macro-F1值.
                acc = accuracy_score(total_labels, total_preds)
                f1 = f1_score(total_labels, total_preds, average='macro')  # macro: 所有类别F1的平均值.
                # 6.5.2 计算当前累计的平均损失: 总损失 / 累计批次数量.
                batch_count = i % 10 + 1  # 累计批次数量( 1 ~ 10)
                avg_loss = total_loss / batch_count  # 当前累计的平均损失.
                # 6.5.3 打印训练集日志.
                print(f'\n轮次: {epoch + 1}, 批次: {i + 1}, 损失: {avg_loss:.4f}, acc准确率: {acc:.4f}, F1: {f1:.4f}')
                # 6.5.4 重置累计损失, 预测标签和真实标签.
                total_loss, total_preds, total_labels = 0.0, [], []

            # 6.6 每100个批次或者轮次末尾: 在验证集评估模型并保存最优模型.
            if (i + 1) % 100 == 0 or i == len(train_dataloader) - 1:
                # 6.6.1 调用验证函数.
                report, f1, acc, precision, recall = model2dev(model, dev_dataloader, config.device)
                # 6.6.2 打印验证集日志: 展示详细评估结果, 判断模型的泛化能力.
                print(f'验证集评估报告: \n {report}')
                print(f'验证集F1: {f1:.4f}, 准确率: {acc:.4f}, 精确率: {precision:.4f}, 召回率: {recall:.4f}\n')
                # 6.6.3 重置模型为训练模式.
                model.train()
                # 6.6.4 保存最优模型, 保存条件: 当前验证集F1值 > 最优F1值.
                if f1 > best_f1:
                    # 更新历史最佳F1值.
                    best_f1 = f1
                    # 保存模型.
                    torch.save(model.state_dict(), config.model_path)
                    print(f'模型保存成功, 当前的F1值: {f1:.4f}\n\n')


#  程序主入口, 即: 测试代码.
if __name__ == '__main__':
    # 调用模型训练函数, 启动完整训练流程.
    train_model()
