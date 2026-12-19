# 该脚本用于: 在验证集(或者测试集)上评估 BERT分类模型的性能.

import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from tqdm import tqdm

from bert import config

config = config.Config()

# 定义评估函数
def model2dev(model, dataloader, device):
    """
    在验证和测试集上 评估BERT分类模型的性能.
    :param model: 分类模型.
    :param data_loader: 数据加载器
    :param device: 设备 cuda 或者 cpu
    :return: 元组形式(分类报告, F1分数, 准确率, 精确率, 召回率)
    """
    # 设置模型为评估模式
    model.eval()

    # 初始化预测标签和真实标签列表
    total_preds = []
    total_labels = []

    # 遍历数据加载器
    # 关闭梯度计算，避免更新权重
    with torch.no_grad():

        # 遍历数据加载器
        for i, batch in enumerate(tqdm(dataloader, desc='验证集评估中...')):

            # 提取批次数据并移动到指定设备
            input_ids, attention_mask, labels = batch
            input_ids = input_ids.to(device=device)
            attention_mask = attention_mask.to(device=device)
            labels = labels.to(device=device)

            # 前向传播
            logits = model(input_ids, attention_mask)

            # 获取预测标签
            # 这里不用使用 softmax 函数, 因为 argmax 函数会自动忽略最大值的索引
            # logits: 模型的输出, dim=1: 沿着分类维度取最大值, 获取预测标签
            preds = torch.argmax(logits, dim=1)

            # 将预测标签和真实标签添加到列表中
            total_preds.extend(preds.cpu().numpy())
            total_labels.extend(labels.cpu().numpy())

    # 计算分类报告
    my_classification_report = classification_report(total_labels, total_preds)
    f1 = f1_score(total_labels, total_preds, average='macro')
    acc = accuracy_score(total_labels, total_preds)
    precision = precision_score(total_labels, total_preds, average='macro')
    recall = recall_score(total_labels, total_preds, average='macro')


    # 返回元组
    # （分类报告, F1分数, 准确率, 精确率, 召回率）
    return my_classification_report, f1, acc, precision, recall
