# 该脚本用于: 剪枝版BERT分类模型的定义 和 创建.

import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer, BertConfig
from config import Config


# 配置参数
config = Config()

# BERT分类模型定义 (教师模型)
class BertClassifier(nn.Module):
    # 模型初始化 -> 加载预训练BERT并定义分类层.
    def __init__(self):
        # 1. 初始化父类成员.
        super().__init__()
        # 2. 加载预训练的BERT模型.
        self.bert = BertModel.from_pretrained(config.bert_path)

        # 随机失活率
        self.dropout = nn.Dropout(config.dropout_rate)

        # 3. 定义全连接层 -> 分类层, 输入为BERT隐藏层维度(768), 输出为类别数量(10)
        self.fc = nn.Linear(config.bert_config.hidden_size, config.num_classes)

    # 前向传播.
    def forward(self, input_ids, attention_mask):
        # 1. 将tokenID 和 注意力掩码 输入BERT模型, 获取模型输出(包含last_hidden_state, pooler_output等...)
        # input_ids形状是: [batch_size, max_length]
        # attention_mask形状是: [batch_size, max_length]
        # 经过BERT模型输出形状是: [batch_size, max_length, hidden_size]
        outputs = self.bert(input_ids, attention_mask)

        # ------------------------- 有更改 --------------------------
        # 提取[CLS] Token的特征作为句子整体表示 -> 缓解模型过拟合
        pooled_output = self.dropout(outputs[1])

        # 2. 取BERT的 pooler_output([CLS] token的隐藏状态, 经过一层全连接 + Tanh激活)作为句子整体表示, 输入分类层.
        logits = self.fc(pooled_output)
        # logits = self.fc(outputs.pooler_output)

        # print(f'看看就删除了: {outputs.pooler_output.shape}, 输出: {logits.shape}')
        # print(f'看看就删除了: {outputs[1].shape}, 输出: {logits.shape}')

        # 3. 返回结果.
        return logits       # 返回未归一化的分类得分(logits 后续可以通过 softmax()转成概率)


# 测试代码.
if __name__ == '__main__':
    # 1. 加载BERT分词器, 将文本转为模型可识别的token ID
    tokenizer = BertTokenizer.from_pretrained(config.bert_path)

    # 2. 准备实例文本: 用于测试模型的输入数据.
    texts = ['王者荣耀', '今天天气真好']

    # 3. 编码文本, 将原始文本转换为模型所需的tokenID 和 注意力掩码.
    encoded_inputs = tokenizer(
        texts,                   # 待编码的文本列表.
        padding='max_length',    # 填充策略: 统一填充到最长文本长度.
        max_length=9,            # 目标序列长度, 超长则阶段, 不足则填充.
        truncation=True,         # 是否截断超出长度的文本.
        return_tensors='pt'      # 返回PyTorch张量.
    )

    # 4. 提取模型输入张量: 从编码结果中获取 input_ids 和 attention_mask.
    input_ids = encoded_inputs['input_ids']
    attention_mask = encoded_inputs['attention_mask']
    print(f'input_ids: {input_ids}')            # 打印tokenID张量 -> 展示文本的编码接轨哦.
    print(f'attention_mask: {attention_mask}')  # 打印注意力掩码张量 -> 显示文本的有效部分.

    # input_ids: tensor([[101, 4374, 5442, 5783, 5438, 102, 0, 0, 0],
    #                    [101, 791, 1921, 1921, 3698, 4696, 1962, 102, 0]])
    # attention_mask: tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0],
    #                         [1, 1, 1, 1, 1, 1, 1, 1, 0]])

    # 5. 创建自定义BERT分类模型实例.
    model = BertClassifier()
    # 6. 模型前向传播, 输入: tokenID 和 注意力掩码张量 -> 得到: 分类得分.
    logits = model(input_ids, attention_mask)
    print(f'logits 分类得分: {logits}')

    # 7. 计算类别概率.
    probs = torch.softmax(logits, dim=-1)   # dim=-1表示: 在类别维度做softmax归一化.
    print(f'probs 分类概率: {probs}')
    # tensor([[0.0858, 0.0575, 0.0914, 0.0827, 0.1477, 0.1226, 0.1297, 0.0568, 0.0782,
    #          0.1476],
    #         [0.1150, 0.0491, 0.0651, 0.0943, 0.1547, 0.1025, 0.1871, 0.0505, 0.0670,
    #          0.1146]], grad_fn=<SoftmaxBackward0>)

    # 8. 获取预测类别索引 -> 概率最大的类别索引.
    preds = torch.argmax(probs, dim=-1)
    print(f'preds 预测类别索引: {preds}')
    # preds 预测类别索引: tensor([4, 6])