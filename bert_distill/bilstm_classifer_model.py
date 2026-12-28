# 该脚本用于: 学生模型.

import torch
import torch.nn as nn
from config import Config
from transformers import BertTokenizer

# 加载配置文件
config = Config()

# 定义学生模型，定义BiLSTM分类模型
class BiLSTMClassifier(nn.Module):

    def __init__(self):
        # 1.初始化父类成员.
        super().__init__()

        # 2.定义嵌入层(Embedding): 将词的整数ID(词索引)映射为: 稠密向量.
        # 参1: 输入维度 -> 词汇表大小(vocab_size),  参2: 输出维度 -> 词向量维度(embed_size)
        self.embedding = nn.Embedding(config.bert_config.vocab_size, config.embedding_size)

        # 3. 定义双向LSTM层.
        # 参1(input_size): 输入的维度 -> 词向量维度(embed_size)
        # 参2(hidden_size): 隐藏层的维度 -> LSTM隐藏层维度(hidden_size_lstm)
        # 参3(num_layers): LSTM的层数 -> LSTM层数(num_layers)
        # 参4(bidirectional): 是否双向 -> 双向LSTM(True)
        # 参5(batch_first): 输入和输出张量的顺序 -> 批次优先(True)
        self.lstm = nn.LSTM(config.embedding_size, config.lstm_hidden_size, config.lstm_num_layers, bidirectional=True, batch_first=True)

        # 4. 定义dropout层: 防止过拟合.
        self.dropout = nn.Dropout(config.dropout)

        # 5. 定义全连接分类鞥: 将LSTM输出映射到类别空间.
        # 参1: 输入维度, 双向LSTM输出维度翻倍(hidden_size_lstm * 2)
        # 参2: 输出维度, 类别数量(num_classes)
        self.fc = nn.Linear(config.lstm_hidden_size * 2, config.num_classes)


    # 2.2 前向传播.
    # - `input_ids`：`[batch, seq_len]`，句子里每个 token 的 id
    # - `attention_mask`：`[batch, seq_len]`，BERT 标准掩码，1 = 有效非 padding，0=padding
    def forward(self, input_ids, attention_mask):

        # 1. Embedding层: 将输入的tokenID映射为词向量.   把 token id 转成稠密向量。输出形状 `[batch, seq_len, embed_dim]`。
        embed = self.embedding(input_ids)

        # 2. 过滤无效token, 例如: [CLS]和[SEP]的词向量, 生成掩码.
        # 2.1 获取[CLS]和[SEP]的tokenID.
        cls_token_id = 101
        sep_token_id = 102

        # 2.2 生成掩码: 将[CSL]和[SEP]位置标记为False(无效), 其它位置标记为True(有效).
        cls_sep_mask = (input_ids != cls_token_id) & (input_ids != sep_token_id)

        # 3. 结合attention_mask, 得到最终的有效token掩码(过滤填充和特殊标记)
        valid_mask = attention_mask & cls_sep_mask

        # 4. 扩展掩码维度, 使其能与词向量相乘(保持维度一致)
        #  `unsqueeze(-1)` 在最后一维加一维：`[B, L] → [B, L, 1]`，才能和 `[B, L, embed_dim]` 的向量逐元素相乘广播。
        valid_mask_embed = valid_mask.unsqueeze(-1)

        # 5. 过滤无效token的词向量 -> 将无效位置的词向量重置为0
        embed = embed * valid_mask_embed

        # 6. BiLSTM的前向传播.
        # 6.1 输入 embed: [batch_size, seq_len, embed_size]
        # 6.2 输出 lstm_out: [batch_size, seq_len, hidden_size_lstm * 2]
        lstm_out, (hn, cn) = self.lstm(embed)

        # 7. 平均池化, 计算有效token的LSTM输出的平均值, 作为句子的整体表示.
        # 7.1 扩展有效掩码维度, 用于过滤LSTM输出. 同样升维，适配 `lstm_out: [B, L, 2H]`。
        valid_mask_out = valid_mask.unsqueeze(-1)

        # 7.2 过滤LSTM输出, 只保留有效token的输出
        valid_lstm_out = lstm_out * valid_mask_out

        # 7.3 对序列维度求和, 得到有效token的输出总和.
        sum_hidden = valid_lstm_out.sum(dim=1)

        # 8.计算有效token的数量 -> 避免除以0, 加一个极小值.
        valid_token_count = valid_mask_out.sum(dim=1) + 1e-8

        # 9.计算平均值, 得到句子的整体表示.
        hidden = sum_hidden / valid_token_count

        # 10. dropout层 和 全连接层: 输出分类得分.
        # 10.1 应用dropout防止过拟合.
        hidden = self.dropout(hidden)

        # 10.2 全连接层映射到类别空间, 得到未归一化的得分.
        logits = self.fc(hidden)

        return logits

# 测试代码.
if __name__ == '__main__':
    # 1. 创建BiLSTM模型对象.
    model = BiLSTMClassifier()

    # 2. 准备实例文本, 用于测试模型输入输出.
    texts = ['倚天屠龙记十大创新概览', '锌价难续去年辉煌']

    # 3. 加载BERT分词器.
    tokenizer = BertTokenizer.from_pretrained(config.bert_path)

    # 4. 编码文本: 将文本转换为BERT模型所需的输入张量.
    encoded_inputs = tokenizer(
        texts,  # 待编码的文本列表.
        padding='max_length',  # 填充策略: 统一填充到最长文本长度.
        max_length=100,  # 目标序列长度, 超长则阶段, 不足则填充.
        return_tensors='pt'  # 返回PyTorch张量.
    )

    # 5. 提取模型输入张量: 从编码结果中获取 input_ids 和 attention_mask.
    input_ids = encoded_inputs['input_ids']
    attention_mask = encoded_inputs['attention_mask']
    print(f'input_ids: {input_ids}')            # 打印tokenID张量 -> 展示文本的编码结果: [batch_size=2, seq_len=100].
    print(f'attention_mask: {attention_mask}')  # 打印注意力掩码张量 -> 显示文本的有效部分: [batch_size=2, seq_len=100]


    # 6. 模型前向传播, 输入: tokenID 和 注意力掩码张量 -> 得到: 分类得分.
    logits = model(input_ids, attention_mask)
    print(f'logits 分类得分: {logits}')

    # 7. 计算类别概率.
    probs = torch.softmax(logits, dim=-1)  # dim=-1表示: 在类别维度做softmax归一化.
    print(f'probs 分类概率: {probs}')

    # 8. 获取预测类别索引 -> 概率最大的类别索引.
    preds = torch.argmax(probs, dim=-1)
    print(f'preds 预测类别索引: {preds}')