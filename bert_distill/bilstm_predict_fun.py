import warnings
warnings.filterwarnings("ignore")

import torch
from bilstm_classifer_model import BiLSTMClassifier
from torch.utils.data import DataLoader
from config import Config


# 配置文件
config = Config()

# 准备BERT预训练模型 -> 初始化模型并加载训练好的权重(模型参数)
model = BiLSTMClassifier()
# weights_only=True 表示: 只加载模型权重, 规避pickle安全风险.
model.load_state_dict(torch.load(config.bert_model_distillation_model_path, weights_only=True))
# 模型移动到指定设备(CPU或GPU)
model.to(config.device)
# 设置模型为: 评估模式
model.eval()

# 定义预测函数
def predict_fn(data_dict : dict) -> dict:  # 定义预测函数, 输入: 字典, 输出: 字典
    """
    该函数用于: 接收文本数据, 经过BERT模型处理之后, 返回: 带预测结果的字典.
    :param data: 格式为为 {'text': '待预测的文本内容'}, 例如: {'text': '体验2D巅峰 倚天屠龙记十大创新概览'}
    :return: 带分类结果的字典, 例如: {'text': '体验2D巅峰 倚天屠龙记十大创新概览', 'pred_class': 'game'}
    """

    # 1. 提取输入内容中的 文本数据.
    text = data_dict['text']

    # 2. 文本编码, 即: 将原始文本转成BERT模型可识别的token ID 和 注意力掩码.
    encoded_inputs = config.tokenizer(
        [text],  # 传入列表形式的文本 -> 即使单条数据, 也用列表适配批量编码接口.
        padding='max_length',  # 填充策略: 统一填充到最长文本长度.
        max_length=config.pad_size,  # 文本的最大长度
        # pad_to_max_length=True      # 强制填充到max_length(确保输入维度统一)
    )

    # 3. 提取模型输入特征, 即: 从编码结果中获取到 input_ids 和 attention_mask.
    input_ids = encoded_inputs['input_ids']  # token(字)对应的ID(词表中的索引) -> 模型可识别的'语言'
    attention_mask = encoded_inputs['attention_mask']  # 注意力掩码 -> 标记有效token(1) 和 填充token(0)

    # 由于这是预测，不用lanel

    # 4. 转换数据格式为 张量, 并移动到指定设备.
    input_ids = torch.tensor(input_ids).to(config.device)
    attention_mask = torch.tensor(attention_mask).to(config.device)

    # 5. 禁用梯度计算, 因为: 推理(预测阶段)无需计算梯度, 以便减少内存占用, 提升预测速度.
    with torch.no_grad():
        # 5.1 模型的前向传播, 输入: tokenID 和 注意力掩码 -> 获取: 分类得分.
        logits = model(input_ids, attention_mask)
        # 5.2 获取预测类别索引.
        preds = torch.argmax(logits, dim=1)
        # 5.3 转换索引格式 -> 得到 分类索引
        pred_idx = preds.item()
        # 5.4 根据 分类索引, 获取: 类别名称.
        pred_class = config.class_list[pred_idx]
        # 5.5 打印预测类别(可选)
        # print(f'预测类别: {pred_class}')
        # 5.6 构建字典, 封装预测结果.
        data_dict['pred_class'] = pred_class

    # 6. 返回带预测结果的字典.
    return data_dict


# 4. 测试代码.
if __name__ == '__main__':
    # 1. 定义变量, 记录: 预测的文本(字典形式)
    data_dict = {'text': '体验2D巅峰 倚天屠龙记十大创新概览'}
    # 2. 调用预测函数, 获取预测结果.
    result = predict_fn(data_dict)
    # 3. 打印预测结果.
    print(result)