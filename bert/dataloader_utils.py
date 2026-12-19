"""
该脚本的目的是: 为BERT预训练模型准备数据, 包含: 原始数据加载, 自定义数据集, 批量处理, 构架数据加载器等功能...
"""

from tqdm import tqdm                                        # 进度条
import torch                                                # PyTorch库
from torch.utils.data import Dataset, DataLoader            # 数据加载器
from transformers import BertTokenizer                      # BERT分词器
from transformers.utils import logging, PaddingStrategy     # 日志记录, 填充策略
from config import Config                                   # 配置类
import time                                               # 时间模块

# 配置日志记录
logging.set_verbosity_warning()
logging.set_verbosity_error()
logging.set_verbosity_info()
logging.set_verbosity_debug()

# 配置参数
config = Config()

# 定义原始数据加载函数
def load_raw_data(file_path) -> list:
    """
    函数功能: 从指定文本文件中加载数据, 处理成'文本内容-标签索引'的元组列表, 供后续数据集封装使用.
    :param file_path: 原始数据文件路径. 文件内容(每行数据)格式为: '文本\t标签'
    :return:
        list: 元素为元组形式, 格式为: [('文本标题', '标签索引'), ('文本标题', '标签索引'), ...]
        例如: [('体验2D 巅峰 倚天屠龙记十大创新概览', 8), ('六月触发考研“多米诺”--统考专业课指导', 3), ...]
    """
    result = []
    with open(file_path, 'r', encoding='utf-8') as f:
        # 3. 用tqdm包装文件迭代器, 显示进度条.    参数desc作用: 设置进度条的描述信息.
        for line in tqdm(f, desc=f'加载原始数据文件: {file_path}'):

            # 3.1 去除首尾空格.
            line = line.strip()

            # 3.2 如果处理后为空, 说明是空行, 就跳过, 继续往后处理.
            if not line:
                continue

            # 3.3 切割, 获取文本和标签.
            text, label = line.split('\t')

            # 3.4 把标签转成数字类型.
            label = int(label)  # '3' -> 3

            # 3.4 添加到结果列表中.
            result.append((text, label))

            # 4. 返回结果.
        return result


# 定义自定义数据集类
class TextDataset(Dataset):
    # 自定义的数据集类, 封装"文本-标签"数据, 使PyTorch的DataLoader能批量加载.
    # 我们自定义的数据集类的作用: 将原始数据(load_raw_data函数的输出结果) 转换为DataLoader可识别的格式.

    # 1. 初始化数据集, 接收: 原始数据列表.
    def __init__(self, data_list : list) -> None:
        self.data_list = data_list  # data_list格式: [('文本标题', '标签索引'), ('文本标题', '标签索引'), ...]

    # 2. 定义函数, 获取: 数据集的样本总数.
    def __len__(self) -> int:
        return len(self.data_list)

    # 3. 定义函数, 获取: 指定索引的样本数据.
    def __getitem__(self, index : int) -> tuple :
        # step1: 根据索引去列表中获取对应的样本数据.
        text, label = self.data_list[index]   # 返回: ('文本标题', '标签索引')     拆包获取

        # step2: 返回结果.
        # return text, label 是构造并返回元组
        return text, label


# 定义批数据处理函数 collate_fn, 用于将一批原始数据进行预处理, 生成模型可直接输入的张量.
# 因为DataLoader从Dataset中取出一批原始数据后, 会调用collate_fn函数对数据进行统一处理(例如: 分词, 填充, 转张量等...)
# 该函数的作用: 解决样本长度不一致问题, 生成模型可直接输入的张量(input_ids, attention_mask, labels)
def collate_fn(batch : list) -> tuple:
    """
    函数作用: 最DataLoader的一个批次(batch)原始数据进行预处理, 例如: 分词, 填充, 转张量.
    :param batch: 格式为: [(标题1, 分类索引), (标题2, 分类索引), (text3, label3)...]
    :return: 包含3个PyTorch张量的元组
        input_ids: 分词后token的id, 形状为: (batch_size, max_length)
        attention_mask: 注意力掩码(标记有效token 和 填充token), 形状和 input_ids一致.
        labels: 批次标签, 形状是: (batch_size, )
    """

    # 1. 用zip()函数, 将文本和标签组合成元组 -> 并解压为2个元组.
    texts, labels = zip(*batch)      # 等价于: texts = [item[0] for item in batch], labels = [item[1] for item in batch]

    # 2. 调用BERT分词器的 batch_encode_plus() 函数, 对文本进行编码.
    encoded_text = config.tokenizer(
        texts,  # 文本列表
        add_special_tokens=True,  # 添加特殊标记
        max_length=config.pad_size,  # 最大长度
        padding='max_length',  # 填充到最大长度
        truncation=True,  # 截断到最大长度
        return_attention_mask=True,  # 返回注意力掩码
        return_tensors='pt'  # 返回张量
    )

    # 3. 提取分词后每个token的ID列表.
    input_ids = encoded_text['input_ids']

    # 4. 提取每个token的注意力掩码.
    attention_mask = encoded_text['attention_mask']

    # 5. 将列表转换为PyTorc张量 -> 模型计算需要张量形式.
    input_ids = torch.tensor(input_ids)
    attention_mask = torch.tensor(attention_mask)
    labels = torch.tensor(labels)

    # 6. 返回结果 -> 模型可直接使用的张量形式.
    return input_ids, attention_mask, labels

# 定义数据加载器函数, 用于构建训练集, 测试集, 验证集的数据加载器.
def create_dataloader() -> tuple:
    """
    函数作用: 构建训练集, 测试集, 验证集的数据加载器, 供模型训练, 评估使用.
    :return: 包含3个DataLoader的元组, 顺序为: (train_dataloader, dev_dataloader, test_dataloader)
    """
    # 1. 调用load_raw_data()函数, 加载原始数据.
    train_data_list = load_raw_data(config.train_path)
    dev_data_list = load_raw_data(config.dev_path)
    test_data_list = load_raw_data(config.test_path)

    # 2. 创建数据集.
    train_dataset = TextDataset(train_data_list)
    dev_dataset = TextDataset(dev_data_list)
    test_dataset = TextDataset(test_data_list)

    # 3. 创建数据加载器.
    train_dataloader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn)   # 训练集
    dev_dataloader = DataLoader(dev_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)      # 验证集
    test_dataloader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)

    # 4. 返回结果.
    # 返回3个数据加载器, 顺序为: (train_dataloader, dev_dataloader, test_dataloader)
    return train_dataloader, dev_dataloader, test_dataloader


# 测试代码.
if __name__ == '__main__':
    # 测试1: load_raw_data()
    data_list = load_raw_data(config.dev_path)        # 加载验证集原始数据.
    print(f'第1条数据: {data_list[0]}')
    print(f'第2条数据: {data_list[1]}')
    print('-' * 30)
    print(f'前10条数据: {data_list[:10]}')
    print('♥️' * 15)

    # 测试2: TextDataset()
    dataset = TextDataset(data_list)        # 实例化自定义数据集对象.
    print(f'数据集大小: {len(dataset)}')
    print(f'第1条数据: {dataset[0]}')
    print(f'第2条数据: {dataset[1]}')
    print('♠️' * 30)


    # 测试3: build_dataloader() 构建数据加载器.
    train_dataloader, dev_dataloader, test_dataloader = create_dataloader()
    # 打印各DataLoader的批次数量, 即: 批次数量 = (总样本数 + 批次大小 - 1) // 批次大小
    print(len(train_dataloader))        # 批次数 = (180000 + 64 - 1) // 64 = 2813
    print(len(dev_dataloader))          # 批次数 = (10000 + 64 - 1) // 64 = 157
    print(len(test_dataloader))         # 批次数 = (10000 + 64 - 1) // 64 = 157
    print('♦️' * 30)


    # 测试4:  collate_fn() 批处理函数, 即: 查看下批处理之后, 数据格式.
    """
    DataLoader加载流程:
        1. 从TextDataset中, 按索引取一批样本.
        2. 调用collate_fn()函数对这批原始样本(文本+标签)进行预处理.
        3. collate_fn()返回: input_ids, attention_mask, labels张量, 供模型使用.
    """
    for i, batch in enumerate(train_dataloader):
        input_ids, attention_mask, labels = batch
        print(f'input_ids: {input_ids.tolist()}, {input_ids.shape}')                # torch.Size([64, 10]) -> (批次大小, 句子长度)
        print(f'attention_mask: {attention_mask.tolist()}, {attention_mask.shape}') # torch.Size([64, 10])
        print(f'labels: {labels.tolist()}, {labels.shape}')                         # torch.Size([64])     -> 该批次64个句子的 预测标签索引
        break           # 只打印1批次的数据, 方便测试.