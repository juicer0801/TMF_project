# 该脚本用于: BERT版投满分案例的 配置文件.

import warnings
warnings.filterwarnings("ignore")

# 导包
import torch        # 深度学习模型的构建和训练
import datetime     # 时间处理
from transformers import BertModel, BertTokenizer, BertConfig       # 具体模型的方式, 加载BERT预训练模型.


# 获取当前的日期字符串, 例如: 20260605
current_date = datetime.datetime.now().date().strftime('"%Y-%m-%d %H-%M-%S"')
# print(current_date)       # 2026-06-05 12-34-56


# 定义配置类(即: Config类) -> 用于集中管理项目中所有数据文件的路径配置.
# 即: 采用类的形式管理配置, 可提高代码的可维护性, 便于统一修改和调用.
class Config():
    # 定义类的初始化方法, 封装: 文件路径.

    def __init__(self):
        # 定义变量, 记录模型名.

        self.model_name = 'bert'

        # 端口号
        self.flask_port : int | None = 9999
        # ip
        self.flask_host : str | None = '0.0.0.0'

        #    项目根目录.
        self.root_path = 'D:/python_project/NLP/TMF_project/'

        # 源文件的路径 ------------------
        # 1. 配置训练集路径.
        self.train_path = self.root_path + 'row_data/train.txt'
        # 2. 配置测试集路径.
        self.test_path = self.root_path + 'row_data/test.txt'
        # 3. 配置验证集路径.
        self.dev_path = self.root_path + 'row_data/dev.txt'
        # 4. 配置类别定义文件路径.
        self.class_path = self.root_path + 'row_data/class.txt'
        # 5. 从类别文件中读取所有类别的名称, 封装成: 列表. 例如: ['finance', 'realty', 'stocks', 'education', 'science', 'society', 'politics', 'sports', 'game', 'entertainment']
        self.class_list : list[str] = [line.strip() for line in open(self.class_path, encoding='utf-8')]

        # 模型保存路径.
        self.model_path = self.root_path + 'bert/model/bert_classifier_model.pt'
        # self.model_save_path = self.root_path +  '04-bert/model/bert_classifier_model_old.pt'

        # 设备配置, 自动选择训练设备, 如果GPU可用就使用GPU, 否则使用CPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')      # mac本写成: self.device = 'mps'

        # BERT模型相关配置.
        self.bert_path = self.root_path + 'bert/bert-base-chinese'      # 预训练的BERT模型存储路径.
        self.bert_model = BertModel.from_pretrained(self.bert_path)         # 加载BERT预训练模型
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)      # 加载BERT预训练模型对应的分词器
        self.bert_config = BertConfig.from_pretrained(self.bert_path)       # 加载BERT预训练模型对应的配置

        # 训练参数配置.
        self.num_classes = len(self.class_list)     # 类别数量
        self.num_epochs = 2                         # 训练的轮数
        self.batch_size = 64                        # 批处理大小
        self.pad_size = 10                          # 文本序列的固定长度(短文本补全, 长文本阶段)
        self.learning_rate = 5e-5                   # 学习率.


        # 量化模型配置 -> 即:量化模型的存储路径.
        # 量化模型: 通常用于减少模型大小和计算量, 优先使用CPU设备.
        self.bert_model_quantization_model_path = self.root_path + 'bert/model/bert_classifier_quantization_model.pt'


# 测试配置类的功能.
if __name__ == '__main__':
    # 1. 创建Config对象
    conf = Config()

    # 2. 打印设备信息.
    print(f'conf.device: {conf.device}')
    print(f'类别列表: {conf.class_list}')
    print(f'分词器对象: {conf.tokenizer}')

    # 3. 测试分词器的token 转 id的功能, 将: ['你', '好', '夯'] 转换为对应的id
    input_size = conf.tokenizer.convert_tokens_to_ids(['你', '好', '夯'])
    print(f'input_size: {input_size}')
    print('♥️' * 20)

    # 4. 扩展: 打印BERT模型 和 配置详情.
    print(conf.bert_model)
    print(conf.bert_config)