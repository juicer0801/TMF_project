"""
config module: 集中管理项目中所有文件的路径配置.
"""

from pathlib import Path


class Config():
    """
    Config class for the fasttext package.
    路径全部基于本文件位置推导, 换机器无需修改.
    """
    def __init__(self):
        # 项目根目录: fasttext/ 的上一级 (即 TMF_project/)
        self.fasttext_dir = Path(__file__).resolve().parent
        self.root_path = self.fasttext_dir.parent

        # ------------------ 数据集路径 ------------------
        row_data = self.root_path / "row_data"
        # 数据集路径
        self.train_path = str(row_data / "train.txt")
        # 测试集路径
        self.test_path = str(row_data / "test.txt")
        # 验证集路径
        self.dev_path = str(row_data / "dev.txt")
        # 类别文件路径
        self.class_path = str(row_data / "class.txt")
        # 停用词文件路径
        self.stopwords_path = str(row_data / "stopwords.txt")

        # ------------------ 保存处理后的数据集路径 ------------------
        final_data = self.fasttext_dir / "final_data"
        # 字符级别
        self.processed_train_char_path = str(final_data / "processed_train_char.txt")
        self.processed_test_char_path = str(final_data / "processed_test_char.txt")
        self.processed_dev_char_path = str(final_data / "processed_dev_char.txt")

        # 单词级别
        self.processed_train_word_path = str(final_data / "processed_train_word.txt")
        self.processed_test_word_path = str(final_data / "processed_test_word.txt")
        self.processed_dev_word_path = str(final_data / "processed_dev_word.txt")

        # ------------------ 模型保存的路径 ------------------
        self.ft_model_save_path = str(self.fasttext_dir / "model")

        # ------------------ 服务配置 ------------------
        self.flask_host = '0.0.0.0'
        self.flask_port = 8888

        # ------------------ 预测使用的模型 ------------------
        # 二选一:
        #   方案A(推荐): 使用词级别模型, 预测时 jieba 分词, 与训练数据格式一致.
        #   方案B: 使用字符级别模型, 预测时按字符分割.
        self.predict_model_level = 'word'        # 'word' 或 'char'
        # 设为 None: 自动使用 model/ 目录下最新的 .bin; 也可写死指定文件名.
        self.predict_model_name = None

        # ------------------ 类别字典 ------------------
        # id -> 类别名 的映射, 格式为: {0: 'finance', 1: 'realty', ...}
        with open(self.class_path, encoding='utf-8') as f:
            self.id2class_dict = {i: line.strip() for i, line in enumerate(f)}


if __name__ == '__main__':
    conf = Config()

    print(f'原始的训练集路径: {conf.train_path}')
    print(f'模型保存目录: {conf.ft_model_save_path}')
    print(conf.id2class_dict)
