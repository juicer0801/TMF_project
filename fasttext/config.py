"""
config module for row_data package
"""

class Config():
    """
    Config class for row_data package
    """
    def __init__(self):


        self.root_path = "D:/python_project/NLP/TMF_project/"

        # ------------------ 数据集路径 ------------------

        # 数据集路径
        self.train_path = self.root_path + "row_data/train.txt"
        # 测试集路径
        self.test_path = self.root_path + "row_data/test.txt"
        # 验证集路径
        self.dev_path = self.root_path + "row_data/dev.txt"
        # 类别文件路径
        self.class_path = self.root_path + "row_data/class.txt"
        # 停用词文件路径
        self.stopwords_path = self.root_path + "row_data/stopwords.txt"

        # ------------------ 保存处理后的数据集路径 ------------------
        # ------------------      字符级别       ------------------
        self.processed_train_char_path = self.root_path + "fasttext/final_data/processed_train_char.txt"
        # 保存处理后的测试集路径
        self.processed_test_char_path = self.root_path + "fasttext/final_data/processed_test_char.txt"
        # 保存处理后的验证集路径
        self.processed_dev_char_path = self.root_path + "fasttext/final_data/processed_dev_char.txt"

        # ------------------      字节级别       ------------------
        self.processed_train_byte_path = self.root_path + "fasttext/final_data/processed_train_byte.txt"
        # 保存处理后的测试集路径
        self.processed_test_byte_path = self.root_path + "fasttext/final_data/processed_test_byte.txt"
        # 保存处理后的验证集路径
        self.processed_dev_byte_path = self.root_path + "fasttext/final_data/processed_dev_byte.txt"

        # ------------------      单词级别       ------------------
        self.processed_train_word_path = self.root_path + "fasttext/final_data/processed_train_word.txt"
        # 保存处理后的测试集路径
        self.processed_test_word_path = self.root_path + "fasttext/final_data/processed_test_word.txt"
        # 保存处理后的验证集路径
        self.processed_dev_word_path = self.root_path + "fasttext/final_data/processed_dev_word.txt"

        # ------------------ 模型与分词器保存的路径 ------------------
        self.ft_model_save_path = self.root_path + "fasttext/model"

       # ------------------ 处理完的数据集保存路径 ------------------
        self.final_data_path = self.root_path + "fasttext/final_data/final_data"

        # ------------------ 模型预测结果保存的路径 ------------------
        self.prediction_save_path = self.root_path + "fasttext/result/prediction.txt"

        # ------------------ 类别字典 ------------------
        self.id2class_dict = {i: line.strip() for i, line in enumerate(open(self.class_path, encoding='utf-8'))}








if __name__ == '__main__':
    # 1. 创建配置类的对象.
    conf = Config()

    # 2. 打印配置路径并验证.
    print(f'原始的训练集路径: {conf.train_path}')

    # 3. 打印id 和 类别的映射关系.
    print(conf.id2class_dict)