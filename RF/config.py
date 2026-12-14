"""
config module for row_data package
"""

class Config:
    """
    Config class for row_data package
    """
    def __init__(self):
        # 数据集路径
        self.train_path = "../row_data/train.txt"
        # 测试集路径
        self.test_path = "../row_data/test.txt"
        # 验证集路径
        self.dev_path = "../row_data/dev.txt"
        # 类别文件路径
        self.class_path = "../row_data/class.txt"
        # 停用词文件路径
        self.stopwords_path = "../row_data/stopwords.txt"

        # 保存处理后的训练集路径
        self.processed_train_path = "./data/processed_train.csv"
        # 保存处理后的测试集路径
        self.processed_test_path = "./data/processed_test.csv"
        # 保存处理后的验证集路径
        self.processed_dev_path = "./data/processed_dev.csv"

        # ------------------ 模型保存的路径 ------------------
        self.model_save_path = "./model/rf_model.pkl"
        self.tfidf_save_path = "./model/tfidf_model.pkl"

        # ------------------ 模型预测结果保存的路径 ------------------
        self.prediction_save_path = "./result/prediction.txt"











if __name__ == "__main__":
    config = Config()
    print(f'保存处理后的训练集路径: {config.processed_train_path}')
    print(f'保存处理后的测试集路径: {config.processed_test_path}')
    print(f'保存处理后的验证集路径: {config.processed_dev_path}')
    print(f'模型保存路径: {config.model_save_path}')
    print(f'TF-IDF模型保存路径: {config.tfidf_save_path}')
    print(f'模型预测结果保存路径: {config.prediction_save_path}')
