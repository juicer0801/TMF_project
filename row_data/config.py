"""
config module for row_data package
"""

class Config:
    """
    Config class for row_data package
    """
    def __init__(self):
        # 数据集路径
        self.train_path = "./train.csv"
        # 测试集路径
        self.test_path = "./test_flask.csv"
        # 验证集路径
        self.val_path = "./val.csv"
        # 类别文件路径
        self.class_path = "./class.csv"




if __name__ == "__main__":
    config = Config()
    print(f'训练集路径: {config.train_path}')
    print(f'测试集路径: {config.test_path}')
    print(f'验证集路径: {config.val_path}')
    print(f'类别文件路径: {config.class_path}')

