# 该脚本用于: 基于BERT预训练版分类模型 -> 做模型剪枝的动作.  采用: 全局非结构化剪枝.
# 精简版: 只有剪枝和保存模型的动作, 其它的(帮助你理解的, 查看程序中间运行过程的)代码全部删除.

# 导包
import torch
import torch.nn.utils.prune as prune                # PyTorch官网的剪枝工具库.
from bert_classifier_model import BertClassifier    # 导入自定义的BERT分类模型.
from dataloader_utils import create_dataloader       # 导入数据加载工具.
from config import Config                           # 导入配置文件.
from model2dev_utils import model2dev               # 模型验证工具.

# 加载配置.
conf = Config()


# 测试代码
if __name__ == '__main__':
    # 1. 加载数据, 构建数据加载器.
    train_loader, dev_loader, test_loader = create_dataloader()

    # 2. 加载预训练的BERT分类模型
    # 2.1 创建模型实例.
    model = BertClassifier()
    # 2.2 加载预训练好的模型权重,  strict=False 兼容部分键不匹配
    model.load_state_dict(torch.load(conf.model_path, weights_only=True), strict=False)
    # 2.3 把模型移动到指定设备.
    model.to(conf.device)


    print('===================== 剪枝开始 =====================')
    # 6. 定义全局非结构化剪枝的目标参数: 所有encoder层的query权重
    parameters_to_prune = [(model.bert.encoder.layer[i].attention.self.query, 'weight') for i in range(12)]

    # 7. 执行全局非结构化剪枝
    # 参1: 要剪枝的参数列表,   参2: 剪枝方法: 这里是按L1范数剪枝,  参3: 剪枝比例: 这里是移除20%的参数
    prune.global_unstructured(parameters_to_prune, pruning_method=prune.L1Unstructured, amount=0.2)

    # 8. 固话剪枝: 将剪枝后的稀疏权重永久保存到模型中 -> 即: 移除剪枝的临时掩码结构
    for module, param in parameters_to_prune:
        prune.remove(module, param)     # 该行代码执行后: 模型仅保留剪枝后的权重, 不再包含剪枝相关的临时结构.
    print('===================== 剪枝结束 =====================')


    # 12. 保存剪枝后的模型(权重)
    torch.save(model.state_dict(), conf.bert_model_pruning_model_path)
    print('剪枝后的模型 保存成功!')