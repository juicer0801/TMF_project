# 该脚本用于: 基于BERT预训练版分类模型 -> 做模型剪枝的动作.  采用: 全局非结构化剪枝.
# 精简版: 只有剪枝和保存模型的动作, 其它的(帮助你理解的, 查看程序中间运行过程的)代码全部删除.

# 导包
import torch
import torch.nn.utils.prune as prune                # PyTorch官网的剪枝工具库.
from bert_classifier_model import BertClassifier    # 导入自定义的BERT分类模型.
from dataloader_utils import create_dataloader       # 导入数据加载工具.
from config import Config                           # 导入配置文件.
from model2dev_utils import model2dev               # 模型验证工具.

# 配置参数
config = Config()

# 工具函数: 计算BERT encoder层query权重的稀疏度, 即: 零值参数占比.
def compute_sparsity(model : BertClassifier) -> float | None:
    """
    函数作用: 统计BERT所有encoder层(编码器层), attention模块 query权重的 稀疏度, 公式: 零值参数数量 / 总参数数量
    :param model: 待评估的BERT分类模型
    :return:稀疏度, float类型, 范围: [0, 1]
    """

    # 1. 定义变量, 记录: 总参数数量, 零值参数数量. BERT的encoder层的层数(默认: 12层)
    total_params, zero_params, layer_num = 0, 0, len(model.bert.encoder.layer)

    # 2. 遍历每一(编码器层)层.
    for i in range(layer_num):
        # 2.1 获取当前encoder层的attention模块中 query的权重张量.
        weight = model.bert.encoder.layer[i].attention.self.query.weight
        # 2.2 统计该权重中 值为0的参数数量.
        zero_params += (weight == 0).sum().item()
        # 2.3 统计该权重的总参数数量.
        total_params += weight.numel()

    # 3. 计算稀疏度, 并返回.
    return zero_params / total_params if total_params > 0 else 0


# 3.工具函数: 打印权重张量的局部内容, 方便观察剪枝前后参数分布变化.
def print_weight(weight, name, rows=5, cols=5) -> None:
    """
    函数作用: 打印权重张量的"前rows行, 前cols列"局部区域, 直观展示参数数值分布
    :param weight: 待打印的权重张量, 例如: 某层query的权重
    :param name: 权重的名称, 用于日志区分, 例如: layer0 query权重
    :param rows: 显示的行数, 默认: 5行
    :param cols: 显示的列数, 默认: 5列
    :return: 无
    """
    print(f'\n{name} (前 {rows} * {cols} 区域): ')
    print(weight[:rows, :cols])         # 切片方式, 获取权重张量的局部区域, 并打印


# 4. 测试代码
if __name__ == '__main__':
    # 1. 加载数据, 构建数据加载器.
    train_loader, dev_loader, test_loader = create_dataloader()

    # 2. 加载预训练的BERT分类模型
    # 2.1 创建模型实例.
    model = BertClassifier()
    # 2.2 加载预训练好的模型权重,  strict=False 兼容部分键不匹配
    model.load_state_dict(torch.load(config.model_path, weights_only=True), strict=False)
    # 2.3 把模型移动到指定设备.
    model.to(config.device)

    # 3. 剪枝前: 打印模型局部参数, 观察原始权重分布.
    print('===================== 剪枝前模型 =====================')
    print_weight(
        model.bert.encoder.layer[0].attention.self.query.weight,
        'layer[0].attention.self.query.weight 剪枝前'
    )

    # 4. 剪枝前: 计算并打印权重稀疏度.
    sparsity = compute_sparsity(model)
    print(f'剪枝前的稀疏度: {sparsity:.4f}')

    # 5. 剪枝前: 在验证集上评估模型性能.
    report, f1score, accuracy, precision, recall = model2dev(model, dev_loader, config.device)
    print(f'剪枝前 准确率: {accuracy:.4f}, F1值: {f1score:.4f}')
    print('♥️' * 30)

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

    # 9. 剪枝后, 打印模型局部参数, 观察剪枝后的权重分布.
    print('===================== 剪枝后模型 =====================')
    print_weight(
        model.bert.encoder.layer[0].attention.self.query.weight,
        'layer[0].attention.self.query.weight 剪枝后'
    )

    # 10. 剪枝后: 计算并打印权重稀疏度.
    sparsity = compute_sparsity(model)
    print(f'剪枝后的稀疏度: {sparsity:.4f}')

    # 11. 剪枝后: 在验证集上评估模型性能.
    report, f1score, accuracy, precision, recall = model2dev(model, dev_loader, config.device)
    print(f'剪枝后 准确率: {accuracy:.4f}, F1值: {f1score:.4f}')

    # 12. 保存剪枝后的模型(权重)
    torch.save(model.state_dict(), config.bert_model_pruning_model_path)
    print('剪枝后的模型 保存成功!')