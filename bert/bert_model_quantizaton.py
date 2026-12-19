"""
Quantization for BERT model.
动态量化 for BERT model.
"""

from bert_classifier_model import BertClassifier
from dataloader_utils import create_dataloader
from config import Config
import torch
from model2dev_utils import model2dev

# 指定cpu，模型量化最好在cpu上执行
device = torch.device("cpu")

# 查看并配置量化引擎
print(torch.backends.quantized.supported_engines)

# 显示设置量化引擎
torch.backends.quantized.engine = 'onednn'

# 配置文件移动
config = Config()
config.device = device

# 构建数据加载器
train_loader, test_loader, dev_loader = create_dataloader()

# 加载模型
model = BertClassifier()

# 加载预训练参数并移动到指定设备
model.load_state_dict(torch.load(config.model_path, map_location=device))
model.to(device)

# 打印模型
print(f'量化前模型: {model}')

# 量化前评估
report, f1_score, acc, precision, recall = model2dev(model, dev_loader, device)
print(f'量化前模型评估报告: \n {report}')
print(f'量化前模型评估结果: \n F1: {f1_score:.4f}, Acc: {acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}')

# 动态量化模型
# 参数1: 待量化的模型
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8  # 参数2: 需量化的层, 参数3: 量化类型
)


# 移动量化模型
quantized_model.to(device)

# 打印量化后模型
print(f'量化后模型: {quantized_model}')

# 量化后评估
report, f1_score, acc, precision, recall = model2dev(quantized_model, dev_loader, device)
print(f'量化后模型评估报告: \n {report}')
print(f'量化后模型评估结果: \n F1: {f1_score:.4f}, Acc: {acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}')

# 保存量化后模型
torch.save(quantized_model.state_dict(), config.bert_model_quantization_model_path)
