# 导入 datasets 库并显式调用 load_dataset 函数
import datasets
from datasets import load_dataset

# 加载本地数据集（路径为你的 openwebtext-10k 目录）
# 若数据集是文件夹格式（含train.json/csv等），会自动识别格式；若格式特殊可指定 data_files 参数
dataset = load_dataset("/home/wch/wch/datasets/openwebtext-10k")["train"]

# 基础验证：查看数据集基本信息
print("数据集总条数：", len(dataset))
print("\n数据集特征结构：")
print(dataset.features)
print("\n第一条数据样例：")
print(dataset[0])