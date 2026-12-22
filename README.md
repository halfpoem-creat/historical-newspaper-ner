# 基于 DistilBERT 的英文历史报纸地名识别

数字图书馆技术课程大作业 · 第三类「实体发现」

本项目从英文历史报纸的 OCR 文本中识别地名（LOC）、街道名（STREET）和建筑物名（BUILDING）。识别结果包含实体原文、类别及字符区间，可用于馆藏文本标注、索引和检索。

## 数据与方法

实验采用 HIPE-2022 TopRes19th v2.1 的官方划分，共 455 篇，其中训练集 309 篇、验证集 34 篇、测试集 112 篇。词级标签采用 BIO 格式。模型输入按 WordPiece 编码，在原词边界切分为最多 160 个位置的窗口，只对每个原词的第一个子词计算分类损失。 [数据来源与文件说明](data/数据集说明.md)

词典基线从训练集收集标注实体，采用忽略大小写的最长匹配。两组 DistilBERT 实验分别冻结编码器、仅训练分类头，以及微调编码器与分类头。两组均训练 8 轮，使用 42、43、44 三个随机种子。分类头学习率为 0.001，完整微调组的编码器学习率为 0.00003。每次训练按验证集 F1 选择权重，并在测试集上按实体边界和类别同时一致的规则计算指标。 [模型结构与预训练权重](https://huggingface.co/distilbert/distilbert-base-cased)

## 实验结果

| 方法 | Precision | Recall | 实体 micro-F1 |
| --- | ---: | ---: | ---: |
| 词典匹配 | 18.75% | 53.75% | 27.81% |
| 冻结 DistilBERT 编码器 | 65.76% | 45.83% | 54.01% |
| 完整微调 DistilBERT | 73.15% | 73.74% | **73.39%** |

神经模型结果为三次运行的均值。完整微调的平均 F1 比冻结编码器高 19.38 个百分点。当在原始 OCR 文本上额外替换 20% 的可替换字符时，完整微调的平均 F1 降至 60.85%。模拟只覆盖单字符替换。按验证集 F1 选出的导出模型在地名、街道名和建筑物名上的测试 F1 分别为 80.29%、66.67% 和 45.29%。 [分项结果、噪声曲线及错例](results/实验结果.md)

## 运行与复现

运行环境为 Python 3.11、PyTorch 2.9.1 和 Transformers 4.57.6。正式训练使用 Windows 下的 PyTorch CUDA 12.8 构建。推理默认使用 CPU，已导出的权重由 Git LFS 管理。

```bash
git lfs pull
python -m pip install -r requirements.txt
python infer.py --text "The British Museum is located on Great Russell Street in London."
```

推理支持 `--file` 读取 UTF-8 文本文件。输出格式为 JSON 列表，每条记录包括 `text`、`type`、`start` 和 `end`。区间起点从 0 开始，终点不包含在区间内，位置按 Python 字符索引计算。

```bash
python data_io.py
python train.py --device cuda
python benchmark.py --device cuda --output runs/evaluation --export runs/export
```

训练需要支持当前 PyTorch CUDA 构建的显卡。省略 `--base` 时使用配置中固定版本的预训练模型，也可用 `--base` 指定本地权重目录。新的评测结果及导出权重可写入 `runs/`。

## 文件结构

| 文件 | 内容 |
| --- | --- |
| `data/` | 带标注的 OCR 原始数据与出处说明 |
| `config.json` | 数据与模型版本、学习率、窗口长度、种子及干扰比例 |
| `data_io.py`、`model_io.py` | 数据读取、标签对齐、动态组批及模型预测 |
| `train.py` | 训练、验证及检查点保存 |
| `metrics.py`、`benchmark.py` | 实体级评分、词典基线、OCR 干扰实验及错例分析 |
| `infer.py`、`model/` | 推理入口及导出的模型权重、配置和分词器 |
| `results/` | 实验摘要、分项指标、训练记录及错例 |
