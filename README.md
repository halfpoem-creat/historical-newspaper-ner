# 基于 DistilBERT 的英文历史报纸地名识别

数字图书馆技术课程大作业 · 第三类「实体发现」

本项目从英文历史报纸的 OCR 文本中识别地名（LOC）、街道名（STREET）和建筑物名（BUILDING）。识别结果包含实体原文、类别及字符区间，可用于馆藏文本标注、索引和检索。

## 课程材料和演示

[实验报告](课程作业/实验报告.docx)　[张子敬的心得](课程作业/1120233179_张子敬_心得体会.docx)　[汪诗涵的心得](课程作业/1120232856_汪诗涵_心得体会.docx)　[录屏（4 分 26 秒）](课程作业/录屏.mp4)

课程提交包命名为 `汪诗涵_1120233179张子敬.zip`。解压后，实验报告、两份心得及录屏与“项目”目录同级。Windows 演示从“项目”目录双击 `启动演示.exe` 即可启动，运行期间请保留控制台。程序在本机加载权重并打开浏览器，也可使用 `启动演示.cmd`。

从仓库运行时，先安装 Git LFS 和 Python 3.11 或 3.12。在仓库根目录执行以下命令。网页已构建好，无需安装 Node.js 即可演示。

```bash
git lfs pull
python -m pip install -r requirements-web.txt
python server.py
```

主页默认打开 1860 年 6 月 28 日的航运广告。点击 Liverpool 核对字符位置，再选“街道”定位 John Street。切到“OCR 干扰实验”选择 20%，对比第一行 Australia 的识别结果。性能页可切换三次实验均值和单次训练结果，错例页可按原词序核对边界。[详细操作](使用说明.txt)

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

### 词典结果复核

复查训练集时发现，文章 `8254599_Manchester1800` 有一个被还原为独立建筑物的句点。它被收入词典后在测试集造成 2,266 次误报。运行 `python dictionary_check.py` 可对照查看过滤纯标点词条的影响。正确匹配数仍为 638，预测数由 3,402 降为 1,136，F1 变为 54.93%。这是看到错例后的补充检查，表格和录屏仍报告原始基线。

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
| `server.py`、`requirements-web.txt` | 本地推理服务和依赖 |
| `frontend/`、`web/` | Vue 前端源码、可直接使用的网页及授权说明 |
| `Launcher.cs`、`启动演示.exe`、`启动演示.cmd` | Windows 启动器源码及两种启动入口 |
| `dictionary_check.py` | 复核纯标点词条对词典结果的影响 |
| `课程作业/` | 实验报告、个人心得和带配音的演示视频。离线包将这四项放在压缩包顶层 |

## 重新构建

如需修改界面，使用支持 Vite 7 的 Node.js，在 `frontend` 目录执行 `npm ci` 和 `npm run build`。产物和授权文件会写入 `web/`。界面参考 [Endfield UI](https://github.com/hhikr/endfield-ui-skill)，使用了该项目提供的等高线模块和 Saira 字体，相关许可见 [frontend/licenses](frontend/licenses)。

在 Windows PowerShell 中可以用系统的 .NET Framework C# 编译器重建启动器。

```powershell
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /codepage:65001 /optimize+ /out:启动演示.exe Launcher.cs
```

启动器优先使用离线包中的 `runtime`，其次使用 `.venv`，最后尝试系统 Python。仅离线压缩包附带 Windows x64 运行环境。克隆仓库时须自行安装依赖并下载 Git LFS 权重。
