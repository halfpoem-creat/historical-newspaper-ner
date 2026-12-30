"""训练与推理共用的数据转换和 DistilBERT 接口。

输入按原词分解为子词并切成窗口，同批窗口动态补齐。
预测完成后，借助窗口对应的文章编号和起始词位置恢复到原词顺序。
"""

from contextlib import nullcontext

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer

from data_io import CONFIG, LABELS, LABEL_ID


def load_tokenizer(source, revision=None):
    """加载指定来源和版本的快速分词器，保留子词到原词的映射能力。"""
    return AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)


def base_model(source, revision=None):
    """加载预训练编码器，并为本任务建立使用统一 BIO 编号的分类头。"""
    return AutoModelForTokenClassification.from_pretrained(
        source, revision=revision, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=LABEL_ID,
    )


def encode_articles(articles, tokenizer, max_length):
    """构建模型输入窗口，记录子词编号、对齐标签、文章编号和窗口起始词。"""
    if not 8 <= max_length <= 512:
        raise ValueError("窗口长度须在 8 到 512 之间")
    windows = []
    # 在最大长度中给窗口首尾标记预留位置。
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    for article_index, article in enumerate(articles):
        # 输入已按 OCR 词分组，word_ids 将分词结果映射回各原词。
        encoded = tokenizer(article.words, is_split_into_words=True, add_special_tokens=False,
                            return_attention_mask=False, verbose=False)
        pieces_by_word = [[] for _ in article.words]
        for token_id, word_id in zip(encoded.input_ids, encoded.word_ids(), strict=True):
            pieces_by_word[word_id].append(token_id)
        ids, labels = [tokenizer.cls_token_id], [-100]
        first_word = 0
        for word_index, pieces in enumerate(pieces_by_word):
            # 对被分词器滤掉或单词过长的词保留 UNK 位置，保持原词与标签对齐。
            pieces = pieces or [tokenizer.unk_token_id]
            if len(pieces) > budget:
                pieces = [tokenizer.unk_token_id]
            if len(ids) - 1 + len(pieces) > budget:
                # 下一个完整原词进入新窗口，当前窗口先补结束标记并存回列表。
                windows.append((ids + [tokenizer.sep_token_id], labels + [-100], article_index, first_word))
                ids, labels = [tokenizer.cls_token_id], [-100]
                first_word = word_index
            ids.extend(pieces)
            # 首子词承担该原词的监督，其余子词用 -100 屏蔽损失，避免重复计分。
            labels.extend([LABEL_ID[article.labels[word_index]]] + [-100] * (len(pieces) - 1))
        if len(ids) > 1:
            windows.append((ids + [tokenizer.sep_token_id], labels + [-100], article_index, first_word))
    return windows


def make_batches(windows, tokenizer, batch_size, seed=None):
    """用动态补齐构造批次；指定种子时，按可记录的随机顺序取训练窗口。"""

    def collate(items):
        """按本批最长窗口补齐张量，同时保留恢复原文位置所需的索引。"""
        ids, labels, article_indices, first_words = zip(*items)
        input_tensors = [torch.tensor(row) for row in ids]
        # attention_mask 的填充值 0 遮住补位；labels 的填充值 -100 跳过损失。
        return {
            "input_ids": pad_sequence(input_tensors, batch_first=True, padding_value=tokenizer.pad_token_id),
            "attention_mask": pad_sequence([torch.ones_like(row) for row in input_tensors], batch_first=True),
            "labels": pad_sequence([torch.tensor(row) for row in labels], batch_first=True, padding_value=-100),
        }, list(zip(article_indices, first_words))

    return DataLoader(windows, batch_size=batch_size, collate_fn=collate, shuffle=seed is not None,
                      generator=torch.Generator().manual_seed(seed) if seed is not None else None)


def auto_device(requested="auto"):
    """解析自动或显式指定的设备，并对 CUDA 执行实际的计算检查。"""
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        torch.ones(1, device=device).add_(1).item()  # 验证 CUDA 内核可运行
    return device


def amp(device):
    """在支持原生 BF16 的 CUDA 上启用自动混合精度，其他设备沿用默认精度。"""
    if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.inference_mode()
def predict(model, articles, batches, device):
    """输出每篇文章的逐词 BIO 标签。预测不计算梯度或使用标签内容。"""
    model.eval()
    predictions = [[None] * len(article.words) for article in articles]
    for batch, positions in batches:
        # 标签仅用于定位有效的首子词，从批次取出后不传入模型。
        first_subword = batch.pop("labels") != -100
        with amp(device):
            outputs = model(**{key: value.to(device) for key, value in batch.items()})
        # 最后一维是各个 BIO 类别的分数，取最高分对应的类别编号。
        best = outputs.logits.argmax(dim=-1).cpu()
        for (article_index, first), row, mask in zip(positions, best, first_subword, strict=True):
            tags = [LABELS[index] for index in row[mask].tolist()]
            # 按文章索引和起始词回填，恢复切分窗口前的文档顺序。
            predictions[article_index][first:first + len(tags)] = tags
    if any(None in article for article in predictions):
        raise RuntimeError("有原文词没有得到预测")
    return predictions


def resolved_base(local_base):
    """返回模型源及版本；显式本地路径优先，远端模型固定到配置的版本。"""
    if local_base is not None:
        return str(local_base), None
    return CONFIG["model"], CONFIG["model_revision"]
