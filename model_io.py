"""DistilBERT 的分词、组批、实体预测与权重加载。"""

from contextlib import nullcontext

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer

from data_io import CONFIG, LABELS, LABEL_ID


def load_tokenizer(source, revision=None):
    return AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)


def base_model(source, revision=None):
    return AutoModelForTokenClassification.from_pretrained(
        source, revision=revision, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=LABEL_ID,
    )


def encode_articles(articles, tokenizer, max_length):
    """在 OCR 词边界切分窗口，只在第一个子词上计算该词的损失。"""
    if not 8 <= max_length <= 512:
        raise ValueError("窗口长度须在 8 到 512 之间")
    windows = []
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    for article_index, article in enumerate(articles):
        # 空白或控制字符可能被 tokenizer 丢弃。此处显式给它一个 UNK 位置。
        encoded = tokenizer(article.words, is_split_into_words=True, add_special_tokens=False,
                            return_attention_mask=False, verbose=False)
        pieces_by_word = [[] for _ in article.words]
        for token_id, word_id in zip(encoded.input_ids, encoded.word_ids(), strict=True):
            pieces_by_word[word_id].append(token_id)
        ids, labels = [tokenizer.cls_token_id], [-100]
        first_word = 0
        for word_index, pieces in enumerate(pieces_by_word):
            pieces = pieces or [tokenizer.unk_token_id]
            if len(pieces) > budget:
                pieces = [tokenizer.unk_token_id]
            if len(ids) - 1 + len(pieces) > budget:
                windows.append((ids + [tokenizer.sep_token_id], labels + [-100], article_index, first_word))
                ids, labels = [tokenizer.cls_token_id], [-100]
                first_word = word_index
            ids.extend(pieces)
            labels.extend([LABEL_ID[article.labels[word_index]]] + [-100] * (len(pieces) - 1))
        if len(ids) > 1:
            windows.append((ids + [tokenizer.sep_token_id], labels + [-100], article_index, first_word))
    return windows


def make_batches(windows, tokenizer, batch_size, seed=None):
    def collate(items):
        ids, labels, article_indices, first_words = zip(*items)
        input_tensors = [torch.tensor(row) for row in ids]
        return {
            "input_ids": pad_sequence(input_tensors, batch_first=True, padding_value=tokenizer.pad_token_id),
            "attention_mask": pad_sequence([torch.ones_like(row) for row in input_tensors], batch_first=True),
            "labels": pad_sequence([torch.tensor(row) for row in labels], batch_first=True, padding_value=-100),
        }, list(zip(article_indices, first_words))

    return DataLoader(windows, batch_size=batch_size, collate_fn=collate, shuffle=seed is not None,
                      generator=torch.Generator().manual_seed(seed) if seed is not None else None)


def auto_device(requested="auto"):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        torch.ones(1, device=device).add_(1).item()  # 验证 CUDA 内核可运行
    return device


def amp(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.inference_mode()
def predict(model, articles, batches, device):
    model.eval()
    predictions = [[None] * len(article.words) for article in articles]
    for batch, positions in batches:
        first_subword = batch.pop("labels") != -100
        with amp(device):
            outputs = model(**{key: value.to(device) for key, value in batch.items()})
        best = outputs.logits.argmax(dim=-1).cpu()
        for (article_index, first), row, mask in zip(positions, best, first_subword, strict=True):
            tags = [LABELS[index] for index in row[mask].tolist()]
            predictions[article_index][first:first + len(tags)] = tags
    if any(None in article for article in predictions):
        raise RuntimeError("有原文词没有得到预测")
    return predictions


def resolved_base(local_base):
    if local_base is not None:
        return str(local_base), None
    return CONFIG["model"], CONFIG["model_revision"]
