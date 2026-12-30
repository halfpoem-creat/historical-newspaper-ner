"""命令行和界面共用的离线推理入口。

加载导出的模型，接收任意英文 OCR 文本，返回名称、类别和半开字符区间。
保留原文坐标供后续界面高亮。
"""

import argparse
import json
import re
import sys
from pathlib import Path

from transformers import AutoModelForTokenClassification

from data_io import Article, CONFIG, ROOT
from metrics import entities
from model_io import auto_device, encode_articles, load_tokenizer, make_batches, predict

# 先匹配连续单词字符，再匹配单个非空白标点，保留原文匹配位置。
WORD_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class Recognizer:
    """可重复调用的识别器；初始化一次，之后可处理多段文本。"""

    def __init__(self, model_path, device="auto"):
        """加载同一导出目录中的分词器和任务权重，并部署到所选设备。"""
        self.device = auto_device(device)
        self.tokenizer = load_tokenizer(str(model_path))
        self.model = AutoModelForTokenClassification.from_pretrained(model_path, local_files_only=True).to(self.device)

    def recognize(self, text):
        """识别地理实体，返回按起始位置排列的原文区间及类别。"""
        matches = list(WORD_PATTERN.finditer(text))
        if not matches:
            return []
        words = [match.group() for match in matches]
        # 新输入没有金标准；占位 O 仅用于共享编码流程和定位首子词。
        article = Article("input", words, ["O"] * len(words))
        windows = encode_articles([article], self.tokenizer, CONFIG["max_length"])
        batches = make_batches(windows, self.tokenizer, CONFIG["batch_size"])
        labels, = predict(self.model, [article], batches, self.device)
        results = []
        for first, last, kind in sorted(entities(labels)):
            # 实体词区间为左闭右开，last - 1 才是实体的最后一个词。
            # 使用正则匹配坐标切原文，保留名称内部实际的空格和换行。
            start, end = matches[first].start(), matches[last - 1].end()
            results.append({"text": text[start:end], "type": kind, "start": start, "end": end})
        return results


def main():
    """解析文本输入，验证权重文件，并以 UTF-8 兼容的 JSON 输出实体。"""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()  # 文本参数和文件输入只能二选一。
    source.add_argument("--text")
    source.add_argument("--file", type=Path, help="读取 UTF-8 文本文件。")
    parser.add_argument("--model", type=Path, default=ROOT / "model")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.file is not None:
        text = args.file.read_text(encoding="utf-8-sig")
    elif args.text is not None:
        text = args.text
    else:
        # 支持从命令行管道读取文本。
        text = sys.stdin.read()
    if not (args.model / "model.safetensors").is_file():
        parser.error(f"{args.model} 缺少导出的 model.safetensors")
    recognizer = Recognizer(args.model, args.device)
    print(json.dumps(recognizer.recognize(text), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
