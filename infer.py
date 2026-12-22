"""用已导出的本地模型识别地名，输出含原文字位置的 JSON。"""

import argparse
import json
import re
import sys
from pathlib import Path

from transformers import AutoModelForTokenClassification

from data_io import Article, CONFIG, ROOT
from metrics import entities
from model_io import auto_device, encode_articles, load_tokenizer, make_batches, predict

WORD_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class Recognizer:
    def __init__(self, model_path, device="auto"):
        self.device = auto_device(device)
        self.tokenizer = load_tokenizer(str(model_path))
        self.model = AutoModelForTokenClassification.from_pretrained(model_path, local_files_only=True).to(self.device)

    def recognize(self, text):
        matches = list(WORD_PATTERN.finditer(text))
        if not matches:
            return []
        words = [match.group() for match in matches]
        article = Article("input", words, ["O"] * len(words))
        windows = encode_articles([article], self.tokenizer, CONFIG["max_length"])
        batches = make_batches(windows, self.tokenizer, CONFIG["batch_size"])
        labels, = predict(self.model, [article], batches, self.device)
        results = []
        for first, last, kind in sorted(entities(labels)):
            start, end = matches[first].start(), matches[last - 1].end()
            results.append({"text": text[start:end], "type": kind, "start": start, "end": end})
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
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
        text = sys.stdin.read()
    if not (args.model / "model.safetensors").is_file():
        parser.error(f"{args.model} 缺少导出的 model.safetensors")
    recognizer = Recognizer(args.model, args.device)
    print(json.dumps(recognizer.recognize(text), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
