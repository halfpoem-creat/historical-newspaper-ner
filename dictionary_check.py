"""复核词典的纯标点词条。只读训练集和测试集，不改动主实验文件。"""

from collections import Counter
from pathlib import Path
import sys

# Windows 便携版 Python 不一定会自动加入当前脚本目录。
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import make_dictionary, dictionary_predict
from data_io import load_split
from metrics import entities, score


def punctuation_only(phrase):
    """仅过滤完全由标点组成的词条，含字母或数字的名称照常匹配。"""
    import unicodedata
    return bool(phrase) and all(
        unicodedata.category(ch).startswith("P") for word in phrase for ch in word
    )


def main():
    """在同一测试划分对照原词典与过滤词典，并报告纯标点导致的多报。"""
    train, test = load_split("train"), load_split("test")
    lookup = make_dictionary(train)
    # 重新建一个字典，不改变原始候选项和最长匹配的次序。
    kept = {k: [(p, t) for p, t in choices if not punctuation_only(p)]
            for k, choices in lookup.items()}
    for article in train:
        for start, end, kind in sorted(entities(article.labels)):
            phrase = article.words[start:end]
            if punctuation_only(phrase):
                window = slice(max(0, start - 2), end + 2)
                print("train", article.article_id, (start, end), phrase, kind,
                      list(zip(article.words[window], article.labels[window])))

    # 对两份词典使用相同匹配规则和评测函数，隔离过滤纯标点的影响。
    for title, index in [("original", lookup), ("filtered", kept)]:
        predictions = [dictionary_predict(a.words, index) for a in test]
        false_positives = Counter()
        for article, tags in zip(test, predictions, strict=True):
            for start, end, kind in entities(tags) - entities(article.labels):
                phrase = tuple(article.words[start:end])
                if punctuation_only(phrase):
                    false_positives[phrase, kind] += 1
        scores = score(test, predictions)["micro"]
        count = sum(len(x) for x in index.values())
        print(title, "entries", count, "punctuation false positives", dict(false_positives))
        print("gold={gold} predicted={predicted} correct={correct} "
              "P={precision:.2%} R={recall:.2%} F1={f1:.2%}".format(**scores))


if __name__ == "__main__":
    main()
