"""以文章内词序号计算实体级严格匹配指标。"""

from collections import Counter

from data_io import KINDS


def entities(labels):
    """返回 (起点, 终点不含, 类别)。孤立 I 标签按同类实体开头处理。"""
    spans = set()
    start = None
    kind = None
    for index, label in enumerate([*labels, "O"]):
        prefix, _, current_kind = label.partition("-")
        if kind is not None and prefix == "I" and current_kind == kind:
            continue
        if kind is not None:
            spans.add((start, index, kind))
        start, kind = (index, current_kind) if prefix in ("B", "I") else (None, None)
    return spans


def score(articles, predictions):
    counts = {kind: Counter() for kind in KINDS}
    for article, predicted in zip(articles, predictions, strict=True):
        if len(predicted) != len(article.labels):
            raise ValueError(f"{article.article_id} 的预测词数与标注词数不同")
        gold, guess = entities(article.labels), entities(predicted)
        for start, end, kind in gold:
            counts[kind]["gold"] += 1
            if (start, end, kind) in guess:
                counts[kind]["correct"] += 1
        for _, _, kind in guess:
            counts[kind]["predicted"] += 1

    def summarize(totals):
        correct, predicted, gold = (totals[k] for k in ("correct", "predicted", "gold"))
        return {
            "precision": correct / predicted if predicted else 0.0,
            "recall": correct / gold if gold else 0.0,
            "f1": 2 * correct / (gold + predicted) if gold + predicted else 0.0,
            "gold": gold, "predicted": predicted, "correct": correct,
        }

    combined = sum(counts.values(), Counter())
    return {"micro": summarize(combined), "by_type": {kind: summarize(counts[kind]) for kind in KINDS}}
