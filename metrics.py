"""实体级评测：BIO 转跨度，按相同文档、边界及类别统计精确匹配。

每类分别记录标准数、预测数和正确数；总体 micro 指标由各类计数加总后计算。
"""

from collections import Counter

from data_io import KINDS


def entities(labels):
    """返回 (起点, 终点不含, 类别)。孤立 I 标签按同类实体开头处理。"""
    spans = set()
    start = None
    kind = None
    # 追加一个实体外标签，使文章最后一个实体也会进入结果集合。
    for index, label in enumerate([*labels, "O"]):
        prefix, _, current_kind = label.partition("-")
        if kind is not None and prefix == "I" and current_kind == kind:
            # 当前词接续同类实体，保持已记录的起点。
            continue
        if kind is not None:
            spans.add((start, index, kind))
        # B 开始新实体；缺少匹配前缀的 I 按同类实体起点处理。
        start, kind = (index, current_kind) if prefix in ("B", "I") else (None, None)
    return spans


def score(articles, predictions):
    """对各文章独立比较跨度，返回总体和分类型的指标及原始计数。"""
    counts = {kind: Counter() for kind in KINDS}
    for article, predicted in zip(articles, predictions, strict=True):
        if len(predicted) != len(article.labels):
            raise ValueError(f"{article.article_id} 的预测词数与标注词数不同")
        gold, guess = entities(article.labels), entities(predicted)
        for start, end, kind in gold:
            counts[kind]["gold"] += 1
            if (start, end, kind) in guess:  # 同篇文章内起点、终点和类别均须匹配。
                counts[kind]["correct"] += 1
        for _, _, kind in guess:
            counts[kind]["predicted"] += 1

    def summarize(totals):
        """将三项计数换算为 P/R/F1，分母为零时返回 0。"""
        correct, predicted, gold = (totals[k] for k in ("correct", "predicted", "gold"))
        return {
            "precision": correct / predicted if predicted else 0.0,
            "recall": correct / gold if gold else 0.0,
            "f1": 2 * correct / (gold + predicted) if gold + predicted else 0.0,
            "gold": gold, "predicted": predicted, "correct": correct,
        }

    # 先加总实体计数再计算 micro 指标，类别权重由实际实体数决定。
    combined = sum(counts.values(), Counter())
    return {"micro": summarize(combined), "by_type": {kind: summarize(counts[kind]) for kind in KINDS}}
