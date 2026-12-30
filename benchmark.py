"""对词典和 DistilBERT 进行固定测试集评测，并导出可复查的实验结果。

比较原始 OCR 和不同幅度的额外字符替换。记录总体及分类型的 P/R/F1、
匹配计数、错例和训练开销，同时导出验证集表现最佳的完整微调模型。
"""

import argparse
import csv
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import torch
from transformers import __version__ as transformers_version

from data_io import Article, CONFIG, KINDS, ROOT, load_split
from metrics import entities, score
from model_io import auto_device, encode_articles, load_tokenizer, make_batches, predict, resolved_base
from train import MODES, load_checkpoint

# 使用无界面后端，脚本可直接在命令行生成 PNG 曲线。
matplotlib.use("Agg")
from matplotlib import pyplot as plt

NAMES = {"dictionary": "Dictionary", "frozen": "Frozen DistilBERT", "finetuned": "Fine-tuned DistilBERT"}
KINDS_ZH = {"LOC": "地名", "STREET": "街道", "BUILDING": "建筑物"}
# 单字符替换维持原文词的位置，原有 BIO 标注可直接用于评测。
CONFUSIONS = {"O": "0", "o": "0", "0": "O", "l": "1", "I": "1", "1": "l", "S": "5", "5": "S",
              "B": "8", "8": "B", "Z": "2", "2": "Z", "c": "e", "e": "c", "u": "n", "n": "u"}


def make_dictionary(train):
    """仅从训练集建立实体词典，按首词索引并优先匹配最长候选。"""
    counts = defaultdict(Counter)
    for article in train:
        for start, end, kind in entities(article.labels):
            surface = tuple(word.casefold() for word in article.words[start:end])
            counts[surface][kind] += 1
    lookup = defaultdict(list)
    for phrase, labels in counts.items():
        # 同一写法标过不同类别时按频数取多数，同频时按名称排序保证确定性。
        kind = min(labels, key=lambda label: (-labels[label], label))
        lookup[phrase[0]].append((phrase, kind))
    for choices in lookup.values():
        choices.sort(key=lambda entry: (-len(entry[0]), entry[0]))
    return lookup


def dictionary_predict(words, lookup):
    """按词典从左到右匹配名称，结果转换回逐词 BIO 标签。"""
    words = tuple(word.casefold() for word in words)
    result = ["O"] * len(words)
    start = 0
    while start < len(words):
        for phrase, kind in lookup.get(words[start], []):
            end = start + len(phrase)
            if words[start:end] == phrase:
                # 匹配后跳到名称之后，避免同一位置重复生成相互重叠的标签。
                result[start:end] = [f"B-{kind}"] + [f"I-{kind}"] * (len(phrase) - 1)
                start = end
                break
        else:
            start += 1
    return result


def noisy_tests(articles):
    """按全测试集可替换字符抽样，较高噪声包含较低噪声的所有替换。"""
    # (文章序号, 原词序号, 字符序号) 唯一确定一个可替换位置。
    locations = [(a, w, c) for a, article in enumerate(articles) for w, word in enumerate(article.words)
                 for c, char in enumerate(word) if char in CONFUSIONS]
    random.Random(CONFIG["noise_seed"]).shuffle(locations)
    tests = {}
    for level in CONFIG["noise_levels"]:
        # 比例的分母是可替换位置总数。固定排序的前缀让各档干扰可比较。
        count = round(level * len(locations))
        replacements = {}
        for article_index, word_index, char_index in locations[:count]:
            word = articles[article_index].words[word_index]
            edited = replacements.setdefault((article_index, word_index), list(word))
            edited[char_index] = CONFUSIONS[word[char_index]]
        # 替换保持原词序号和实体边界，因此沿用同一份金标准标签。
        edited_articles = [Article(article.article_id, ["".join(replacements.get((a, w), word))
                           for w, word in enumerate(article.words)], article.labels)
                           for a, article in enumerate(articles)]
        tests[level] = (edited_articles, count, len(locations))
    return tests


def collect_errors(test, predictions):
    """导出原始 OCR 的漏报和多报，记录文章编号、词区间与局部上下文。"""
    examples = []
    for article, tags in zip(test, predictions, strict=True):
        gold, guess = entities(article.labels), entities(tags)
        # 边界错或类型错会丢失一个金标准跨度，也可能多报一个预测跨度。
        for category, spans in (("missed", gold - guess), ("spurious", guess - gold)):
            for start, end, kind in sorted(spans):
                examples.append({"article": article.article_id, "error": category, "type": kind,
                                 "span": " ".join(article.words[start:end]), "start_word": start,
                                 "end_word_exclusive": end,
                                 "context": " ".join(article.words[max(0, start - 8):end + 8])})
    return examples


def compare_noisy_entities(original, altered, original_predictions, altered_predictions):
    """逐个核对直接被替换的金标准实体，比较干扰前后是否严格命中。"""
    examples = []
    for before, after, before_tags, after_tags in zip(original, altered, original_predictions, altered_predictions, strict=True):
        before_spans, after_spans = entities(before_tags), entities(after_tags)
        for start, end, kind in sorted(entities(before.labels)):
            # 只保留实体自身文字发生改变的行，便于查看具体字符替换。
            if before.words[start:end] == after.words[start:end]:
                continue
            examples.append({"article": before.article_id, "type": kind, "start_word": start,
                             "original_ocr": " ".join(before.words[start:end]),
                             "perturbed_ocr": " ".join(after.words[start:end]),
                             "original_correct": (start, end, kind) in before_spans,
                             "perturbed_correct": (start, end, kind) in after_spans})
    return examples


def save_plot(rows, output):
    """绘制干扰幅度与实体 F1 的折线图，误差线为样本标准差。"""
    fig, axis = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    for mode, color in zip(NAMES, ("#697280", "#23679a", "#a13a25"), strict=True):
        levels = CONFIG["noise_levels"]
        groups = [[row["micro"]["f1"] * 100 for row in rows if row["mode"] == mode and row["noise"] == level]
                  for level in levels]
        # 词典只有确定的一次计算，用零长度误差线；神经模型用多个种子。
        axis.errorbar([100 * level for level in levels], [statistics.mean(group) for group in groups],
                      yerr=[statistics.stdev(group) if len(group) > 1 else 0 for group in groups],
                      marker="o", capsize=4, linewidth=2, color=color, label=NAMES[mode])
    axis.set(xticks=[100 * level for level in CONFIG["noise_levels"]],
             xlabel="Additional substitutions (% of eligible characters)", ylabel="Strict entity micro-F1 (%)")
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def write_summary(rows, test, best, output, device, noise_meta, histories):
    """汇总原始 OCR、分类型得分、噪声对照与训练开销，生成 Markdown 报告。"""

    def percentage(values):
        """单次结果显示数值；多次运行显示均值和样本标准差。"""
        mean = statistics.mean(values) * 100
        if len(values) == 1:
            return f"{mean:.2f}%"
        return f"{mean:.2f} ± {statistics.stdev(values) * 100:.2f}%"

    lines = ["# 历史报纸地名识别实验结果", "",
             f"测试集共 {len(test)} 篇报纸，{sum(len(a.words) for a in test):,} 个 OCR 词元。",
             f"运行环境为 PyTorch {torch.__version__}、Transformers {transformers_version}，设备为 "
             f"{torch.cuda.get_device_name(device) if device.type == 'cuda' else str(device)}。", "",
             "## 原始 OCR 文本", "",
             "实体的起点、终点和类别全部一致才计为正确。以下报告微平均，神经模型为各已运行种子的均值与样本标准差。", "",
             "| 方法 | Precision | Recall | F1 |", "| --- | ---: | ---: | ---: |"]
    for mode in NAMES:
        # 主结果表只使用原始 OCR 文本，对同一方法的各次运行取均值。
        clean = [row for row in rows if row["mode"] == mode and row["noise"] == 0]
        fields = [percentage([row["micro"][key] for row in clean]) for key in ("precision", "recall", "f1")]
        lines.append(f"| {NAMES[mode]} | {' | '.join(fields)} |")
    lines.extend(["", f"导出的模型使用 seed {best['seed']} 的完整微调权重，按验证集 F1 选择。", "",
                  "| 实体 | 测试金标准数量 | 导出模型 Precision | Recall | F1 |", "| --- | ---: | ---: | ---: | ---: |"])
    for kind in KINDS:
        result = best["by_type"][kind]
        lines.append(f"| {KINDS_ZH[kind]} | {result['gold']} | {result['precision']:.2%} | {result['recall']:.2%} | {result['f1']:.2%} |")
    lines.extend(["", "## OCR 干扰实验", "", "0% 指数据集原有 OCR 文本。其余条件按可替换字符抽样，使用固定的单字符混淆表。"
                  "同一噪声级的输入对所有方法一致，模拟替换的结果用于分析字符干扰，真实 OCR 还可能出现断词和版面错误。", "",
                  "| 新增干扰 | 替换数 | 词典 F1 | 冻结 F1 | 完整微调 F1 |", "| --- | ---: | ---: | ---: | ---: |"])
    for level, counts in noise_meta.items():
        fields = [percentage([row["micro"]["f1"] for row in rows if row["mode"] == mode and row["noise"] == level]) for mode in NAMES]
        lines.append(f"| {level:.0%} | {counts[0]:,} / {counts[1]:,} | {' | '.join(fields)} |")
    lines.extend(["", "![实体 F1 随模拟 OCR 干扰变化](ocr_noise.png)", "",
                  "20% 条件下，直接受到字符替换的实体及其前后识别结果见 [ocr_examples.csv](ocr_examples.csv)。", "", "## 训练开销", "",
                  "下表用同一电脑、组批大小和精度配置，汇总第 2 轮起各轮含前向、反向和参数更新的耗时。显存是 PyTorch 张量峰值分配量。", "",
                  "| 方法 | 平均毫秒每批 | 峰值显存 MiB |", "| --- | ---: | ---: |"])
    for mode in MODES:
        # 舍弃各次训练第 1 轮的启动开销，汇总其余轮的每批耗时和显存峰值。
        epochs = [epoch for label, history in histories if label == mode for epoch in history[1:]]
        memory = [epoch["peak_mib"] for epoch in epochs if epoch["peak_mib"] is not None]
        peak = f"{max(memory):,.0f}" if memory else "CPU"
        lines.append(f"| {NAMES[mode]} | {statistics.mean(e['ms_per_batch'] for e in epochs):.1f} | {peak} |")
    lines.extend(["", "逐组 P/R/F1 见 [metrics.csv](metrics.csv)，逐轮日志见 [training_history.json](training_history.json)，按文章编号定位错例见 [errors.csv](errors.csv)。"])
    (output / "实验结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    """读取已训练权重，依次评测全部方法和干扰级别，再写入报告与明细。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--export", type=Path, default=ROOT / "model")
    parser.add_argument("--seed", type=int, nargs="+", default=CONFIG["seeds"])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    source, revision = resolved_base(args.base)
    tokenizer = load_tokenizer(source, revision)
    device = auto_device(args.device)
    test = load_split("test")
    tests = noisy_tests(test)
    # 词典的构造只访问训练划分，避免测试实体进入词表。
    lookup = make_dictionary(load_split("train"))
    args.output.mkdir(parents=True, exist_ok=True)
    metadata, histories = {}, []
    for mode in MODES:
        for seed in args.seed:
            run = args.runs / f"{mode}-{seed}"
            metadata[mode, seed] = json.loads((run / "best.json").read_text(encoding="utf-8"))
            histories.append((mode, seed, json.loads((run / "history.json").read_text(encoding="utf-8"))))
    # 在查看测试得分前，根据验证集分数确定要导出的完整微调运行。
    best_seed = max(args.seed, key=lambda seed: metadata["finetuned", seed]["dev"]["micro"]["f1"])
    rows, encoded = [], {}
    for level, (articles, _, _) in tests.items():
        # 每档噪声只编码一次，所有神经模型复用相同数据窗口。
        encoded[level] = encode_articles(articles, tokenizer, CONFIG["max_length"])
        prediction = [dictionary_predict(a.words, lookup) for a in articles]
        rows.append({"mode": "dictionary", "seed": None, "noise": level, **score(articles, prediction)})
    for mode in MODES:
        for seed in args.seed:
            model = load_checkpoint(mode, args.runs / f"{mode}-{seed}" / "best.safetensors", source, revision).to(device)
            export_predictions = {}
            for level, (articles, _, _) in tests.items():
                batches = make_batches(encoded[level], tokenizer, CONFIG["batch_size"])
                prediction = predict(model, articles, batches, device)
                result = {"mode": mode, "seed": seed, "noise": level, **score(articles, prediction)}
                rows.append(result)
                print(f"{mode}-{seed} noise={level:.0%} test_f1={result['micro']['f1']:.4f}", flush=True)
                if mode == "finetuned" and seed == best_seed:
                    export_predictions[level] = prediction
                    if level == 0:
                        best = result
            if mode == "finetuned" and seed == best_seed:
                # 单独保留被选模型的权重与分词器，以及对应原始／干扰错例。
                args.export.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(args.export)
                tokenizer.save_pretrained(args.export)
                errors = collect_errors(test, export_predictions[0])
                highest_noise = max(tests)
                noise_examples = compare_noisy_entities(test, tests[highest_noise][0],
                                                        export_predictions[0], export_predictions[highest_noise])
            del model
    with (args.output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as file:
        # 每种方法、种子和噪声级别写入总体与三个实体类别的行。
        header = ["mode", "seed", "additional_noise", "entity_type", "precision", "recall", "f1", "gold", "predicted", "correct"]
        writer = csv.writer(file)
        writer.writerow(header)
        for row in rows:
            for kind, values in {"micro": row["micro"], **row["by_type"]}.items():
                writer.writerow([row["mode"], row["seed"], row["noise"], kind, *(values[key] for key in header[4:])])
    with (args.output / "errors.csv").open("w", encoding="utf-8-sig", newline="") as file:
        header = ["article", "error", "type", "span", "start_word", "end_word_exclusive", "context"]
        writer = csv.DictWriter(file, fieldnames=header)
        writer.writeheader()
        writer.writerows(errors)
    with (args.output / "ocr_examples.csv").open("w", encoding="utf-8-sig", newline="") as file:
        header = ["article", "type", "start_word", "original_ocr", "perturbed_ocr", "original_correct", "perturbed_correct"]
        writer = csv.DictWriter(file, fieldnames=header)
        writer.writeheader()
        writer.writerows(noise_examples)
    (args.output / "training_history.json").write_text(json.dumps([
        {"mode": mode, "seed": seed, "epochs": history} for mode, seed, history in histories], indent=2), encoding="utf-8")
    save_plot(rows, args.output / "ocr_noise.png")
    write_summary(rows, test, best, args.output, device,
                  {level: testset[1:] for level, testset in tests.items()}, [(mode, history) for mode, _, history in histories])


if __name__ == "__main__":
    main()
