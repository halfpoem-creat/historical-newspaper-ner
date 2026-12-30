"""数据入口：读取 HIPE-2022 TopRes19th，按文章组织 OCR 词和 BIO 标注。

模型取用官方训练、验证、测试划分。数据准备可补全缺失文件，
核对文档边界、各划分的数量与编号，并输出原始文件指纹。
"""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
KINDS = ("LOC", "STREET", "BUILDING")
# O 是实体外的词；B 是某类实体的第一个词，I 是同一实体的后续词。
# 标签顺序与输出层编号一一对应，训练、评测和推理共用这组编号。
LABELS = ("O", *(f"{prefix}-{kind}" for kind in KINDS for prefix in ("B", "I")))
LABEL_ID = {label: index for index, label in enumerate(LABELS)}
SPLITS = {"train": 309, "dev": 34, "test": 112}


@dataclass(frozen=True)
class Article:
    """一篇报纸文档；words[i] 与 labels[i] 分别是第 i 个词及其标注。"""

    article_id: str
    words: list[str]
    labels: list[str]


def filename(split):
    """由官方划分名构造 v2.1 英文 TSV 文件名。"""
    return f"HIPE-2022-v2.1-topres19th-{split}-en.tsv"


def load_articles(path):
    """解析单个官方 TSV，返回文章列表，并校验词行及标签。"""
    articles = []
    article_id = None
    words, labels = [], []
    with path.open(encoding="utf-8", newline="") as source:
        # 保留 OCR 字面引号，通过表头定位词列和粗粒度字面实体标注列。
        rows = csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(rows)
        token_col = header.index("TOKEN")
        label_col = header.index("NE-COARSE-LIT")
        for row in rows:
            if not row:
                continue
            if len(row) == 1 and row[0].startswith("# hipe2022:document_id = "):
                # 新文档标识出现时，先收存上一文档，再开始累积当前文档。
                if article_id is not None:
                    articles.append(Article(article_id, words, labels))
                article_id = row[0].split(" = ", 1)[1]
                words, labels = [], []
                continue
            if len(row) == 1 and row[0].startswith("#"):
                continue
            # 严格检查列数、所属文章和标签，避免错行造成词与标注错位。
            if article_id is None or len(row) != len(header) or row[label_col] not in LABEL_ID:
                raise ValueError(f"{path}:{rows.line_num} 不是有效的带标注词行")
            words.append(row[token_col])
            labels.append(row[label_col])
    # 末篇之后没有新的文档分隔行，须在文件读完时单独写入。
    if article_id is not None:
        articles.append(Article(article_id, words, labels))
    if any(not article.words for article in articles):
        raise ValueError(f"{path} 含空文章")
    return articles


def load_split(split):
    """读取指定划分，核对官方文章数量及划分内编号的唯一性。"""
    articles = load_articles(DATA / filename(split))
    if len(articles) != SPLITS[split] or len({a.article_id for a in articles}) != len(articles):
        raise ValueError(f"{split} 的文章数量或文档标识与官方划分不符")
    return articles


def download_data():
    """按固定上游提交补齐数据，核对划分间无重复，并报告文件指纹。"""
    DATA.mkdir(exist_ok=True)
    source = "https://raw.githubusercontent.com/hipe-eval/HIPE-2022-data/"
    folder = CONFIG["data_revision"] + "/data/v2.1/topres19th/en/"
    seen_articles = set()
    for split in SPLITS:
        path = DATA / filename(split)
        if not path.exists():
            # 验证临时下载文件后再更名，避免中断时留下伪完整的正式文件。
            partial = path.with_suffix(".partial")
            with urlopen(source + folder + path.name, timeout=60) as response:
                partial.write_bytes(response.read())
            if len(load_articles(partial)) != SPLITS[split]:
                raise ValueError(f"{partial} 的文档数与预期不符")
            partial.replace(path)
        articles = load_split(split)
        ids = {a.article_id for a in articles}
        if ids & seen_articles:
            raise ValueError(f"{split} 与其他数据划分有重叠的文档")
        seen_articles.update(ids)
        # 指纹用于确认复现实验时读取的是同一份原始 TSV。
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{split:5} {len(articles):3} 篇 / {sum(len(a.words) for a in articles):6} 词元  SHA-256 {digest}")


if __name__ == "__main__":
    download_data()
