"""读取 HIPE-2022 官方 TSV，保留原始 OCR 词和文章边界。"""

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
LABELS = ("O", *(f"{prefix}-{kind}" for kind in KINDS for prefix in ("B", "I")))
LABEL_ID = {label: index for index, label in enumerate(LABELS)}
SPLITS = {"train": 309, "dev": 34, "test": 112}


@dataclass(frozen=True)
class Article:
    article_id: str
    words: list[str]
    labels: list[str]


def filename(split):
    return f"HIPE-2022-v2.1-topres19th-{split}-en.tsv"


def load_articles(path):
    articles = []
    article_id = None
    words, labels = [], []
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(rows)
        token_col = header.index("TOKEN")
        label_col = header.index("NE-COARSE-LIT")
        for row in rows:
            if not row:
                continue
            if len(row) == 1 and row[0].startswith("# hipe2022:document_id = "):
                if article_id is not None:
                    articles.append(Article(article_id, words, labels))
                article_id = row[0].split(" = ", 1)[1]
                words, labels = [], []
                continue
            if len(row) == 1 and row[0].startswith("#"):
                continue
            if article_id is None or len(row) != len(header) or row[label_col] not in LABEL_ID:
                raise ValueError(f"{path}:{rows.line_num} 不是有效的带标注词行")
            words.append(row[token_col])
            labels.append(row[label_col])
    if article_id is not None:
        articles.append(Article(article_id, words, labels))
    if any(not article.words for article in articles):
        raise ValueError(f"{path} 含空文章")
    return articles


def load_split(split):
    articles = load_articles(DATA / filename(split))
    if len(articles) != SPLITS[split] or len({a.article_id for a in articles}) != len(articles):
        raise ValueError(f"{split} 的文章数量或文档标识与官方划分不符")
    return articles


def download_data():
    DATA.mkdir(exist_ok=True)
    source = "https://raw.githubusercontent.com/hipe-eval/HIPE-2022-data/"
    folder = CONFIG["data_revision"] + "/data/v2.1/topres19th/en/"
    seen_articles = set()
    for split in SPLITS:
        path = DATA / filename(split)
        if not path.exists():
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
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{split:5} {len(articles):3} 篇 / {sum(len(a.words) for a in articles):6} 词元  SHA-256 {digest}")


if __name__ == "__main__":
    download_data()
