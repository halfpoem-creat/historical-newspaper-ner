"""为报刊演示页提供本地推理、实验数据和原文上下文。"""

import ast
import csv
import json
import os
import random
import socket
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
# 嵌入式 Python 不一定将脚本目录加入搜索路径。
sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE="1", USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")
from data_io import DATA, CONFIG, filename, SPLITS


def read(name):
    return (ROOT / name).read_text(encoding="utf-8-sig")


def table(name):
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def confusion_map():
    # 只读取评测程序定义的字典常量，避免在演示时加载训练和绘图库。
    for node in ast.parse(read("benchmark.py")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CONFUSIONS":
            return ast.literal_eval(node.value)
    raise ValueError("未找到 benchmark.py 中的 CONFUSIONS 字符混淆表")


def corpus():
    """按文章分组，利用 NoSpaceAfter 还原空格，另存原始词序供复查。"""
    articles = {}
    for line in (DATA / filename("test")).read_text(encoding="utf-8").splitlines():
        if line.startswith("# hipe2022:document_id = "):
            key = line.split(" = ", 1)[1]
            doc = dict(id=key, text="", words=[], labels=[])
            articles[key] = doc
            space = ""
        elif line.startswith(("# hipe2022:date = ", "# topres19th:publication_title = ")):
            doc["date" if ":date " in line else "paper"] = line.split(" = ", 1)[1]
        elif "\t" in line and not line.startswith("TOKEN\t"):
            cells = line.split("\t")
            doc["text"] += space + cells[0]
            space = "" if "NoSpaceAfter" in cells[-1] else " "
            doc["words"].append(cells[0])
            doc["labels"].append(cells[1])
    return articles


def codeblock(file, start, length):
    """从本次运行的源文件截取片段，保留原始行号。"""
    lines = read(file).splitlines()
    pos = next(i for i, line in enumerate(lines) if start in line)
    return dict(file=file, first=pos + 1, lines=lines[pos:pos + length])


mapping = confusion_map()
docs = corpus()
# 报表始终来自全测试集的已保存结果，不由单篇演示的识别数量反推。
info = dict(
    docs=[{k: v for k, v in d.items() if k not in ("words", "labels")} for d in docs.values()],
    errors=table("errors.csv"),
    examples=table("ocr_examples.csv"),
    metrics=table("metrics.csv"),
    history=json.loads(read("results/training_history.json")),
    config=CONFIG,
    splits=SPLITS,
    code=[
        codeblock("train.py", "def optimizer_for", 14),
        codeblock("infer.py", "def recognize", 15),
        codeblock("metrics.py", "def score", 16),
        codeblock("benchmark.py", "def noisy_tests", 16),
    ],
)
lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    import torch
    from infer import Recognizer

    torch.set_num_threads(min(6, os.cpu_count() or 1))
    app.state.model = Recognizer(ROOT / "model", "cpu")
    app.state.model.recognize("London.")  # 预热后再打开网页
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class Request(BaseModel):
    text: str = Field(max_length=40000)
    noise: int = 0


@app.get("/api/overview")
def overview():
    return info


@app.post("/api/recognize")
def recognize(req: Request):
    if not req.text.strip():
        raise HTTPException(422, "请先输入英文文本")
    if req.noise not in (0, 5, 10, 20):
        raise HTTPException(422, "干扰比例无效")
    chars = list(req.text)
    # 只对当前输入抽样。固定种子使高干扰档包含低档的全部替换位置。
    loc = [i for i, ch in enumerate(chars) if ch in mapping]
    random.Random(CONFIG["noise_seed"]).shuffle(loc)
    edits = loc[:round(len(loc) * req.noise / 100)]
    for i in edits:
        chars[i] = mapping[chars[i]]
    text = "".join(chars)
    with lock:
        start = time.perf_counter()
        result = app.state.model.recognize(text)
        elapsed = round((time.perf_counter() - start) * 1000)
    return dict(text=text, items=result, ms=elapsed, edits=edits, eligible=len(loc))


@app.get("/api/context/{key}")
def context(key: str):
    if key not in docs:
        raise HTTPException(404, "没有该档案")
    return dict(words=docs[key]["words"], labels=docs[key]["labels"])


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    # 由系统选择空闲端口，只允许本机访问。
    sock = socket.socket()
    sock.bind(("127.0.0.1", int(os.environ.get("NER_PORT", "0"))))
    url = "http://127.0.0.1:" + str(sock.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))

    def launch():
        while not server.started:
            time.sleep(0.1)
        print("Ready:", url, flush=True)
        if "--no-browser" not in sys.argv:
            webbrowser.open(url)

    threading.Thread(target=launch, daemon=True).start()
    print("Loading DistilBERT ...", flush=True)
    server.run(sockets=[sock])
