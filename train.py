"""训练两种配置。每次训练只用验证集 F1 选择保存的模型。"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from data_io import CONFIG, ROOT, load_split
from metrics import score
from model_io import amp, auto_device, base_model, encode_articles, load_tokenizer, make_batches, predict, resolved_base

MODES = ("frozen", "finetuned")


def optimizer_for(model, mode):
    model.distilbert.requires_grad_(mode == "finetuned")
    parameter_groups = [{"params": model.classifier.parameters(), "lr": CONFIG["head_lr"]}]
    if mode == "finetuned":
        parameter_groups.append({"params": model.distilbert.parameters(), "lr": CONFIG["encoder_lr"]})
    return torch.optim.AdamW(parameter_groups, weight_decay=CONFIG["weight_decay"])


def train_step(model, batch, optimizer, device):
    optimizer.zero_grad(set_to_none=True)
    with amp(device):
        loss = model(**{key: value.to(device) for key, value in batch.items()}).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    return float(loss.detach())


def save_checkpoint(model, mode, path):
    module = model if mode == "finetuned" else model.classifier
    state = {key: tensor.detach().cpu().contiguous() for key, tensor in module.state_dict().items()}
    temporary = path.with_suffix(".partial")
    save_file(state, str(temporary))
    temporary.replace(path)


def load_checkpoint(mode, path, source, revision):
    model = base_model(source, revision)
    module = model if mode == "finetuned" else model.classifier
    module.load_state_dict(load_file(str(path)))
    return model


def fit(mode, seed, source, revision, tokenizer, train_windows, dev_windows, dev, device, output):
    random.seed(seed)
    torch.manual_seed(seed)
    model = base_model(source, revision).to(device)
    optimizer = optimizer_for(model, mode)
    train_batches = make_batches(train_windows, tokenizer, CONFIG["batch_size"], seed)
    dev_batches = make_batches(dev_windows, tokenizer, CONFIG["batch_size"])
    run = output / f"{mode}-{seed}"
    run.mkdir(parents=True, exist_ok=True)
    history, best_f1 = [], -1.0
    print(f"{mode} seed={seed} trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        if mode == "frozen":
            model.distilbert.eval()  # 关闭冻结部分的 dropout，仅训练分类头。
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        loss_sum = sum(train_step(model, batch, optimizer, device) for batch, _ in train_batches)
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
        dev_metrics = score(dev, predict(model, dev, dev_batches, device))
        f1 = dev_metrics["micro"]["f1"]
        row = {"epoch": epoch, "loss": loss_sum / len(train_batches), "dev": dev_metrics,
               "seconds": seconds, "ms_per_batch": 1000 * seconds / len(train_batches), "peak_mib": peak}
        history.append(row)
        if f1 > best_f1:
            best_f1 = f1
            save_checkpoint(model, mode, run / "best.safetensors")
            (run / "best.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        (run / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"epoch={epoch} loss={row['loss']:.4f} dev_f1={f1:.4f} seconds={seconds:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="预训练模型的本地目录。省略时下载固定版本。")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    parser.add_argument("--mode", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--seed", type=int, nargs="+", default=CONFIG["seeds"])
    args = parser.parse_args()
    source, revision = resolved_base(args.base)
    device = auto_device(args.device)
    tokenizer = load_tokenizer(source, revision)
    train = load_split("train")
    print(f"torch={torch.__version__} device={torch.cuda.get_device_name(device) if device.type == 'cuda' else device}", flush=True)
    dev = load_split("dev")
    train_windows = encode_articles(train, tokenizer, CONFIG["max_length"])
    dev_windows = encode_articles(dev, tokenizer, CONFIG["max_length"])
    print(f"train_windows={len(train_windows)} dev_windows={len(dev_windows)}", flush=True)
    for seed in args.seed:
        for mode in args.mode:
            fit(mode, seed, source, revision, tokenizer, train_windows, dev_windows, dev, device, args.output)


if __name__ == "__main__":
    main()
