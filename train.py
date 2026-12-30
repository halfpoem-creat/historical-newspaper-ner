"""训练 DistilBERT 地名识别模型，支持冻结编码器和完整微调。

每轮更新后在验证集计算实体 micro-F1。检查点只依据验证分数保存，
逐轮记录训练损失和资源使用，留待独立的测试集评测。
"""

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
    """设置可训练参数和分组学习率，返回 AdamW 优化器。"""
    # 两组都更新分类头；完整微调额外以较小学习率更新预训练编码器。
    model.distilbert.requires_grad_(mode == "finetuned")
    parameter_groups = [{"params": model.classifier.parameters(), "lr": CONFIG["head_lr"]}]
    if mode == "finetuned":
        parameter_groups.append({"params": model.distilbert.parameters(), "lr": CONFIG["encoder_lr"]})
    return torch.optim.AdamW(parameter_groups, weight_decay=CONFIG["weight_decay"])


def train_step(model, batch, optimizer, device):
    """进行一批前向、交叉熵、反向传播和参数更新，返回该批损失。"""
    # 每一批独立更新一次，先清空上一批保留的梯度。
    optimizer.zero_grad(set_to_none=True)
    with amp(device):
        # 传入词元编号、注意力掩码和标签，由模型计算带标签掩码的交叉熵。
        loss = model(**{key: value.to(device) for key, value in batch.items()}).loss
    loss.backward()
    # 限制参数梯度的总范数，降低过大梯度引起的不稳定更新。
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    # 日志保留标量损失，不把训练计算图留在历史记录中。
    return float(loss.detach())


def save_checkpoint(model, mode, path):
    """保存最佳验证轮权重。冻结组只保存分类头，完整微调组保存整模型。"""
    module = model if mode == "finetuned" else model.classifier
    state = {key: tensor.detach().cpu().contiguous() for key, tensor in module.state_dict().items()}
    temporary = path.with_suffix(".partial")  # 写入成功后再替换上一次的检查点。
    save_file(state, str(temporary))
    temporary.replace(path)


def load_checkpoint(mode, path, source, revision):
    """从同一预训练基础恢复分类头或整模型，供评测使用。"""
    model = base_model(source, revision)
    module = model if mode == "finetuned" else model.classifier
    module.load_state_dict(load_file(str(path)))
    return model


def fit(mode, seed, source, revision, tokenizer, train_windows, dev_windows, dev, device, output):
    """执行一项方法和种子的训练，记录逐轮指标并保存验证集最佳权重。"""
    # 每项运行重设随机状态，训练组批使用种子洗牌，验证按顺序读取。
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
            # 清空上轮显存峰值统计，并等候之前的设备运算结束再开始计时。
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        loss_sum = sum(train_step(model, batch, optimizer, device) for batch, _ in train_batches)
        seconds = time.perf_counter() - start
        # 先记录训练段的张量分配峰值，再跑验证，避免混入验证开销。
        peak = torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
        dev_metrics = score(dev, predict(model, dev, dev_batches, device))
        f1 = dev_metrics["micro"]["f1"]
        row = {"epoch": epoch, "loss": loss_sum / len(train_batches), "dev": dev_metrics,
               "seconds": seconds, "ms_per_batch": 1000 * seconds / len(train_batches), "peak_mib": peak}
        history.append(row)
        # 同分时保留更早的轮次。测试集由 benchmark.py 在训练完成后读取。
        if f1 > best_f1:
            best_f1 = f1
            save_checkpoint(model, mode, run / "best.safetensors")
            (run / "best.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        (run / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"epoch={epoch} loss={row['loss']:.4f} dev_f1={f1:.4f} seconds={seconds:.1f}", flush=True)


def main():
    """读取运行参数，预处理训练与验证数据，依次执行各训练配置。"""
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
    # 两种训练方式和各随机种子共用同一份原词对齐后的数据窗口。
    train_windows = encode_articles(train, tokenizer, CONFIG["max_length"])
    dev_windows = encode_articles(dev, tokenizer, CONFIG["max_length"])
    print(f"train_windows={len(train_windows)} dev_windows={len(dev_windows)}", flush=True)
    for seed in args.seed:
        for mode in args.mode:
            fit(mode, seed, source, revision, tokenizer, train_windows, dev_windows, dev, device, args.output)


if __name__ == "__main__":
    main()
