"""使用 starter 风格 CNN 训练 float32 baseline。

所有超参数均从 config.yaml 读取：

    python train.py
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "config.yaml"
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml

from dataset import CLASSES, create_dataloaders
from model import build_model, count_parameters


def load_config(path: Path) -> dict:
    """读取 YAML，并检查训练所需的配置段。"""
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {"experiment", "model", "data", "training", "latency"}
    missing = required - set(config or {})
    if missing:
        raise ValueError(f"config.yaml 缺少配置段：{sorted(missing)}")
    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    """根据配置选择训练设备。延迟测试始终单独在 CPU 上执行。"""
    if name != "auto":
        device = torch.device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("配置要求 CUDA，但当前环境不可用")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("配置要求 MPS，但当前环境不可用")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model: nn.Module,
    loader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.item()) * labels.size(0)
        correct += int((logits.argmax(1) == labels).sum().item())
        total += labels.size(0)
    return loss_sum / total, correct / total


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    loss_sum = 0.0
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss_sum += float(loss_fn(logits, labels).item()) * labels.size(0)
        predictions.append(logits.argmax(1).cpu().numpy())
        targets.append(labels.cpu().numpy())
        total += labels.size(0)
    pred = np.concatenate(predictions)
    true = np.concatenate(targets)
    return loss_sum / total, float((pred == true).mean()), pred, true


def confusion_matrix(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for target, prediction in zip(true, pred):
        matrix[int(target), int(prediction)] += 1
    return matrix


def per_class_metrics(matrix: np.ndarray) -> list[dict]:
    rows = []
    for index, name in enumerate(CLASSES):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        support = int(matrix[index, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "class": name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    return rows


def save_history(history: list[dict], output_dir: Path) -> None:
    with (output_dir / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="validation")
    axes[0].set(xlabel="epoch", ylabel="loss", title="Loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="train")
    axes[1].plot(
        epochs, [row["validation_accuracy"] for row in history], label="validation"
    )
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy", ylim=(0, 1))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_history.png", dpi=160)
    plt.close(fig)


def save_confusion_plot(matrix: np.ndarray, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(xlabel="Predicted", ylabel="True", title="Float32 baseline")
    threshold = matrix.max() / 2
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def benchmark_latency(
    model: nn.Module,
    image_size: int,
    warmup_runs: int,
    measured_runs: int,
) -> tuple[float, float]:
    """以 CPU、float32、单线程、batch=1 测量中位数和 p99 延迟。"""
    model = model.cpu().float().eval()
    sample = torch.zeros(1, 1, image_size, image_size, dtype=torch.float32)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            for _ in range(warmup_runs):
                model(sample)
            times = []
            for _ in range(measured_runs):
                start = time.perf_counter()
                model(sample)
                times.append((time.perf_counter() - start) * 1000.0)
    finally:
        torch.set_num_threads(previous_threads)
    return float(np.median(times)), float(np.percentile(times, 99))


def save_checkpoint(
    path: Path,
    model: nn.Module,
    epoch: int,
    validation_accuracy: float,
    config: dict,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "validation_accuracy": validation_accuracy,
            "classes": CLASSES,
            "config": config,
        },
        path,
    )


def main() -> None:
    config = load_config(CONFIG_PATH)
    experiment = config["experiment"]
    data_config = config["data"]
    training = config["training"]
    latency = config["latency"]

    seed = int(experiment["seed"])
    set_seed(seed)
    output_dir = (PROJECT_DIR / experiment["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config_used.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    train_loader, validation_loader, test_loader, splits = create_dataloaders(
        data_root=(PROJECT_DIR / data_config["root"]).resolve(),
        batch_size=int(data_config["batch_size"]),
        seed=seed,
        image_size=int(data_config["image_size"]),
        num_workers=int(data_config["num_workers"]),
    )
    device = choose_device(str(training["device"]))
    model_name = str(config["model"]["name"])
    model = build_model(
        model_name=model_name,
        num_classes=len(CLASSES),
    ).to(device).float()
    parameters = count_parameters(model)

    print(f"model:      {model_name}")
    print(f"device:     {device}")
    print(f"dtype:      float32")
    print(f"parameters: {parameters:,}")
    print(
        f"data:       train={len(splits.train)}, "
        f"validation={len(splits.validation)}, test={len(splits.test)}"
    )

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    checkpoint_path = output_dir / "best_float32_model.pt"
    best_accuracy = -1.0
    history = []

    for epoch in range(1, int(training["epochs"]) + 1):
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, loss_fn, optimizer, device
        )
        validation_loss, validation_accuracy, _, _ = evaluate(
            model, validation_loader, loss_fn, device
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }
        )
        print(
            f"epoch {epoch:02d}/{training['epochs']}  "
            f"train loss={train_loss:.4f} acc={train_accuracy:.4f}  "
            f"val loss={validation_loss:.4f} acc={validation_accuracy:.4f}"
        )

        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            save_checkpoint(checkpoint_path, model, epoch, validation_accuracy, config)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_accuracy, pred, true = evaluate(model, test_loader, loss_fn, device)
    matrix = confusion_matrix(pred, true)
    metrics = per_class_metrics(matrix)
    worst = min(metrics, key=lambda row: row["recall"])

    save_history(history, output_dir)
    save_confusion_plot(matrix, output_dir)
    with (output_dir / "per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)

    latency_median, latency_p99 = benchmark_latency(
        model,
        int(data_config["image_size"]),
        int(latency["warmup_runs"]),
        int(latency["measured_runs"]),
    )
    model_size_kb = checkpoint_path.stat().st_size / 1024
    results = {
        "model": model.__class__.__name__,
        "dtype": "float32",
        "best_epoch": checkpoint["epoch"],
        "best_validation_accuracy": checkpoint["validation_accuracy"],
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "worst_class": worst["class"],
        "worst_class_recall": worst["recall"],
        "parameters": parameters,
        "model_size_kb": model_size_kb,
        "latency_conditions": "PyTorch CPU, float32, single thread, batch=1",
        "latency_median_ms": latency_median,
        "latency_p99_ms": latency_p99,
        "latency_budget_ms": float(latency["budget_ms"]),
        "verdict": "FITS" if latency_p99 < float(latency["budget_ms"]) else "TOO_SLOW",
    }
    (output_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\nfloat32 baseline result")
    print(f"best epoch:        {results['best_epoch']}")
    print(f"validation acc:    {results['best_validation_accuracy']:.4f}")
    print(f"test accuracy:     {test_accuracy:.4f}")
    print(f"worst recall:      {worst['class']} {worst['recall']:.4f}")
    print(f"model size:        {model_size_kb:.1f} kB")
    print(f"latency median:    {latency_median:.3f} ms")
    print(f"latency p99:       {latency_p99:.3f} ms")
    print(f"budget verdict:    {results['verdict']}")
    print(f"output directory:  {output_dir}")


if __name__ == "__main__":
    main()
