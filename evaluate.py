"""在固定测试集上评估训练完成的 float32 模型。

从 config.yaml 读取 checkpoint 和输出目录：

    python evaluate.py

"""

from __future__ import annotations

import csv
import json
import os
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


@torch.inference_mode()
def predict_test_set(
    model: nn.Module,
    test_loader,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """返回测试集平均损失、预测标签和真实标签。"""
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    loss_sum = 0.0
    total = 0
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss_sum += float(loss_fn(logits, labels).item()) * labels.size(0)
        total += labels.size(0)
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(labels.cpu().numpy())

    return (
        loss_sum / total,
        np.concatenate(predictions),
        np.concatenate(targets),
    )


def confusion_matrix(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    for target, prediction in zip(targets, predictions):
        matrix[int(target), int(prediction)] += 1
    return matrix


def calculate_class_metrics(matrix: np.ndarray) -> list[dict]:
    """从混淆矩阵计算各类别 precision、recall、F1 和样本数。"""
    rows = []
    for index, class_name in enumerate(CLASSES):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        support = int(matrix[index, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "class": class_name,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )
    return rows


def save_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(xlabel="Predicted class", ylabel="True class", title="Test confusion matrix")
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
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def benchmark_latency(
    model: nn.Module,
    image_size: int,
    warmup_runs: int,
    measured_runs: int,
) -> tuple[float, float]:
    """以 CPU、单线程、batch=1 测量 float32 推理延迟。"""
    model = model.cpu().float().eval()
    sample = torch.zeros(1, 1, image_size, image_size, dtype=torch.float32)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            for _ in range(warmup_runs):
                model(sample)
            timings = []
            for _ in range(measured_runs):
                start = time.perf_counter()
                model(sample)
                timings.append((time.perf_counter() - start) * 1000.0)
    finally:
        torch.set_num_threads(previous_threads)
    return float(np.median(timings)), float(np.percentile(timings, 99))


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    runtime_config = load_yaml(CONFIG_PATH)
    evaluation_config = runtime_config["evaluation"]
    checkpoint_path = (PROJECT_DIR / evaluation_config["checkpoint"]).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"找不到模型 checkpoint：{checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    # 优先采用 checkpoint 内保存的配置，避免后来修改 config.yaml 导致测试划分变化。
    config = checkpoint.get("config") or runtime_config
    seed = int(config["experiment"]["seed"])
    image_size = int(config["data"]["image_size"])
    batch_size = int(config["data"]["batch_size"])
    num_workers = int(config["data"]["num_workers"])
    latency_config = config["latency"]

    _, _, test_loader, splits = create_dataloaders(
        data_root=(PROJECT_DIR / runtime_config["data"]["root"]).resolve(),
        batch_size=batch_size,
        seed=seed,
        image_size=image_size,
        num_workers=num_workers,
    )
    if len(splits.test) != 360:
        raise RuntimeError(f"测试集数量异常：期望 360，实际 {len(splits.test)}")

    model_name = str(config.get("model", {}).get("name", "baseCNN"))
    model = build_model(
        model_name=model_name,
        num_classes=len(CLASSES),
    ).float()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    device = torch.device("cpu")
    model.to(device)

    test_loss, predictions, targets = predict_test_set(model, test_loader, device)
    accuracy = float((predictions == targets).mean())
    matrix = confusion_matrix(predictions, targets)
    metrics = calculate_class_metrics(matrix)
    worst = min(metrics, key=lambda row: row["recall"])
    macro_precision = float(np.mean([row["precision"] for row in metrics]))
    macro_recall = float(np.mean([row["recall"] for row in metrics]))
    macro_f1 = float(np.mean([row["f1"] for row in metrics]))
    latency_median, latency_p99 = benchmark_latency(
        model,
        image_size,
        int(latency_config["warmup_runs"]),
        int(latency_config["measured_runs"]),
    )

    output_dir = (PROJECT_DIR / evaluation_config["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)

    with (output_dir / "test_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["path", "true_label", "true_class", "predicted_label", "predicted_class", "correct"]
        )
        for sample, target, prediction in zip(splits.test, targets, predictions):
            writer.writerow(
                [
                    sample.path.relative_to(
                        (PROJECT_DIR / runtime_config["data"]["root"]).resolve()
                    ),
                    int(target),
                    CLASSES[int(target)],
                    int(prediction),
                    CLASSES[int(prediction)],
                    bool(target == prediction),
                ]
            )

    save_confusion_matrix(matrix, output_dir / "confusion_matrix.png")
    budget_ms = float(latency_config["budget_ms"])
    results = {
        "checkpoint": str(checkpoint_path),
        "model": model_name,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_validation_accuracy": float(checkpoint["validation_accuracy"]),
        "test_images": len(targets),
        "test_loss": test_loss,
        "test_accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "worst_class": worst["class"],
        "worst_class_recall": worst["recall"],
        "parameters": count_parameters(model),
        "model_size_kb": checkpoint_path.stat().st_size / 1024,
        "latency_conditions": "PyTorch CPU, float32, single thread, batch=1",
        "latency_median_ms": latency_median,
        "latency_p99_ms": latency_p99,
        "latency_budget_ms": budget_ms,
        "verdict": "FITS" if latency_p99 < budget_ms else "TOO_SLOW",
    }
    (output_dir / "evaluation_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("test-set evaluation")
    print(f"checkpoint epoch:  {results['checkpoint_epoch']}")
    print(f"test images:       {results['test_images']}")
    print(f"test loss:         {test_loss:.4f}")
    print(f"test accuracy:     {accuracy:.4f}")
    print(f"macro precision:   {macro_precision:.4f}")
    print(f"macro recall:      {macro_recall:.4f}")
    print(f"macro F1:          {macro_f1:.4f}")
    print(f"worst recall:      {worst['class']} {worst['recall']:.4f}")
    print(f"latency median:    {latency_median:.3f} ms")
    print(f"latency p99:       {latency_p99:.3f} ms")
    print(f"budget verdict:    {results['verdict']}")
    print(f"output directory:  {output_dir}")


if __name__ == "__main__":
    main()
