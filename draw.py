"""绘制 NEU-DET 各类别的训练集样本。

绘图设置全部来自 config.yaml。直接运行：

    python draw.py
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "config.yaml"
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".matplotlib-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from PIL import Image

from dataset import CLASSES, discover_images, stratified_split


def load_config() -> dict:
    """读取项目的统一 YAML 配置。"""
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def select_samples(train_samples, samples_per_class: int) -> dict[str, list]:
    """从训练集中为每个类别选择固定数量的样本。"""
    if samples_per_class < 1:
        raise ValueError("samples_per_class 必须至少为 1")

    selected = {}
    for label, class_name in enumerate(CLASSES):
        class_samples = [sample for sample in train_samples if sample.label == label]
        if len(class_samples) < samples_per_class:
            raise RuntimeError(
                f"类别 {class_name} 只有 {len(class_samples)} 张训练图像，"
                f"无法选择 {samples_per_class} 张"
            )
        selected[class_name] = class_samples[:samples_per_class]
    return selected


def draw_samples(
    selected: dict[str, list],
    output_path: Path,
    samples_per_class: int,
) -> None:
    """将各类别样本绘制为“类别数 × 每类样本数”的网格。"""
    figure, axes = plt.subplots(
        nrows=len(CLASSES),
        ncols=samples_per_class,
        figsize=(3.4 * samples_per_class, 2.5 * len(CLASSES)),
        squeeze=False,
    )

    for row, class_name in enumerate(CLASSES):
        for column, sample in enumerate(selected[class_name]):
            with Image.open(sample.path) as image:
                original = image.convert("L").copy()
            axis = axes[row, column]
            axis.imshow(original, cmap="gray", vmin=0, vmax=255)
            axis.set_title(f"{class_name}\n{sample.path.name}", fontsize=9)
            axis.axis("off")

    figure.suptitle("NEU-DET training samples", fontsize=16)
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    config = load_config()
    data_config = config["data"]
    seed = int(config["experiment"]["seed"])
    data_root = (PROJECT_DIR / data_config["root"]).resolve()
    output_path = (PROJECT_DIR / data_config["sample_figure"]).resolve()
    samples_per_class = int(data_config["samples_per_class"])

    files_by_class = discover_images(data_root)
    splits = stratified_split(files_by_class, seed=seed)
    selected = select_samples(splits.train, samples_per_class)
    draw_samples(selected, output_path, samples_per_class)

    print(f"classes:          {len(CLASSES)}")
    print(f"samples per class:{samples_per_class}")
    print(f"source split:     train")
    print(f"figure:           {output_path}")


if __name__ == "__main__":
    main()
