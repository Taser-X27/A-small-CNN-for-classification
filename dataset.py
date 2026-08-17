"""NEU-DET 数据加载与分层划分。

本模块将六类各 300 张图像按类别独立划分为：

- 训练集：60%，每类 180 张，共 1080 张；
- 验证集：20%，每类 60 张，共 360 张；
- 测试集：20%，每类 60 张，共 360 张。

划分只依赖固定随机种子，不复制或移动原始图像。直接运行本文件可检查
数据集并在 ``pro2/splits`` 下生成可复现的 CSV 清单：

    python dataset.py
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset


CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
IMAGE_SIZE = 128
DEFAULT_SEED = 42
PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "config.yaml"
DATA_ROOT = PROJECT_DIR / "NEU-DET"
SplitName = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class Sample:
    """一张图像及其类别标签。"""

    path: Path
    label: int

    @property
    def class_name(self) -> str:
        return CLASSES[self.label]


@dataclass(frozen=True)
class DatasetSplits:
    """训练、验证和测试样本清单。"""

    train: list[Sample]
    validation: list[Sample]
    test: list[Sample]

    def as_dict(self) -> dict[SplitName, list[Sample]]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }


def discover_images(data_root: Path) -> dict[str, list[Path]]:
    """查找图像并按照图像的父目录名称确定类别。"""
    data_root = data_root.expanduser().resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"NEU-DET 数据目录不存在：{data_root}")

    files_by_class: dict[str, list[Path]] = {name: [] for name in CLASSES}
    for path in data_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.parent.name in CLASS_TO_INDEX:
            files_by_class[path.parent.name].append(path.resolve())

    for class_name, files in files_by_class.items():
        files.sort()
        if not files:
            raise FileNotFoundError(
                f"没有找到类别 {class_name!r} 的图像。"
                "图像应位于以类别命名的目录中。"
            )
        if len(files) != len(set(files)):
            raise RuntimeError(f"类别 {class_name!r} 中存在重复路径")
    return files_by_class


def stratified_split(
    files_by_class: dict[str, list[Path]],
    seed: int = DEFAULT_SEED,
) -> DatasetSplits:
    """按照类别进行可复现的 60/20/20 随机划分。"""
    rng = np.random.default_rng(seed)
    groups: dict[SplitName, list[Sample]] = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for class_name in CLASSES:
        label = CLASS_TO_INDEX[class_name]
        paths = files_by_class[class_name]
        order = rng.permutation(len(paths))
        shuffled = [paths[index] for index in order]

        train_end = int(len(shuffled) * 0.60)
        validation_end = train_end + int(len(shuffled) * 0.20)
        groups["train"].extend(Sample(path, label) for path in shuffled[:train_end])
        groups["validation"].extend(
            Sample(path, label) for path in shuffled[train_end:validation_end]
        )
        groups["test"].extend(
            Sample(path, label) for path in shuffled[validation_end:]
        )

    # 再次打乱各集合，避免 DataLoader 在不启用 shuffle 时按类别顺序读取。
    for samples in groups.values():
        rng.shuffle(samples)

    splits = DatasetSplits(**groups)
    validate_splits(splits)
    return splits


def validate_splits(splits: DatasetSplits) -> None:
    """检查三个集合无交集、无内部重复且六类均存在。"""
    paths_by_split = {
        name: [sample.path for sample in samples]
        for name, samples in splits.as_dict().items()
    }
    for name, paths in paths_by_split.items():
        if len(paths) != len(set(paths)):
            raise RuntimeError(f"{name} 集合内部存在重复图像")

    names = list(paths_by_split)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            overlap = set(paths_by_split[left_name]) & set(paths_by_split[right_name])
            if overlap:
                raise RuntimeError(
                    f"数据泄漏：{left_name} 与 {right_name} 有 {len(overlap)} 张重复图像"
                )

    for name, samples in splits.as_dict().items():
        counts = Counter(sample.label for sample in samples)
        missing = [class_name for i, class_name in enumerate(CLASSES) if counts[i] == 0]
        if missing:
            raise RuntimeError(f"{name} 集合缺少类别：{missing}")


class NEUDetDataset(Dataset):
    """返回已归一化的单通道 float32 图像张量及其整数标签。"""

    def __init__(self, samples: list[Sample], image_size: int = IMAGE_SIZE) -> None:
        if image_size <= 0:
            raise ValueError("image_size 必须为正整数")
        self.samples = samples
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        with Image.open(sample.path) as image:
            image = image.convert("L").resize((self.image_size, self.image_size))
            array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).unsqueeze(0)
        return tensor, sample.label


def create_datasets(
    data_root: Path = DATA_ROOT,
    seed: int = DEFAULT_SEED,
    image_size: int = IMAGE_SIZE,
) -> tuple[NEUDetDataset, NEUDetDataset, NEUDetDataset, DatasetSplits]:
    """发现、划分数据并创建三个 PyTorch Dataset。"""
    splits = stratified_split(discover_images(data_root), seed=seed)
    return (
        NEUDetDataset(splits.train, image_size),
        NEUDetDataset(splits.validation, image_size),
        NEUDetDataset(splits.test, image_size),
        splits,
    )


def create_dataloaders(
    data_root: Path = DATA_ROOT,
    batch_size: int = 64,
    seed: int = DEFAULT_SEED,
    image_size: int = IMAGE_SIZE,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader, DatasetSplits]:
    """创建训练、验证和测试 DataLoader。"""
    if batch_size <= 0:
        raise ValueError("batch_size 必须为正整数")
    train_set, validation_set, test_set, splits = create_datasets(
        data_root=data_root,
        seed=seed,
        image_size=image_size,
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, validation_loader, test_loader, splits


def save_split_csv(splits: DatasetSplits, data_root: Path, output_dir: Path) -> None:
    """将三个集合的文件清单保存为独立 CSV，便于复现实验。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = data_root.resolve()
    for split_name, samples in splits.as_dict().items():
        output_path = output_dir / f"{split_name}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "label", "class_name"])
            for sample in samples:
                try:
                    path_text = str(sample.path.relative_to(data_root))
                except ValueError:
                    path_text = str(sample.path)
                writer.writerow([path_text, sample.label, sample.class_name])


def main() -> None:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_config = config["data"]
    seed = int(config["experiment"]["seed"])
    data_root = (PROJECT_DIR / data_config["root"]).resolve()
    output_dir = (PROJECT_DIR / data_config["split_output_dir"]).resolve()

    files_by_class = discover_images(data_root)
    splits = stratified_split(files_by_class, seed=seed)
    save_split_csv(splits, data_root, output_dir)

    print(f"dataset root: {data_root}")
    print(f"seed:         {seed}")
    for name, samples in splits.as_dict().items():
        print(f"{name:10s}: {len(samples):4d} images")

    # 同时读取一个 batch，验证形状、类型和归一化范围。
    train_loader, _, _, _ = create_dataloaders(
        data_root=data_root,
        batch_size=8,
        seed=seed,
        image_size=int(data_config["image_size"]),
        num_workers=int(data_config["num_workers"]),
    )
    images, labels = next(iter(train_loader))
    image_size = int(data_config["image_size"])
    assert images.shape == (8, 1, image_size, image_size)
    assert images.dtype == torch.float32
    assert 0.0 <= float(images.min()) <= float(images.max()) <= 1.0
    assert labels.dtype == torch.int64
    print("dataset self-check: PASS")
    print(f"sample batch: {tuple(images.shape)}, {images.dtype}")
    print(f"split files:  {output_dir}")


if __name__ == "__main__":
    main()
