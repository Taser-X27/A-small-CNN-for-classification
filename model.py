"""Project 2 的两种 float32 卷积分类模型。

模型约定：
- ``baseCNN`` 输入为 ``(batch, 1, 96, 96)``；
- ``GAPcnn`` 输入为 ``(batch, 1, 128, 128)``；
- 输出：形状为 ``(batch, 6)`` 的原始分类分数（logits）；
- ``baseCNN``：与 starter_p1.py 相同的两层卷积结构；
- ``GAPcnn``：四层宽通道 CNN，并使用全局平均池化；

直接运行本文件可以执行模型自检：

    python model.py
"""

from __future__ import annotations

import torch
import torch.nn as nn


CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

IMAGE_SIZE = 96
GAP_IMAGE_SIZE = 128


class baseCNN(nn.Module):
    """与 starter_p1.py 结构一致的六类 float32 CNN。"""

    def __init__(self, num_classes: int = len(CLASSES)) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes 必须至少为 2")

        n_features = 32 * (IMAGE_SIZE // 4) * (IMAGE_SIZE // 4)
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(),
            nn.Linear(n_features, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """根据一批灰度图像返回未经过 softmax 的分类分数。"""
        return self.network(images)


class GAPcnn(nn.Module):
    """固定接收 128×128 灰度图像的四层 GAP 分类 CNN。"""

    def __init__(self, num_classes: int = len(CLASSES)) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes 必须至少为 2")
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
        )
        self.global_average_pool = nn.AdaptiveAvgPool2d(output_size=1)
        self.classifier = nn.Linear(192, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """根据一批灰度图像返回未经过 softmax 的分类分数。"""
        # ONNX 导出采用已经在 export_onnx.py 中验证过的固定输入形状；
        # 普通 PyTorch 推理仍保留清晰的输入错误提示。
        if not torch.jit.is_tracing() and (
            images.ndim != 4 or tuple(images.shape[1:]) != (1, 128, 128)
        ):
            raise ValueError(
                "GAPcnn 输入必须为 (batch, 1, 128, 128)，"
                f"实际为 {tuple(images.shape)}"
            )
        features = self.features(images)
        pooled = self.global_average_pool(features)
        flattened = torch.flatten(pooled, start_dim=1)
        return self.classifier(flattened)


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "baseCNN": baseCNN,
    "GAPcnn": GAPcnn,
}


def build_model(
    model_name: str = "baseCNN",
    num_classes: int = len(CLASSES),
) -> nn.Module:
    """按名称构建 float32 模型。"""
    try:
        model_class = MODEL_REGISTRY[model_name]
    except KeyError as error:
        choices = ", ".join(MODEL_REGISTRY)
        raise ValueError(f"未知模型 {model_name!r}，可选值：{choices}") from error

    return model_class(num_classes=num_classes).float()


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """统计模型参数量；默认只统计需要训练的参数。"""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad or not trainable_only
    )


def self_check() -> None:
    """检查两种模型的输出形状和数值精度。"""
    for model_name in MODEL_REGISTRY:
        image_size = GAP_IMAGE_SIZE if model_name == "GAPcnn" else IMAGE_SIZE
        sample = torch.zeros(2, 1, image_size, image_size, dtype=torch.float32)
        model = build_model(model_name=model_name).eval()
        with torch.inference_mode():
            output = model(sample)
        parameters = count_parameters(model)
        assert output.shape == (2, len(CLASSES))
        assert output.dtype == torch.float32
        print(f"{model_name} self-check: PASS")
        print(f"  input shape:  {tuple(sample.shape)}")
        print(f"  output shape: {tuple(output.shape)}")
        print(f"  parameters:   {parameters:,}")
        print(f"  dtype:        {output.dtype}")


if __name__ == "__main__":
    self_check()
