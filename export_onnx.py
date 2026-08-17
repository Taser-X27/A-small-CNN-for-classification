"""将训练完成的 float32 分类模型导出为 ONNX 并验证测试集结果。

所有路径和导出参数均来自 config.yaml，直接运行：

    python export_onnx.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml

from dataset import CLASSES, create_dataloaders
from model import build_model


PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "config.yaml"


def project_path(path_text: str) -> Path:
    """将 config.yaml 中相对 pro2 的路径转换为绝对路径。"""
    path = Path(path_text).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def load_config() -> dict:
    """读取项目配置。"""
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_trained_model(checkpoint_path: Path) -> tuple[torch.nn.Module, dict, dict]:
    """加载 checkpoint，并严格检查它与当前模型定义是否匹配。"""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint：{checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_config = checkpoint.get("config")
    if not saved_config:
        raise ValueError("checkpoint 中缺少训练配置，无法可靠复现模型和预处理")
    model_name = saved_config["model"]["name"]
    model = build_model(model_name=model_name, num_classes=len(CLASSES))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.cpu().float().eval(), checkpoint, saved_config


def export_model(
    model: torch.nn.Module,
    output_path: Path,
    image_size: int,
    onnx_config: dict,
) -> None:
    """用固定 batch=1、单通道 float32 输入导出 ONNX。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros(1, 1, image_size, image_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        sample,
        output_path,
        export_params=True,
        opset_version=int(onnx_config["opset_version"]),
        do_constant_folding=True,
        input_names=[onnx_config["input_name"]],
        output_names=[onnx_config["output_name"]],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(output_path))


def validate_test_set(
    model: torch.nn.Module,
    session: ort.InferenceSession,
    saved_config: dict,
    onnx_config: dict,
) -> dict:
    """在完整测试集上比较 PyTorch 与 ONNX Runtime 的预测。"""
    data_config = saved_config["data"]
    seed = int(saved_config["experiment"]["seed"])
    image_size = int(data_config["image_size"])
    _, _, test_loader, _ = create_dataloaders(
        data_root=project_path(data_config["root"]),
        batch_size=1,
        seed=seed,
        image_size=image_size,
        num_workers=int(data_config["num_workers"]),
    )

    correct = 0
    agreement = 0
    total = 0
    max_absolute_difference = 0.0
    input_name = onnx_config["input_name"]
    with torch.inference_mode():
        for images, labels in test_loader:
            torch_logits = model(images).cpu().numpy()
            onnx_logits = session.run(None, {input_name: images.numpy()})[0]
            max_absolute_difference = max(
                max_absolute_difference,
                float(np.max(np.abs(torch_logits - onnx_logits))),
            )
            torch_prediction = int(torch_logits.argmax(axis=1)[0])
            onnx_prediction = int(onnx_logits.argmax(axis=1)[0])
            correct += int(onnx_prediction == int(labels.item()))
            agreement += int(onnx_prediction == torch_prediction)
            total += 1

    return {
        "test_samples": total,
        "onnx_test_accuracy": correct / total,
        "pytorch_onnx_prediction_agreement": agreement / total,
        "maximum_absolute_logit_difference": max_absolute_difference,
    }


def main() -> None:
    runtime_config = load_config()
    onnx_config = runtime_config["onnx"]
    checkpoint_path = project_path(onnx_config["checkpoint"])
    output_path = project_path(onnx_config["output_path"])
    report_path = project_path(onnx_config["report_path"])

    model, checkpoint, saved_config = load_trained_model(checkpoint_path)
    image_size = int(saved_config["data"]["image_size"])
    export_model(model, output_path, image_size, onnx_config)

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(output_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]
    expected_input_shape = [1, 1, image_size, image_size]
    if input_info.shape != expected_input_shape:
        raise RuntimeError(
            f"ONNX 输入形状错误：期望 {expected_input_shape}，实际 {input_info.shape}"
        )

    validation = validate_test_set(model, session, saved_config, onnx_config)
    if validation["pytorch_onnx_prediction_agreement"] != 1.0:
        raise RuntimeError("PyTorch 与 ONNX 在测试集上的分类结果不完全一致")

    report = {
        "model": saved_config["model"]["name"],
        "precision": "float32",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_validation_accuracy": float(checkpoint["validation_accuracy"]),
        "onnx_path": str(output_path),
        "onnx_size_kb": output_path.stat().st_size / 1024,
        "opset_version": int(onnx_config["opset_version"]),
        "input": {"name": input_info.name, "shape": input_info.shape, "type": input_info.type},
        "output": {"name": output_info.name, "shape": output_info.shape, "type": output_info.type},
        **validation,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("ONNX export and validation: PASS")
    print(f"model:       {report['model']}")
    print(f"input:       {input_info.name} {input_info.shape} {input_info.type}")
    print(f"output:      {output_info.name} {output_info.shape} {output_info.type}")
    print(f"test acc:    {report['onnx_test_accuracy']:.4f}")
    print(f"agreement:   {report['pytorch_onnx_prediction_agreement']:.4f}")
    print(f"max |diff|:  {report['maximum_absolute_logit_difference']:.8f}")
    print(f"ONNX file:   {output_path}")
    print(f"report:      {report_path}")


if __name__ == "__main__":
    main()
