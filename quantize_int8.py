"""对 float32 ONNX 执行静态 INT8 量化并完成精度、大小和延迟对比。

所有设置均来自 config.yaml，直接运行：

    python quantize_int8.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

from dataset import CLASSES, NEUDetDataset, create_datasets


PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "config.yaml"


def project_path(path_text: str) -> Path:
    """将配置中的项目相对路径转换为绝对路径。"""
    path = Path(path_text).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def load_config() -> dict:
    """读取项目配置。"""
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def create_session(model_path: Path) -> ort.InferenceSession:
    """创建单线程 CPU ONNX Runtime 会话。"""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


class TrainingCalibrationReader(CalibrationDataReader):
    """按类别从训练集选取固定数量图像，逐张提供给量化器。"""

    def __init__(
        self,
        dataset: NEUDetDataset,
        samples_per_class: int,
        input_name: str,
    ) -> None:
        if samples_per_class <= 0:
            raise ValueError("calibration_samples_per_class 必须为正整数")
        selected_indices: list[int] = []
        counts = [0] * len(CLASSES)
        for index, sample in enumerate(dataset.samples):
            if counts[sample.label] < samples_per_class:
                selected_indices.append(index)
                counts[sample.label] += 1
        if any(count != samples_per_class for count in counts):
            raise ValueError(f"训练集校准样本不足，各类别实际数量：{counts}")
        self.dataset = dataset
        self.indices = selected_indices
        self.input_name = input_name
        self.position = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        """返回一张 float32 校准图，全部读完后返回 None。"""
        if self.position >= len(self.indices):
            return None
        image, _ = self.dataset[self.indices[self.position]]
        self.position += 1
        return {self.input_name: image.unsqueeze(0).numpy()}

    def rewind(self) -> None:
        """允许量化器重新读取校准数据。"""
        self.position = 0


def evaluate_session(
    session: ort.InferenceSession,
    dataset: NEUDetDataset,
) -> tuple[float, np.ndarray]:
    """计算完整测试集准确率并返回所有预测。"""
    input_name = session.get_inputs()[0].name
    predictions: list[int] = []
    correct = 0
    for image, label in dataset:
        logits = session.run(None, {input_name: image.unsqueeze(0).numpy()})[0]
        prediction = int(np.argmax(logits, axis=1)[0])
        predictions.append(prediction)
        correct += int(prediction == label)
    return correct / len(dataset), np.asarray(predictions)


def measure_latency(
    session: ort.InferenceSession,
    sample: np.ndarray,
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, float]:
    """测量单线程、batch-1 推理延迟，单位为毫秒。"""
    input_name = session.get_inputs()[0].name
    feed = {input_name: sample}
    for _ in range(warmup_runs):
        session.run(None, feed)
    timings = np.empty(measured_runs, dtype=np.float64)
    for index in range(measured_runs):
        start = time.perf_counter_ns()
        session.run(None, feed)
        timings[index] = (time.perf_counter_ns() - start) / 1_000_000
    return {
        "median_ms": float(np.median(timings)),
        "p99_ms": float(np.percentile(timings, 99)),
    }


def main() -> None:
    config = load_config()
    data_config = config["data"]
    quant_config = config["quantization"]
    latency_config = config["latency"]
    seed = int(config["experiment"]["seed"])
    image_size = int(data_config["image_size"])
    float_path = project_path(quant_config["float32_model"])
    int8_path = project_path(quant_config["int8_model"])
    report_path = project_path(quant_config["report_path"])
    if not float_path.is_file():
        raise FileNotFoundError(
            f"找不到 float32 ONNX：{float_path}，请先运行 python export_onnx.py"
        )

    train_set, _, test_set, _ = create_datasets(
        data_root=project_path(data_config["root"]),
        seed=seed,
        image_size=image_size,
    )
    float_session = create_session(float_path)
    input_name = float_session.get_inputs()[0].name
    calibration_reader = TrainingCalibrationReader(
        train_set,
        int(quant_config["calibration_samples_per_class"]),
        input_name,
    )

    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        model_input=str(float_path),
        model_output=str(int8_path),
        calibration_data_reader=calibration_reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )
    onnx.checker.check_model(onnx.load(int8_path))
    int8_session = create_session(int8_path)

    float_accuracy, float_predictions = evaluate_session(float_session, test_set)
    int8_accuracy, int8_predictions = evaluate_session(int8_session, test_set)
    agreement = float(np.mean(float_predictions == int8_predictions))
    sample, _ = test_set[0]
    sample_array = sample.unsqueeze(0).numpy()
    warmup_runs = int(latency_config["warmup_runs"])
    measured_runs = int(latency_config["measured_runs"])
    float_latency = measure_latency(
        float_session, sample_array, warmup_runs, measured_runs
    )
    int8_latency = measure_latency(
        int8_session, sample_array, warmup_runs, measured_runs
    )

    report = {
        "model": config["model"]["name"],
        "calibration_source": "training split only",
        "calibration_samples_per_class": int(
            quant_config["calibration_samples_per_class"]
        ),
        "calibration_samples_total": len(calibration_reader.indices),
        "test_samples": len(test_set),
        "float32": {
            "path": str(float_path),
            "size_kb": float_path.stat().st_size / 1024,
            "test_accuracy": float_accuracy,
            "latency": float_latency,
        },
        "int8": {
            "path": str(int8_path),
            "size_kb": int8_path.stat().st_size / 1024,
            "test_accuracy": int8_accuracy,
            "latency": int8_latency,
        },
        "accuracy_change": int8_accuracy - float_accuracy,
        "prediction_agreement": agreement,
        "size_reduction_percent": (
            1.0 - int8_path.stat().st_size / float_path.stat().st_size
        )
        * 100.0,
        "latency_environment": "current computer, ONNX Runtime CPU, single thread, batch=1",
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Static INT8 quantization and validation: PASS")
    print(f"calibration: {len(calibration_reader.indices)} training images")
    print(f"float32:     acc={float_accuracy:.4f}, size={report['float32']['size_kb']:.1f} kB")
    print(f"int8:        acc={int8_accuracy:.4f}, size={report['int8']['size_kb']:.1f} kB")
    print(f"agreement:   {agreement:.4f}")
    print(f"float32 latency: median={float_latency['median_ms']:.3f} ms, p99={float_latency['p99_ms']:.3f} ms")
    print(f"int8 latency:    median={int8_latency['median_ms']:.3f} ms, p99={int8_latency['p99_ms']:.3f} ms")
    print(f"INT8 model:  {int8_path}")
    print(f"report:      {report_path}")


if __name__ == "__main__":
    main()
