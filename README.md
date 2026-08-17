v# NEU-DET 钢材表面缺陷分类

本项目提供两种轻量化CNN，对 NEU-DET 钢材表面图像进行六分类。模型采用 float32 精度，并以 Raspberry Pi 5 单次推理 `15 ms` 为部署预算。当前版本完成了数据分层划分、float32 baseline 训练、逐类评估和 float32 ONNX 导出验证。

## 数据与模型

- 数据集：NEU-DET，共 1800 张灰度图像，六个类别，每类 300 张。
- 类别：`crazing`、`inclusion`、`patches`、`pitted_surface`、`rolled-in_scale`、`scratches`。
- 划分：按类别分层为训练集 60%、验证集 20%、测试集 20%划分，随机种子为 42。
- 输入：`baseCNN` 使用 `1 × 96 × 96`，`GAPcnn` 使用 `1 × 128 × 128`；像素均归一化至 `0～1`。
- `baseCNN`：与 `starter_p1.py` 相同的两层 CNN，115,398 个参数。
- `GAPcnn`：四层 Wide GAP CNN，315,622 个参数，通道为 `32→64→128→192`。

数据目录应保持以下结构：

```text
pro2/
├── NEU-DET/
│   ├── train/images/<class_name>/*.jpg
│   └── validation/images/<class_name>/*.jpg
├── config.yaml
├── dataset.py
├── export_onnx.py
├── model.py
└── train.py
```

程序会汇总两个原始图像目录，再以固定随机种子重新进行 60/20/20 分层划分；不会复制或移动原图。

`dataset.py` 检查数据和划分，`model.py` 检查模型输入输出，`train.py` 执行完整训练和最终测试。数据、训练和评估设置统一位于 `config.yaml`：

在 `config.yaml` 中选择网络：
```yaml
model:
  name: baseCNN  # 可改为 GAPcnn
```
切换模型时应同时修改 `experiment.output_dir`，避免覆盖另一模型的 checkpoint 和结果。

## GAPcnn float32 ONNX

训练完成后直接运行以下命令，无需命令行参数：

```bash
python export_onnx.py
```

脚本从 `config.yaml` 的 `onnx` 部分读取 checkpoint、输出路径和 opset，严格加载权重，导出固定输入为 `1 × 1 × 128 × 128` 的 float32 ONNX。随后使用 ONNX Checker 检查文件，并通过 ONNX Runtime 在全部 360 张测试图上与 PyTorch 比较。

当前 GAPcnn 导出验证结果：

| 指标 | 结果 |
|---|---:|
| checkpoint epoch | 16 |
| 最佳验证准确率 | 0.9861 |
| ONNX 测试准确率 | 0.9917 |
| PyTorch/ONNX 预测一致率 | 1.0000 |
| 最大 logits 绝对误差 | 0.00000715 |
| ONNX 文件大小 | 1234.0 kB |

导出文件为 `results/gapcnn/gapcnn_float32.onnx`，验证详情为 `results/gapcnn/onnx_report.json`。

## 静态 INT8 量化

先完成 float32 ONNX 导出，然后运行：

```bash
python quantize_int8.py
```

脚本按类别从训练集抽取 30 张图像，共 180 张作为校准数据；验证集和测试集不会参与校准。量化使用 ONNX Runtime 的 QDQ 静态 INT8 格式，并在完整测试集上比较精度、预测一致率、文件大小以及本机单线程 batch-1 延迟。

| 指标 | float32 ONNX | INT8 ONNX |
|---|---:|---:|
| 测试准确率 | 0.9917 | 0.9917 |
| 文件大小 | 1234.0 kB | 321.1 kB |
| 延迟中位数 | 0.852 ms | 1.186 ms |
| 延迟 p99 | 0.929 ms | 1.248 ms |

INT8 文件缩小约 73.98%，且 360 张测试图的预测与 float32 完全一致。当前 Mac 上 INT8 延迟略高，说明量化能压缩文件，但不保证在所有硬件上加速；最终速度应在 Raspberry Pi 5 上重新测量。

量化模型为 `results/gapcnn/gapcnn_int8.onnx`，完整结果为 `results/gapcnn/int8_report.json`。

## Float32 baseline 结果

以下是此前 `baseCNN` checkpoint 的结果，用作与当前 GAPcnn 的对照：

| 指标 | 结果 |
|---|---:|
| 最佳验证准确率 | 0.9083 |
| 测试准确率 | 0.9056 |
| 最差类别 recall | 0.8000（scratches） |
| 模型参数量 | 115,398 |
| 模型文件大小 | 454.7 kB |
| CPU 延迟中位数 | 0.689 ms |
| CPU 延迟 p99 | 0.763 ms |
| 15 ms 预算结论 | FITS |

延迟测量条件为本机 PyTorch CPU、float32、单线程、batch size 1、预热 30 次并正式测量 200 次；该数字不能直接代替 Raspberry Pi 5 的实机结果。

训练输出保存在 `results/starter_cnn_float32_starter_hparams/`：

- `best_float32_model.pt`：验证集上表现最佳的模型；
- `results.json`：总体测试结果和延迟；
- `per_class_metrics.csv`：各类别 precision、recall 和 F1；
- `training_history.csv/png`：逐轮训练及验证结果；
- `confusion_matrix.png`：测试集混淆矩阵；
- `config_used.yaml`：本次实验实际使用的配置。

## 当前限制与后续工作

当前导出、量化和正确性验证均在开发机完成，尚未构成 Raspberry Pi 5 部署证据。下一阶段应将 float32 与 INT8 ONNX 放到 Raspberry Pi 5 上，使用相同的单线程 batch-1 设置复测中位数和 p99 延迟，并补充逐类指标与混淆矩阵对照。
