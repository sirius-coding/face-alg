# 真实模型说明

本项目已支持真实模型优先（非随机mock），其中：

- 人脸检测：OpenCV Haar Cascade（内置预训练模型，已默认启用）
- 情绪识别：ONNX `emotion-ferplus-8.onnx`（可选，存在即启用）
- 人脸识别：视觉嵌入 + 余弦检索（与本地人脸库联动）
- 生理信号：ROI 绿通道 rPPG 估计（时序FFT）

## ONNX 情绪模型

把模型文件放到：

- `models/emotion-ferplus-8.onnx`

如果文件不存在，系统会自动降级为启发式情绪分类（不是随机数）。

## 下载脚本

可使用：

```bash
bash scripts/download_models.sh
```
