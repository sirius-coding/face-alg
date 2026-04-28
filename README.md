# 多模态视频识别系统（MVP）

本项目实现本地部署的实时多任务视频算法服务，支持：
- 视频输入：USB / RTSP / ONVIF(通过 RTSP URL)
- 能力输出：人脸识别、情绪识别、生命体征估计、风险分层、头眼动作、肢体动作
- 服务接口：REST + WebSocket + 本地可视化页面

## 目录

- `src/face_alg/ingest`：视频输入与重连管理
- `src/face_alg/pipeline`：多任务推理编排
- `src/face_alg/fusion`：时序融合与风险分层
- `src/face_alg/registry`：本地人脸库
- `src/face_alg/service`：FastAPI 路由 + WebSocket
- `src/face_alg/events`：事件存储
- `configs`：配置样例
- `tests`：单元测试
- `docker`：容器启动文件

## 快速启动

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
# 需要ONNX情绪模型时
pip install -e '.[vision]'
# WebSocket 运行依赖（若你单独装了最小依赖）
pip install websockets
# 更硬核生产栈（InsightFace RetinaFace+ArcFace, DeepSORT, Kafka）
pip install -e '.[vision,queue]'
# 首次使用硬核栈前，预下载 InsightFace buffalo_l 模型
bash scripts/download_insightface_models.sh
uvicorn face_alg.main:app --reload
```

一键生产依赖与模型初始化：

```bash
bash scripts/bootstrap_production.sh
```

打开：
- API 文档：`http://127.0.0.1:8000/docs`
- 本地可视化：`http://127.0.0.1:8000/`

## 公共 API（MVP）

- `POST /streams`
- `GET /streams`
- `DELETE /streams/{id}`
- `GET /streams/{id}/metrics`
- `GET /streams/{id}/video`
- `GET /devices/usb-cameras`
- `POST /faces/enroll`
- `GET /faces`
- `DELETE /faces/{person_id}`
- `GET /events?stream_id=...`
- `GET /models/status`
- `GET /health/ready`
- `WS /ws/streams/{id}`

## 说明

- 默认采用真实视觉算法链路（OpenCV检测、rPPG时序估计、动作与风险规则融合）。
- 情绪识别支持 ONNX FER+ 模型（`models/emotion-ferplus-8.onnx`），缺失时自动降级到启发式分析。
- 生产增强链路支持：RetinaFace + ArcFace（InsightFace）、DeepSORT、多 provider ONNXRuntime（TensorRT/CUDA/CPU 自动优先）。
- 情绪输出包含多分类分布 `distribution`（Top-K），不再只给单标签。
- GPU 推理后端切换通过配置项 `inference_backend` 预留（`onnxruntime` / `tensorrt` / `cpu`）。
- 心理体征输出仅为“非诊断风险分层”。
- 首页控制台支持：USB设备选择、创建/停止流、实时分析视频、中文+数值双字段展示、模型状态查看。
- 创建流支持参数：`width`、`height`、`target_fps`（用于提高采集分辨率和帧率）。
- 视频流接口支持参数：`jpeg_quality`、`font_scale`、`line_thickness`（用于画质/叠加样式调节）。
- Kafka 事件发布为可选能力（`Settings.kafka_enabled=true` 时生效）。

## 生产环境变量

- `FACE_ALG_INFERENCE_MODE=real`
- `FACE_ALG_USE_RETINAFACE_ARCFACE=true`
- `FACE_ALG_USE_DEEPSORT=true`
- `FACE_ALG_KAFKA_ENABLED=true`
- `FACE_ALG_KAFKA_BROKERS=127.0.0.1:9092`
- `FACE_ALG_KAFKA_TOPIC=face_alg.events`
