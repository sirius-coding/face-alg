from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class Settings:
    app_name: str = "Multimodal Video Recognition"
    host: str = "0.0.0.0"
    port: int = 8000
    max_event_buffer: int = 5000
    pipeline_fps: float = 15.0
    inference_backend: str = "onnxruntime"
    inference_mode: str = "real"
    use_retinaface_arcface: bool = True
    use_deepsort: bool = True
    face_registry_path: Path = Path("models/face_registry.json")
    emotion_model_path: Path = Path("models/emotion-ferplus-8.onnx")
    video_jpeg_quality: int = 80
    kafka_enabled: bool = False
    kafka_brokers: str = "127.0.0.1:9092"
    kafka_topic: str = "face_alg.events"


settings = Settings()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    return raw if raw is not None else default


settings.host = _env_str("FACE_ALG_HOST", settings.host)
settings.port = _env_int("FACE_ALG_PORT", settings.port)
settings.max_event_buffer = _env_int("FACE_ALG_MAX_EVENT_BUFFER", settings.max_event_buffer)
settings.pipeline_fps = _env_float("FACE_ALG_PIPELINE_FPS", settings.pipeline_fps)
settings.inference_backend = _env_str("FACE_ALG_INFERENCE_BACKEND", settings.inference_backend)
settings.inference_mode = _env_str("FACE_ALG_INFERENCE_MODE", settings.inference_mode)
settings.use_retinaface_arcface = _env_bool("FACE_ALG_USE_RETINAFACE_ARCFACE", settings.use_retinaface_arcface)
settings.use_deepsort = _env_bool("FACE_ALG_USE_DEEPSORT", settings.use_deepsort)
settings.kafka_enabled = _env_bool("FACE_ALG_KAFKA_ENABLED", settings.kafka_enabled)
settings.kafka_brokers = _env_str("FACE_ALG_KAFKA_BROKERS", settings.kafka_brokers)
settings.kafka_topic = _env_str("FACE_ALG_KAFKA_TOPIC", settings.kafka_topic)
settings.video_jpeg_quality = _env_int("FACE_ALG_VIDEO_JPEG_QUALITY", settings.video_jpeg_quality)
