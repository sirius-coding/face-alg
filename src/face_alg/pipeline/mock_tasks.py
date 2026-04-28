from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from face_alg.registry import FaceRegistry


@dataclass(slots=True)
class TaskTiming:
    face_ms: float = 2.5
    emotion_ms: float = 1.5
    vitals_ms: float = 2.0
    actions_ms: float = 1.8


def _seed(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)


def run_multitask(stream_id: str, frame_idx: int, registry: FaceRegistry) -> dict:
    key = f"{stream_id}:{frame_idx}"
    rnd = random.Random(_seed(key))

    embedding = registry._build_embedding([key])
    top = registry.search(embedding, top_k=1)
    face_id = top[0]["person_id"] if top and top[0]["score"] > 0.82 else None
    confidence = top[0]["score"] if top else 0.0

    emotions = ["neutral", "happy", "sad", "angry", "fear", "surprise", "disgust"]
    emotion_cn = {
        "neutral": "平静",
        "happy": "高兴",
        "sad": "伤心",
        "angry": "愤怒",
        "fear": "恐惧",
        "surprise": "惊讶",
        "disgust": "厌恶",
    }
    emotion_label = emotions[rnd.randint(0, len(emotions) - 1)]
    emotion_conf = round(0.5 + rnd.random() * 0.5, 3)

    quality = round(rnd.random(), 3)
    hr = 60 + rnd.randint(0, 35)
    rr = 12 + rnd.randint(0, 10)
    vitals = {
        "heart_rate_bpm": hr,
        "heart_rate_text": f"{hr} 次/分",
        "resp_rate_bpm": rr,
        "resp_rate_text": f"{rr} 次/分",
        "quality": quality,
        "quality_text": "高" if quality > 0.65 else "中" if quality > 0.35 else "低",
        "degraded": quality < 0.35,
    }

    head_eye_actions = {
        "blink_rate": round(8 + rnd.random() * 15, 2),
        "eyes_closed": rnd.random() > 0.75,
        "gaze_off": rnd.random() > 0.65,
        "nod": rnd.random() > 0.88,
        "shake": rnd.random() > 0.9,
        "head_down": rnd.random() > 0.86,
        "yawn": rnd.random() > 0.92,
    }

    body_actions = {
        "posture_abnormal": rnd.random() > 0.85,
        "away_from_desk": rnd.random() > 0.93,
        "long_static": rnd.random() > 0.82,
        "large_motion": rnd.random() > 0.9,
    }

    timings = TaskTiming()

    return {
        "track_id": f"trk-{abs(_seed(key)) % 5:02d}",
        "face_id": face_id,
        "confidence": round(confidence if face_id else emotion_conf, 3),
        "emotion": {"label": emotion_label, "label_cn": emotion_cn[emotion_label], "confidence": emotion_conf},
        "vitals": vitals,
        "head_eye_actions": head_eye_actions,
        "body_actions": body_actions,
        "quality_flags": {
            "low_light": quality < 0.2,
            "motion_blur": body_actions["large_motion"],
            "low_ppg_quality": quality < 0.35,
        },
        "model_time_ms": {
            "face": timings.face_ms,
            "emotion": timings.emotion_ms,
            "vitals": timings.vitals_ms,
            "actions": timings.actions_ms,
        },
    }
