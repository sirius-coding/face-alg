from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(slots=True)
class TrackWindow:
    emotions: deque[str] = field(default_factory=lambda: deque(maxlen=30))
    eye_closed: deque[int] = field(default_factory=lambda: deque(maxlen=30))
    gaze_off: deque[int] = field(default_factory=lambda: deque(maxlen=30))
    large_motion: deque[int] = field(default_factory=lambda: deque(maxlen=30))


class TemporalFusion:
    def __init__(self) -> None:
        self._state: dict[str, TrackWindow] = {}

    def fuse(self, track_id: str, frame_result: dict) -> dict:
        window = self._state.setdefault(track_id, TrackWindow())
        emotion = frame_result["emotion"]["label"]
        window.emotions.append(emotion)
        window.eye_closed.append(1 if frame_result["head_eye_actions"].get("eyes_closed") else 0)
        window.gaze_off.append(1 if frame_result["head_eye_actions"].get("gaze_off") else 0)
        window.large_motion.append(1 if frame_result["body_actions"].get("large_motion") else 0)

        stress_signals = 0
        if self._ratio(window.eye_closed) > 0.3:
            stress_signals += 1
        if self._ratio(window.gaze_off) > 0.4:
            stress_signals += 1
        if self._ratio(window.large_motion) > 0.3:
            stress_signals += 1
        if self._most_common(window.emotions) in {"fear", "sad", "angry"}:
            stress_signals += 1

        risk_map = {0: "low", 1: "low", 2: "medium", 3: "high", 4: "high"}
        level = risk_map[stress_signals]
        risk_cn = {"low": "低风险", "medium": "中风险", "high": "高风险"}[level]

        return {
            "risk_level": {
                "level": level,
                "level_cn": risk_cn,
                "confidence": min(0.5 + stress_signals * 0.1, 0.9),
                "confidence_text": f"{int(min(0.5 + stress_signals * 0.1, 0.9) * 100)}%",
                "factors": {
                    "eye_closure_ratio": round(self._ratio(window.eye_closed), 3),
                    "gaze_off_ratio": round(self._ratio(window.gaze_off), 3),
                    "large_motion_ratio": round(self._ratio(window.large_motion), 3),
                    "dominant_emotion": self._most_common(window.emotions),
                },
                "note": "Non-diagnostic risk stratification",
            }
        }

    @staticmethod
    def _ratio(values: deque[int]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)

    @staticmethod
    def _most_common(values: deque[str]) -> str:
        if not values:
            return "neutral"
        counts: dict[str, int] = {}
        for value in values:
            counts[value] = counts.get(value, 0) + 1
        return max(counts.items(), key=lambda x: x[1])[0]
