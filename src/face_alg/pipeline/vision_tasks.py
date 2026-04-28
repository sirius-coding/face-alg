from __future__ import annotations

import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import shutil

import numpy as np

from face_alg.config import settings
from face_alg.registry import FaceRegistry


EMOTION_MAP = {
    0: ("neutral", "平静"),
    1: ("happy", "高兴"),
    2: ("surprise", "惊讶"),
    3: ("sad", "伤心"),
    4: ("angry", "愤怒"),
    5: ("disgust", "厌恶"),
    6: ("fear", "恐惧"),
    7: ("contempt", "轻蔑"),
}


@dataclass(slots=True)
class StreamState:
    prev_gray: np.ndarray | None = None
    prev_center: tuple[float, float] | None = None
    ppg_samples: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=256))


class VisionTaskRunner:
    def __init__(self, registry: FaceRegistry) -> None:
        import cv2  # type: ignore

        self._cv2 = cv2
        self._registry = registry
        self._states: dict[str, StreamState] = {}
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(cascade_path)
        self._emotion_sess = self._load_emotion_session()
        self._emotion_input = None
        if self._emotion_sess is not None:
            self._emotion_input = self._emotion_sess.get_inputs()[0].name
        self._face_app, self._face_app_status = self._load_insightface()
        self._tracker, self._tracker_status = self._load_deepsort()

    def _onnx_providers(self) -> list[str]:
        providers = ["CPUExecutionProvider"]
        try:
            import onnxruntime as ort  # type: ignore

            available = set(ort.get_available_providers())
            preferred = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            providers = [p for p in preferred if p in available]
        except Exception:
            providers = ["CPUExecutionProvider"]
        return providers

    def _load_emotion_session(self):
        try:
            import onnxruntime as ort  # type: ignore
        except Exception:
            return None
        if not settings.emotion_model_path.exists():
            return None
        try:
            return ort.InferenceSession(str(settings.emotion_model_path), providers=self._onnx_providers())
        except Exception:
            return None

    def _load_insightface(self):
        if not settings.use_retinaface_arcface:
            return None, "disabled"
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

        root = Path.home() / ".insightface" / "models"
        model_dir = root / "buffalo_l"
        candidate_dirs = [model_dir, root]
        found = False
        for model_dir in candidate_dirs:
            if (model_dir / "det_10g.onnx").exists() and (model_dir / "w600k_r50.onnx").exists():
                found = True
                break
        if not found:
            return None, "model-not-downloaded"

        # Normalize layout: some manual downloads unpack directly under ~/.insightface/models.
        src_root = root
        dst_root = root / "buffalo_l"
        try:
            dst_root.mkdir(parents=True, exist_ok=True)
            for file in src_root.glob("*.onnx"):
                target = dst_root / file.name
                if not target.exists():
                    shutil.copy2(file, target)
        except Exception:
            return None, "model-layout-error"
        try:
            from insightface.app import FaceAnalysis  # type: ignore
        except Exception:
            return None, "missing-insightface"

        providers = ["CPUExecutionProvider"]
        try:
            import onnxruntime as ort  # type: ignore

            available = set(ort.get_available_providers())
            preferred = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            providers = [p for p in preferred if p in available]
        except Exception:
            providers = ["CPUExecutionProvider"]

        try:
            app = FaceAnalysis(name="buffalo_l", providers=providers)
            app.prepare(ctx_id=0, det_size=(640, 640))
            return app, "ready"
        except Exception:
            return None, "init-failed"

    def _load_deepsort(self):
        if not settings.use_deepsort:
            return None, "disabled"
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort  # type: ignore
        except Exception:
            return None, "missing-deepsort"
        try:
            tracker = DeepSort(max_age=20, n_init=2, max_cosine_distance=0.2, embedder=None)
            return tracker, "ready"
        except Exception:
            return None, "init-failed"

    def model_status(self) -> dict:
        emotion_loaded = self._emotion_sess is not None
        providers = []
        if self._emotion_sess is not None:
            try:
                providers = list(self._emotion_sess.get_providers())
            except Exception:
                providers = []

        return {
            "face_detector": {
                "name": "RetinaFace (InsightFace)" if self._face_app is not None else "OpenCV Haar Cascade",
                "status": self._face_app_status,
            },
            "face_recognition": {
                "name": "ArcFace (InsightFace)" if self._face_app is not None else "Visual embedding + cosine search",
                "status": self._face_app_status,
            },
            "tracker": {
                "name": "DeepSORT" if self._tracker is not None else "BBox deterministic ID",
                "status": self._tracker_status,
            },
            "emotion_model": {
                "name": "FER+ (emotion-ferplus-8.onnx)",
                "path": str(settings.emotion_model_path),
                "loaded": emotion_loaded,
                "providers": providers,
                "fallback": "Heuristic rules",
            },
            "vitals": "ROI green-channel rPPG",
        }

    def run(self, stream_id: str, frame_idx: int, frame: np.ndarray) -> dict:
        t0 = time.perf_counter()
        gray = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2GRAY)
        state = self._states.setdefault(stream_id, StreamState())

        face_roi, bbox, track_id, recog = self._detect_track_recognize(frame, gray)
        t_face = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        emotion = self._emotion(face_roi)
        t_emo = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        vitals = self._vitals(face_roi, state)
        t_vitals = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        h, w = frame.shape[:2]
        head_eye_actions = self._head_eye_actions(state, bbox, w, h, frame)
        body_actions = self._body_actions(state, gray, face_roi is not None)
        t_actions = (time.perf_counter() - t3) * 1000.0

        confidence = float(recog.get("score", 0.0)) if recog.get("person_id") else float(emotion["confidence"])
        quality = vitals["quality"]

        return {
            "track_id": track_id,
            "face_id": recog.get("person_id"),
            "confidence": round(confidence, 3),
            "emotion": emotion,
            "vitals": vitals,
            "head_eye_actions": head_eye_actions,
            "body_actions": body_actions,
            "quality_flags": {
                "low_light": float(np.mean(gray)) < 50,
                "motion_blur": float(self._cv2.Laplacian(gray, self._cv2.CV_64F).var()) < 40,
                "low_ppg_quality": quality < 0.35,
            },
            "bbox": bbox,
            "model_time_ms": {
                "face": round(t_face, 2),
                "emotion": round(t_emo, 2),
                "vitals": round(t_vitals, 2),
                "actions": round(t_actions, 2),
            },
            "model_source": "real",
        }

    def _detect_track_recognize(self, frame: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray | None, tuple[int, int, int, int], str, dict]:
        h, w = frame.shape[:2]
        face_roi: np.ndarray | None = None
        bbox = (w // 3, h // 4, w // 3, h // 3)
        track_id = "trk-00"
        recog: dict = {"person_id": None, "score": 0.0}

        if self._face_app is not None:
            try:
                faces = self._face_app.get(frame)
            except Exception:
                faces = []
            if faces:
                best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                x1, y1, x2, y2 = [int(v) for v in best.bbox]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                fw, fh = max(1, x2 - x1), max(1, y2 - y1)
                bbox = (x1, y1, fw, fh)
                face_roi = frame[y1:y2, x1:x2]

                # ArcFace embedding from InsightFace model
                emb = getattr(best, "normed_embedding", None)
                if emb is not None:
                    vec = np.asarray(emb, dtype=np.float32).tolist()
                    top = self._registry.search_visual(vec, top_k=1)
                    if top and top[0]["score"] > 0.35:
                        recog = {"person_id": top[0]["person_id"], "score": float(top[0]["score"])}

                if self._tracker is not None:
                    try:
                        det = [([float(x1), float(y1), float(fw), float(fh)], float(getattr(best, "det_score", 0.9)), "face")]
                        tracks = self._tracker.update_tracks(det, frame=frame)
                        confirmed = [t for t in tracks if t.is_confirmed()]
                        if confirmed:
                            track_id = f"trk-{int(confirmed[0].track_id):03d}"
                        else:
                            track_id = f"trk-{(x1 + y1 + fw + fh) % 997:03d}"
                    except Exception:
                        track_id = f"trk-{(x1 + y1 + fw + fh) % 997:03d}"
                else:
                    track_id = f"trk-{(x1 + y1 + fw + fh) % 997:03d}"

                return face_roi, bbox, track_id, recog

        # Fallback: OpenCV Haar + visual embedding
        faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(64, 64))
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda item: item[2] * item[3])
            x2, y2 = min(w, x + fw), min(h, y + fh)
            face_roi = frame[y:y2, x:x2]
            bbox = (int(x), int(y), int(fw), int(fh))
            emb = self._registry.visual_embedding(face_roi)
            top = self._registry.search_visual(emb, top_k=1)
            if top and top[0]["score"] > 0.86:
                recog = {"person_id": top[0]["person_id"], "score": float(top[0]["score"])}
            track_id = f"trk-{(x + y + fw + fh) % 997:03d}"

        return face_roi, bbox, track_id, recog

    def _emotion(self, face_roi: np.ndarray | None) -> dict:
        if face_roi is None:
            return {
                "label": "unknown",
                "label_cn": "未知",
                "confidence": 0.0,
                "valence": 0.0,
                "distribution": [],
            }

        if self._emotion_sess is not None and self._emotion_input:
            img = self._cv2.cvtColor(face_roi, self._cv2.COLOR_BGR2GRAY)
            img = self._cv2.resize(img, (64, 64)).astype(np.float32) / 255.0
            blob = img[None, None, :, :]
            try:
                pred = self._emotion_sess.run(None, {self._emotion_input: blob})[0]
                probs = np.exp(pred[0]) / np.sum(np.exp(pred[0]) + 1e-9)
                idx = int(np.argmax(probs))
                code, cn = EMOTION_MAP.get(idx, ("neutral", "平静"))
                conf = float(probs[idx])
                ranking = sorted([(i, float(p)) for i, p in enumerate(probs)], key=lambda x: x[1], reverse=True)
                topk = [
                    {
                        "label": EMOTION_MAP.get(i, ("unknown", "未知"))[0],
                        "label_cn": EMOTION_MAP.get(i, ("unknown", "未知"))[1],
                        "score": round(p, 4),
                    }
                    for i, p in ranking[:5]
                ]
                return {
                    "label": code,
                    "label_cn": cn,
                    "confidence": round(conf, 3),
                    "valence": round(self._valence(code), 3),
                    "distribution": topk,
                }
            except Exception:
                pass

        # Heuristic fallback: output multi-class distribution instead of single neutral.
        gray = self._cv2.cvtColor(face_roi, self._cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        lower = gray[gray.shape[0] // 2 :, :]
        activity = float(np.std(lower))

        raw = {
            "happy": max(0.0, (brightness - 90.0) / 80.0 + (activity - 35.0) / 90.0),
            "surprise": max(0.0, (activity - 45.0) / 80.0),
            "sad": max(0.0, (85.0 - brightness) / 80.0),
            "angry": max(0.0, (activity - 50.0) / 120.0),
            "neutral": 0.4,
            "fear": max(0.0, (activity - 55.0) / 150.0),
            "disgust": max(0.0, (activity - 60.0) / 160.0),
            "contempt": 0.08,
        }
        total = sum(raw.values()) + 1e-9
        dist = {k: v / total for k, v in raw.items()}
        code = max(dist.items(), key=lambda x: x[1])[0]
        cn_map = {v[0]: v[1] for v in EMOTION_MAP.values()}
        topk = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:5]
        return {
            "label": code,
            "label_cn": cn_map.get(code, "未知"),
            "confidence": round(float(dist[code]), 3),
            "valence": round(self._valence(code), 3),
            "distribution": [
                {
                    "label": key,
                    "label_cn": cn_map.get(key, "未知"),
                    "score": round(float(val), 4),
                }
                for key, val in topk
            ],
        }

    def _vitals(self, face_roi: np.ndarray | None, state: StreamState) -> dict:
        now = time.time()
        if face_roi is not None:
            g = float(np.mean(face_roi[:, :, 1]))
            state.ppg_samples.append((now, g))

        quality = 0.0
        hr = None
        rr = None
        if len(state.ppg_samples) >= 40:
            ts = np.array([x[0] for x in state.ppg_samples], dtype=np.float64)
            ys = np.array([x[1] for x in state.ppg_samples], dtype=np.float64)
            ys = ys - np.mean(ys)
            duration = ts[-1] - ts[0]
            if duration > 8:
                fs = len(ts) / duration
                window = np.hanning(len(ys))
                sp = np.abs(np.fft.rfft(ys * window))
                freqs = np.fft.rfftfreq(len(ys), d=1.0 / fs)
                mask_hr = (freqs >= 0.8) & (freqs <= 3.0)
                if np.any(mask_hr):
                    f_hr = float(freqs[mask_hr][np.argmax(sp[mask_hr])])
                    hr = int(round(f_hr * 60.0))
                    quality = min(1.0, float(np.max(sp[mask_hr]) / (np.mean(sp[mask_hr]) + 1e-6) / 8.0))
                mask_rr = (freqs >= 0.1) & (freqs <= 0.5)
                if np.any(mask_rr):
                    f_rr = float(freqs[mask_rr][np.argmax(sp[mask_rr])])
                    rr = int(round(f_rr * 60.0))

        degraded = quality < 0.35
        return {
            "heart_rate_bpm": hr,
            "heart_rate_text": f"{hr} 次/分" if hr else "无效",
            "resp_rate_bpm": rr,
            "resp_rate_text": f"{rr} 次/分" if rr else "无效",
            "quality": round(float(quality), 3),
            "quality_text": "高" if quality >= 0.65 else "中" if quality >= 0.35 else "低",
            "degraded": degraded,
        }

    def _head_eye_actions(
        self,
        state: StreamState,
        bbox: tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
        frame: np.ndarray,
    ) -> dict:
        x, y, bw, bh = bbox
        cx = x + bw / 2
        cy = y + bh / 2
        gaze_offset = abs(cx - frame_w / 2) / max(frame_w / 2, 1)
        gaze_off = gaze_offset > 0.35

        eyes_roi = frame[y : y + bh // 2, x : x + bw]
        eye_var = float(np.var(self._cv2.cvtColor(eyes_roi, self._cv2.COLOR_BGR2GRAY))) if eyes_roi.size else 0.0
        eyes_closed = eye_var < 180

        nod = False
        shake = False
        head_down = cy > frame_h * 0.7
        if state.prev_center is not None:
            px, py = state.prev_center
            dx = cx - px
            dy = cy - py
            nod = abs(dy) > max(8, bh * 0.08)
            shake = abs(dx) > max(10, bw * 0.1)
        state.prev_center = (cx, cy)

        mouth_roi = frame[y + bh // 2 : y + bh, x : x + bw]
        yawn = False
        if mouth_roi.size:
            mstd = float(np.std(self._cv2.cvtColor(mouth_roi, self._cv2.COLOR_BGR2GRAY)))
            yawn = mstd > 50

        blink_rate = 20.0 if eyes_closed else 12.0
        return {
            "blink_rate": round(blink_rate, 2),
            "blink_rate_text": f"{blink_rate:.1f} 次/分钟",
            "eyes_closed": eyes_closed,
            "eyes_closed_text": "是" if eyes_closed else "否",
            "gaze_off": gaze_off,
            "gaze_off_text": "偏离" if gaze_off else "正常",
            "gaze_offset_ratio": round(float(gaze_offset), 3),
            "nod": nod,
            "shake": shake,
            "head_down": head_down,
            "yawn": yawn,
        }

    def _body_actions(self, state: StreamState, gray: np.ndarray, has_face: bool) -> dict:
        away_from_desk = not has_face
        large_motion = False
        long_static = False
        motion_score = 0.0
        if state.prev_gray is not None:
            diff = self._cv2.absdiff(gray, state.prev_gray)
            motion_score = float(np.mean(diff))
            large_motion = motion_score > 20
            long_static = motion_score < 2.5
        state.prev_gray = gray
        posture_abnormal = has_face and motion_score > 18

        return {
            "posture_abnormal": posture_abnormal,
            "posture_abnormal_text": "异常" if posture_abnormal else "正常",
            "away_from_desk": away_from_desk,
            "away_from_desk_text": "离岗" if away_from_desk else "在岗",
            "long_static": long_static,
            "large_motion": large_motion,
            "motion_score": round(motion_score, 2),
        }

    @staticmethod
    def _valence(emotion_code: str) -> float:
        table = {
            "happy": 0.9,
            "surprise": 0.2,
            "neutral": 0.0,
            "sad": -0.7,
            "angry": -0.8,
            "fear": -0.8,
            "disgust": -0.7,
            "contempt": -0.4,
            "unknown": 0.0,
        }
        return table.get(emotion_code, 0.0)
