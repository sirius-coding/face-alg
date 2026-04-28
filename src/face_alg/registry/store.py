from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
import base64
from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np


class FaceRegistry:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = RLock()
        self._version = 0
        self._persons: dict[str, dict[str, Any]] = {}
        self._load()

    def enroll(self, name: str, images: list[str], meta: dict[str, Any]) -> tuple[str, int]:
        person_id = uuid.uuid4().hex[:12]
        embedding = self._build_embedding(images if images else [name])
        visual_embedding = self._build_visual_embedding_from_inputs(images)
        with self._lock:
            self._persons[person_id] = {
                "person_id": person_id,
                "name": name,
                "meta": meta,
                "embedding": embedding,
                "visual_embedding": visual_embedding,
                "created_at": time.time(),
            }
            self._version += 1
            self._save()
            return person_id, self._version

    def delete(self, person_id: str) -> bool:
        with self._lock:
            if person_id not in self._persons:
                return False
            self._persons.pop(person_id, None)
            self._version += 1
            self._save()
            return True

    def search(self, embedding: list[float], top_k: int = 3) -> list[dict[str, Any]]:
        with self._lock:
            persons = list(self._persons.values())
        scored = []
        for p in persons:
            score = self._cosine(embedding, p["embedding"])
            scored.append(
                {
                    "person_id": p["person_id"],
                    "name": p["name"],
                    "score": score,
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def search_visual(self, embedding: list[float], top_k: int = 3) -> list[dict[str, Any]]:
        with self._lock:
            persons = list(self._persons.values())

        query = self._align_dims(embedding)
        scored = []
        for p in persons:
            target = p.get("visual_embedding") or p.get("embedding")
            score = self._cosine(query, self._align_dims(target, len(query)))
            scored.append(
                {
                    "person_id": p["person_id"],
                    "name": p["name"],
                    "score": score,
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    @staticmethod
    def _align_dims(vec: list[float], dim: int = 64) -> list[float]:
        if len(vec) < dim:
            out = list(vec) + [0.0] * (dim - len(vec))
        else:
            out = list(vec[:dim])
        norm = math.sqrt(sum(v * v for v in out)) + 1e-9
        return [v / norm for v in out]

    def list_people(self) -> list[dict[str, Any]]:
        with self._lock:
            persons = list(self._persons.values())
        return [
            {
                "person_id": p["person_id"],
                "name": p["name"],
                "meta": p["meta"],
                "created_at": p["created_at"],
            }
            for p in persons
        ]

    @staticmethod
    def _build_embedding(tokens: list[str], dim: int = 64) -> list[float]:
        acc = [0.0] * dim
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for i in range(dim):
                acc[i] += digest[i % len(digest)] / 255.0

        norm = math.sqrt(sum(v * v for v in acc)) + 1e-9
        return [v / norm for v in acc]

    @staticmethod
    def _decode_base64_image(token: str) -> np.ndarray | None:
        if not token:
            return None
        raw = token
        if token.startswith("data:image/") and "," in token:
            raw = token.split(",", 1)[1]
        try:
            data = base64.b64decode(raw, validate=False)
            arr = np.frombuffer(data, dtype=np.uint8)
            import cv2  # type: ignore

            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return img
        except Exception:
            return None

    @staticmethod
    def visual_embedding(image: np.ndarray, dim: int = 64) -> list[float]:
        import cv2  # type: ignore

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        tiny = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        vec = (tiny.flatten() / 255.0).tolist()
        if len(vec) < dim:
            vec.extend([0.0] * (dim - len(vec)))
        vec = vec[:dim]
        norm = math.sqrt(sum(v * v for v in vec)) + 1e-9
        return [v / norm for v in vec]

    def _build_visual_embedding_from_inputs(self, images: list[str]) -> list[float]:
        decoded = []
        for token in images:
            img = self._decode_base64_image(token)
            if img is not None:
                decoded.append(self.visual_embedding(img))

        if decoded:
            acc = [0.0] * len(decoded[0])
            for vec in decoded:
                for idx, value in enumerate(vec):
                    acc[idx] += value
            norm = math.sqrt(sum(v * v for v in acc)) + 1e-9
            return [v / norm for v in acc]

        return self._build_embedding(images if images else ["unknown"])

    @staticmethod
    def _cosine(v1: list[float], v2: list[float]) -> float:
        return sum(a * b for a, b in zip(v1, v2))

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            obj = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            return

        self._version = int(obj.get("version", 0))
        persons = obj.get("persons", {})
        if isinstance(persons, dict):
            self._persons = persons

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        body = {"version": self._version, "persons": self._persons}
        self._path.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
