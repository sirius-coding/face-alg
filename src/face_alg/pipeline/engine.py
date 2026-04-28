from __future__ import annotations

import asyncio
import time
from collections import defaultdict

import numpy as np

from face_alg.config import settings
from face_alg.events import EventStore
from face_alg.fusion import TemporalFusion
from face_alg.ingest import IngestManager
from face_alg.pipeline.mock_tasks import run_multitask
from face_alg.pipeline.vision_tasks import VisionTaskRunner
from face_alg.registry import FaceRegistry
from face_alg.schemas import EventRecord


class PipelineEngine:
    def __init__(
        self,
        ingest: IngestManager,
        event_store: EventStore,
        registry: FaceRegistry,
        push_event,
        publisher,
    ) -> None:
        self._ingest = ingest
        self._events = event_store
        self._registry = registry
        self._push_event = push_event
        self._publisher = publisher
        self._fusion = TemporalFusion()
        self._workers: dict[str, asyncio.Task] = {}
        self._stop = False
        self._model_time_ms: dict[str, dict[str, float]] = defaultdict(dict)
        self._latest_events: dict[str, EventRecord] = {}
        self._runner = VisionTaskRunner(registry)

    async def ensure_stream_worker(self, stream_id: str) -> None:
        if stream_id in self._workers and not self._workers[stream_id].done():
            return
        self._workers[stream_id] = asyncio.create_task(self._stream_loop(stream_id))

    async def stop_stream_worker(self, stream_id: str) -> None:
        task = self._workers.get(stream_id)
        if not task:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        self._workers.pop(stream_id, None)

    async def shutdown(self) -> None:
        self._stop = True
        for stream_id in list(self._workers.keys()):
            await self.stop_stream_worker(stream_id)

    def model_time_metrics(self, stream_id: str) -> dict[str, float]:
        return self._model_time_ms.get(stream_id, {})

    def latest_event(self, stream_id: str) -> EventRecord | None:
        return self._latest_events.get(stream_id)

    def model_status(self) -> dict:
        return {
            "mode": settings.inference_mode,
            "backend": settings.inference_backend,
            "models": self._runner.model_status(),
            "kafka": self._publisher.status(),
        }

    async def _stream_loop(self, stream_id: str) -> None:
        while not self._stop:
            frame = self._ingest.pop_frame(stream_id, timeout_s=0.2)
            if frame is None:
                await asyncio.sleep(0.01)
                continue

            started = time.perf_counter()
            use_real = isinstance(frame.payload, np.ndarray) and settings.inference_mode == "real"
            if use_real:
                base = self._runner.run(stream_id=stream_id, frame_idx=frame.frame_idx, frame=frame.payload)
            else:
                base = run_multitask(stream_id, frame.frame_idx, self._registry)
            fused = self._fusion.fuse(base["track_id"], base)
            model_time_ms = base.pop("model_time_ms")
            self._model_time_ms[stream_id] = model_time_ms

            event = EventRecord(
                timestamp=frame.timestamp,
                stream_id=stream_id,
                track_id=base["track_id"],
                face_id=base["face_id"],
                confidence=base["confidence"],
                emotion=base["emotion"],
                vitals=base["vitals"],
                risk_level=fused["risk_level"],
                head_eye_actions=base["head_eye_actions"],
                body_actions=base["body_actions"],
                quality_flags=base["quality_flags"],
            )

            self._events.add(event)
            self._latest_events[stream_id] = event
            self._publisher.publish(event.model_dump())
            await self._push_event(stream_id, event)

            used = (time.perf_counter() - started) * 1000.0
            await asyncio.sleep(max(0.0, 0.005 - used / 1000.0))
