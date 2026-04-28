from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from queue import Empty, Queue

from face_alg.schemas import StreamCreateRequest, StreamMetrics

from .sources import BaseSource, Frame, OpenCVSource


@dataclass(slots=True)
class StreamRuntime:
    stream_id: str
    request: StreamCreateRequest
    source: BaseSource
    running: bool = False
    reconnect_count: int = 0
    dropped_frames: int = 0
    queue: Queue[Frame] = field(default_factory=lambda: Queue(maxsize=3))
    worker: threading.Thread | None = None
    fps_counter: float = 0.0
    latest_frame: Frame | None = None
    _last_tick: float = field(default_factory=time.time)


class IngestManager:
    def __init__(self) -> None:
        self._streams: dict[str, StreamRuntime] = {}
        self._lock = threading.RLock()

    def create_stream(self, request: StreamCreateRequest) -> str:
        stream_id = uuid.uuid4().hex[:12]
        source = OpenCVSource(
            source=request.source,
            stream_type=request.stream_type,
            width=request.width,
            height=request.height,
            target_fps=request.target_fps,
        )
        runtime = StreamRuntime(stream_id=stream_id, request=request, source=source)
        runtime.running = True
        runtime.worker = threading.Thread(target=self._reader_loop, args=(runtime,), daemon=True)
        with self._lock:
            self._streams[stream_id] = runtime
        runtime.worker.start()
        return stream_id

    def delete_stream(self, stream_id: str) -> bool:
        with self._lock:
            runtime = self._streams.get(stream_id)
        if runtime is None:
            return False

        runtime.running = False
        if runtime.worker is not None:
            runtime.worker.join(timeout=1.0)

        runtime.source.close()
        with self._lock:
            self._streams.pop(stream_id, None)
        return True

    def list_stream_ids(self) -> list[str]:
        with self._lock:
            return list(self._streams.keys())

    def list_streams(self) -> list[dict]:
        with self._lock:
            runtimes = list(self._streams.values())
        return [
            {
                "stream_id": rt.stream_id,
                "stream_type": rt.request.stream_type,
                "source": rt.request.source,
                "name": rt.request.name,
                "status": "running" if rt.running else "stopped",
                "width": rt.request.width,
                "height": rt.request.height,
                "target_fps": rt.request.target_fps,
            }
            for rt in runtimes
        ]

    def pop_frame(self, stream_id: str, timeout_s: float = 0.1) -> Frame | None:
        with self._lock:
            runtime = self._streams.get(stream_id)
        if runtime is None:
            return None

        try:
            return runtime.queue.get(timeout=timeout_s)
        except Empty:
            return None

    def latest_frame(self, stream_id: str) -> Frame | None:
        with self._lock:
            runtime = self._streams.get(stream_id)
            if runtime is None:
                return None
            return runtime.latest_frame

    def get_metrics(self, stream_id: str, model_time_ms: dict[str, float]) -> StreamMetrics | None:
        with self._lock:
            runtime = self._streams.get(stream_id)
        if runtime is None:
            return None

        return StreamMetrics(
            stream_id=stream_id,
            fps=runtime.fps_counter,
            latency_ms_p50=0.0,
            dropped_frames=runtime.dropped_frames,
            reconnect_count=runtime.reconnect_count,
            model_time_ms=model_time_ms,
        )

    def _reader_loop(self, runtime: StreamRuntime) -> None:
        runtime.source.open()
        frame_count = 0
        tick_start = time.time()
        while runtime.running:
            try:
                frame = runtime.source.read()
            except Exception:
                runtime.reconnect_count += 1
                time.sleep(0.2)
                runtime.source.close()
                runtime.source.open()
                continue

            frame_count += 1
            runtime.latest_frame = frame
            elapsed = time.time() - tick_start
            if elapsed >= 1.0:
                runtime.fps_counter = frame_count / elapsed
                frame_count = 0
                tick_start = time.time()

            if runtime.queue.full():
                runtime.dropped_frames += 1
                try:
                    runtime.queue.get_nowait()
                except Empty:
                    pass
            runtime.queue.put(frame)

        runtime.source.close()
