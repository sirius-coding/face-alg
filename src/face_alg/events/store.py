from __future__ import annotations

from collections import deque
from threading import RLock

from face_alg.schemas import EventRecord


class EventStore:
    def __init__(self, maxlen: int) -> None:
        self._buffer: deque[EventRecord] = deque(maxlen=maxlen)
        self._lock = RLock()

    def add(self, event: EventRecord) -> None:
        with self._lock:
            self._buffer.append(event)

    def query(self, stream_id: str | None = None, limit: int = 100) -> list[EventRecord]:
        with self._lock:
            items = list(self._buffer)

        if stream_id:
            items = [x for x in items if x.stream_id == stream_id]

        return items[-limit:]
