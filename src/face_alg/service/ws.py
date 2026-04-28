from __future__ import annotations

import asyncio
from collections import defaultdict

from fastapi import WebSocket

from face_alg.schemas import EventRecord


class WebSocketHub:
    def __init__(self) -> None:
        self._clients: dict[str, set[WebSocket]] = defaultdict(set)
        self._lock = asyncio.Lock()

    async def connect(self, stream_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients[stream_id].add(websocket)

    async def disconnect(self, stream_id: str, websocket: WebSocket) -> None:
        async with self._lock:
            group = self._clients.get(stream_id)
            if group and websocket in group:
                group.remove(websocket)

    async def broadcast(self, stream_id: str, event: EventRecord) -> None:
        async with self._lock:
            targets = list(self._clients.get(stream_id, set()))
        for ws in targets:
            try:
                await ws.send_json(event.model_dump())
            except Exception:
                await self.disconnect(stream_id, ws)
