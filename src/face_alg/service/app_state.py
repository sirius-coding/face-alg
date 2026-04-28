from __future__ import annotations

from dataclasses import dataclass

from face_alg.config import settings
from face_alg.events import EventStore, KafkaEventPublisher
from face_alg.ingest import IngestManager
from face_alg.pipeline import PipelineEngine
from face_alg.registry import FaceRegistry

from .ws import WebSocketHub


@dataclass(slots=True)
class AppState:
    ingest: IngestManager
    events: EventStore
    registry: FaceRegistry
    ws_hub: WebSocketHub
    pipeline: PipelineEngine
    publisher: KafkaEventPublisher


def build_state() -> AppState:
    ingest = IngestManager()
    events = EventStore(maxlen=settings.max_event_buffer)
    publisher = KafkaEventPublisher()
    registry = FaceRegistry(path=settings.face_registry_path)
    ws_hub = WebSocketHub()
    pipeline = PipelineEngine(
        ingest=ingest,
        event_store=events,
        registry=registry,
        push_event=ws_hub.broadcast,
        publisher=publisher,
    )
    return AppState(
        ingest=ingest,
        events=events,
        registry=registry,
        ws_hub=ws_hub,
        pipeline=pipeline,
        publisher=publisher,
    )
