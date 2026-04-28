from __future__ import annotations

import json
from typing import Any

from face_alg.config import settings


class KafkaEventPublisher:
    def __init__(self) -> None:
        self._enabled = settings.kafka_enabled
        self._producer = None
        self._topic = settings.kafka_topic
        self._status = "disabled"
        if not self._enabled:
            return

        try:
            from kafka import KafkaProducer  # type: ignore
        except Exception:
            self._status = "missing-kafka-python"
            self._enabled = False
            return

        try:
            self._producer = KafkaProducer(
                bootstrap_servers=[x.strip() for x in settings.kafka_brokers.split(",") if x.strip()],
                value_serializer=lambda obj: json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                linger_ms=20,
                acks=1,
            )
            self._status = "ready"
        except Exception:
            self._producer = None
            self._enabled = False
            self._status = "connect-error"

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self._enabled,
            "topic": self._topic,
            "brokers": settings.kafka_brokers,
            "status": self._status,
        }

    def publish(self, event: dict[str, Any]) -> None:
        if not self._enabled or self._producer is None:
            return
        try:
            self._producer.send(self._topic, event)
        except Exception:
            return

    def close(self) -> None:
        if self._producer is not None:
            try:
                self._producer.flush(timeout=1.0)
                self._producer.close(timeout=1.0)
            except Exception:
                return
