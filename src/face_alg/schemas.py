from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class StreamType(str, Enum):
    usb = "usb"
    rtsp = "rtsp"
    onvif = "onvif"


class StreamCreateRequest(BaseModel):
    stream_type: StreamType
    source: str = Field(..., description="USB index or rtsp/onvif url")
    name: str | None = None
    width: int = Field(default=1280, ge=320, le=3840)
    height: int = Field(default=720, ge=240, le=2160)
    target_fps: int = Field(default=25, ge=1, le=60)


class StreamCreateResponse(BaseModel):
    stream_id: str
    status: str


class StreamInfo(BaseModel):
    stream_id: str
    stream_type: StreamType
    source: str
    name: str | None
    status: str
    width: int
    height: int
    target_fps: int


class StreamMetrics(BaseModel):
    stream_id: str
    fps: float
    latency_ms_p50: float
    dropped_frames: int
    reconnect_count: int
    model_time_ms: dict[str, float]


class FaceEnrollRequest(BaseModel):
    name: str
    images: list[str] = Field(default_factory=list, description="base64/uri/raw token list")
    meta: dict[str, Any] = Field(default_factory=dict)


class FaceEnrollResponse(BaseModel):
    person_id: str
    version: int


class FaceRecord(BaseModel):
    person_id: str
    name: str
    meta: dict[str, Any]
    created_at: float


class EventRecord(BaseModel):
    timestamp: float
    stream_id: str
    track_id: str
    face_id: str | None
    confidence: float
    emotion: dict[str, Any]
    vitals: dict[str, Any]
    risk_level: dict[str, Any]
    head_eye_actions: dict[str, Any]
    body_actions: dict[str, Any]
    quality_flags: dict[str, Any]


class EventQueryResponse(BaseModel):
    events: list[EventRecord]
