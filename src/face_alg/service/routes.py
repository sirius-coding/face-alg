from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.responses import StreamingResponse

from face_alg.config import settings
from face_alg.ingest.sources import probe_usb_cameras
from face_alg.schemas import (
    EventQueryResponse,
    FaceRecord,
    FaceEnrollRequest,
    FaceEnrollResponse,
    StreamCreateRequest,
    StreamCreateResponse,
    StreamInfo,
    StreamMetrics,
)
from face_alg.service.app_state import AppState

router = APIRouter()
STATIC_INDEX = Path(__file__).resolve().parent.parent / "static" / "index.html"


def state_dep(request: Request) -> AppState:
    return request.app.state.core


@router.get("/")
def index() -> FileResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=500, detail="static ui not found")
    return FileResponse(STATIC_INDEX)


@router.get("/streams", response_model=list[StreamInfo])
def list_streams(state: AppState = Depends(state_dep)) -> list[StreamInfo]:
    return [StreamInfo(**item) for item in state.ingest.list_streams()]


@router.get("/devices/usb-cameras")
def list_usb_cameras() -> dict:
    devices = probe_usb_cameras(max_devices=12)
    return {"devices": devices}


@router.post("/streams", response_model=StreamCreateResponse)
async def create_stream(req: StreamCreateRequest, state: AppState = Depends(state_dep)) -> StreamCreateResponse:
    stream_id = state.ingest.create_stream(req)
    await state.pipeline.ensure_stream_worker(stream_id)
    return StreamCreateResponse(stream_id=stream_id, status="running")


@router.delete("/streams/{stream_id}")
async def delete_stream(stream_id: str, state: AppState = Depends(state_dep)) -> dict:
    ok = state.ingest.delete_stream(stream_id)
    await state.pipeline.stop_stream_worker(stream_id)
    if not ok:
        raise HTTPException(status_code=404, detail="stream not found")
    return {"status": "stopped", "stream_id": stream_id}


@router.get("/streams/{stream_id}/metrics", response_model=StreamMetrics)
def stream_metrics(stream_id: str, state: AppState = Depends(state_dep)) -> StreamMetrics:
    metrics = state.ingest.get_metrics(stream_id, state.pipeline.model_time_metrics(stream_id))
    if metrics is None:
        raise HTTPException(status_code=404, detail="stream not found")
    return metrics


@router.post("/faces/enroll", response_model=FaceEnrollResponse)
def enroll_face(req: FaceEnrollRequest, state: AppState = Depends(state_dep)) -> FaceEnrollResponse:
    person_id, version = state.registry.enroll(name=req.name, images=req.images, meta=req.meta)
    return FaceEnrollResponse(person_id=person_id, version=version)


@router.get("/faces", response_model=list[FaceRecord])
def list_faces(state: AppState = Depends(state_dep)) -> list[FaceRecord]:
    return [FaceRecord(**item) for item in state.registry.list_people()]


@router.delete("/faces/{person_id}")
def delete_face(person_id: str, state: AppState = Depends(state_dep)) -> dict:
    ok = state.registry.delete(person_id)
    if not ok:
        raise HTTPException(status_code=404, detail="person not found")
    return {"status": "deleted", "person_id": person_id}


@router.get("/events", response_model=EventQueryResponse)
def query_events(
    stream_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    state: AppState = Depends(state_dep),
) -> EventQueryResponse:
    events = state.events.query(stream_id=stream_id, limit=limit)
    return EventQueryResponse(events=events)


@router.get("/metrics", response_class=PlainTextResponse)
def metrics(state: AppState = Depends(state_dep)) -> str:
    stream_count = len(state.ingest.list_stream_ids())
    return "\n".join(
        [
            "# HELP face_alg_streams Active streams",
            "# TYPE face_alg_streams gauge",
            f"face_alg_streams {stream_count}",
        ]
    )


@router.get("/models/status")
def model_status(state: AppState = Depends(state_dep)) -> dict:
    return state.pipeline.model_status()


@router.get("/health/ready")
def health_ready(state: AppState = Depends(state_dep)) -> dict:
    status = state.pipeline.model_status()
    root = Path.home() / ".insightface" / "models"
    insightface_ready = (
        ((root / "buffalo_l" / "det_10g.onnx").exists() and (root / "buffalo_l" / "w600k_r50.onnx").exists())
        or ((root / "det_10g.onnx").exists() and (root / "w600k_r50.onnx").exists())
    )
    checks = {
        "ferplus_model": Path(settings.emotion_model_path).exists(),
        "insightface_model": insightface_ready,
        "websocket_runtime": True,
    }
    ready = all(checks.values())
    return {"ready": ready, "checks": checks, "model_status": status}


def _annotate_frame(img, event, jpeg_quality: int, font_scale: float, line_thickness: int) -> bytes:
    import cv2  # type: ignore

    if event is not None:
        lines = [
            f"stream={event.stream_id} track={event.track_id}",
            f"emotion={event.emotion.get('label')} conf={event.emotion.get('confidence', 0):.2f}",
            f"risk={event.risk_level.get('level')} conf={event.risk_level.get('confidence', 0):.2f}",
            f"hr={event.vitals.get('heart_rate_bpm', '-')}, rr={event.vitals.get('resp_rate_bpm', '-')}",
        ]
    else:
        lines = ["waiting for analysis ..."]

    y = 28
    for line in lines:
        cv2.putText(img, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), line_thickness, cv2.LINE_AA)
        y += 28
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        return b""
    return bytes(buf)


@router.get("/streams/{stream_id}/video")
async def stream_video(
    stream_id: str,
    jpeg_quality: int = Query(default=settings.video_jpeg_quality, ge=40, le=100),
    font_scale: float = Query(default=0.62, ge=0.4, le=1.8),
    line_thickness: int = Query(default=2, ge=1, le=4),
    state: AppState = Depends(state_dep),
) -> StreamingResponse:
    if stream_id not in state.ingest.list_stream_ids():
        raise HTTPException(status_code=404, detail="stream not found")

    async def frame_generator():
        while True:
            frame = state.ingest.latest_frame(stream_id)
            if frame is None:
                await asyncio.sleep(0.05)
                continue
            payload = frame.payload
            if payload is None:
                await asyncio.sleep(0.03)
                continue
            img = payload.copy()
            event = state.pipeline.latest_event(stream_id)
            jpg = _annotate_frame(img, event, jpeg_quality, font_scale, line_thickness)
            if not jpg:
                await asyncio.sleep(0.03)
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(0.03)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.websocket("/ws/streams/{stream_id}")
async def ws_stream(websocket: WebSocket, stream_id: str) -> None:
    state: AppState = websocket.app.state.core
    await state.ws_hub.connect(stream_id, websocket)
    try:
        while True:
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                continue
    except Exception:
        await state.ws_hub.disconnect(stream_id, websocket)
