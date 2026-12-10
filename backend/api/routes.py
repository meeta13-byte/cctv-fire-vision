"""FastAPI REST and WebSocket routes for cctv-fire-vision."""

import asyncio
from typing import AsyncIterator, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from backend import __version__
from backend.api.schemas import (
    AlertEventSchema,
    ConnectStreamRequest,
    HealthResponse,
    MetricsSummaryResponse,
    ResetStreamResponse,
    ScanCamerasResponse,
    StreamInfoSchema,
    WindowInferenceRequest,
    WindowInferenceResponse,
)
from backend.api.stream_manager import StreamManager
from backend.decision.state import AlertState

router = APIRouter()


def _get_manager(request: Request) -> StreamManager:
    return request.app.state.stream_manager


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> HealthResponse:
    """Return service health, CUDA availability, and active stream count."""
    manager = _get_manager(request)
    return HealthResponse(
        status="ok",
        cuda=manager.cuda,
        mode=manager.mode,
        active_streams=len(manager.workers) or len(manager.gates),
        version=__version__,
    )


@router.get(
    "/api/v1/streams",
    response_model=List[StreamInfoSchema],
    tags=["streams"],
)
def list_streams(request: Request) -> List[StreamInfoSchema]:
    """List only currently connected and active camera streams."""
    manager = _get_manager(request)
    return manager.list_streams()


@router.post(
    "/api/v1/streams/scan",
    response_model=ScanCamerasResponse,
    tags=["streams"],
)
def scan_streams(request: Request) -> ScanCamerasResponse:
    """Probe connected USB/UVC cameras and return updated active stream list."""
    manager = _get_manager(request)
    streams = manager.scan_and_sync_usb_cameras()
    return ScanCamerasResponse(connected_count=len(streams), streams=streams)


@router.post(
    "/api/v1/streams/connect",
    response_model=StreamInfoSchema,
    tags=["streams"],
)
def connect_stream(
    payload: ConnectStreamRequest,
    request: Request,
) -> StreamInfoSchema:
    """Connect a USB index, RTSP URL, HTTP phone stream, or local video file."""
    manager = _get_manager(request)
    info = manager.connect_stream(source=payload.source, name=payload.name)
    if info is None:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot open camera/video source: {payload.source}",
        )
    return info


@router.delete(
    "/api/v1/streams/{stream_id}",
    tags=["streams"],
)
def disconnect_stream(stream_id: str, request: Request) -> dict[str, str]:
    """Disconnect and remove an active camera stream."""
    manager = _get_manager(request)
    if not manager.disconnect_stream(stream_id):
        raise HTTPException(status_code=404, detail=f"Stream {stream_id} not found")
    return {"stream_id": stream_id, "status": "disconnected"}


@router.get("/api/v1/streams/{stream_id}/video", tags=["streams"])
async def stream_video_mjpeg(stream_id: str, request: Request) -> StreamingResponse:
    """Serve live annotated MJPEG video frames for a connected stream."""
    manager = _get_manager(request)
    if stream_id not in manager.workers:
        raise HTTPException(status_code=404, detail=f"Stream {stream_id} not found")

    async def _mjpeg_generator() -> AsyncIterator[bytes]:
        while stream_id in manager.workers:
            jpeg = manager.get_stream_frame(stream_id)
            if jpeg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    + jpeg
                    + b"\r\n"
                )
            await asyncio.sleep(0.08)

    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@router.post(
    "/api/v1/infer/window",
    response_model=WindowInferenceResponse,
    tags=["inference"],
)
def infer_window(
    payload: WindowInferenceRequest,
    request: Request,
) -> WindowInferenceResponse:
    """Run window inference and PersistenceGate evaluation."""
    manager = _get_manager(request)
    return manager.infer_window(payload)


@router.get(
    "/api/v1/alerts",
    response_model=List[AlertEventSchema],
    tags=["alerts"],
)
def list_alerts(
    request: Request,
    stream_id: Optional[str] = Query(default=None),
    state: Optional[AlertState] = Query(default=None),
) -> List[AlertEventSchema]:
    """List confirmed FIRE/SMOKE alert events."""
    manager = _get_manager(request)
    return manager.get_alerts(stream_id=stream_id, state=state)


@router.get(
    "/api/v1/metrics/summary",
    response_model=MetricsSummaryResponse,
    tags=["metrics"],
)
def metrics_summary(request: Request) -> MetricsSummaryResponse:
    """Return evaluation metrics, FAH 95% Poisson CI, and latency summary."""
    manager = _get_manager(request)
    return manager.get_metrics_summary()


@router.post(
    "/api/v1/streams/{stream_id}/reset",
    response_model=ResetStreamResponse,
    tags=["streams"],
)
def reset_stream(stream_id: str, request: Request) -> ResetStreamResponse:
    """Reset the PersistenceGate state for a given stream_id."""
    manager = _get_manager(request)
    state = manager.reset_stream(stream_id)
    return ResetStreamResponse(stream_id=stream_id, status="reset", state=state)


@router.websocket("/api/v1/streams/{stream_id}/events")
async def stream_events(websocket: WebSocket, stream_id: str) -> None:
    """WebSocket endpoint for real-time per-window inference & alert streaming."""
    await websocket.accept()
    manager: StreamManager = websocket.app.state.stream_manager
    try:
        while True:
            data = await websocket.receive_json()
            try:
                data.setdefault("stream_id", stream_id)
                req = WindowInferenceRequest(**data)
                resp = manager.infer_window(req)
                await websocket.send_json(resp.model_dump(mode="json"))
            except ValidationError as exc:
                await websocket.send_json(
                    {"error": "validation_error", "details": exc.errors()}
                )
    except WebSocketDisconnect:
        return
