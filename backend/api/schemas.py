"""Pydantic v2 API schemas aligned with the detection engine and Frontend contract."""

from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from backend.decision.state import AlertState


class SpatialDetectionSchema(BaseModel):
    """Single-frame bounding-box detection produced by YOLO11s."""

    class_id: int = Field(ge=0)
    class_name: Literal["fire", "smoke"]
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: Tuple[float, float, float, float]


class TemporalScoresSchema(BaseModel):
    """Clip-level class probabilities from TemporalConvLSTM."""

    no_event: float = Field(ge=0.0, le=1.0)
    fire: float = Field(ge=0.0, le=1.0)
    smoke: float = Field(ge=0.0, le=1.0)
    sigma: Optional[float] = Field(
        default=None, description="Reserved for Phase 2 epistemic variance."
    )


class PhysicsSchema(BaseModel):
    """ROI-restricted Farneback optical-flow emergence kinematics."""

    mean_vy: float
    area_growth_rate: float
    edge_gradient_degradation: float
    mean_magnitude: float = Field(ge=0.0)
    is_consistent: bool


class DecisionSchema(BaseModel):
    """N-of-M PersistenceGate decision output."""

    state: AlertState
    alert_active: bool
    active_class: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0)
    window_hits: int = Field(ge=0)
    window_size: int = Field(ge=1)
    cooldown_remaining: int = Field(ge=0)
    alarm_duration_sec: int = Field(ge=1)
    reason: str


class WindowInferenceRequest(BaseModel):
    """Request payload for running inference or gate evaluation on a window."""

    stream_id: str = Field(min_length=1, max_length=128)
    window_index: int = Field(default=0, ge=0)
    frame_index: int = Field(default=0, ge=0)
    timestamp_sec: float = Field(default=0.0, ge=0.0)
    fire_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    smoke_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    physics_consistent: bool = True
    frames_b64: Optional[List[str]] = Field(
        default=None,
        description="Optional base64-encoded RGB frames for live model inference.",
    )


class WindowInferenceResponse(BaseModel):
    """Canonical per-window response shared between Backend and Frontend."""

    stream_id: str
    window_index: int
    frame_index: int
    timestamp_sec: float
    inference_latency_ms: float = Field(ge=0.0)
    spatial_detections: List[SpatialDetectionSchema]
    temporal_scores: TemporalScoresSchema
    physics: PhysicsSchema
    decision: DecisionSchema


class AlertEventSchema(BaseModel):
    """Persisted confirmed alert event for timeline display."""

    stream_id: str
    frame_index: int
    timestamp_sec: float
    state: AlertState
    active_class: Optional[str]
    confidence: float = Field(ge=0.0, le=1.0)
    alarm_duration_sec: int = Field(ge=1)
    reason: str


class MetricsSummaryResponse(BaseModel):
    """Evaluation and runtime latency summary."""

    mode: Literal["mock", "live"]
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    ttd_sec: Optional[float] = None
    fah_per_hour: float = Field(ge=0.0)
    fah_ci_95: Tuple[float, float]
    inference_latency_ms: float = Field(ge=0.0)


class HealthResponse(BaseModel):
    """Service health and GPU readiness status."""

    status: Literal["ok"]
    cuda: bool
    mode: Literal["mock", "live"]
    active_streams: int = Field(ge=0)
    version: str


class ResetStreamResponse(BaseModel):
    """Confirmation of stream PersistenceGate reset."""

    stream_id: str
    status: Literal["reset"]
    state: AlertState


class StreamInfoSchema(BaseModel):
    """Live metadata and current gate state for an actively connected camera."""

    stream_id: str
    name: str
    source: str
    source_type: Literal["usb", "ip"]
    status: Literal["LIVE", "OFFLINE"]
    state: AlertState
    alert_active: bool
    active_class: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    window_hits: int = Field(default=0, ge=0)
    window_size: int = Field(default=5, ge=1)
    alarm_duration_sec: int = Field(default=5, ge=1)
    fps: float = Field(default=2.0, ge=0.0)
    inference_latency_ms: float = Field(default=0.0, ge=0.0)
    last_event: Optional[str] = None
    video_url: str


class ConnectStreamRequest(BaseModel):
    """Request payload to connect a USB index, RTSP URL, HTTP stream, or video file."""

    source: str = Field(min_length=1, max_length=512)
    name: Optional[str] = Field(default=None, max_length=128)


class ScanCamerasResponse(BaseModel):
    """Result of probing connected USB/IP cameras."""

    connected_count: int = Field(ge=0)
    streams: List[StreamInfoSchema]
