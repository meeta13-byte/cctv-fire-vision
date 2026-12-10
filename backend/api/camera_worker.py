"""Background camera capture, YOLO11s inference, and MJPEG frame buffering."""

import os
import sys
import threading
import time
from datetime import datetime
from typing import Any, Callable, List, Optional, Set, Union

import cv2

from backend.api.schemas import AlertEventSchema, StreamInfoSchema
from backend.decision.persistence_gate import PersistenceGate
from backend.decision.state import AlertState, FrameEvidence


def _open_capture(source: Union[int, str]) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture using DirectShow on Windows for USB indices."""
    if isinstance(source, int) and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(source)


def probe_usb_cameras(
    active_indices: Set[int],
    max_index: int = 3,
) -> List[int]:
    """Probe local USB/UVC camera indices 0..max_index not already in active_indices."""
    if os.getenv("DISABLE_CAMERA_PROBE", "").strip().lower() in ("1", "true", "yes"):
        return []

    found: List[int] = []
    for idx in range(max_index + 1):
        if idx in active_indices:
            continue
        cap = _open_capture(idx)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    found.append(idx)
        finally:
            cap.release()
    return found


class CameraWorker:
    """Dedicated background thread reading frames, running YOLO11s + PersistenceGate."""

    def __init__(
        self,
        stream_id: str,
        name: str,
        source: Union[int, str],
        gate: PersistenceGate,
        model: Any,
        sample_fps: float = 2.0,
        conf_threshold: float = 0.35,
        alarm_duration_sec: int = 5,
        on_alert: Optional[Callable[[AlertEventSchema], None]] = None,
    ) -> None:
        """Initialize a camera worker for a single USB or IP video stream."""
        self.stream_id = stream_id
        self.name = name
        self.source = source
        self.source_str = str(source)
        self.source_type = "usb" if isinstance(source, int) else "ip"
        self.gate = gate
        self.model = model
        self.sample_fps = max(0.5, sample_fps)
        self.conf_threshold = conf_threshold
        self.alarm_duration_sec = alarm_duration_sec
        self.on_alert = on_alert

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest_jpeg: Optional[bytes] = None
        self._running: bool = False
        self._was_active: bool = False

        self.info = StreamInfoSchema(
            stream_id=stream_id,
            name=name,
            source=self.source_str,
            source_type=self.source_type,  # type: ignore[arg-type]
            status="LIVE",
            state=AlertState.NO_EVENT,
            alert_active=False,
            active_class=None,
            confidence=0.0,
            window_hits=0,
            window_size=gate.n_of_m_window,
            alarm_duration_sec=alarm_duration_sec,
            fps=self.sample_fps,
            inference_latency_ms=0.0,
            last_event=None,
            video_url=f"/api/v1/streams/{stream_id}/video",
        )

    def start(self) -> bool:
        """Verify the camera source opens and start the background capture thread."""
        cap = _open_capture(self.source)
        if not cap.isOpened():
            cap.release()
            return False

        self._running = True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, args=(cap,), daemon=True
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        """Signal the capture thread to stop and wait briefly for cleanup."""
        self._stop_event.set()
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    @property
    def is_alive(self) -> bool:
        """Return True while the camera capture thread is actively running."""
        return self._running and not self._stop_event.is_set()

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Return the most recent annotated JPEG frame bytes."""
        with self._lock:
            return self._latest_jpeg

    def get_info(self) -> StreamInfoSchema:
        """Return a thread-safe snapshot of the current camera stream state."""
        with self._lock:
            return self.info.model_copy()

    def _run_loop(self, cap: cv2.VideoCapture) -> None:
        """Continuously grab frames, run inference at sample_fps, and update state."""
        frame_idx = 0
        consecutive_failures = 0
        interval_sec = 1.0 / self.sample_fps
        last_infer_ts = 0.0
        start_time = time.perf_counter()

        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= 15:
                        break
                    time.sleep(0.05)
                    continue

                consecutive_failures = 0
                now = time.perf_counter()

                # Run YOLO11s + PersistenceGate at target sample_fps; encode JPEG for display.
                if (now - last_infer_ts) >= interval_sec:
                    last_infer_ts = now
                    ts_sec = now - start_time
                    annotated = self._process_frame(frame, frame_idx, ts_sec)
                    frame_idx += 1
                else:
                    annotated = frame

                ok_enc, buf = cv2.imencode(
                    ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                )
                if ok_enc:
                    with self._lock:
                        self._latest_jpeg = buf.tobytes()

                time.sleep(0.01)
        finally:
            cap.release()
            with self._lock:
                self._running = False
                self.info = self.info.model_copy(update={"status": "OFFLINE"})

    def _process_frame(self, frame: Any, frame_idx: int, ts_sec: float) -> Any:
        """Run YOLO11s prediction (if loaded) and update the N-of-M PersistenceGate."""
        t0 = time.perf_counter()
        fire_score = 0.0
        smoke_score = 0.0
        annotated = frame

        if self.model is not None:
            result = self.model.predict(
                frame,
                conf=self.conf_threshold,
                imgsz=640,
                verbose=False,
            )[0]
            annotated = result.plot()
            for box in result.boxes:
                cls_name = str(result.names[int(box.cls)]).lower()
                conf = float(box.conf)
                if cls_name == "fire":
                    fire_score = max(fire_score, conf)
                elif cls_name == "smoke":
                    smoke_score = max(smoke_score, conf)

        decision = self.gate.update(
            FrameEvidence(
                frame_index=frame_idx,
                timestamp_sec=ts_sec,
                fire_score=fire_score,
                smoke_score=smoke_score,
                physics_consistent=True,
            )
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        label = f"{self.stream_id} | {decision.state.value.upper()} hits={decision.window_hits}/{self.gate.n_of_m_window}"
        if decision.alert_active:
            label += f" ({decision.confidence:.2f})"
        color = (0, 0, 255) if decision.alert_active else (0, 200, 0)
        cv2.putText(
            annotated,
            label,
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2,
        )

        event_time = self.info.last_event
        if decision.alert_active and not self._was_active:
            event_time = datetime.now().strftime("%H:%M:%S")
            if self.on_alert is not None:
                self.on_alert(
                    AlertEventSchema(
                        stream_id=self.stream_id,
                        frame_index=frame_idx,
                        timestamp_sec=round(ts_sec, 2),
                        state=decision.state,
                        active_class=decision.active_class,
                        confidence=decision.confidence,
                        alarm_duration_sec=self.alarm_duration_sec,
                        reason=decision.reason,
                    )
                )
        self._was_active = decision.alert_active

        with self._lock:
            self.info = self.info.model_copy(
                update={
                    "status": "LIVE",
                    "state": decision.state,
                    "alert_active": decision.alert_active,
                    "active_class": decision.active_class,
                    "confidence": round(decision.confidence, 4),
                    "window_hits": decision.window_hits,
                    "inference_latency_ms": latency_ms,
                    "last_event": event_time,
                }
            )
        return annotated
