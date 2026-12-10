# Backend, Frontend & Model Output Specification

**Project:** `cctv-fire-vision` (PyTorch 2.x + Ultralytics YOLO11s)  
**Purpose:** Define exact model output shapes, backend API contracts, and frontend UI specifications so model training (Member 2), decision/eval ops (Member 3), and service/UI development can proceed in parallel without schema mismatches.

---

## 1. Model & Pipeline Result Shapes (ML Engine Contract)

Every stage in `model/` and `backend/` produces a strictly typed output that feeds the next stage and serializes cleanly to JSON for the backend API.

### 1.1 Stage-by-Stage Tensor & Data Shapes

> **Supported Video Sources:** OpenCV (`cv2.VideoCapture`) accepts recorded `.mp4` files, **RTSP** IP CCTV streams (`rtsp://...`), local/USB webcams (`0`, or `1` via Iriun/DroidCam for Android USB), and **HTTP** phone camera streams (`http://<phone-ip>:8080/video`).

| Stage | Module | Input Shape / Type | Output Shape / Type | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **1. Frame Sampling** | `model/data/frame_extractor.py` | Video stream (`2–3 FPS`) | `ExtractedFrame` + RGB `(640, 640, 3)` | `sample_fps: 2.0`, `image_size: [640, 640]` |
| **2. Sliding Window** | `model/data/sliding_window.py` | Ordered frame indices | `TemporalWindow` (`T = 8`, `stride = 2`) | Clip tensor `(B, 8, 3, 640, 640)` |
| **3. Spatial Detector** | `model/detectors/spatial_detector.py` | Frame `(640, 640, 3)` | `List[SpatialDetection]` + `P3`/`P4` maps | `P3` stride-8 `(B, C, 80, 80)`, `P4` stride-16 `(B, C, 40, 40)` |
| **4. Temporal Head** | `model/temporal/temporal_convlstm.py` | Cached features `(B, 8, 256, H, W)` | Logits `(B, 3)` → Probs `[p_no_event, p_fire, p_smoke]` | 2-layer ConvLSTM (`hidden_channels: 64`, `3×3`) |
| **5. Emergence Physics** | `model/physics/optical_flow.py` | `(prev_frame, curr_frame, roi_box)` | `BuoyancyPriorResult` | Farnebäck flow: `mean_vy < 0`, `d(Area)/dt`, edge degradation |
| **6. Persistence Gate** | `backend/decision/persistence_gate.py` | `FrameEvidence` | `GateDecision` | Deterministic `3-of-5` window check over 4-value `AlertState` |

### 1.2 Canonical JSON Output Schema (Per-Window Inference Result)

This is the unified payload produced by the detection engine and consumed by both the **Backend** and **Frontend**:

```json
{
  "stream_id": "cam_corridor_01",
  "window_index": 42,
  "frame_index": 84,
  "timestamp_sec": 42.0,
  "inference_latency_ms": 34.8,
  "spatial_detections": [
    {
      "class_id": 1,
      "class_name": "smoke",
      "confidence": 0.78,
      "bbox_xyxy": [210.5, 145.0, 312.0, 268.4]
    }
  ],
  "temporal_scores": {
    "no_event": 0.09,
    "fire": 0.12,
    "smoke": 0.79,
    "sigma": null
  },
  "physics": {
    "mean_vy": -1.42,
    "area_growth_rate": 0.085,
    "edge_gradient_degradation": 0.21,
    "mean_magnitude": 1.65,
    "is_consistent": true
  },
  "decision": {
    "state": "smoke",
    "alert_active": true,
    "active_class": "smoke",
    "confidence": 0.79,
    "window_hits": 3,
    "window_size": 5,
    "cooldown_remaining": 6,
    "reason": "smoke_threshold_met"
  }
}
```

> **Phase 2 Forward Compatibility:** `temporal_scores.sigma` is `null` in Phase 1 and `decision.state` supports `"uncertain"` (`AlertState.UNCERTAIN`, reserved log-only in Phase 1) so Phase 2 uncertainty quantification plugs in without breaking API or UI schemas.

---

## 2. Backend Development Specification (Phase 2 Service Layer)

The backend wraps the `model/` and `backend/decision/` detection engine as a **FastAPI** service inside the existing Docker container (`cctv-fire-vision:phase1`).

### 2.1 Suggested Backend Layout

```text
backend/
└── api/
    ├── __init__.py
    ├── app.py           # FastAPI app, lifespan model loading (YOLO11s + ConvLSTM)
    ├── schemas.py       # Pydantic models matching Section 1.2 JSON contracts
    └── routes.py        # REST + WebSocket endpoints
```

### 2.2 Core Endpoints

| Method & Path | Purpose | Request / Response |
| :--- | :--- | :--- |
| `GET /health` | Container & GPU readiness check | `{ "status": "ok", "cuda": true, "model": "yolo11s+convlstm" }` |
| `POST /api/v1/infer/window` | Run inference on an 8-frame clip/window | Input: `stream_id` + 8 frames → Output: Section 1.2 JSON |
| `WS /api/v1/streams/{stream_id}/events` | Live frame-by-frame / window-by-window alert stream | Pushes Section 1.2 JSON on every stride (`2` frames) |
| `GET /api/v1/alerts` | Query persisted `FIRE` / `SMOKE` alert events | Filter by `stream_id`, `state`, `start_ts`, `end_ts` |
| `GET /api/v1/metrics/summary` | Return evaluation & runtime telemetry | `precision`, `recall`, `f1`, `ttd_sec`, `fah_per_hour`, `fah_ci_95`, `latency_ms` |
| `POST /api/v1/streams/{stream_id}/reset` | Reset `PersistenceGate` state between videos | Calls `PersistenceGate.reset()` |

### 2.3 Backend Engineering Rules
1. **Single Config Source:** Load thresholds (`fire_threshold`, `smoke_threshold`, `n_of_m_required`, `n_of_m_window`, `cooldown_frames`) exclusively from `shared/configs/config.yaml`.
2. **State Isolation:** Maintain one `PersistenceGate` instance per `stream_id` so multi-camera streams never share window history.
3. **Latency Separation:** Always report `inference_latency_ms` (`< 80 ms/window` target) separately from `ttd_sec` (`3–6 s` video emergence-to-alert delay).

---

## 3. Frontend Development Specification (Monitoring Dashboard)

The frontend is a lightweight web dashboard (React/Vite or Streamlit) consuming the backend REST & WebSocket endpoints.

### 3.1 Core UI Views & Components

1. **Live Camera & Detection Canvas**
   - Displays the video feed / sampled frame with SVG/Canvas bounding boxes from `spatial_detections[].bbox_xyxy`.
   - Color-codes boxes by `class_name` (`fire` = red/orange, `smoke` = amber/slate) with confidence labels.
2. **Persistence Gate Status Panel**
   - **State Badge:** `NO_EVENT` (green), `SMOKE` (amber/red alert), `FIRE` (red alert), `UNCERTAIN` (gray log-only).
   - **N-of-M Progress Bar:** Visualizes `window_hits / 5` (triggers at `3/5`) and `cooldown_remaining`.
3. **Emergence Physics Readout**
   - Displays `mean_vy` (upward plume indicator when `< 0`), `area_growth_rate`, and `is_consistent` badge.
4. **Alert Timeline & TTD Log**
   - Chronological event table showing `timestamp_sec`, `stream_id`, `active_class`, `confidence`, and `ttd_sec`.
5. **Evaluation & Latency Telemetry Card**
   - Shows `mAP@50`, `Precision`, `Recall`, `F1`, `FAH/hour` with **95% Poisson CI** (`[ci_low, ci_high]`), and per-window `inference_latency_ms`.

---

## 4. Model Training Handoff Checklist (For Member 2)

When Member 2 finishes training **YOLO11s** (`P1-B`) and **TemporalConvLSTM** (`P1-C`), drop artifacts into the mounted directories so the backend picks them up cleanly:

- **YOLO11s checkpoint:** `outputs/weights/yolo11s_fire_smoke.pt` (2 classes: `0: fire`, `1: smoke`)
- **ConvLSTM checkpoint:** `outputs/weights/convlstm_64ch.pt` (`in_channels: 256`, `hidden_channels: 64`, `num_layers: 2`, `num_classes: 3`)
- **Feature cache:** `data/feature_cache/` (`.pt` / `.npy` tensors shaped `(T=8, 256, H, W)`)
- **Evaluation report:** `outputs/eval_summary.json` (containing `BinaryMetrics`, `TTD`, and `FAH` + `95% Poisson CI`)
