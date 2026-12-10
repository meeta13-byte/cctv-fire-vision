# cctv-fire-vision

Video-only early fire and smoke detection for CCTV streams. YOLO11s finds candidate fire/smoke boxes; a deterministic **3-of-5 persistence gate** removes single-frame flickers before an alert is raised.

![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11s-00b4d8)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)
![React](https://img.shields.io/badge/React-19-61dafb)
![Status](https://img.shields.io/badge/status-Phase%201%20scaffold-yellow)

> **Current status: Phase 1 scaffold.** The standalone CLI detector runs end-to-end with a trained checkpoint. The backend exposes the full API contract with score-driven inference; the spatial detector wrapper, frame extractor, optical-flow prior, ConvLSTM integration, and ONNX/TensorRT export are Phase 2 stubs. The React dashboard currently renders mock data.

---

## Why

Most fire alarms trigger on flame, which can be minutes after smoke appears. A camera can often see the plume first, but raw per-frame detectors also fire on steam, dust, glare, and compression noise. This project pairs spatial detection with a short temporal confirmation step so a single bad frame cannot raise an alert.

The system reports **what the camera observes** — class, confidence, time, and a snapshot. It does not claim to measure fire intensity or decide whether a fire is controllable.

---

## What works today

| Area | Current behavior |
|---|---|
| **CLI detector** | `scripts/detect_video.py` runs `models/best.pt` on a video file or webcam at 3 FPS (default), 640 px input. Draws YOLO boxes, overlays the gate state, saves a snapshot on the rising edge of an alert, and can write an annotated MP4. |
| **Temporal gate** | `PersistenceGate` confirms after **3 positive samples in the last 5**. Fire threshold `0.55`, smoke threshold `0.50`, hysteresis `0.10`, cooldown `6` frames. |
| **Backend API** | FastAPI service with per-`stream_id` gates: window inference, alert history, metrics summary, stream reset, and a WebSocket event loop. |
| **Dashboard** | React 19 + TypeScript + Vite monitoring UI (`frontend/my-app`) with camera grid, alert list, and metric cards. Data is mocked in the component today. |
| **Config** | One YAML file (`shared/configs/config.yaml`) for sampling, model, gate, physics, evaluation, and deployment settings. |
| **Tests** | 15 pytest tests covering the gate, metrics, and API contract. |

### Phase 2 stubs

These modules have interfaces and tests but raise `NotImplementedError` or are not wired into the running service yet:

- `model/detectors/spatial_detector.py` — Ultralytics wrapper / P3–P4 feature hooks.
- `model/data/frame_extractor.py` — video decode and frame sampling.
- `model/physics/optical_flow.py` — ROI-restricted Farnebäck kinematics.
- `model/deploy/export.py` — ONNX / TensorRT export.
- ConvLSTM training and integration (`model/temporal/temporal_convlstm.py` is implemented as a PyTorch module but not connected to the API).
- Backend `frames_b64` decoding: the request schema accepts frames, but Phase 1 inference is score-driven.

---

## How it works

### Working CLI path

```text
video file / webcam / RTSP
  -> sample at 3 FPS (default)
  -> YOLO11s (models/best.pt), 640 px
  -> keep max fire and smoke confidence per frame
  -> PersistenceGate: 3 hits in the last 5 samples
  -> alert state + snapshot + annotated video
```

The gate is deliberately simple and deterministic: a single high-confidence frame is not enough, and a confirmed alert holds through a short cooldown instead of flickering off immediately.

### API path (Phase 1 scaffold)

```text
client sends fire_score / smoke_score (or frames)
  -> StreamManager keeps one PersistenceGate per stream_id
  -> gate decision + spatial/temporal/physics response
  -> in-memory alert history, metrics summary, WebSocket stream
```

The backend does not run YOLO yet; it exercises the same decision logic with caller-supplied scores.

---

## Tech stack

| Layer | Choice |
|---|---|
| Detection | Ultralytics YOLO11s, PyTorch 2.x, OpenCV |
| Temporal model | 2-layer ConvLSTM (64 hidden channels, 3×3 kernel) |
| Decision logic | Deterministic N-of-M `PersistenceGate` (3-of-5) |
| Backend | FastAPI, Uvicorn, Pydantic v2 |
| Frontend | React 19, TypeScript, Vite |
| Config / eval | PyYAML, NumPy, pandas, scikit-learn |
| Containers | CUDA runtime Dockerfile + CPU-only Dockerfile |

---

## Model checkpoint

The trained weights are **not committed** to the repository (`*.pt` is ignored). Download the public release asset:

```bash
mkdir -p models
curl -L -o models/best.pt \
  https://github.com/meeta13-byte/cctv-fire-vision/releases/download/model-v1/best.pt

# Optional integrity check
shasum -a 256 models/best.pt
```

Expected SHA-256:

```text
19c14729a8230742242b36332656017c0f1717a2f61d2328246a35f22197d6e3
```

The checkpoint is a YOLO11s model with two classes: `fire` and `smoke`. It was trained on the public **D-Fire** dataset. Dataset setup and licensing notes are in [docs/DATA_GUIDE.md](docs/DATA_GUIDE.md).

---

## Repository layout

```text
cctv-fire-vision/
├── backend/
│   ├── api/                  # FastAPI app, routes, schemas, StreamManager
│   └── decision/             # AlertState + PersistenceGate
├── model/
│   ├── data/                 # FrameExtractor (stub), SlidingWindowDataset
│   ├── detectors/            # SpatialDetector (stub)
│   ├── temporal/             # TemporalConvLSTM
│   ├── physics/              # OpticalFlowAnalyzer (stub)
│   ├── eval/                 # Precision/recall/F1, TTD, FAH + Poisson CI
│   ├── deploy/               # ONNX / TensorRT export (stub)
│   └── utils/                # Logging and deterministic seeding
├── frontend/
│   ├── my-app/               # React + TypeScript + Vite dashboard
│   └── src/                  # Placeholder dirs for shared frontend modules
├── scripts/
│   └── detect_video.py       # Standalone YOLO + gate CLI
├── shared/
│   ├── configs/config.yaml   # Single source of truth for settings
│   └── contracts/openapi.json
├── data/                     # Raw, processed, cached features & manifests
├── tests/                    # pytest suite
├── docs/                     # Design, data, pipeline, and output docs
├── Dockerfile                # CUDA runtime image
├── Dockerfile.cpu            # CPU-only image
├── docker-compose.yml
├── run_eval.py               # Config validation / evaluation entrypoint
├── RUN_GUIDE.md              # Step-by-step Windows run guide
└── AGENTS.md                 # Contributor and AI-agent rules
```

---

## Getting started

### Prerequisites

- Python **3.11**
- Node.js + npm for the dashboard
- Optional: NVIDIA GPU with a CUDA-enabled PyTorch build
- Optional: Docker Desktop for containerized runs

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/meeta13-byte/cctv-fire-vision.git
cd cctv-fire-vision

python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .\.venv\Scripts\Activate.ps1     # Windows PowerShell
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For CUDA, install the matching PyTorch build first so pip does not select CPU-only wheels:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

> `tests/test_api.py` uses FastAPI's `TestClient`, which needs `httpx`. If your environment does not already have it, run `pip install httpx`.

### 3. Download the checkpoint

```bash
mkdir -p models
curl -L -o models/best.pt \
  https://github.com/meeta13-byte/cctv-fire-vision/releases/download/model-v1/best.pt
```

### 4. Validate the configuration

```bash
python run_eval.py --config shared/configs/config.yaml --dry-run
```

Expected output ends with:

```text
Dry-run complete. Configuration is valid.
```

### 5. Run the CLI detector

Webcam:

```bash
python scripts/detect_video.py --source 0 --show
```

Video file:

```bash
python scripts/detect_video.py \
  --source path/to/clip.mp4 \
  --save-video outputs/demo.mp4
```

Useful flags:

| Flag | Meaning |
|---|---|
| `--conf` | YOLO confidence threshold (default `0.35`) |
| `--sample-fps` | Frames sampled per second (default `3.0`) |
| `--img-size` | Inference size (default `640`) |
| `--model` | Checkpoint path (default `models/best.pt`) |
| `--show` | Display an annotated window |
| `--save-video` | Write an annotated MP4 |
| `--out-dir` | Snapshot directory (default `outputs/alerts`) |

Snapshots are written to `outputs/alerts/` when an alert first becomes active. `outputs/` is gitignored.

> If `--show` fails with an OpenCV GUI error, the environment has the headless wheel. Install the GUI build with `pip install opencv-python` (the detector itself works without `--show`).

### 6. Run the backend

```bash
python -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000 --reload
```

- Swagger UI: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>

Run with mock mode forced:

```bash
MOCK_MODE=1 python -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000 --reload
```

> Mode is reported by `/health`. In Phase 1 the inference path is score-driven either way; `live` is reported when both `outputs/weights/yolo11s_fire_smoke.pt` and `outputs/weights/convlstm_64ch.pt` exist, but those checkpoints are not loaded by the service yet.

### 7. Run the dashboard

In a second terminal:

```bash
npm --prefix frontend/my-app install
npm --prefix frontend/my-app run dev
```

Open <http://localhost:5173>. The UI currently uses mock camera and alert data.

### 8. Run the tests

```bash
python -m pytest -q
```

Expected:

```text
15 passed
```

### 9. Docker

CPU-only:

```bash
docker build -f Dockerfile.cpu -t cctv-fire-vision:cpu .
docker run --rm cctv-fire-vision:cpu pytest -v
```

GPU backend:

```bash
docker build --pull=false -t cctv-fire-vision:phase1 .
docker compose up
```

The default container command validates the config; Compose starts the FastAPI service on port `8000`. The CLI detector is not copied into the image — run it from the host.

---

## Configuration

All runtime settings live in [`shared/configs/config.yaml`](shared/configs/config.yaml). Do not duplicate thresholds in code.

| Section | Controls |
|---|---|
| `data` | Sample rate, image size, window size and stride, class order |
| `spatial_detector` | YOLO weights, confidence/IoU thresholds, feature layers |
| `temporal_model` | ConvLSTM channels, kernel, layers, classes |
| `physics` | Optical-flow method and emergence thresholds |
| `decision_gate` | Fire/smoke thresholds, N-of-M, cooldown, hysteresis |
| `evaluation` | IoU threshold, target recall, Poisson CI alpha, TTD window |
| `deploy` | ONNX opset, dynamic axes, FP16 |

Environment variable:

| Variable | Effect |
|---|---|
| `MOCK_MODE=1` | Force the backend to report `mock` mode |

---

## API quick reference

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Status, CUDA availability, mode, active stream count |
| `POST` | `/api/v1/infer/window` | Run one window through the per-stream gate |
| `GET` | `/api/v1/alerts` | List confirmed alerts (`stream_id`, `state` filters) |
| `GET` | `/api/v1/metrics/summary` | Metrics summary; reads `outputs/eval_summary.json` if present |
| `POST` | `/api/v1/streams/{stream_id}/reset` | Reset that stream's gate |
| `WS` | `/api/v1/streams/{stream_id}/events` | Bidirectional per-window inference stream |

Example — send three smoke windows to confirm an alert:

```bash
for i in 1 2 3; do
  curl -s -X POST http://127.0.0.1:8000/api/v1/infer/window \
    -H 'content-type: application/json' \
    -d "{\"stream_id\":\"cam-01\",\"window_index\":$i,\"frame_index\":$i,\"timestamp_sec\":$i,\"fire_score\":0.05,\"smoke_score\":0.82,\"physics_consistent\":true}"
  echo
done
```

The third response reaches `decision.state: "smoke"` and `alert_active: true`. See `shared/contracts/openapi.json` for the full schema.

---

## Alert states

| State | Meaning |
|---|---|
| `fire` | Fire threshold met in at least 3 of the last 5 samples |
| `smoke` | Smoke threshold met in at least 3 of the last 5 samples |
| `uncertain` | Reserved for Phase 2 uncertainty routing; never alerts in Phase 1 |
| `no_event` | No confirmed event |

A confirmed state holds for the cooldown period (6 frames by default) before returning to `no_event`; hysteresis lowers the threshold slightly while an alert is active.

---

## Known limitations

- The checkpoint is trained on D-Fire (mostly outdoor/industrial scenes). Indoor steam, vape, cigarette smoke, toast, and screen glare can still produce false positives; validate on your own normal-room clips.
- The CLI gate samples frames at 3 FPS, so very fast events can fall between samples.
- The backend is a Phase 1 scaffold: it does not decode `frames_b64` or run the YOLO/ConvLSTM pipeline yet.
- Alert history is in memory and resets when the service restarts.
- `GET /api/v1/metrics/summary` returns zeroed metrics until `outputs/eval_summary.json` exists.

---

## Documentation

- [RUN_GUIDE.md](RUN_GUIDE.md) — Windows setup and run walkthrough
- [docs/TECHNICAL_GUIDE.md](docs/TECHNICAL_GUIDE.md) — file-by-file reference
- [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md) — edge/cloud topology and event storage
- [docs/PIPELINES.md](docs/PIPELINES.md) — detection, training, and evaluation pipelines
- [docs/DATA_GUIDE.md](docs/DATA_GUIDE.md) — D-Fire download, labeling, and test clips
- [docs/FINAL_OUTPUT.md](docs/FINAL_OUTPUT.md) — what an alert and demo output should contain
- [AGENTS.md](AGENTS.md) — repository boundaries and contribution rules

---

## Contributing

Read [AGENTS.md](AGENTS.md) before changing code. Keep `shared/configs/config.yaml` as the single source of truth, import `AlertState` from `backend/decision/state.py`, and update `docs/TECHNICAL_GUIDE.md` when files move. Run the config check and test suite before opening a pull request.
