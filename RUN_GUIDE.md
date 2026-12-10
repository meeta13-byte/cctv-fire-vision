# Run Guide — `cctv-fire-vision`

Step-by-step guide to set up, run, and verify the entire project (Backend, Frontend, Model CLI, Tests, and Docker) smoothly on Windows PowerShell.

---

## 1. Prerequisites

- **Python 3.11** (for `.venv`)
- **Node.js & npm** (for `frontend/my-app`)
- **NVIDIA GPU + Driver** (for CUDA acceleration; CPU fallback is supported for tests and `Dockerfile.cpu`)
- **Docker Desktop** *(optional, for containerized runs)*

---

## 2. One-Time Environment Setup

### 2.1 Python Virtual Environment (`.venv`)
```powershell
# Create virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install CUDA-enabled PyTorch 2.x first (prevents CPU-only PyTorch from PyPI)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install all project & backend dependencies
pip install -r requirements.txt
```

> **Tip:** If PowerShell blocks `Activate.ps1`, run once:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### 2.2 Frontend Dependencies
```powershell
npm --prefix frontend\my-app install
```

---

## 3. Run the Full Application Locally (Backend + Frontend)

Open **two terminals** at the repository root (`cctv-fire-vision/`):

### Terminal 1 — FastAPI Backend (Port `8000`)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000 --reload
```
- **Swagger UI / Docs:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/health

### Terminal 2 — React + Vite Frontend (Port `5173`)
```powershell
npm --prefix frontend\my-app run dev -- --port 5173
```
- **Dashboard UI:** http://localhost:5173/

*(By default, the backend starts in `mock` mode using the real `PersistenceGate` until trained weights are placed at `outputs/weights/yolo11s_fire_smoke.pt` and `outputs/weights/convlstm_64ch.pt`.)*

---

## 4. Run CLI Tools & Verification

### 4.1 Validate Config & Pipeline Entrypoint
```powershell
.\.venv\Scripts\python.exe run_eval.py --config shared/configs/config.yaml --dry-run
```

### 4.2 Run Standalone Video / Real-Time Camera Detection

- **Video File (`.mp4`):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/detect_video.py --source path\to\video.mp4 --model outputs/weights/yolo11s_fire_smoke.pt --save-video outputs\demo.mp4
  ```

- **Laptop Webcam (`--source 0`, press `q` to quit):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/detect_video.py --source 0 --model outputs/weights/yolo11s_fire_smoke.pt --show
  ```

- **IP CCTV Camera (RTSP Stream):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/detect_video.py --source "rtsp://user:pass@<camera-ip>:554/stream1" --model outputs/weights/yolo11s_fire_smoke.pt --show
  ```

- **Android Mobile Phone Camera:**
  Android phones connect over USB as `WPD` (MTP storage) by default rather than a UVC camera. To stream your phone camera into `detect_video.py`:
  1. **USB Webcam (Iriun Webcam / DroidCam):** Install the app on your phone + Windows client so it registers as camera index `1`:
     ```powershell
     .\.venv\Scripts\python.exe scripts/detect_video.py --source 1 --model outputs/weights/yolo11s_fire_smoke.pt --show
     ```
  2. **Direct HTTP Stream (IP Webcam app — no PC driver required):** Start the server on your phone and pass its stream URL:
     ```powershell
     .\.venv\Scripts\python.exe scripts/detect_video.py --source "http://<phone-ip>:8080/video" --model outputs/weights/yolo11s_fire_smoke.pt --show
     ```

### 4.3 Run Automated Tests
```powershell
# Backend, Decision Gate, and Evaluation Metrics tests (15 tests)
.\.venv\Scripts\python.exe -m pytest -v

# Frontend TypeScript & production build check
npm --prefix frontend\my-app run build
```

---

## 5. Run with Docker

Make sure **Docker Desktop** is running first.

### GPU Container (`Dockerfile` + `docker-compose.yml`)
```powershell
# Build image
docker build --pull=false -t cctv-fire-vision:phase1 .

# Start backend service with GPU + mounted ./shared, ./data, ./outputs
docker compose up

# Run tests inside container
docker run --rm cctv-fire-vision:phase1 pytest -v
```

### CPU-Only Container (`Dockerfile.cpu`)
```powershell
docker build -f Dockerfile.cpu -t cctv-fire-vision:cpu .
docker run --rm cctv-fire-vision:cpu pytest -v
```

---

## 6. Quick Troubleshooting

- **`git push` says `no upstream branch`:** Run `git push -u origin <your-branch>` once.
- **Large `torch` download times out with `pip`:** Use `uv pip install` (`uv pip install --python .\.venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124`).
- **Docker `x509: certificate signed by unknown authority` on `docker build`:** Pull the base image first (`docker pull pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`), then build with `docker build --pull=false -t cctv-fire-vision:phase1 .`.
