"""Minimal Pipeline B: best.pt on a video/webcam with smoke risk tiers.

Usage (from repo root):
    python3 scripts/detect_video.py --source sample.mp4 --save-video outputs/demo.mp4
    python3 scripts/detect_video.py --source 0 --show --suppress-near-person
"""

import argparse
import json
import os
import sys
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow imports from the project root
from backend.decision.persistence_gate import PersistenceGate
from backend.decision.smoke_risk import TIER_RANK, SmokeRiskTracker
from backend.decision.state import AlertState, FrameEvidence


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="video path or 0 for webcam")
    p.add_argument("--model", default="models/best.pt")
    p.add_argument("--camera-id", default="cam0")
    p.add_argument("--conf", type=float, default=0.35, help="detector confidence")
    p.add_argument("--sample-fps", type=float, default=3.0)
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--alert-tier", default="escalate",
                   choices=["low", "investigate", "escalate", "fire"],
                   help="minimum tier that raises an alarm")
    p.add_argument("--json-out", default=None, help="append JSONL event records here")
    p.add_argument("--suppress-near-person", action="store_true",
                   help="flag smoke overlapping a person as suppressed (vape/cigarette)")
    p.add_argument("--person-model", default="yolo11n.pt")
    p.add_argument("--show", action="store_true")
    p.add_argument("--save-video", default=None)
    p.add_argument("--out-dir", default="outputs/alerts")
    p.add_argument("--config", default="shared/configs/config.yaml")
    p.add_argument("--alarm-duration", type=int, default=None, help="Override alarm duration in seconds")
    p.add_argument("--webhook-url", default=None, help="Optional ntfy/webhook URL for mobile alerts")
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args()


def _box(box) -> list:
    return [float(v) for v in box.xyxy[0].tolist()]


def _area(box: list) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _overlaps(a: list, b: list, pad: float = 0.2) -> bool:
    w, h = b[2] - b[0], b[3] - b[1]
    b = [b[0] - pad * w, b[1] - pad * h, b[2] + pad * w, b[3] + pad * h]
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def _resolve_alarm_settings(args: argparse.Namespace) -> tuple[int, str | None]:
    """Load alarm duration (default 120s, prototype 5s) and webhook URL from config/CLI."""
    cfg: dict = {}
    cfg_path = Path(args.config)
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
            if isinstance(loaded, dict):
                cfg = loaded.get("alarm", {})

    if args.alarm_duration is not None:
        duration_sec = args.alarm_duration
    elif cfg.get("use_prototype_duration", False):
        duration_sec = int(cfg.get("prototype_duration_sec", 5))
    else:
        duration_sec = int(cfg.get("default_duration_sec", 120))

    webhook = args.webhook_url or os.getenv("ALERT_WEBHOOK_URL", "").strip() or cfg.get("webhook_url")
    return duration_sec, webhook


def _send_webhook_alert(webhook_url: str | None, message: str) -> None:
    """Dispatch a non-blocking HTTP POST alert to a mobile webhook (e.g. ntfy.sh)."""
    if not webhook_url:
        return

    def _post() -> None:
        try:
            req = urllib.request.Request(
                webhook_url,
                data=message.encode("utf-8"),
                headers={"Title": "CCTV Fire/Smoke Alert", "Priority": "urgent"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=3)
        except Exception:
            pass

    threading.Thread(target=_post, daemon=True).start()


def main() -> None:
    args = parse_args()
    alarm_duration_sec, webhook_url = _resolve_alarm_settings(args)
    # Convert numeric string (e.g. "0") to webcam device index for OpenCV.
    source = int(args.source) if args.source.isdigit() else args.source

    model = YOLO(args.model)
    person_model = YOLO(args.person_model) if args.suppress_near_person else None
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"cannot open source: {args.source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / args.sample_fps))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alert_rank = TIER_RANK[args.alert_tier]

    writer = None
    gate = PersistenceGate()  # 3-of-5, fire 0.55 / smoke 0.50
    tracker = SmokeRiskTracker()
    reported_tier = None
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step:
            frame_idx += 1
            continue
        if args.max_frames and frame_idx >= args.max_frames:
            break

        ts = frame_idx / src_fps
        result = model.predict(
            frame, conf=args.conf, imgsz=args.img_size, device=args.device, verbose=False
        )[0]

        fire = smoke = 0.0
        fire_box = smoke_box = None
        for box in result.boxes:
            name = result.names[int(box.cls)]
            conf = float(box.conf)
            if name == "fire" and conf > fire:
                fire, fire_box = conf, _box(box)
            elif name == "smoke" and conf > smoke:
                smoke, smoke_box = conf, _box(box)
        smoke_area = _area(smoke_box) if smoke_box else 0.0

        near_person = False
        if person_model is not None and smoke_box is not None:
            persons = person_model.predict(
                frame, conf=0.35, imgsz=args.img_size, device=args.device, verbose=False
            )[0]
            for pbox in persons.boxes:
                if persons.names[int(pbox.cls)] == "person" and _overlaps(smoke_box, _box(pbox)):
                    near_person = True
                    break

        decision = gate.update(FrameEvidence(frame_idx, ts, fire, smoke))
        risk = tracker.update(
            ts,
            smoke_area,
            fire_active=decision.state == AlertState.FIRE,
            near_person=near_person,
        )

        annotated = result.plot()
        label = (
            f"{decision.state.value} {risk.tier} {risk.duration_s:.1f}s "
            f"x{risk.area_ratio:.2f} hits={decision.window_hits}/5"
        )
        cv2.putText(annotated, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        if not decision.alert_active:
            reported_tier = None
        elif (
            risk.tier != reported_tier
            and TIER_RANK[risk.tier] >= TIER_RANK["investigate"]
        ):
            reported_tier = risk.tier
            alarm = TIER_RANK[risk.tier] >= alert_rank
            name = f"{args.camera_id}_{int(ts * 1000):08d}_{risk.tier}.jpg"
            snapshot = out_dir / name
            cv2.imwrite(str(snapshot), annotated)
            message = (
                f"EVENT t={ts:7.2f}s tier={risk.tier} alarm={alarm} "
                f"class={decision.active_class} conf={decision.confidence:.2f} "
                f"dur={risk.duration_s:.1f}s x{risk.area_ratio:.2f} snapshot={snapshot}"
            )
            print(message, flush=True)
            if alarm:
                _send_webhook_alert(webhook_url, f"{message} alarm_duration={alarm_duration_sec}s")
            if args.json_out:
                bbox = fire_box if risk.tier == "fire" and fire_box else smoke_box
                h, w = frame.shape[:2]
                record = {
                    "camera_id": args.camera_id,
                    "detected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "video_ts": round(ts, 2),
                    "tier": risk.tier,
                    "alarm": alarm,
                    "class": decision.active_class,
                    "confidence": round(decision.confidence, 3),
                    "bbox": [round(v, 1) for v in bbox] if bbox else None,
                    "frame_width": w,
                    "frame_height": h,
                    "duration_s": round(risk.duration_s, 1),
                    "area_ratio": round(risk.area_ratio, 2),
                    "reason": risk.reason,
                    "snapshot": str(snapshot),
                }
                with open(args.json_out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

        if args.save_video:
            if writer is None:
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), args.sample_fps, (w, h)
                )
            writer.write(annotated)

        if args.show:
            cv2.imshow("detect", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
