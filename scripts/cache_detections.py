"""Run the detector once on a video and save raw detections to outputs/_cache/<video>_<model>.npz.

Lets the tracking / counting / evaluation steps be re-run in seconds without the model.

Usage:
    python scripts/cache_detections.py --source data/mot17-04.mp4 --model yolov8n.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.detector import Detector  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--device", default="auto")
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()

    cfg = load_config(args.config)
    cfg["model"].update(name=args.model, device=args.device, imgsz=args.imgsz)
    source = resolve_path(args.source)
    if not source.exists():
        sys.exit(f"Video not found: {source}")
    detector = Detector.from_config(cfg)
    detector.warmup()

    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    rows, ms, n = [], [], 0
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        d = detector(frame)
        ms.append(detector.last_inference_ms)
        if len(d):
            rows.append(np.column_stack([np.full(len(d), n), d.xyxy, d.confidence, d.class_id]))
        n += 1
        if n % 100 == 0:
            print(f"{source.stem}: {n} frames, {(time.perf_counter() - t0) / n * 1000:.0f} ms/frame", flush=True)
    cap.release()
    if n == 0:
        sys.exit("No frame processed.")

    out = resolve_path("outputs/_cache") / f"{source.stem}_{detector.name}_{args.imgsz}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, rows=np.concatenate(rows) if rows else np.empty((0, 7)), frames=n, fps=fps,
                        size=size, imgsz=args.imgsz, conf=detector.conf, inference_ms=np.mean(ms),
                        device=detector.device)
    print(f"Saved {out} ({n} frames, mean inference {np.mean(ms):.0f} ms)")


if __name__ == "__main__":
    main()
