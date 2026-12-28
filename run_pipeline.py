"""Headless pipeline: video + config.yaml -> annotated video, SQLite event log, JSON metrics.

Runs on CPU locally or on GPU (Colab / Kaggle). All outputs of one run go to
``<output_dir>/<video>_<model>/``:
    annotated.mp4   H.264 video with boxes, IDs, trajectories, line, zones, counters, alerts
    events.db       SQLite: runs, events (line crossings, zone entries), alerts
    metrics.json    speed (FPS) and final counts

Usage:
    python run_pipeline.py --source data/pex1.mp4 --model yolov8n.pt
    python run_pipeline.py --source data/pex1.mp4 --max-frames 50          # RT-DETR (config default)
    python run_pipeline.py --source data/MOT17-04.mp4 --device cuda:0 --imgsz 640
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2

from src.config import config_path_for, load_config, resolve_path
from src.database import EventDB
from src.detector import Detector
from src.pipeline import SurveillancePipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detection + tracking + counting + alerts on a video")
    p.add_argument("--config", help="default: configs/<video name>.yaml if it exists, else config.yaml")
    p.add_argument("--source", help="input video (overrides config)")
    p.add_argument("--output-dir", help="parent folder for results (default from config)")
    p.add_argument("--model", help="weights name, e.g. rtdetr-l.pt or yolov8n.pt")
    p.add_argument("--device", help="auto, cpu or cuda:0")
    p.add_argument("--imgsz", type=int, help="inference image size, e.g. 640")
    p.add_argument("--max-frames", type=int, help="stop after N frames")
    p.add_argument("--resize-width", type=int, help="resize frames to this width (faster)")
    p.add_argument("--show", action="store_true", help="display frames in a window (q to quit)")
    return p.parse_args()


def to_h264(src: Path, dst: Path) -> bool:
    """Re-encode to H.264 so browsers / Streamlit can play the video. Returns success."""
    if not shutil.which("ffmpeg"):
        return False
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast", "-movflags", "+faststart", str(dst)]
    return subprocess.run(cmd).returncode == 0


def main() -> None:
    args = parse_args()
    args.config = args.config or (config_path_for(args.source) if args.source else "config.yaml")
    print(f"Config : {args.config}")
    cfg = load_config(args.config)
    for key, val in (("name", args.model), ("device", args.device), ("imgsz", args.imgsz)):
        if val:
            cfg["model"][key] = val

    source = resolve_path(args.source or cfg["video"]["source"])
    if not source.exists():
        sys.exit(f"Video not found: {source}")
    max_frames = args.max_frames or cfg["video"].get("max_frames")
    resize_width = args.resize_width or cfg["video"].get("resize_width")

    cap = cv2.VideoCapture(str(source))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if resize_width and resize_width < w:
        h, w = int(h * resize_width / w), resize_width
    n_target = min(total, max_frames) if max_frames else total

    detector = Detector.from_config(cfg)
    run_dir = resolve_path(args.output_dir or cfg["video"].get("output_dir", "outputs")) / \
        f"{source.stem}_{detector.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    video_out, db_path, metrics_path = run_dir / "annotated.mp4", run_dir / "events.db", run_dir / "metrics.json"
    db_path.unlink(missing_ok=True)  # one database per run folder

    print(f"Input  : {source.name} {w}x{h} @ {fps_in:.2f} fps, {n_target} frames to process")
    print(f"Model  : {detector.name} ({'RT-DETR' if detector.is_rtdetr else 'YOLO'}) on {detector.device}"
          f", imgsz {detector.imgsz}, conf {detector.conf}")
    detector.warmup((h, w, 3))
    pipeline = SurveillancePipeline(cfg, w, h, fps_in, detector=detector)
    for line in pipeline.describe():
        print(f"Rule   : {line}")

    db = EventDB(db_path)
    db.start_run(str(source.name), detector.name, detector.device, w, h, fps_in, cfg)

    raw_video = run_dir / "annotated_raw.mp4"
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
    frame_ms: list[float] = []
    stats: dict = {}
    n = 0
    t_start = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and n >= max_frames):
                break
            if frame.shape[1] != w:
                frame = cv2.resize(frame, (w, h))
            res = pipeline.process(frame)
            stats = res.stats
            frame_ms.append(pipeline.last_timings["total_ms"])
            db.log(res.events, res.alerts)
            for a in res.alerts:
                print(f"  [{a['time_s']:6.2f}s] ALERT {a['message']}")
            writer.write(res.frame)
            if args.show:
                cv2.imshow("surveillance", res.frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            n += 1
            if n % 100 == 0:
                print(f"  {n}/{n_target} frames, mean {sum(frame_ms) / len(frame_ms):.0f} ms/frame")
    finally:
        elapsed = time.perf_counter() - t_start
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    if n == 0:
        db.close()
        sys.exit("No frame processed.")
    mean_ms = sum(frame_ms) / len(frame_ms)
    db.end_run(n, round(1000 / mean_ms, 2))
    db.close()

    if to_h264(raw_video, video_out):
        raw_video.unlink()
    else:
        raw_video.replace(video_out)
        print("ffmpeg not found: video kept as mp4v (plays in VLC, not in browsers)")

    metrics = {
        "source": source.name, "model": detector.name, "device": detector.device,
        "imgsz": detector.imgsz, "resolution": [w, h], "frames": n,
        "pipeline_ms_per_frame": round(mean_ms, 1), "pipeline_fps": round(1000 / mean_ms, 2),
        "end_to_end_fps": round(n / elapsed, 2),
        "unique_tracks": stats["unique_tracks"], "unique_tracks_by_class": stats["unique_tracks_by_class"],
        "lines": stats["lines"], "zones": stats["zones"], "alerts": stats["alerts"],
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n=== Results ===")
    print(f"Frames processed : {n}")
    print(f"Speed            : {mean_ms:.1f} ms/frame ({1000 / mean_ms:.2f} FPS pipeline,"
          f" {n / elapsed:.2f} FPS end-to-end)")
    print(f"Unique objects   : {stats['unique_tracks']} {stats['unique_tracks_by_class']}")
    for name, s in stats["lines"].items():
        dirs = [k for k in s if k not in ("total", "by_class")]
        print(f"Line {name:<20}: " + " | ".join(f"{d} {s[d]}" for d in dirs) + f"  by class {s['by_class']}")
    for name, s in stats["zones"].items():
        print(f"Zone {name:<20}: entered total {s['entered_total']} {s['entered_by_class']}"
              f" | max inside at once {s['max_simultaneous']}")
    print(f"Alerts           : {stats['alerts'] or 'none'}")
    print(f"Outputs          : {run_dir}")


if __name__ == "__main__":
    main()
