"""Run detection + tracking + line/zone counting on a video and write an annotated video.

Usage:
    python scripts/run_video.py --source data/pex1.mp4
    python scripts/run_video.py --source data/pex1.mp4 --model yolov8n.pt --max-frames 300
    python scripts/run_video.py --source data/pex1.mp4 --no-track   # detection only
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import supervision as sv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve_path  # noqa: E402
from src.detector import Detector  # noqa: E402
from src.pipeline import SurveillancePipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detection + tracking + counting -> annotated video")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", help="input video (overrides config)")
    p.add_argument("--output", help="output video (overrides config)")
    p.add_argument("--model", help="weights name, e.g. rtdetr-l.pt or yolov8n.pt")
    p.add_argument("--device", help="auto, cpu or cuda:0")
    p.add_argument("--imgsz", type=int, help="inference image size, e.g. 640")
    p.add_argument("--max-frames", type=int, help="stop after N frames")
    p.add_argument("--resize-width", type=int, help="resize frames to this width")
    p.add_argument("--no-track", action="store_true", help="detection only (no tracking/counting)")
    p.add_argument("--show", action="store_true", help="display frames in a window (q to quit)")
    return p.parse_args()


def open_video(source: Path, resize_width: int | None):
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if resize_width and resize_width < w:
        h, w = int(h * resize_width / w), resize_width
    return cap, fps, total, w, h


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.model:
        cfg["model"]["name"] = args.model
    if args.device:
        cfg["model"]["device"] = args.device
    if args.imgsz:
        cfg["model"]["imgsz"] = args.imgsz

    source = resolve_path(args.source or cfg["video"]["source"])
    model_stem = Path(cfg["model"]["name"]).stem
    default_out = resolve_path(cfg["video"]["output"])
    suffix = "det" if args.no_track else "track"
    output = resolve_path(args.output) if args.output else default_out.with_name(
        f"{source.stem}_{model_stem}_{suffix}{default_out.suffix}"
    )
    max_frames = args.max_frames or cfg["video"].get("max_frames")
    resize_width = args.resize_width or cfg["video"].get("resize_width")

    if not source.exists():
        sys.exit(f"Video not found: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)

    cap, fps_in, total, w, h = open_video(source, resize_width)
    n_target = min(total, max_frames) if max_frames else total
    print(f"Input : {source.name} {w}x{h} @ {fps_in:.2f} fps, {n_target} frames to process")

    detector = Detector.from_config(cfg)
    print(f"Model : {detector.name} ({'RT-DETR' if detector.is_rtdetr else 'YOLO'}) on {detector.device}"
          f", imgsz {detector.imgsz}, conf {detector.conf}")
    detector.warmup((h, w, 3))
    pipeline = None if args.no_track else SurveillancePipeline(cfg, w, h, fps_in, detector=detector)

    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    det_counter: Counter = Counter()
    event_counter: Counter = Counter()
    frame_ms: list[float] = []
    stats: dict = {}
    n = 0
    t_start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        if frame.shape[1] != w:
            frame = cv2.resize(frame, (w, h))

        if pipeline is None:  # detection only
            t0 = time.perf_counter()
            detections = detector(frame)
            frame_ms.append((time.perf_counter() - t0) * 1000)
            det_counter.update(detector.class_names[int(c)] for c in detections.class_id)
            labels = [f"{detector.class_names[int(c)]} {s:.2f}"
                      for c, s in zip(detections.class_id, detections.confidence)]
            annotated = box_annotator.annotate(frame.copy(), detections)
            annotated = label_annotator.annotate(annotated, detections, labels)
        else:
            annotated, events, stats = pipeline.process(frame)
            frame_ms.append(pipeline.last_timings["total_ms"])
            event_counter.update(f"{e['type']}:{e['source']}" for e in events)
        writer.write(annotated)

        if args.show:
            cv2.imshow("surveillance", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
        if n % 50 == 0:
            print(f"  {n}/{n_target} frames, mean {sum(frame_ms) / len(frame_ms):.0f} ms/frame")

    elapsed = time.perf_counter() - t_start
    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    if n == 0:
        sys.exit("No frame processed.")
    mean_ms = sum(frame_ms) / len(frame_ms)
    print("\n=== Results ===")
    print(f"Frames processed      : {n}")
    print(f"Mean pipeline time    : {mean_ms:.1f} ms/frame ({1000 / mean_ms:.2f} FPS)")
    print(f"End-to-end throughput : {n / elapsed:.2f} FPS (read + process + write)")
    if pipeline is None:
        print(f"Detections per class  : {dict(det_counter.most_common())}")
    else:
        print(f"Unique track IDs      : {len(pipeline.track_ids)} {dict(pipeline.track_classes)}")
        for name, s in stats["lines"].items():
            print(f"Line  {name:<16}: in {s['in']} {s['in_by_class']} | out {s['out']} {s['out_by_class']}")
        for name, s in stats["zones"].items():
            print(f"Zone  {name:<16}: unique entries {s['total_entries']} {s['entries_by_class']}"
                  f" | max simultaneous {s['max_simultaneous']}")
        print(f"Events                : {dict(event_counter)}")
    print(f"Output video          : {output}")


if __name__ == "__main__":
    main()
