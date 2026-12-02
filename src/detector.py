"""Object detection with RT-DETR or YOLOv8 (Ultralytics), output as supervision Detections."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import supervision as sv

from src.config import resolve_path


def resolve_device(device: str | None = "auto") -> str:
    """'auto' (or None) -> 'cuda:0' if a GPU is available, else 'cpu'."""
    if device in (None, "", "auto"):
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(device)


class Detector:
    """Wraps an Ultralytics RT-DETR / YOLO model.

    The model family is chosen from the weights name: names containing
    "rtdetr" load ultralytics.RTDETR, anything else loads ultralytics.YOLO.
    Weights are looked up (and auto-downloaded) in ``weights_dir``.
    """

    def __init__(
        self,
        name: str = "rtdetr-l.pt",
        weights_dir: str = "weights",
        device: str = "auto",
        conf: float = 0.4,
        iou: float = 0.5,
        imgsz: int = 640,
        classes: list[int] | None = None,
    ):
        from ultralytics import RTDETR, YOLO

        wdir = resolve_path(weights_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        weights = Path(name) if Path(name).is_absolute() else wdir / name

        self.name = Path(name).stem
        self.is_rtdetr = "rtdetr" in self.name.lower()
        model_cls = RTDETR if self.is_rtdetr else YOLO
        self.model = model_cls(str(weights))
        self.device = resolve_device(device)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.classes = classes
        self.class_names: dict[int, str] = self.model.names
        self.last_inference_ms = 0.0

    @classmethod
    def from_config(cls, cfg: dict) -> "Detector":
        m = cfg["model"]
        return cls(
            name=m.get("name", "rtdetr-l.pt"),
            weights_dir=m.get("weights_dir", "weights"),
            device=m.get("device", "auto"),
            conf=m.get("conf", 0.4),
            iou=m.get("iou", 0.5),
            imgsz=m.get("imgsz", 640),
            classes=m.get("classes"),
        )

    def __call__(self, frame: np.ndarray) -> sv.Detections:
        t0 = time.perf_counter()
        result = self.model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )[0]
        self.last_inference_ms = (time.perf_counter() - t0) * 1000
        detections = sv.Detections.from_ultralytics(result)
        # Safety net: enforce class filter even if the backend ignored it.
        if self.classes and len(detections):
            detections = detections[np.isin(detections.class_id, self.classes)]
        return detections

    def warmup(self, shape=(640, 640, 3)) -> None:
        self(np.zeros(shape, dtype=np.uint8))
