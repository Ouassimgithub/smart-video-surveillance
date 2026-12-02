"""Load config.yaml and convert normalized geometry to pixel coordinates."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(p: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def to_pixels(points, width: int, height: int) -> np.ndarray:
    """Convert normalized [[x, y], ...] (0..1) to integer pixel coordinates.

    Values > 1 are assumed to already be pixels and are kept as-is.
    """
    arr = np.asarray(points, dtype=float)
    if arr.max() <= 1.0:
        arr = arr * np.array([width, height])
    return arr.round().astype(int)
