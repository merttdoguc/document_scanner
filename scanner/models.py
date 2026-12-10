"""Data models and type aliases for document detection and scanning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

OutputMode = Literal["color", "bw", "both"]
StrategyName = Literal["canny_edge", "hsv_saturation", "adaptive_fallback"]


@dataclass(frozen=True)
class QuadCandidate:
    """Scored 4-corner document candidate produced by a detection strategy."""

    corners: np.ndarray
    score: float
    strategy: StrategyName
    debug_map: np.ndarray


@dataclass(frozen=True)
class ScanResult:
    """Result container for a scanned document."""

    warped_color: np.ndarray
    warped_bw: np.ndarray | None
    corners_original: np.ndarray
    ratio: float
    debug_images: dict[str, np.ndarray]
    strategy: str = ""
    score: float = 0.0
