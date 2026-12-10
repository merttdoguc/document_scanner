"""Public facade for the modular document scanner package."""

from __future__ import annotations

from scanner.exceptions import (
    DocumentNotFoundError,
    ImageReadError,
    ImageWriteError,
    ScannerError,
)
from scanner.geometry import (
    four_point_transform,
    order_points,
    resize_for_detection,
)
from scanner.io import read_image, save_image
from scanner.models import OutputMode, QuadCandidate, ScanResult, StrategyName
from scanner.pipeline import scan_document, scan_file
from scanner.postprocess import draw_debug_corners, to_bw
from scanner.preprocess import find_document_corners, preprocess_edges
from scanner.scoring import (
    _score_quadrilateral as _score_quadrilateral,
    score_quadrilateral,
)
from scanner.strategies import (
    _extract_candidates_from_contours as _extract_candidates_from_contours,
    _generate_adaptive_fallback_candidates as _generate_adaptive_fallback_candidates,
    _generate_canny_candidates as _generate_canny_candidates,
    _generate_saturation_candidates as _generate_saturation_candidates,
    detect_document_multi_strategy,
)

__all__ = [
    "DocumentNotFoundError",
    "ImageReadError",
    "ImageWriteError",
    "OutputMode",
    "QuadCandidate",
    "ScanResult",
    "ScannerError",
    "StrategyName",
    "detect_document_multi_strategy",
    "draw_debug_corners",
    "find_document_corners",
    "four_point_transform",
    "order_points",
    "preprocess_edges",
    "read_image",
    "resize_for_detection",
    "save_image",
    "scan_document",
    "scan_file",
    "score_quadrilateral",
    "to_bw",
]
