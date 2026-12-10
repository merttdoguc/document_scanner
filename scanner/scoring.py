"""Geometric quality scoring for candidate 4-corner document polygons."""

from __future__ import annotations

import math

import cv2
import numpy as np

from scanner.geometry import order_points


def _compute_area_score(area_ratio: float, min_area_ratio: float) -> float:
    """Score polygon area ratio, strongly preferring the 20%–95% document range."""
    if area_ratio >= 0.20:
        return 0.85 + 0.15 * min((area_ratio - 0.20) / 0.50, 1.0)
    return 0.35 * (
        (area_ratio - min_area_ratio) / max(0.20 - min_area_ratio, 1e-5)
    )


def _compute_angle_score(rect: np.ndarray) -> float | None:
    """Score interior angles (ideal 60°–120°); return None if any angle is degenerate."""
    angle_scores: list[float] = []
    for idx in range(4):
        prev_pt = rect[(idx - 1) % 4]
        curr_pt = rect[idx]
        next_pt = rect[(idx + 1) % 4]
        v1 = prev_pt - curr_pt
        v2 = next_pt - curr_pt
        norm1 = float(np.linalg.norm(v1))
        norm2 = float(np.linalg.norm(v2))
        if norm1 == 0.0 or norm2 == 0.0:
            return None

        cos_val = float(np.clip(float(np.dot(v1, v2)) / (norm1 * norm2), -1.0, 1.0))
        deg = math.degrees(math.acos(cos_val))
        if deg < 48.0 or deg > 132.0:
            return None

        if 60.0 <= deg <= 120.0:
            score_i = 1.0 - 0.30 * (abs(deg - 90.0) / 30.0)
        else:
            score_i = 0.25 * (1.0 - (abs(deg - 90.0) - 30.0) / 12.0)
        angle_scores.append(score_i)

    return sum(angle_scores) / 4.0


def _compute_border_penalty(
    rect: np.ndarray,
    width: int,
    height: int,
    margin: float = 3.0,
) -> float | None:
    """Compute border contact penalty; return None if quad leaks onto >= 3 frame edges."""
    tl, tr, br, bl = rect
    max_x = float(width - 1) - margin
    max_y = float(height - 1) - margin

    top_flush = tl[1] <= margin and tr[1] <= margin
    right_flush = tr[0] >= max_x and br[0] >= max_x
    bottom_flush = bl[1] >= max_y and br[1] >= max_y
    left_flush = tl[0] <= margin and bl[0] <= margin
    flush_edges = (
        int(top_flush) + int(right_flush) + int(bottom_flush) + int(left_flush)
    )

    frame_corners = 0
    border_verts = 0
    for x_coord, y_coord in rect:
        on_x = x_coord <= margin or x_coord >= max_x
        on_y = y_coord <= margin or y_coord >= max_y
        if on_x and on_y:
            frame_corners += 1
        if on_x or on_y:
            border_verts += 1

    if flush_edges >= 3 or frame_corners >= 3:
        return None
    if flush_edges == 2 or frame_corners == 2:
        return 0.22
    if flush_edges == 1:
        return 0.03
    if border_verts > 0:
        return 0.12 * border_verts
    return 0.0


def score_quadrilateral(
    pts: np.ndarray,
    image_shape: tuple[int, int],
    min_area_ratio: float = 0.10,
    max_area_ratio: float = 0.95,
) -> float:
    """Compute a geometric quality score for a candidate 4-corner document polygon."""
    height, width = image_shape
    total_area = float(height * width)
    if total_area <= 0.0:
        return -1.0

    rect = order_points(pts)
    poly_i32 = np.round(rect).astype(np.int32).reshape(4, 1, 2)
    if not cv2.isContourConvex(poly_i32):
        return -1.0

    tl, tr, br, bl = rect
    w_top = float(np.linalg.norm(tr - tl))
    w_bot = float(np.linalg.norm(br - bl))
    h_right = float(np.linalg.norm(tr - br))
    h_left = float(np.linalg.norm(tl - bl))
    if min(w_top, w_bot, h_left, h_right) < 20.0:
        return -1.0

    area = float(cv2.contourArea(rect.reshape(4, 1, 2)))
    area_ratio = area / total_area
    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        return -1.0

    angle_score = _compute_angle_score(rect)
    if angle_score is None:
        return -1.0

    border_penalty = _compute_border_penalty(rect, width, height)
    if border_penalty is None:
        return -1.0

    area_score = _compute_area_score(area_ratio, min_area_ratio)
    w_sym = min(w_top, w_bot) / max(w_top, w_bot)
    h_sym = min(h_left, h_right) / max(h_left, h_right)

    return (
        0.35 * angle_score
        + 0.22 * w_sym
        + 0.22 * h_sym
        + 0.21 * area_score
        - border_penalty
    )


_score_quadrilateral = score_quadrilateral
