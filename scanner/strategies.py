"""Multi-strategy document candidate generation and automatic selection."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from scanner.geometry import order_points
from scanner.models import QuadCandidate, StrategyName
from scanner.scoring import score_quadrilateral


def _extract_candidates_from_contours(
    contours: Sequence[np.ndarray],
    image_shape: tuple[int, int],
    strategy: StrategyName,
    debug_map: np.ndarray,
    min_area_ratio: float = 0.10,
    max_candidates: int = 8,
    pad_offset: int = 0,
    allow_min_area_rect: bool = False,
    score_bonus: float = 0.0,
) -> list[QuadCandidate]:
    """Extract and score convex quadrilateral candidates from contours."""
    height, width = image_shape
    min_area = float(height * width) * min_area_ratio

    sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:max_candidates]
    candidates: list[QuadCandidate] = []

    for contour in sorted_contours:
        if pad_offset != 0:
            shifted = contour.astype(np.int32).copy()
            shifted[:, :, 0] = np.clip(shifted[:, :, 0] - pad_offset, 0, width - 1)
            shifted[:, :, 1] = np.clip(shifted[:, :, 1] - pad_offset, 0, height - 1)
        else:
            shifted = contour

        hull = cv2.convexHull(shifted)
        hull_area = float(cv2.contourArea(hull))
        if hull_area < min_area:
            continue

        for candidate_cnt in (shifted, hull):
            if float(cv2.contourArea(candidate_cnt)) < min_area:
                continue
            perimeter = cv2.arcLength(candidate_cnt, True)
            for eps in (0.015, 0.02, 0.03, 0.04, 0.05):
                approx = cv2.approxPolyDP(candidate_cnt, eps * perimeter, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad_area = float(cv2.contourArea(approx))
                    if hull_area > 0.0 and (quad_area / hull_area) < 0.80:
                        continue
                    quad = order_points(approx.reshape(4, 2).astype(np.float32))
                    score = score_quadrilateral(
                        quad,
                        image_shape,
                        min_area_ratio=min_area_ratio,
                    )
                    if score > 0.0:
                        candidates.append(
                            QuadCandidate(
                                corners=quad,
                                score=score + score_bonus,
                                strategy=strategy,
                                debug_map=debug_map,
                            )
                        )

        if allow_min_area_rect:
            rrect = cv2.minAreaRect(hull)
            rect_w, rect_h = rrect[1]
            rect_area = float(rect_w * rect_h)
            if rect_area > 0.0 and (hull_area / rect_area) >= 0.84:
                box = cv2.boxPoints(rrect).astype(np.float32)
                box[:, 0] = np.clip(box[:, 0], 0.0, float(width - 1))
                box[:, 1] = np.clip(box[:, 1], 0.0, float(height - 1))
                quad = order_points(box)
                score = score_quadrilateral(
                    quad,
                    image_shape,
                    min_area_ratio=min_area_ratio,
                )
                if score > 0.0:
                    candidates.append(
                        QuadCandidate(
                            corners=quad,
                            score=(score * 0.95) + score_bonus,
                            strategy=strategy,
                            debug_map=debug_map,
                        )
                    )

    return candidates


def _generate_canny_candidates(
    gray: np.ndarray,
    primary_edges: np.ndarray,
    use_bilateral: bool = False,
    min_area_ratio: float = 0.10,
) -> list[QuadCandidate]:
    """Strategy 1: Standard Canny + CLAHE multi-threshold edge candidates."""
    image_shape = (gray.shape[0], gray.shape[1])
    candidates: list[QuadCandidate] = []

    primary_contours, _ = cv2.findContours(
        primary_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates.extend(
        _extract_candidates_from_contours(
            primary_contours,
            image_shape,
            strategy="canny_edge",
            debug_map=primary_edges,
            min_area_ratio=min_area_ratio,
            score_bonus=0.015,
        )
    )

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_gray = clahe.apply(gray)

    for source in (gray, clahe_gray):
        blurred_variants: list[np.ndarray]
        if use_bilateral:
            blurred_variants = [
                cv2.bilateralFilter(source, d=7, sigmaColor=30, sigmaSpace=30),
                cv2.GaussianBlur(source, (5, 5), 0),
            ]
        else:
            blurred_variants = [cv2.GaussianBlur(source, (5, 5), 0)]

        for blurred in blurred_variants:
            for canny_low, canny_high in ((35, 105), (28, 84), (20, 60), (15, 45)):
                edges = cv2.Canny(blurred, canny_low, canny_high)
                for kernel_size in (7, 9):
                    kernel = cv2.getStructuringElement(
                        cv2.MORPH_RECT, (kernel_size, kernel_size)
                    )
                    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
                    contours, _ = cv2.findContours(
                        closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
                    )
                    candidates.extend(
                        _extract_candidates_from_contours(
                            contours,
                            image_shape,
                            strategy="canny_edge",
                            debug_map=closed,
                            min_area_ratio=min_area_ratio,
                        )
                    )

    return candidates


def _generate_saturation_candidates(
    resized_bgr: np.ndarray,
    min_area_ratio: float = 0.10,
) -> list[QuadCandidate]:
    """Strategy 2: HSV saturation Otsu mask + copyMakeBorder + convexHull candidates."""
    if resized_bgr.ndim != 3 or resized_bgr.shape[2] != 3:
        return []

    hsv = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2HSV)
    saturation = cv2.GaussianBlur(hsv[:, :, 1], (7, 7), 0)
    value = hsv[:, :, 2]

    if float(np.std(saturation)) < 10.0:
        return []

    otsu_t, mask = cv2.threshold(
        saturation, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    fg = mask > 0
    bg = mask == 0
    if float(otsu_t) < 20.0 or not bool(np.any(fg)) or not bool(np.any(bg)):
        return []

    if (
        (float(np.median(saturation[bg])) - float(np.median(saturation[fg]))) < 18.0
        or float(np.median(value[fg])) < 85.0
    ):
        return []

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)

    pad = 10
    padded = cv2.copyMakeBorder(
        opened, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0
    )
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return _extract_candidates_from_contours(
        contours,
        (resized_bgr.shape[0], resized_bgr.shape[1]),
        strategy="hsv_saturation",
        debug_map=opened,
        min_area_ratio=min_area_ratio,
        pad_offset=pad,
    )


def _generate_adaptive_fallback_candidates(
    gray: np.ndarray,
    min_area_ratio: float = 0.10,
) -> list[QuadCandidate]:
    """Strategy 3: Last-resort bilateral + adaptive threshold + minAreaRect candidates."""
    image_shape = (gray.shape[0], gray.shape[1])
    bilateral = cv2.bilateralFilter(gray, d=9, sigmaColor=50, sigmaSpace=50)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    candidates: list[QuadCandidate] = []

    for block_size, c_val in ((31, 6), (21, 5)):
        thresh = cv2.adaptiveThreshold(
            bilateral,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            c_val,
        )
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates.extend(
            _extract_candidates_from_contours(
                contours,
                image_shape,
                strategy="adaptive_fallback",
                debug_map=closed,
                min_area_ratio=min_area_ratio,
                allow_min_area_rect=True,
            )
        )

    return candidates


def detect_document_multi_strategy(
    resized_image: np.ndarray,
    gray: np.ndarray,
    primary_edges: np.ndarray,
    use_bilateral: bool = False,
    min_area_ratio: float = 0.10,
) -> QuadCandidate | None:
    """Run multi-strategy candidate generation and pick the highest-scoring quad."""
    pool = _generate_canny_candidates(
        gray,
        primary_edges,
        use_bilateral=use_bilateral,
        min_area_ratio=min_area_ratio,
    ) + _generate_saturation_candidates(
        resized_image,
        min_area_ratio=min_area_ratio,
    )

    if not pool:
        pool = _generate_adaptive_fallback_candidates(
            gray,
            min_area_ratio=min_area_ratio,
        )

    if not pool:
        return None

    return max(pool, key=lambda candidate: candidate.score)
