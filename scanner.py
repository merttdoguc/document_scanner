"""Core document scanning pipeline with Unicode-safe OpenCV I/O."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

OutputMode = Literal["color", "bw", "both"]
StrategyName = Literal["canny_edge", "hsv_saturation", "adaptive_fallback"]


class ScannerError(Exception):
    """Base exception for document scanner errors."""


class ImageReadError(ScannerError):
    """Raised when an image file cannot be read or decoded."""


class ImageWriteError(ScannerError):
    """Raised when an image cannot be encoded or written to disk."""


class DocumentNotFoundError(ScannerError):
    """Raised when no valid 4-corner document contour can be detected."""

    def __init__(
        self,
        message: str,
        debug_images: dict[str, np.ndarray] | None = None,
    ) -> None:
        super().__init__(message)
        self.debug_images: dict[str, np.ndarray] = (
            dict(debug_images) if debug_images is not None else {}
        )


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


def read_image(path: str | Path) -> np.ndarray:
    """Read an image from a Unicode-safe path without using cv2.imread.

    Args:
        path: Path to the input image file.

    Returns:
        Decoded BGR image as a NumPy uint8 array.

    Raises:
        ImageReadError: If the path is missing, not a file, empty, unreadable,
            or cannot be decoded as an image.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ImageReadError(f"Image file does not exist or is not a file: {file_path}")

    try:
        buffer = np.fromfile(str(file_path), dtype=np.uint8)
    except OSError as exc:
        raise ImageReadError(f"Failed to read file bytes from '{file_path}': {exc}") from exc

    if buffer.size == 0:
        raise ImageReadError(f"Image file is empty (0 bytes): {file_path}")

    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ImageReadError(f"Failed to decode image data from file: {file_path}")

    return image


def save_image(path: str | Path, image: np.ndarray) -> Path:
    """Save an image to a Unicode-safe path without using cv2.imwrite.

    Args:
        path: Destination file path.
        image: Image array to encode and write.

    Returns:
        Resolved Path object of the written file.

    Raises:
        ImageWriteError: If parent directory creation, encoding, or writing fails.
    """
    file_path = Path(path)
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ImageWriteError(
            f"Failed to create output directory '{file_path.parent}': {exc}"
        ) from exc

    ext = file_path.suffix.lower() or ".png"
    try:
        ok, encoded = cv2.imencode(ext, image)
    except cv2.error as exc:
        raise ImageWriteError(f"Failed to encode image with extension '{ext}': {exc}") from exc

    if not ok:
        raise ImageWriteError(f"OpenCV imencode returned False for extension '{ext}'")

    try:
        encoded.tofile(str(file_path))
    except OSError as exc:
        raise ImageWriteError(f"Failed to write image file '{file_path}': {exc}") from exc

    return file_path


def resize_for_detection(
    image: np.ndarray, target_height: int = 500
) -> tuple[np.ndarray, float]:
    """Downscale an image to target_height for contour detection without upscaling.

    Args:
        image: Input BGR or grayscale image.
        target_height: Maximum height in pixels for detection processing.

    Returns:
        Tuple of (resized_image, ratio) where ratio = original_h / resized_h.
        If original height <= target_height, returns (image.copy(), 1.0).
    """
    if target_height <= 0:
        raise ValueError(f"target_height must be positive, got {target_height}")

    height, width = image.shape[:2]
    if height <= target_height:
        return image.copy(), 1.0

    ratio = height / float(target_height)
    new_width = max(1, int(round(width / ratio)))
    resized = cv2.resize(image, (new_width, target_height), interpolation=cv2.INTER_AREA)
    return resized, ratio


def preprocess_edges(
    image: np.ndarray,
    use_bilateral: bool = False,
    canny_low: int = 50,
    canny_high: int = 150,
    morph_kernel_size: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert image to grayscale, blur, detect Canny edges, and close edge gaps.

    Args:
        image: Input BGR or grayscale image.
        use_bilateral: If True, use bilateralFilter instead of GaussianBlur.
        canny_low: Lower hysteresis threshold for Canny edge detection.
        canny_high: Upper hysteresis threshold for Canny edge detection.
        morph_kernel_size: Rectangular structuring element size for MORPH_CLOSE.

    Returns:
        Tuple of (gray_image, closed_edge_image).
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if use_bilateral:
        blurred = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    else:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, canny_low, canny_high)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (morph_kernel_size, morph_kernel_size)
    )
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return gray, closed


def find_document_corners(
    edge_image: np.ndarray,
    min_area_ratio: float = 0.10,
    max_candidates: int = 5,
    approx_eps_factor: float = 0.02,
) -> np.ndarray:
    """Locate the largest convex 4-corner document contour in an edge image.

    Args:
        edge_image: Binary edge map (H, W).
        min_area_ratio: Minimum contour area as a fraction of total image area.
        max_candidates: Number of largest contours to inspect.
        approx_eps_factor: Polygon approximation epsilon ratio of perimeter.

    Returns:
        Array of 4 corner coordinates with shape (4, 2) and dtype float32.

    Raises:
        DocumentNotFoundError: If no qualifying convex quadrilateral contour is found.
    """
    height, width = edge_image.shape[:2]
    min_area = float(height * width) * min_area_ratio

    contours, _ = cv2.findContours(edge_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:max_candidates]

    for contour in sorted_contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            break

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, approx_eps_factor * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)

    raise DocumentNotFoundError(
        "No convex 4-corner document contour covering at least "
        f"{min_area_ratio * 100:.0f}% of the image area was found."
    )


def _score_quadrilateral(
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

    if area_ratio >= 0.20:
        area_score = 0.85 + 0.15 * min((area_ratio - 0.20) / 0.50, 1.0)
    else:
        area_score = 0.35 * (
            (area_ratio - min_area_ratio) / max(0.20 - min_area_ratio, 1e-5)
        )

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
            return -1.0
        cos_val = float(np.clip(float(np.dot(v1, v2)) / (norm1 * norm2), -1.0, 1.0))
        deg = math.degrees(math.acos(cos_val))
        if deg < 48.0 or deg > 132.0:
            return -1.0
        if 60.0 <= deg <= 120.0:
            s_i = 1.0 - 0.30 * (abs(deg - 90.0) / 30.0)
        else:
            s_i = 0.25 * (1.0 - (abs(deg - 90.0) - 30.0) / 12.0)
        angle_scores.append(s_i)

    angle_score = sum(angle_scores) / 4.0
    w_sym = min(w_top, w_bot) / max(w_top, w_bot)
    h_sym = min(h_left, h_right) / max(h_left, h_right)

    margin = 3.0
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
        return -1.0
    if flush_edges == 2 or frame_corners == 2:
        border_penalty = 0.22
    elif flush_edges == 1:
        border_penalty = 0.03
    elif border_verts > 0:
        border_penalty = 0.12 * border_verts
    else:
        border_penalty = 0.0

    return (
        0.35 * angle_score
        + 0.22 * w_sym
        + 0.22 * h_sym
        + 0.21 * area_score
        - border_penalty
    )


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
                    score = _score_quadrilateral(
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
                score = _score_quadrilateral(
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


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner coordinates consistently as [TL, TR, BR, BL].

    Args:
        pts: Array-like of 4 (x, y) coordinates.

    Returns:
        Ordered float32 array of shape (4, 2): [top-left, top-right, bottom-right, bottom-left].
    """
    points = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    sums = points.sum(axis=1)
    rect[0] = points[int(np.argmin(sums))]  # Top-Left
    rect[2] = points[int(np.argmax(sums))]  # Bottom-Right

    diffs = np.diff(points, axis=1).reshape(-1)  # y - x
    rect[1] = points[int(np.argmin(diffs))]  # Top-Right
    rect[3] = points[int(np.argmax(diffs))]  # Bottom-Left

    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a bird's-eye perspective transform using 4 document corner points.

    Args:
        image: Source image to warp.
        pts: 4 corner coordinates in any order, shape (4, 2).

    Returns:
        Perspective-corrected image.
    """
    rect = order_points(pts)
    tl, tr, br, bl = rect

    width_bottom = float(np.linalg.norm(br - bl))
    width_top = float(np.linalg.norm(tr - tl))
    max_width = max(1, int(round(max(width_bottom, width_top))))

    height_right = float(np.linalg.norm(tr - br))
    height_left = float(np.linalg.norm(tl - bl))
    max_height = max(1, int(round(max(height_right, height_left))))

    dst = np.array(
        [
            [0.0, 0.0],
            [float(max_width - 1), 0.0],
            [float(max_width - 1), float(max_height - 1)],
            [0.0, float(max_height - 1)],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, matrix, (max_width, max_height))
    return warped


def to_bw(image: np.ndarray, block_size: int = 21, c: int = 10) -> np.ndarray:
    """Convert an image into a clean shadow-removed black-and-white scan.

    Args:
        image: Input BGR or grayscale image.
        block_size: Odd neighborhood size for Gaussian adaptive thresholding.
        c: Constant subtracted from the weighted mean.

    Returns:
        2D uint8 binary image with pixel values in {0, 255}.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )


def draw_debug_corners(image: np.ndarray, ordered_corners: np.ndarray) -> np.ndarray:
    """Draw the detected document polygon and labeled corners on a copy of image.

    Args:
        image: Base image to annotate.
        ordered_corners: Ordered [TL, TR, BR, BL] coordinates of shape (4, 2).

    Returns:
        Annotated BGR image copy.
    """
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    pts = np.asarray(ordered_corners, dtype=np.float32).reshape(4, 2)
    pts_int = np.round(pts).astype(np.int32)

    cv2.polylines(
        canvas,
        [pts_int.reshape(-1, 1, 2)],
        isClosed=True,
        color=(0, 255, 0),
        thickness=2,
    )

    labels = ("TL", "TR", "BR", "BL")
    for (x, y), label in zip(pts_int, labels):
        center = (int(x), int(y))
        cv2.circle(canvas, center, 6, (0, 0, 255), -1)
        cv2.putText(
            canvas,
            label,
            (int(x) + 8, max(16, int(y) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas


def scan_document(
    image: np.ndarray,
    mode: OutputMode = "both",
    use_bilateral: bool = False,
    target_height: int = 500,
    debug: bool = False,
) -> ScanResult:
    """Run the full document detection and perspective correction pipeline.

    Args:
        image: Input BGR image at original resolution.
        mode: Output mode ("color", "bw", or "both").
        use_bilateral: Whether to use bilateral filtering during preprocessing.
        target_height: Target height for contour detection downscaling.
        debug: Whether to include intermediate debug images in the result.

    Returns:
        ScanResult containing warped outputs, original corners, ratio, and debug images.

    Raises:
        ValueError: If mode is not one of "color", "bw", "both".
        DocumentNotFoundError: If no valid document contour is detected.
    """
    if mode not in ("color", "bw", "both"):
        raise ValueError(f"Unsupported output mode: {mode!r}")

    resized, ratio = resize_for_detection(image, target_height=target_height)
    gray, primary_edges = preprocess_edges(resized, use_bilateral=use_bilateral)

    winner = detect_document_multi_strategy(
        resized,
        gray,
        primary_edges,
        use_bilateral=use_bilateral,
    )
    if winner is None:
        debug_payload = {"gray": gray, "edges": primary_edges} if debug else None
        raise DocumentNotFoundError(
            "No convex 4-corner document contour covering at least 10% of the image area was found.",
            debug_images=debug_payload,
        )

    ordered_small = order_points(winner.corners)

    corners_original = (ordered_small * ratio).astype(np.float32)
    warped_color = four_point_transform(image, corners_original)
    warped_bw = to_bw(warped_color) if mode in ("bw", "both") else None

    debug_images: dict[str, np.ndarray] = {}
    if debug:
        debug_images = {
            "gray": gray,
            "edges": winner.debug_map,
            "corners": draw_debug_corners(resized, ordered_small),
        }

    return ScanResult(
        warped_color=warped_color,
        warped_bw=warped_bw,
        corners_original=corners_original,
        ratio=ratio,
        debug_images=debug_images,
        strategy=winner.strategy,
        score=winner.score,
    )


def scan_file(
    input_path: str | Path,
    output_dir: str | Path = "output",
    mode: OutputMode = "both",
    use_bilateral: bool = False,
    target_height: int = 500,
    debug: bool = False,
) -> dict[str, Path]:
    """Read, scan, and save outputs for a single document image file.

    Args:
        input_path: Path to the input image file.
        output_dir: Directory where scanned outputs will be written.
        mode: Output mode ("color", "bw", or "both").
        use_bilateral: Whether to use bilateral filtering during preprocessing.
        target_height: Target height for contour detection downscaling.
        debug: Whether to save intermediate debug images under <output_dir>/debug/.

    Returns:
        Dictionary mapping output keys ("color", "bw", "debug_gray", etc.) to saved Paths.
    """
    src_path = Path(input_path)
    out_path = Path(output_dir)

    stem = src_path.stem
    image = read_image(src_path)
    try:
        result = scan_document(
            image,
            mode=mode,
            use_bilateral=use_bilateral,
            target_height=target_height,
            debug=debug,
        )
    except DocumentNotFoundError as exc:
        if debug and exc.debug_images:
            debug_dir = out_path / "debug"
            if "gray" in exc.debug_images:
                save_image(debug_dir / f"{stem}_01_gray.png", exc.debug_images["gray"])
            if "edges" in exc.debug_images:
                save_image(debug_dir / f"{stem}_02_edges.png", exc.debug_images["edges"])
        raise

    saved_paths: dict[str, Path] = {}

    if mode in ("color", "both"):
        color_path = out_path / f"{stem}_scanned_color.png"
        saved_paths["color"] = save_image(color_path, result.warped_color)

    if mode in ("bw", "both") and result.warped_bw is not None:
        bw_path = out_path / f"{stem}_scanned_bw.png"
        saved_paths["bw"] = save_image(bw_path, result.warped_bw)

    if debug:
        debug_dir = out_path / "debug"
        saved_paths["debug_gray"] = save_image(
            debug_dir / f"{stem}_01_gray.png", result.debug_images["gray"]
        )
        saved_paths["debug_edges"] = save_image(
            debug_dir / f"{stem}_02_edges.png", result.debug_images["edges"]
        )
        saved_paths["debug_corners"] = save_image(
            debug_dir / f"{stem}_03_corners.png", result.debug_images["corners"]
        )

    return saved_paths
