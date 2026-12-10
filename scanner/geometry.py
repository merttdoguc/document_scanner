"""Geometric operations: aspect-preserving resize, corner ordering, and perspective warp."""

from __future__ import annotations

import cv2
import numpy as np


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
    resized = cv2.resize(
        image, (new_width, target_height), interpolation=cv2.INTER_AREA
    )
    return resized, ratio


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
    return cv2.warpPerspective(image, matrix, (max_width, max_height))
