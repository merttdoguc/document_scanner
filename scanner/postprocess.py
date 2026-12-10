"""Post-processing utilities: shadow-resistant binarization and debug overlays."""

from __future__ import annotations

import cv2
import numpy as np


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
