"""Edge preprocessing and single-map contour corner detection."""

from __future__ import annotations

import cv2
import numpy as np

from scanner.exceptions import DocumentNotFoundError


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
