"""Core document scanning pipeline with Unicode-safe OpenCV I/O."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

OutputMode = Literal["color", "bw", "both"]


class ScannerError(Exception):
    """Base exception for document scanner errors."""


class ImageReadError(ScannerError):
    """Raised when an image file cannot be read or decoded."""


class ImageWriteError(ScannerError):
    """Raised when an image cannot be encoded or written to disk."""


class DocumentNotFoundError(ScannerError):
    """Raised when no valid 4-corner document contour can be detected."""


@dataclass(frozen=True)
class ScanResult:
    """Result container for a scanned document."""

    warped_color: np.ndarray
    warped_bw: np.ndarray | None
    corners_original: np.ndarray
    ratio: float
    debug_images: dict[str, np.ndarray]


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
    gray, edges = preprocess_edges(resized, use_bilateral=use_bilateral)
    raw_corners = find_document_corners(edges)
    ordered_small = order_points(raw_corners)

    corners_original = (ordered_small * ratio).astype(np.float32)
    warped_color = four_point_transform(image, corners_original)
    warped_bw = to_bw(warped_color) if mode in ("bw", "both") else None

    debug_images: dict[str, np.ndarray] = {}
    if debug:
        debug_images = {
            "gray": gray,
            "edges": edges,
            "corners": draw_debug_corners(resized, ordered_small),
        }

    return ScanResult(
        warped_color=warped_color,
        warped_bw=warped_bw,
        corners_original=corners_original,
        ratio=ratio,
        debug_images=debug_images,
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

    image = read_image(src_path)
    result = scan_document(
        image,
        mode=mode,
        use_bilateral=use_bilateral,
        target_height=target_height,
        debug=debug,
    )

    stem = src_path.stem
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
