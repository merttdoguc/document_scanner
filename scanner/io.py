"""Unicode-safe OpenCV image reading and writing utilities."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from scanner.exceptions import ImageReadError, ImageWriteError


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
        raise ImageReadError(
            f"Failed to read file bytes from '{file_path}': {exc}"
        ) from exc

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
        raise ImageWriteError(
            f"Failed to encode image with extension '{ext}': {exc}"
        ) from exc

    if not ok:
        raise ImageWriteError(f"OpenCV imencode returned False for extension '{ext}'")

    try:
        encoded.tofile(str(file_path))
    except OSError as exc:
        raise ImageWriteError(
            f"Failed to write image file '{file_path}': {exc}"
        ) from exc

    return file_path
