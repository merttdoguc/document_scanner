"""Custom exception hierarchy for the document scanner package."""

from __future__ import annotations

import numpy as np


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
