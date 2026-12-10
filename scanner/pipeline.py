"""High-level document scanning pipeline and file I/O orchestration."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scanner.exceptions import DocumentNotFoundError
from scanner.geometry import four_point_transform, order_points, resize_for_detection
from scanner.io import read_image, save_image
from scanner.models import OutputMode, ScanResult
from scanner.postprocess import draw_debug_corners, to_bw
from scanner.preprocess import preprocess_edges
from scanner.strategies import detect_document_multi_strategy


def _save_failure_debug_images(
    out_path: Path,
    stem: str,
    debug_images: dict[str, np.ndarray],
) -> None:
    """Persist available grayscale and edge debug maps when detection fails."""
    debug_dir = out_path / "debug"
    if "gray" in debug_images:
        save_image(debug_dir / f"{stem}_01_gray.png", debug_images["gray"])
    if "edges" in debug_images:
        save_image(debug_dir / f"{stem}_02_edges.png", debug_images["edges"])


def _save_scan_outputs(
    out_path: Path,
    stem: str,
    result: ScanResult,
    mode: OutputMode,
    debug: bool,
) -> dict[str, Path]:
    """Persist requested scan outputs and optional debug artifacts."""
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
            _save_failure_debug_images(out_path, stem, exc.debug_images)
        raise

    return _save_scan_outputs(out_path, stem, result, mode=mode, debug=debug)
