"""Synthetic document image generator with known ground-truth corners."""

from __future__ import annotations

import cv2
import numpy as np


def create_synthetic_document(
    canvas_width: int = 800,
    canvas_height: int = 1000,
    doc_width: int = 500,
    doc_height: int = 700,
    add_shadow: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a dark-background image containing a tilted, shadowed white document.

    Args:
        canvas_width: Width of the output scene in pixels.
        canvas_height: Height of the output scene in pixels.
        doc_width: Width of the flat source document before perspective warp.
        doc_height: Height of the flat source document before perspective warp.
        add_shadow: Whether to apply a directional shadow gradient across the scene.

    Returns:
        A tuple of ``(image_bgr, ground_truth_corners)`` where ``image_bgr`` is a
        ``uint8`` BGR image of shape ``(canvas_height, canvas_width, 3)`` and
        ``ground_truth_corners`` is a ``float32`` array of shape ``(4, 2)`` in
        ``[TL, TR, BR, BL]`` order.
    """
    # Flat white document with dark lines and text
    doc = np.full((doc_height, doc_width, 3), 245, dtype=np.uint8)

    # Header block
    cv2.putText(
        doc,
        "DOCUMENT SCANNER TEST",
        (35, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.line(doc, (35, 90), (doc_width - 35, 90), (40, 40, 40), 2)

    # Body text lines and horizontal rules
    for idx in range(8):
        y = 140 + idx * 65
        cv2.putText(
            doc,
            f"Line {idx + 1}: Sample text content 12345",
            (40, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )
        cv2.line(doc, (40, y + 18), (doc_width - 40, y + 18), (110, 110, 110), 1)

    # Dark textured background
    rng = np.random.default_rng(42)
    background = np.full((canvas_height, canvas_width, 3), 28, dtype=np.uint8)
    noise = rng.integers(-6, 7, size=(canvas_height, canvas_width, 1), dtype=np.int16)
    background = np.clip(background.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Perspective destination corners [TL, TR, BR, BL] on the 800x1000 canvas
    # Scale proportionally if a non-default canvas size is requested
    sx = canvas_width / 800.0
    sy = canvas_height / 1000.0
    ground_truth_corners = np.array(
        [
            [140.0 * sx, 130.0 * sy],
            [670.0 * sx, 175.0 * sy],
            [635.0 * sx, 875.0 * sy],
            [115.0 * sx, 825.0 * sy],
        ],
        dtype=np.float32,
    )

    src_corners = np.array(
        [
            [0.0, 0.0],
            [float(doc_width - 1), 0.0],
            [float(doc_width - 1), float(doc_height - 1)],
            [0.0, float(doc_height - 1)],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(src_corners, ground_truth_corners)
    warped_doc = cv2.warpPerspective(doc, matrix, (canvas_width, canvas_height))

    # Build a crisp polygon mask for compositing onto the dark background
    mask = np.zeros((canvas_height, canvas_width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(ground_truth_corners).astype(np.int32), 255)
    scene = np.where(mask[:, :, None] > 0, warped_doc, background)

    if add_shadow:
        # Smooth diagonal shadow gradient from top-left (bright) to bottom-right (darker)
        x_grad = np.linspace(1.0, 0.52, canvas_width, dtype=np.float32)[None, :]
        y_grad = np.linspace(1.0, 0.68, canvas_height, dtype=np.float32)[:, None]
        shadow = (0.5 * x_grad + 0.5 * y_grad)[:, :, None]
        scene = np.clip(scene.astype(np.float32) * shadow, 0, 255).astype(np.uint8)

    return scene, ground_truth_corners


def create_blank_dark_image(width: int = 800, height: int = 1000) -> np.ndarray:
    """Create a dark image with no document contour."""
    return np.full((height, width, 3), 30, dtype=np.uint8)


def create_small_quad_image(width: int = 800, height: int = 1000) -> np.ndarray:
    """Create a dark image with a white quadrilateral smaller than 10% of image area."""
    img = np.full((height, width, 3), 25, dtype=np.uint8)
    # 120x120 = 14,400 px out of 800,000 px (< 2% of total area)
    pts = np.array([[340, 440], [460, 445], [455, 560], [335, 555]], dtype=np.int32)
    cv2.fillConvexPoly(img, pts, (245, 245, 245))
    return img


def create_low_contrast_wavy_document(
    canvas_width: int = 800,
    canvas_height: int = 1000,
    doc_width: int = 440,
    doc_height: int = 680,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a light-gray background with a low-contrast, slightly wavy white receipt."""
    # Off-white receipt paper with text
    doc = np.full((doc_height, doc_width, 3), 218, dtype=np.uint8)
    cv2.putText(
        doc,
        "POS RECEIPT TEST",
        (45, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (35, 35, 35),
        2,
        cv2.LINE_AA,
    )
    for idx in range(7):
        y = 140 + idx * 70
        cv2.putText(
            doc,
            f"ITEM {idx + 1} ........ 12.50 TL",
            (40, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (40, 40, 40),
            2,
            cv2.LINE_AA,
        )

    # Light-gray table background (low contrast against 218-level paper)
    rng = np.random.default_rng(7)
    background = np.full((canvas_height, canvas_width, 3), 192, dtype=np.uint8)
    noise = rng.integers(-4, 5, size=(canvas_height, canvas_width, 1), dtype=np.int16)
    background = np.clip(background.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    sx = canvas_width / 800.0
    sy = canvas_height / 1000.0
    ground_truth_corners = np.array(
        [
            [185.0 * sx, 165.0 * sy],
            [620.0 * sx, 150.0 * sy],
            [635.0 * sx, 845.0 * sy],
            [190.0 * sx, 835.0 * sy],
        ],
        dtype=np.float32,
    )

    src_corners = np.array(
        [
            [0.0, 0.0],
            [float(doc_width - 1), 0.0],
            [float(doc_width - 1), float(doc_height - 1)],
            [0.0, float(doc_height - 1)],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_corners, ground_truth_corners)
    warped_doc = cv2.warpPerspective(doc, matrix, (canvas_width, canvas_height))

    # Build a slightly wavy polygon mask (curved top edge & gentle side wave)
    mask = np.zeros((canvas_height, canvas_width), dtype=np.uint8)
    tl, tr, br, bl = ground_truth_corners
    top_pts = []
    for t in np.linspace(0.0, 1.0, 25):
        pt = (1.0 - t) * tl + t * tr
        pt[1] -= 8.0 * np.sin(np.pi * t)
        top_pts.append(pt)
    right_pts = []
    for t in np.linspace(0.0, 1.0, 25):
        pt = (1.0 - t) * tr + t * br
        pt[0] += 4.0 * np.sin(2.0 * np.pi * t)
        right_pts.append(pt)
    poly = np.vstack([top_pts, right_pts, [br, bl]]).astype(np.int32)
    cv2.fillPoly(mask, [poly], 255)

    # Subtle contact shadow along the document border
    dilated = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    border_ring = (dilated > 0) & (mask == 0)
    scene = background.copy()
    scene[border_ring] = np.clip(scene[border_ring].astype(np.int16) - 18, 0, 255).astype(np.uint8)
    scene = np.where(mask[:, :, None] > 0, warped_doc, scene)

    return scene, ground_truth_corners


def create_wooden_desk_blank_image(
    canvas_width: int = 750,
    canvas_height: int = 1000,
) -> np.ndarray:
    """Create a warm wooden-desk textured background with high HSV saturation and no paper."""
    rng = np.random.default_rng(99)
    # Warm wood tone in BGR: ~(65, 115, 165) -> high saturation in HSV
    y_grad = np.linspace(-8.0, 8.0, canvas_height, dtype=np.float32)[:, None]
    x_grad = np.linspace(-6.0, 6.0, canvas_width, dtype=np.float32)[None, :]
    grain = (3.0 * np.sin(0.06 * x_grad + 0.02 * y_grad) + x_grad + 0.5 * y_grad).astype(np.int16)
    noise = rng.integers(-4, 5, size=(canvas_height, canvas_width, 1), dtype=np.int16)

    base = np.zeros((canvas_height, canvas_width, 3), dtype=np.int16)
    base[:, :, 0] = 65 + grain + noise[:, :, 0]
    base[:, :, 1] = 115 + grain + noise[:, :, 0]
    base[:, :, 2] = 165 + grain + noise[:, :, 0]
    return np.clip(base, 0, 255).astype(np.uint8)


def create_wooden_desk_cutoff_exam_document(
    canvas_width: int = 750,
    canvas_height: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a wooden-desk scene with a white exam sheet cut off at the bottom edge.

    The sheet includes a strong inner header table (~15% area) and question rows so that
    a naive detector could falsely lock onto the inner table instead of the full page.
    """
    scene = create_wooden_desk_blank_image(canvas_width, canvas_height)

    doc_w, doc_h = 600, 900
    doc = np.full((doc_h, doc_w, 3), 242, dtype=np.uint8)

    # Prominent inner header table (~15% of scene area)
    cv2.rectangle(doc, (40, 45), (doc_w - 40, 235), (25, 25, 25), 3)
    cv2.line(doc, (40, 110), (doc_w - 40, 110), (25, 25, 25), 2)
    cv2.line(doc, (300, 45), (300, 235), (25, 25, 25), 2)
    cv2.putText(doc, "EXAM HEADER", (60, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    cv2.putText(doc, "SCORE: 100", (325, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)

    for idx in range(7):
        y = 300 + idx * 80
        cv2.putText(
            doc,
            f"Q{idx + 1}. Solve the following problem",
            (45, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (30, 30, 30),
            2,
        )

    # Bottom edge is flush with canvas bottom (y = canvas_height - 1)
    ground_truth_corners = np.array(
        [
            [65.0, 55.0],
            [685.0, 45.0],
            [float(canvas_width - 30), float(canvas_height - 1)],
            [35.0, float(canvas_height - 1)],
        ],
        dtype=np.float32,
    )
    src_corners = np.array(
        [
            [0.0, 0.0],
            [float(doc_w - 1), 0.0],
            [float(doc_w - 1), float(doc_h - 1)],
            [0.0, float(doc_h - 1)],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_corners, ground_truth_corners)
    warped = cv2.warpPerspective(doc, matrix, (canvas_width, canvas_height))

    mask = np.zeros((canvas_height, canvas_width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(ground_truth_corners).astype(np.int32), 255)
    scene = np.where(mask[:, :, None] > 0, warped, scene)
    return scene, ground_truth_corners


def create_circle_image(width: int = 800, height: int = 1000) -> np.ndarray:
    """Create a dark image containing a large white circle (not a 4-corner document)."""
    img = np.full((height, width, 3), 28, dtype=np.uint8)
    cv2.circle(img, (width // 2, height // 2), 240, (245, 245, 245), -1)
    return img
