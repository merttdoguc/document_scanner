"""Unit and end-to-end pipeline tests for scanner.py."""

from __future__ import annotations

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

import scanner
from tests.synthetic import (
    create_blank_dark_image,
    create_low_contrast_wavy_document,
    create_small_quad_image,
    create_synthetic_document,
)


class TestUnicodeIO(unittest.TestCase):
    """Tests for Unicode-safe image reading and writing."""

    def test_read_and_save_turkish_path(self) -> None:
        image, _ = create_synthetic_document()
        with tempfile.TemporaryDirectory() as tmp:
            turkish_dir = Path(tmp) / "şğüşıöç_Masaüstü"
            img_path = turkish_dir / "örnek_belge.png"
            saved_path = scanner.save_image(img_path, image)
            self.assertTrue(saved_path.is_file())

            loaded = scanner.read_image(saved_path)
            self.assertEqual(loaded.shape, image.shape)
            self.assertEqual(loaded.dtype, np.uint8)
            np.testing.assert_array_equal(loaded, image)

    def test_read_missing_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "olmayan_dosya.png"
            with self.assertRaises(scanner.ImageReadError):
                scanner.read_image(missing)

    def test_read_directory_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(scanner.ImageReadError):
                scanner.read_image(tmp)

    def test_read_empty_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_file = Path(tmp) / "bos.png"
            empty_file.write_bytes(b"")
            with self.assertRaises(scanner.ImageReadError):
                scanner.read_image(empty_file)

    def test_read_corrupted_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "bozuk.png"
            bad_file.write_bytes(b"not-a-valid-png-image-payload-123456")
            with self.assertRaises(scanner.ImageReadError):
                scanner.read_image(bad_file)


class TestGeometryHelpers(unittest.TestCase):
    """Tests for resizing and corner ordering helpers."""

    def test_resize_for_detection_downscales_large_image(self) -> None:
        large = np.zeros((1000, 800, 3), dtype=np.uint8)
        resized, ratio = scanner.resize_for_detection(large, target_height=500)
        self.assertEqual(resized.shape, (500, 400, 3))
        self.assertAlmostEqual(ratio, 2.0, places=5)

    def test_resize_for_detection_does_not_upscale_small_or_exact(self) -> None:
        exact = np.zeros((500, 400, 3), dtype=np.uint8)
        resized_exact, ratio_exact = scanner.resize_for_detection(exact, target_height=500)
        self.assertEqual(resized_exact.shape, (500, 400, 3))
        self.assertEqual(ratio_exact, 1.0)
        self.assertIsNot(resized_exact, exact)

        small = np.zeros((300, 200, 3), dtype=np.uint8)
        resized_small, ratio_small = scanner.resize_for_detection(small, target_height=500)
        self.assertEqual(resized_small.shape, (300, 200, 3))
        self.assertEqual(ratio_small, 1.0)
        self.assertIsNot(resized_small, small)

    def test_order_points_all_permutations(self) -> None:
        expected = np.array(
            [
                [100.0, 120.0],  # TL
                [600.0, 150.0],  # TR
                [580.0, 850.0],  # BR
                [90.0, 820.0],   # BL
            ],
            dtype=np.float32,
        )
        for perm in itertools.permutations(range(4)):
            shuffled = expected[list(perm)]
            ordered = scanner.order_points(shuffled)
            self.assertEqual(ordered.dtype, np.float32)
            self.assertEqual(ordered.shape, (4, 2))
            np.testing.assert_allclose(ordered, expected, atol=1e-5)


class TestDocumentDetectionAndPipeline(unittest.TestCase):
    """Tests for corner detection, binarization, and scan_document."""

    def test_find_document_corners_and_scan_accuracy(self) -> None:
        image, gt_corners = create_synthetic_document(add_shadow=True)
        result = scanner.scan_document(image, mode="both", debug=True)

        self.assertIsInstance(result, scanner.ScanResult)
        self.assertEqual(result.corners_original.shape, (4, 2))
        self.assertEqual(result.corners_original.dtype, np.float32)
        self.assertGreater(result.ratio, 1.0)

        distances = np.linalg.norm(result.corners_original - gt_corners, axis=1)
        max_err = float(np.max(distances))
        self.assertLess(
            max_err,
            15.0,
            f"Corner error {max_err:.2f} px exceeds 15 px threshold: {distances}",
        )

        # Warped color & bw checks
        self.assertEqual(result.warped_color.ndim, 3)
        self.assertEqual(result.warped_color.shape[2], 3)
        self.assertEqual(result.warped_color.dtype, np.uint8)

        self.assertIsNotNone(result.warped_bw)
        assert result.warped_bw is not None
        self.assertEqual(result.warped_bw.ndim, 2)
        self.assertEqual(result.warped_bw.dtype, np.uint8)
        self.assertTrue(set(np.unique(result.warped_bw).tolist()).issubset({0, 255}))

        # Debug dictionary checks
        self.assertEqual(set(result.debug_images.keys()), {"gray", "edges", "corners"})

    def test_find_document_corners_rejects_blank_and_small_quad(self) -> None:
        for bad_image in (create_blank_dark_image(), create_small_quad_image()):
            resized, _ = scanner.resize_for_detection(bad_image)
            _, edges = scanner.preprocess_edges(resized)
            with self.assertRaises(scanner.DocumentNotFoundError):
                scanner.find_document_corners(edges)

            with self.assertRaises(scanner.DocumentNotFoundError):
                scanner.scan_document(bad_image)

    def test_to_bw_preserves_white_paper_and_black_text_under_shadow(self) -> None:
        image, gt_corners = create_synthetic_document(add_shadow=True)
        warped = scanner.four_point_transform(image, gt_corners)
        bw = scanner.to_bw(warped)

        self.assertEqual(bw.ndim, 2)
        self.assertEqual(bw.dtype, np.uint8)
        unique_vals = set(np.unique(bw).tolist())
        self.assertTrue(unique_vals.issubset({0, 255}))

        white_ratio = float(np.mean(bw == 255))
        black_ratio = float(np.mean(bw == 0))
        self.assertGreater(white_ratio, 0.75, "Paper background should be mostly white")
        self.assertGreater(black_ratio, 0.01, "Text strokes should remain black")

    def test_scan_document_modes_bilateral_and_no_debug(self) -> None:
        image, gt_corners = create_synthetic_document(add_shadow=True)

        color_only = scanner.scan_document(image, mode="color", debug=False)
        self.assertIsNone(color_only.warped_bw)
        self.assertEqual(color_only.debug_images, {})

        bw_mode = scanner.scan_document(image, mode="bw", use_bilateral=True, debug=False)
        self.assertIsNotNone(bw_mode.warped_bw)
        self.assertEqual(bw_mode.debug_images, {})

        distances = np.linalg.norm(bw_mode.corners_original - gt_corners, axis=1)
        self.assertLess(float(np.max(distances)), 15.0)

    def test_scan_file_creates_expected_outputs(self) -> None:
        image, _ = create_synthetic_document(add_shadow=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / "belge_ğüşiöç.png"
            out_dir = tmp_path / "çıktı"
            scanner.save_image(input_path, image)

            outputs = scanner.scan_file(
                input_path=input_path,
                output_dir=out_dir,
                mode="both",
                use_bilateral=False,
                debug=True,
            )
            self.assertTrue(outputs)
            for saved in outputs.values():
                self.assertTrue(saved.is_file(), f"Missing output file: {saved}")

    def test_low_contrast_wavy_document_succeeds_via_fallback(self) -> None:
        image, gt_corners = create_low_contrast_wavy_document()
        result = scanner.scan_document(image, mode="both", debug=True)

        distances = np.linalg.norm(result.corners_original - gt_corners, axis=1)
        max_err = float(np.max(distances))
        self.assertLess(
            max_err,
            15.0,
            f"Low-contrast corner error {max_err:.2f} px exceeds 15 px: {distances}",
        )
        self.assertEqual(set(result.debug_images.keys()), {"gray", "edges", "corners"})
        self.assertIsNotNone(result.warped_bw)

    def test_scan_file_failure_saves_debug_gray_and_edges_only(self) -> None:
        blank = create_blank_dark_image()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / "bos_belge.png"
            out_dir = tmp_path / "out_debug"
            scanner.save_image(input_path, blank)

            with self.assertRaises(scanner.DocumentNotFoundError):
                scanner.scan_file(input_path=input_path, output_dir=out_dir, debug=True)

            self.assertTrue((out_dir / "debug" / "bos_belge_01_gray.png").is_file())
            self.assertTrue((out_dir / "debug" / "bos_belge_02_edges.png").is_file())
            self.assertFalse((out_dir / "debug" / "bos_belge_03_corners.png").exists())

    def test_real_receipt_sample_if_present(self) -> None:
        sample_path = Path(__file__).resolve().parent.parent / "samples" / "fatura_photo.jpeg"
        if not sample_path.is_file():
            self.skipTest("Personal sample samples/fatura_photo.jpeg is not present")

        image = scanner.read_image(sample_path)
        result = scanner.scan_document(image, mode="both", debug=True)
        self.assertEqual(result.corners_original.shape, (4, 2))
        self.assertIsNotNone(result.warped_bw)
        self.assertGreater(result.warped_color.shape[0], 100)
        self.assertGreater(result.warped_color.shape[1], 100)


if __name__ == "__main__":
    unittest.main()
