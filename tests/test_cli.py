"""End-to-end CLI tests for main.py."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import scanner
from tests.synthetic import create_blank_dark_image, create_synthetic_document

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run main.py as a subprocess using the active Python interpreter."""
    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


class TestCLI(unittest.TestCase):
    """Subprocess CLI tests for single-file, batch, flags, Unicode paths, and errors."""

    def test_single_file_both_bilateral_and_debug_turkish_path(self) -> None:
        image, _ = create_synthetic_document(add_shadow=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_file = tmp_path / "şğüşıöç_girdi" / "örnek_belge.png"
            output_dir = tmp_path / "şğüşıöç_çıktı"
            scanner.save_image(input_file, image)

            proc = _run_cli(
                "--input",
                str(input_file),
                "--output",
                str(output_dir),
                "--mode",
                "both",
                "--bilateral",
                "--debug",
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr: {proc.stderr}\nstdout: {proc.stdout}")

            self.assertTrue((output_dir / "örnek_belge_scanned_color.png").is_file())
            self.assertTrue((output_dir / "örnek_belge_scanned_bw.png").is_file())
            self.assertTrue((output_dir / "debug" / "örnek_belge_01_gray.png").is_file())
            self.assertTrue((output_dir / "debug" / "örnek_belge_02_edges.png").is_file())
            self.assertTrue((output_dir / "debug" / "örnek_belge_03_corners.png").is_file())

    def test_single_file_mode_color_and_bw(self) -> None:
        image, _ = create_synthetic_document(add_shadow=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_file = tmp_path / "doc.png"
            scanner.save_image(input_file, image)

            out_color = tmp_path / "out_color"
            proc_color = _run_cli("-i", str(input_file), "-o", str(out_color), "-m", "color")
            self.assertEqual(proc_color.returncode, 0, msg=proc_color.stderr)
            self.assertTrue((out_color / "doc_scanned_color.png").is_file())
            self.assertFalse((out_color / "doc_scanned_bw.png").exists())

            out_bw = tmp_path / "out_bw"
            proc_bw = _run_cli("-i", str(input_file), "-o", str(out_bw), "-m", "bw")
            self.assertEqual(proc_bw.returncode, 0, msg=proc_bw.stderr)
            self.assertFalse((out_bw / "doc_scanned_color.png").exists())
            self.assertTrue((out_bw / "doc_scanned_bw.png").is_file())

    def test_batch_folder_success(self) -> None:
        image, _ = create_synthetic_document(add_shadow=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "batch_in"
            out_dir = tmp_path / "batch_out"
            scanner.save_image(in_dir / "a_page.jpg", image)
            scanner.save_image(in_dir / "b_page.png", image)

            proc = _run_cli("-i", str(in_dir), "-o", str(out_dir))
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue((out_dir / "a_page_scanned_color.png").is_file())
            self.assertTrue((out_dir / "a_page_scanned_bw.png").is_file())
            self.assertTrue((out_dir / "b_page_scanned_color.png").is_file())
            self.assertTrue((out_dir / "b_page_scanned_bw.png").is_file())

    def test_batch_folder_partial_failure_returns_nonzero_and_keeps_valid_outputs(self) -> None:
        valid_doc, _ = create_synthetic_document(add_shadow=True)
        blank_doc = create_blank_dark_image()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_dir = tmp_path / "mixed_in"
            out_dir = tmp_path / "mixed_out"
            scanner.save_image(in_dir / "01_valid.png", valid_doc)
            scanner.save_image(in_dir / "02_blank.png", blank_doc)

            proc = _run_cli("-i", str(in_dir), "-o", str(out_dir))
            self.assertEqual(proc.returncode, 1)
            self.assertTrue(proc.stderr.strip(), "Expected error message on stderr")
            self.assertTrue((out_dir / "01_valid_scanned_color.png").is_file())
            self.assertTrue((out_dir / "01_valid_scanned_bw.png").is_file())

    def test_error_exit_codes_for_missing_corrupt_blank_and_empty_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "out"

            # 1. Non-existent input
            proc_missing = _run_cli("-i", str(tmp_path / "nope.png"), "-o", str(out_dir))
            self.assertEqual(proc_missing.returncode, 1)
            self.assertTrue(proc_missing.stderr.strip())

            # 2. Corrupted image file
            corrupt = tmp_path / "corrupt.png"
            corrupt.write_bytes(b"corrupted-bytes")
            proc_corrupt = _run_cli("-i", str(corrupt), "-o", str(out_dir))
            self.assertEqual(proc_corrupt.returncode, 1)
            self.assertTrue(proc_corrupt.stderr.strip())

            # 3. Blank image (no document contour)
            blank = tmp_path / "blank.png"
            scanner.save_image(blank, create_blank_dark_image())
            proc_blank = _run_cli("-i", str(blank), "-o", str(out_dir))
            self.assertEqual(proc_blank.returncode, 1)
            self.assertTrue(proc_blank.stderr.strip())

            # 4. Empty folder
            empty_dir = tmp_path / "empty_dir"
            empty_dir.mkdir()
            proc_empty = _run_cli("-i", str(empty_dir), "-o", str(out_dir))
            self.assertEqual(proc_empty.returncode, 1)
            self.assertTrue(proc_empty.stderr.strip())

    def test_blank_image_with_debug_saves_gray_and_edges_and_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blank = tmp_path / "empty_scene.png"
            out_dir = tmp_path / "debug_out"
            scanner.save_image(blank, create_blank_dark_image())

            proc = _run_cli("-i", str(blank), "-o", str(out_dir), "--debug")
            self.assertEqual(proc.returncode, 1)
            self.assertTrue(proc.stderr.strip())
            self.assertTrue((out_dir / "debug" / "empty_scene_01_gray.png").is_file())
            self.assertTrue((out_dir / "debug" / "empty_scene_02_edges.png").is_file())
            self.assertFalse((out_dir / "debug" / "empty_scene_03_corners.png").exists())


if __name__ == "__main__":
    unittest.main()
