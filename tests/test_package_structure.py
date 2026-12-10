"""Tests verifying the modular scanner package structure and re-exports."""

from __future__ import annotations

import importlib
import unittest
from pathlib import Path

import scanner

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestPackageModularity(unittest.TestCase):
    """Verify Clean Code package layout, acyclic submodule imports, and re-exports."""

    def test_monolithic_scanner_file_removed_and_package_loaded(self) -> None:
        self.assertFalse(
            (PROJECT_ROOT / "scanner.py").exists(),
            "Monolithic scanner.py should be removed after package modularization",
        )
        package_init = PROJECT_ROOT / "scanner" / "__init__.py"
        self.assertTrue(package_init.is_file())
        self.assertTrue(hasattr(scanner, "__path__"))

    def test_all_submodules_import_cleanly(self) -> None:
        submodules = (
            "scanner.exceptions",
            "scanner.models",
            "scanner.io",
            "scanner.geometry",
            "scanner.preprocess",
            "scanner.scoring",
            "scanner.strategies",
            "scanner.postprocess",
            "scanner.pipeline",
        )
        for mod_name in submodules:
            module = importlib.import_module(mod_name)
            self.assertIsNotNone(module)

    def test_public_all_and_reexports_match_submodules(self) -> None:
        expected_origins = {
            "ScannerError": "scanner.exceptions",
            "ImageReadError": "scanner.exceptions",
            "ImageWriteError": "scanner.exceptions",
            "DocumentNotFoundError": "scanner.exceptions",
            "OutputMode": "scanner.models",
            "StrategyName": "scanner.models",
            "QuadCandidate": "scanner.models",
            "ScanResult": "scanner.models",
            "read_image": "scanner.io",
            "save_image": "scanner.io",
            "resize_for_detection": "scanner.geometry",
            "order_points": "scanner.geometry",
            "four_point_transform": "scanner.geometry",
            "preprocess_edges": "scanner.preprocess",
            "find_document_corners": "scanner.preprocess",
            "score_quadrilateral": "scanner.scoring",
            "detect_document_multi_strategy": "scanner.strategies",
            "to_bw": "scanner.postprocess",
            "draw_debug_corners": "scanner.postprocess",
            "scan_document": "scanner.pipeline",
            "scan_file": "scanner.pipeline",
        }
        self.assertEqual(set(scanner.__all__), set(expected_origins.keys()))
        for symbol, mod_name in expected_origins.items():
            module = importlib.import_module(mod_name)
            self.assertIs(
                getattr(scanner, symbol),
                getattr(module, symbol),
                f"Re-exported {symbol} does not match {mod_name}.{symbol}",
            )


if __name__ == "__main__":
    unittest.main()
