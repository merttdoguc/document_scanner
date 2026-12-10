"""Command-line interface for the Document Scanner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import cast

from scanner import OutputMode, ScannerError, scan_file

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)


def build_parser() -> argparse.ArgumentParser:
    """Build and return the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="document-scanner",
        description="Scan documents from a single image file or a directory of images.",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Path to a single input image file or a directory containing images.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="Output directory for scanned images (default: output).",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=["color", "bw", "both"],
        default="both",
        help="Output mode: color, bw, or both (default: both).",
    )
    parser.add_argument(
        "--bilateral",
        action="store_true",
        help="Use bilateralFilter instead of GaussianBlur during preprocessing.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save intermediate debug images under <output>/debug/.",
    )
    parser.add_argument(
        "--target-height",
        type=int,
        default=500,
        help="Target height in pixels for contour detection scaling (default: 500).",
    )
    return parser


def collect_input_images(directory: Path) -> list[Path]:
    """Return direct child image files in directory sorted alphabetically."""
    return sorted(
        (
            entry
            for entry in directory.iterdir()
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda p: p.name,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning process exit code (0 on success, 1 on error)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path: Path = args.input
    output_dir: Path = args.output
    mode: OutputMode = cast(OutputMode, args.mode)
    use_bilateral: bool = bool(args.bilateral)
    debug: bool = bool(args.debug)
    target_height: int = int(args.target_height)

    if target_height <= 0:
        print(
            f"Error: --target-height must be a positive integer, got {target_height}.",
            file=sys.stderr,
        )
        return 1

    if not input_path.exists():
        print(f"Error: Input path does not exist: {input_path}", file=sys.stderr)
        return 1

    if input_path.is_file():
        try:
            saved = scan_file(
                input_path=input_path,
                output_dir=output_dir,
                mode=mode,
                use_bilateral=use_bilateral,
                target_height=target_height,
                debug=debug,
            )
        except ScannerError as exc:
            print(f"Error scanning '{input_path}': {exc}", file=sys.stderr)
            return 1

        print(f"Scanned '{input_path.name}' -> {len(saved)} file(s) saved in '{output_dir}'.")
        return 0

    if input_path.is_dir():
        image_files = collect_input_images(input_path)
        if not image_files:
            print(
                f"Error: No supported image files found in directory: {input_path}",
                file=sys.stderr,
            )
            return 1

        succeeded = 0
        failed = 0

        for image_file in image_files:
            try:
                saved = scan_file(
                    input_path=image_file,
                    output_dir=output_dir,
                    mode=mode,
                    use_bilateral=use_bilateral,
                    target_height=target_height,
                    debug=debug,
                )
            except ScannerError as exc:
                failed += 1
                print(f"Error scanning '{image_file}': {exc}", file=sys.stderr)
            else:
                succeeded += 1
                print(f"Scanned '{image_file.name}' -> {len(saved)} file(s) saved.")

        print(
            f"Batch scan complete: {succeeded} succeeded, {failed} failed "
            f"(total: {len(image_files)})."
        )
        return 1 if failed > 0 else 0

    print(
        f"Error: Input path is neither a regular file nor a directory: {input_path}",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
