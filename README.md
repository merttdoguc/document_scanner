# Document Scanner (Python + OpenCV)

A clean, modular command-line document scanner built with Python and OpenCV. It automatically detects documents in real-world photos, corrects perspective to a top-down bird's-eye view, and produces crisp, shadow-resistant black-and-white and color scans.

## Key Features

- **Multi-Strategy Detection & Quality Scoring:** Instead of relying on a single edge detector, the scanner generates quadrilateral candidates across 3 complementary strategies (Standard/Multi-Threshold Canny Edges, HSV Saturation Masking, and Adaptive Threshold Fallback) and automatically picks the highest-scoring document.
- **Top-Down Perspective Correction:** Orders the 4 detected corners as `[TL, TR, BR, BL]`, scales them back to the original image resolution, and applies `warpPerspective` for a sharp, distortion-free output.
- **Shadow-Resistant Binarization:** Uses `cv2.adaptiveThreshold` (`ADAPTIVE_THRESH_GAUSSIAN_C`) to remove uneven lighting and shadows for clean, scan-like black-and-white results.
- **Unicode-Safe File I/O (Windows Friendly):** Uses `np.fromfile` + `cv2.imdecode` and `cv2.imencode` + `.tofile()` instead of `cv2.imread` / `cv2.imwrite`, ensuring non-ASCII paths (e.g., Turkish/international folder names) work without issues.
- **Single-File & Batch Directory CLI:** Scan one photo or an entire folder of images in a single command.
- **Debug Mode:** Passing `--debug` saves intermediate processing stages (grayscale, edge/mask map, and detected 4-corner overlay) to `<output>/debug/`—including grayscale and edge maps even when no document is detected, making troubleshooting easy.

---

## Project Structure

```text
document_scanner/
├── scanner/                 # Modular document scanning package (SRP, acyclic DAG)
│   ├── __init__.py          # Public API facade (__all__) and compatibility re-exports
│   ├── exceptions.py        # ScannerError, ImageReadError, ImageWriteError, DocumentNotFoundError
│   ├── models.py            # OutputMode, StrategyName, QuadCandidate, ScanResult
│   ├── io.py                # Unicode-safe read_image & save_image (np.fromfile / imencode)
│   ├── geometry.py          # Aspect-preserving resize, corner ordering, four-point perspective warp
│   ├── preprocess.py        # Edge preprocessing & single-map contour corner detection
│   ├── scoring.py           # Geometric quadrilateral quality scoring (area, angles, borders)
│   ├── strategies.py        # 3 detection strategies (Canny, HSV saturation, adaptive fallback)
│   ├── postprocess.py       # Shadow-resistant adaptive binarization & debug overlays
│   └── pipeline.py          # High-level scan_document & scan_file orchestration
├── main.py                  # argparse-based CLI entry point (single file & batch directory scanning)
├── requirements.txt         # Dependencies (opencv-python, numpy)
├── samples/                 # Real-world sample input photos
├── output/                  # Scanned outputs and --debug intermediate images
└── tests/                   # Synthetic document generators, unit tests, and end-to-end CLI tests (27 tests)
```

---

## How It Works

```mermaid
flowchart TD
    A["1. Image Loading<br/>(Unicode-safe np.fromfile + imdecode)"] --> B["2. Aspect-Preserving Resize<br/>(target_height=500, cv2.INTER_AREA, store ratio)"]
    B --> C["3. Multi-Strategy Candidate Generation"]
    C --> S1["Strategy 1: Standard Edges<br/>Gray + Blur/Bilateral + Canny + MORPH_CLOSE<br/>(+ CLAHE multi-threshold Canny for low-contrast)"]
    C --> S2["Strategy 2: Color / Saturation Mask<br/>HSV S-channel + Otsu + copyMakeBorder + convexHull"]
    S1 --> P["4. Shared Quality Scoring<br/>(Area 20%-95%, Convexity, 60°-120° Angles, Border Check)"]
    S2 --> P
    P -- "No valid candidates" --> S3["Strategy 3: Adaptive Fallback<br/>Bilateral + Adaptive Threshold + minAreaRect"]
    S3 --> P
    P --> D["5. Best 4-Corner Selection<br/>Order [TL, TR, BR, BL] -> rescale by ratio"]
    D --> E["6. Perspective Transform<br/>(getPerspectiveTransform + warpPerspective)"]
    E --> F["7. Output Generation<br/>color (BGR) / bw (Adaptive Threshold) / both"]
```

### 1. Preprocessing & Rescaling
- If the image height exceeds `target_height` (default `500 px`), it is downscaled with `cv2.INTER_AREA` while preserving the aspect ratio, storing `ratio = original_height / resized_height`. Images already `<= 500 px` are never upscaled (`ratio = 1.0`).
- Contour detection runs on the resized image for speed and noise stability; the winning 4 corners are then multiplied by `ratio` so the perspective crop is extracted from the **full-resolution original image**.

### 2. Three Detection Strategies
- **Strategy 1 — Standard & Low-Contrast Edges (`canny_edge`):** Converts `BGR -> GRAY`, applies `GaussianBlur` (or `bilateralFilter` with `--bilateral`), runs `Canny`, and closes gaps with `MORPH_CLOSE`. Excels on dark or clean backgrounds. Also runs CLAHE local contrast enhancement with multi-threshold Canny to catch faint edges on light desks (such as white receipts on white/gray surfaces).
- **Strategy 2 — HSV Saturation Mask (`hsv_saturation`):** Uses the HSV saturation (`S`) channel with Otsu thresholding to separate low-saturation paper from colorful or textured surfaces (e.g., wooden desks). Applies `copyMakeBorder` and `convexHull` so documents with internal tables or edges touching the bottom frame are captured cleanly as one piece.
- **Strategy 3 — Adaptive Fallback (`adaptive_fallback`):** Runs only if Strategies 1 and 2 find no valid candidate. Combines `bilateralFilter`, `adaptiveThreshold`, and rectangularity-checked `minAreaRect` as a last resort while avoiding false positives on blank backgrounds.

### 3. Quality Scoring (Automatic Selection)
Every candidate quadrilateral is scored with shared geometric rules, and the highest-scoring candidate wins automatically:
- **Convexity (`cv2.isContourConvex`):** Concave or self-intersecting (hourglass) shapes are rejected immediately.
- **Area Ratio:** Documents covering `20%–95%` of the frame receive high scores, automatically filtering out small inner tables or header boxes.
- **Corner Angles:** Interior angles in the `60°–120°` range score highest; overly acute (`<48°`) or obtuse (`>132°`) shapes are rejected.
- **Frame-Border Balance:** Allows a single edge touching the frame (e.g., bottom-cropped pages) while penalizing and rejecting full-frame (`>= 3` flush edges) background leaks.

### 4. Perspective Warping & Binarization
- The 4 corners are ordered into `[TL, TR, BR, BL]` using `x+y` (TL/BR) and `y-x` (TR/BL).
- Target `maxWidth` and `maxHeight` are computed from Euclidean edge lengths, followed by `cv2.getPerspectiveTransform` and `cv2.warpPerspective`.
- In `bw` (or `both`) mode, `cv2.adaptiveThreshold(..., cv2.ADAPTIVE_THRESH_GAUSSIAN_C, ...)` removes shadows and sharpens text.

---

## Installation

Python 3.10+ is recommended. Install the required dependencies:

```bash
pip install -r requirements.txt
```

> **Windows Note:** If `python` redirects to the Microsoft Store alias in PowerShell, use the `py` launcher instead (`py -m pip install -r requirements.txt`).

---

## Usage

### Scan a Single Image
```bash
python main.py --input samples/real_yirtik_kilavuz.png --output output --mode both --debug
```

### Batch Scan a Directory
```bash
python main.py --input samples --output output --mode both
```

### Black-and-White Only with Bilateral Filtering
```bash
python main.py -i samples/real_burusuk_fis.png -o output -m bw --bilateral
```

### CLI Options

| Option | Short | Default | Description |
|---|---|---|---|
| `--input` | `-i` | *(required)* | Path to a single input image file or a directory of images |
| `--output` | `-o` | `output` | Output directory for scanned images |
| `--mode` | `-m` | `both` | Output mode: `color`, `bw`, or `both` |
| `--bilateral` | — | `False` | Use `bilateralFilter` instead of `GaussianBlur` during preprocessing |
| `--debug` | — | `False` | Save intermediate debug images under `<output>/debug/` |
| `--target-height` | — | `500` | Target height in pixels for contour detection scaling |

Supported input formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.webp`.

### Output Naming Convention
For an input file named `document.jpg`:
- Color output: `output/document_scanned_color.png`
- Black-and-white output: `output/document_scanned_bw.png`
- Debug outputs (when `--debug` is enabled):
  - `output/debug/document_01_gray.png`
  - `output/debug/document_02_edges.png`
  - `output/debug/document_03_corners.png`

---

## Sample Results

Real-world camera examples included in this repository:

| Original Photo | Perspective-Corrected Color | Scanned Black & White |
|---|---|---|
| ![Torn manual](samples/real_yirtik_kilavuz.png) | ![Torn manual color](output/real_yirtik_kilavuz_scanned_color.png) | ![Torn manual bw](output/real_yirtik_kilavuz_scanned_bw.png) |
| ![Magazine on wood](samples/real_ahsap_dergi.png) | ![Magazine color](output/real_ahsap_dergi_scanned_color.png) | ![Magazine bw](output/real_ahsap_dergi_scanned_bw.png) |
| ![Crumpled receipt](samples/real_burusuk_fis.png) | ![Crumpled receipt color](output/real_burusuk_fis_scanned_color.png) | ![Crumpled receipt bw](output/real_burusuk_fis_scanned_bw.png) |

---

## Testing & Type Checking

Run the automated test suite (covers synthetic angled/shadowed/low-contrast documents, wooden-desk cutoff exam papers, quality scoring rules, negative cases, Unicode paths, and CLI behavior):

```bash
python -m unittest discover -s tests -v
```

Run static type checking (if `mypy` is installed):

```bash
python -m mypy scanner main.py tests
```

---

## License

This project is licensed under the [MIT License](LICENSE).
