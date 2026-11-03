# Project 1 - Sudoku Scan

COMP 482 Computer Vision, Fall 2026. Reads a printed sudoku puzzle from a phone
photograph and returns it as a 9x9 digital grid.

## Setup

Requires Python 3.10+ and the Tesseract OCR engine.

```bash
# 1. Tesseract engine (pytesseract is only a wrapper)
brew install tesseract                 # macOS
# sudo apt-get install tesseract-ocr   # Ubuntu

# 2. Python packages
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python sudoku_scan.py --input photo.jpg --outdir out/
python sudoku_scan.py --batch images_dir/ --outdir results/
```

For each image `<name>` the output directory receives:

| File | Content |
|---|---|
| `<name>_grid.txt` | 9 lines of 9 digits, 0 for empty cells |
| `<name>_result.json` | corners, A3/A4/H4 matrices, residuals, grid, verdict, runtime |
| `<name>_harris.png` | Harris response map with candidates and selected corners |
| `<name>_rect_A3.png`, `_rect_A4.png`, `_rect_H4.png` | 450x450 rectified images |
| `<name>_debug.png` | H4 rectification with cells, digits and conflicts |

If no puzzle is found, the result file has `"verdict": "not_found"`.

## Pipeline

- [ ] Stage 1: preprocessing
- [ ] Stage 2: Harris corner detection and corner selection
- [ ] Stage 3: A3 / A4 / H4 rectification
- [ ] Stage 4: affine versus homography comparison
- [ ] Stage 5: cell extraction and OCR
- [ ] Stage 6: validity check

## Layout

```
sudoku_scan.py        command-line entry point
sudokuscan/           pipeline modules
data/                 datasets (not committed)
notebooks/            experiments and analysis
```
