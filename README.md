# Project 1 - Sudoku Scan

COMP 482 Computer Vision, Fall 2026.

The program reads a printed sudoku from a phone photo. It finds the four corners
with Harris, rectifies the puzzle (A3, A4 and H4), reads the digits with
Tesseract and checks the sudoku rules.

## Setup

You need Python 3.10+ and Tesseract.

```bash
brew install tesseract                  # macOS
# sudo apt-get install tesseract-ocr    # Ubuntu

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

One image:

```bash
python sudoku_scan.py --input photo.jpg --outdir out/
```

A folder of images:

```bash
python sudoku_scan.py --batch images_dir/ --outdir results/
```

## Output

For each image `<name>`:

| File | Content |
|---|---|
| `<name>_grid.txt` | 9 lines of 9 digits, 0 = empty |
| `<name>_result.json` | corners, A3/A4/H4 matrices, A3 and A4 errors, grid, verdict, runtime |
| `<name>_harris.png` | Harris response, all candidates and the 4 chosen corners |
| `<name>_rect_A3.png`, `_rect_A4.png`, `_rect_H4.png` | the three 450x450 rectifications |
| `<name>_debug.png` | H4 image with cells, read digits and conflicting cells in red |

If no puzzle is found, the JSON has `"verdict": "not_found"`.

## Code

| File | Stage |
|---|---|
| `sudoku_scan/preprocessed.py` | 1. greyscale, blur, illumination normalisation, threshold |
| `sudoku_scan/corners.py` | 2. Harris response, candidates, corner selection |
| `sudoku_scan/rectify.py` | 3. A3, A4 and H4 rectification |
| `sudoku_scan/ocr.py` | 5. cells, empty-cell test, OCR |
| `sudoku_scan/validity.py` | 6. rule check and debug image |
| `analysis/stage4.py` | 4. affine vs homography comparison |
| `tools/evaluate.py` | metrics on an annotated set |
| `tools/param_study.py` | Harris parameter study |
| `tools/annotate.py` | corner annotation tool |
| `tools/gallery.py` | HTML page of the outputs |

## Evaluation

These scripts need the data folders, which are not in the repository:

- development set (from the course): `data/images/`, `data/annotations/`
- my dataset (from the LMS zip): copy `dataset/images` and `dataset/annotations`
  to `data/personal/images/` and `data/personal/annotations/`

```bash
python tools/evaluate.py            # metrics, writes report/results/
python tools/param_study.py         # Harris parameter study
python sudoku_scan.py --batch data/personal/images --outdir out/personal
python analysis/stage4.py           # Stage 4 figures, writes report/stage4/
```
