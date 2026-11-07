# Project 1 - Sudoku Scan

COMP 482 Computer Vision, Fall 2026. Reads a printed sudoku puzzle from a phone
photograph and returns it as a 9x9 digital grid, using Harris corners, affine and
projective rectification, and Tesseract OCR.

## Setup

Requirements: Python 3.10+ and the Tesseract OCR engine.

```bash
# 1. Install the Tesseract engine (pytesseract is only a wrapper)
brew install tesseract                 # macOS
# sudo apt-get install tesseract-ocr   # Ubuntu

# 2. Create .venv and install the Python packages
./setup.sh
source .venv/bin/activate
```

`setup.sh` uses `python3`. If that is older than 3.10, run `PYTHON=python3.12 ./setup.sh`.
Manual alternative: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.

