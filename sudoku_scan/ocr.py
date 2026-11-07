import cv2
import numpy as np
import pytesseract

CELL = 50                  # px per cell in the rectified image
MARGIN = 6                 # px cropped from each side of a cell (grid line + corner error)
INK_BLOCK = 25             # adaptive-threshold window (about half a cell)
INK_C = 15                 # ink must be this much darker than its neighbourhood
CENTER_FRAC = 0.7          # a component counts only if its centre lies in the central 70 %
MIN_HEIGHT_FRAC = 0.35     # empty/filled: tallest kept component >= 35 % of the cell
MIN_AREA_FRAC = 0.02       # ... and its ink area >= 2 % of the cell
DIGIT_HEIGHT = 48          # digit is scaled to this height for OCR
# psm 13 = raw line; psm 10 (single char) failed on ~20 % of the dev digits
OCR_CONFIG = "--psm 13 --oem 1 -c tessedit_char_whitelist=123456789"


def ink_mask(rect_bgr):
    """Binary ink mask (ink = 255) of a rectified puzzle image."""
    gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY) if rect_bgr.ndim == 3 else rect_bgr
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, INK_BLOCK, INK_C)


def cell_crop(img, r, c, cell=CELL, margin=MARGIN):
    y, x = r * cell, c * cell
    return img[y + margin:y + cell - margin, x + margin:x + cell - margin]


def digit_mask(cell_ink, cell=CELL):
    """Keep only the connected components near the cell centre (drops grid-line
    remnants at the edges and specks). Returns the cleaned mask and the height
    of its tallest component."""
    n, lab, stats, cent = cv2.connectedComponentsWithStats(cell_ink, connectivity=8)
    h, w = cell_ink.shape
    lo_x, hi_x = w * (1 - CENTER_FRAC) / 2, w * (1 + CENTER_FRAC) / 2
    lo_y, hi_y = h * (1 - CENTER_FRAC) / 2, h * (1 + CENTER_FRAC) / 2
    keep = np.zeros_like(cell_ink)
    tallest, area = 0, 0
    for i in range(1, n):
        cx, cy = cent[i]
        if lo_x <= cx <= hi_x and lo_y <= cy <= hi_y and stats[i, cv2.CC_STAT_AREA] >= 4:
            keep[lab == i] = 255
            tallest = max(tallest, stats[i, cv2.CC_STAT_HEIGHT])
            area += stats[i, cv2.CC_STAT_AREA]
    return keep, tallest, area


def is_filled(tallest, area, cell=CELL):
    """Explicit empty/filled criterion, decided before OCR."""
    return tallest >= MIN_HEIGHT_FRAC * cell and area >= MIN_AREA_FRAC * cell * cell


def prepare(mask):
    """Make a cell OCR-friendly: crop to the digit, scale it to DIGIT_HEIGHT
    (keeping its aspect ratio), pad with white. Output: black digit on white."""
    ys, xs = np.nonzero(mask)
    digit = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = digit.shape
    digit = cv2.resize(digit, (max(1, round(w * DIGIT_HEIGHT / h)), DIGIT_HEIGHT),
                       interpolation=cv2.INTER_CUBIC)
    pad = DIGIT_HEIGHT // 2
    digit = cv2.copyMakeBorder(digit, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    return 255 - (digit > 127).astype(np.uint8) * 255


def ocr_digit(img):
    txt = pytesseract.image_to_string(img, config=OCR_CONFIG).strip()
    return int(txt[0]) if txt[:1].isdigit() and txt[0] != "0" else 0


def read_cell(mask):
    """OCR a prepared digit; if unreadable, retry with slightly thicker strokes."""
    d = ocr_digit(prepare(mask))
    if d == 0:
        d = ocr_digit(prepare(cv2.dilate(mask, np.ones((2, 2), np.uint8))))
    return d


def read_grid(rect_bgr, prepare_cells=True):
    """9x9 grid from a 450x450 rectified image (0 = empty).
    prepare_cells=False feeds the raw grey cell to OCR (for the with/without study)."""
    ink = ink_mask(rect_bgr)
    gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY) if rect_bgr.ndim == 3 else rect_bgr
    grid = np.zeros((9, 9), int)
    crops = {}
    for r in range(9):
        for c in range(9):
            mask, tallest, area = digit_mask(cell_crop(ink, r, c))
            if not is_filled(tallest, area):
                continue
            if prepare_cells:
                d, img = read_cell(mask), prepare(mask)
            else:
                img = cell_crop(gray, r, c)
                d = ocr_digit(img)
            grid[r, c] = d if d else -1        # -1 = filled but unreadable
            crops[(r, c)] = img
    return grid, crops
