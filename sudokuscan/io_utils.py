"""Reading inputs and writing the output files required by the grader."""
import json
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CORNER_ORDER = ("TL", "TR", "BR", "BL")


def list_images(directory):
    """Return the image files in a directory, sorted by name."""
    directory = Path(directory)
    return sorted(p for p in directory.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def read_image(path):
    """Read a colour image. cv2.imread applies the EXIF orientation tag."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    return img


def _to_list(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    return value


def empty_grid():
    return [[0] * 9 for _ in range(9)]


def write_grid_txt(path, grid):
    """9 lines of 9 digits, no separators, 0 for empty cells."""
    lines = ["".join(str(int(d)) for d in row) for row in grid]
    Path(path).write_text("\n".join(lines) + "\n")


def write_result_json(path, result):
    """Write the result dictionary (Appendix A schema) as JSON."""
    clean = {k: _to_list(v) for k, v in result.items()}
    Path(path).write_text(json.dumps(clean, indent=2))


def new_result(image_name):
    """A result in the not_found state; later stages fill in the fields."""
    return {
        "image": image_name,
        "corners": None,
        "A3": None,
        "A4": None,
        "H4": None,
        "a3_corner_err_px": None,
        "a4_rms_px": None,
        "grid": empty_grid(),
        "verdict": "not_found",
        "runtime_s": None,
    }
