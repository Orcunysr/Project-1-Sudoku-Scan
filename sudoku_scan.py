"""SudokuScan command-line interface.

    python sudoku_scan.py --input photo.jpg --outdir out/
    python sudoku_scan.py --batch images_dir/ --outdir results/
"""
import argparse
import glob
import json
import os
import time
import traceback

import cv2

from sudoku_scan.preprocessed import preprocess, to_original
from sudoku_scan.corners import find_corners, refine_corners, draw_harris_debug
from sudoku_scan.rectify import rectify
from sudoku_scan.ocr import read_grid
from sudoku_scan.validity import find_conflicts, draw_debug

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def process(path, outdir):
    t0 = time.time()
    name = os.path.splitext(os.path.basename(path))[0]
    result = {"image": os.path.basename(path), "conditions": [], "verdict": "not_found"}

    try:
        img = cv2.imread(path)
        if img is None:
            raise ValueError("could not read image")

        # Stage 1-2: preprocessing, Harris, corner selection
        pre = preprocess(img)
        corners, R, candidates = find_corners(pre["norm"], pre["binary"])
        if corners is not None:
            corners = refine_corners(pre["norm"], corners)
        cv2.imwrite(os.path.join(outdir, f"{name}_harris.png"),
                    draw_harris_debug(pre["norm"], R, candidates, corners))

        # Stage 3: rectification (None if the corners are degenerate)
        rect = None
        if corners is not None:
            corners = to_original(corners, pre["scale"])
            rect = rectify(img, corners)

        if rect is not None:
            for m in ("A3", "A4", "H4"):
                cv2.imwrite(os.path.join(outdir, f"{name}_rect_{m}.png"), rect[f"rect_{m}"])

            # Stage 5: cells + OCR on the H4 rectification (-1 = unreadable -> 0)
            grid, _ = read_grid(rect["rect_H4"])
            grid[grid < 0] = 0
            with open(os.path.join(outdir, f"{name}_grid.txt"), "w") as f:
                f.write("\n".join("".join(map(str, row)) for row in grid) + "\n")

            # Stage 6: validity
            conflicts = find_conflicts(grid)
            cv2.imwrite(os.path.join(outdir, f"{name}_debug.png"),
                        draw_debug(rect["rect_H4"], grid, conflicts))

            result.update({
                "corners": corners.tolist(),
                "A3": rect["A3"].tolist(),
                "A4": rect["A4"].tolist(),
                "H4": rect["H4"].tolist(),
                "a3_corner_err_px": rect["a3_corner_err_px"],
                "a4_rms_px": rect["a4_rms_px"],
                "grid": grid.tolist(),
                "verdict": "invalid" if conflicts else "valid",
                "conflicts": [[int(r), int(c)] for r, c in conflicts],
            })
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()

    result["runtime_s"] = round(time.time() - t0, 3)
    with open(os.path.join(outdir, f"{name}_result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"{name}: {result['verdict']}  ({result['runtime_s']} s)")
    return result


def main():
    ap = argparse.ArgumentParser(description="Read a sudoku from a photo.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="one image")
    src.add_argument("--batch", help="folder of images")
    ap.add_argument("--outdir", default="out", help="output folder")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    if args.input:
        paths = [args.input]
    else:
        paths = sorted(p for p in glob.glob(os.path.join(args.batch, "*"))
                       if p.endswith(IMAGE_EXTS))
    for p in paths:
        process(p, args.outdir)


if __name__ == "__main__":
    main()
