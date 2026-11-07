import os

import cv2

from sudoku_scan.preprocessed import preprocess, to_original
from sudoku_scan.corners import find_corners, refine_corners, draw_harris_debug

INPUT = "data/images/dev_07.jpg"   # change this to try another image
OUTDIR = "out"


def gray(img_bgr, name, outdir):
    """Stage 1: run preprocessing and save its images."""
    result = preprocess(img_bgr)

    os.makedirs(outdir, exist_ok=True)
    for key in ("gray", "norm", "binary"):
        cv2.imwrite(os.path.join(outdir, f"{name}_{key}.png"), result[key])

    print("gray done, scale:", result["scale"])
    return result


def harris(pre, name, outdir):
    """Stage 2: Harris response, candidates, corner selection, debug image.
    Returns the 4 corners (TL, TR, BR, BL) in ORIGINAL-image pixels, or None."""
    corners, R, candidates = find_corners(pre["norm"], pre["binary"])
    print("harris candidates:", len(candidates))

    if corners is not None:
        corners = refine_corners(pre["norm"], corners)

    vis = draw_harris_debug(pre["norm"], R, candidates, corners)
    cv2.imwrite(os.path.join(outdir, f"{name}_harris.png"), vis)

    if corners is None:
        print("corners: not_found")
        return None
    corners_orig = to_original(corners, pre["scale"])
    print("corners (original px):", corners_orig.round(1).tolist())
    return corners_orig


def main():
    img_bgr = cv2.imread(INPUT)
    if img_bgr is None:
        print("could not read image:", INPUT)
        return
    name = os.path.splitext(os.path.basename(INPUT))[0]

    # steps of the pipeline; comment out the ones you don't want to run
    pre = gray(img_bgr, name, OUTDIR)
    corners = harris(pre, name, OUTDIR)


if __name__ == "__main__":
    main()
