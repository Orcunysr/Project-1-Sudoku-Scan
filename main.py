import os

import cv2

from sudoku_scan.preprocessed import preprocess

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


def main():
    img_bgr = cv2.imread(INPUT)
    if img_bgr is None:
        print("could not read image:", INPUT)
        return
    name = os.path.splitext(os.path.basename(INPUT))[0]

    # steps of the pipeline; comment out the ones you don't want to run
    pre = gray(img_bgr, name, OUTDIR)
    # corners = harris(pre, ...)   # next step


if __name__ == "__main__":
    main()
