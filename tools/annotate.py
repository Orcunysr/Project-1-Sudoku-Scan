import glob
import json
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sudoku_scan.rectify import rectify
from sudoku_scan.ocr import read_grid

IMG_DIR = "data/personal/images"
ANN_DIR = "data/personal/annotations"
ZOOM = 60


def click(img, title, n, extent=None):
    print("  window:", title)
    plt.figure(figsize=(10, 10))
    plt.imshow(img, extent=extent)
    plt.title(title)
    pts = plt.ginput(n, timeout=0)
    plt.close()
    if len(pts) != n:
        sys.exit("window closed")
    return np.array(pts)


def click_corners(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    s = 1200 / max(h, w)
    small = cv2.resize(rgb, None, fx=s, fy=s)
    rough = click(small, "click TL, TR, BR, BL", 4)
    rough = (rough + 0.5) / s - 0.5

    corners = []
    for name, (x, y) in zip(["TL", "TR", "BR", "BL"], rough):
        x0, y0 = int(max(0, x - ZOOM)), int(max(0, y - ZOOM))
        x1, y1 = int(min(w, x + ZOOM)), int(min(h, y + ZOOM))
        extent = (x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5)
        p = click(rgb[y0:y1, x0:x1], name + ": click the exact outer corner", 1, extent)
        corners.append(p[0])
    return np.array(corners)


def annotate(path):
    name = os.path.basename(path)
    print("===", name)
    img = cv2.imread(path)
    corners = click_corners(img)

    grid, _ = read_grid(rectify(img, corners)["rect_H4"])
    grid[grid < 0] = 0

    ann = {
        "image": name,
        "conditions": [],
        "corners": np.round(corners, 1).tolist(),
        "grid": grid.tolist(),
    }
    out = os.path.join(ANN_DIR, name.replace(".jpg", ".json"))
    with open(out, "w") as f:
        json.dump(ann, f, indent=2)
    print("saved", out)


def main():
    os.makedirs(ANN_DIR, exist_ok=True)
    if len(sys.argv) > 1:
        paths = [os.path.join(IMG_DIR, n + ".jpg") for n in sys.argv[1:]]
    else:
        paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))
        paths = [p for p in paths if not os.path.exists(
            os.path.join(ANN_DIR, os.path.basename(p).replace(".jpg", ".json")))]
    for p in paths:
        annotate(p)


if __name__ == "__main__":
    main()
