import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sudoku_scan.preprocessed import preprocess, to_original
from sudoku_scan.corners import find_corners, refine_corners, BLOCK_SIZE, KSIZE, K, THRESH_REL

SETS = {
    "personal": ("data/personal/images", "data/personal/annotations"),
    "dev": ("data/images", "data/annotations"),
}
GRID = {
    "block_size": [2, 3, 5, 7, 9],
    "ksize": [3, 5, 7],
    "k": [0.02, 0.04, 0.06, 0.1],
    "thresh_rel": [0.0005, 0.001, 0.003, 0.01, 0.03],
}
DEFAULT = {"block_size": BLOCK_SIZE, "ksize": KSIZE, "k": K, "thresh_rel": THRESH_REL}
OUT = "report/results"


def load(name):
    img_dir, ann_dir = SETS[name]
    data = []
    for p in sorted(glob.glob(os.path.join(ann_dir, "*.json"))):
        ann = json.load(open(p))
        pre = preprocess(cv2.imread(os.path.join(img_dir, ann["image"])))
        data.append((pre, np.array(ann["corners"])))
    return data


def corner_error(corners, true):
    side = np.mean([np.linalg.norm(true[i] - true[(i + 1) % 4]) for i in range(4)])
    return np.linalg.norm(corners - true, axis=1).mean() / side * 100


def run(data, params):
    counts, raw_err, ref_err, found = [], [], [], 0
    for pre, true in data:
        corners, _, pts = find_corners(pre["norm"], pre["binary"], **params)
        counts.append(len(pts))
        if corners is None or not cv2.isContourConvex(corners.reshape(-1, 1, 2)):
            continue
        found += 1
        raw_err.append(corner_error(to_original(corners, pre["scale"]), true))
        refined = refine_corners(pre["norm"], corners)
        ref_err.append(corner_error(to_original(refined, pre["scale"]), true))
    return np.mean(counts), found, raw_err, ref_err


def study(name):
    data = load(name)
    lines = [f"## {name} set ({len(data)} images)", "",
             "Default: " + ", ".join(f"{k}={v}" for k, v in DEFAULT.items()), ""]
    for param, values in GRID.items():
        lines += [f"### {param}", "",
                  "| value | candidates (mean) | found | raw Harris err % | after cornerSubPix err % | worst % |",
                  "|---|---|---|---|---|---|"]
        for v in values:
            params = dict(DEFAULT, **{param: v})
            cand, found, raw, ref = run(data, params)
            mark = " (used)" if v == DEFAULT[param] else ""
            if ref:
                lines.append(f"| {v}{mark} | {cand:.0f} | {found}/{len(data)} | "
                             f"{np.mean(raw):.2f} | {np.mean(ref):.2f} | {max(ref):.2f} |")
            else:
                lines.append(f"| {v}{mark} | {cand:.0f} | 0/{len(data)} | - | - | - |")
            print(name, param, v, "done")
        lines.append("")
    return lines


def main():
    names = sys.argv[1:] or list(SETS)
    lines = ["# Stage 2 parameter study", "",
             "One parameter is changed at a time, the others stay at the default.", ""]
    for name in names:
        lines += study(name)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "param_study.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("saved", os.path.join(OUT, "param_study.md"))


if __name__ == "__main__":
    main()
