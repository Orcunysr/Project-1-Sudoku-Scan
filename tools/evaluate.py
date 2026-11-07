import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sudoku_scan.preprocessed import preprocess, to_original
from sudoku_scan.corners import find_corners, refine_corners
from sudoku_scan.rectify import rectify
from sudoku_scan.ocr import read_grid

SETS = {
    "dev": ("data/images", "data/annotations"),
    "personal": ("data/personal/images", "data/personal/annotations"),
}
OUT = "report/results"


def side_length(c):
    return np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)])


def run_image(path):
    start = time.time()
    img = cv2.imread(path)
    pre = preprocess(img)
    corners, _, _ = find_corners(pre["norm"], pre["binary"])
    if corners is None:
        return None
    corners = to_original(refine_corners(pre["norm"], corners), pre["scale"])
    rect = rectify(img, corners)
    if rect is None:
        return None
    grid, _ = read_grid(rect["rect_H4"])
    runtime = time.time() - start
    raw, _ = read_grid(rect["rect_H4"], prepare_cells=False)
    grid[grid < 0] = 0
    raw[raw < 0] = 0
    return corners, grid, raw, rect, runtime


def evaluate(name):
    img_dir, ann_dir = SETS[name]
    rows = []
    for ann_path in sorted(glob.glob(os.path.join(ann_dir, "*.json"))):
        ann = json.load(open(ann_path))
        true_corners = np.array(ann["corners"])
        true_grid = np.array(ann["grid"])

        row = {"image": ann["image"], "conditions": " ".join(ann["conditions"])}
        try:
            result = run_image(os.path.join(img_dir, ann["image"]))
            row["crashed"] = 0
        except Exception as e:
            result = None
            row["crashed"] = 1
            print("  crash:", e)

        if result is None:
            row["found"] = 0
            grid = np.zeros((9, 9), int)
        else:
            corners, grid, raw, rect, runtime = result
            err = np.linalg.norm(corners - true_corners, axis=1).mean()
            row.update({
                "found": 1,
                "corner_err_pct": round(err / side_length(true_corners) * 100, 3),
                "cell_acc_raw": round((raw == true_grid).mean(), 4),
                "a3_corner_err_px": round(rect["a3_corner_err_px"], 2),
                "a4_rms_px": round(rect["a4_rms_px"], 2),
                "runtime_s": round(runtime, 2),
            })

        row["cell_acc"] = round((grid == true_grid).mean(), 4)
        row["exact"] = int((grid == true_grid).all())
        row["tp"] = int(((grid > 0) & (true_grid > 0)).sum())
        row["fp"] = int(((grid > 0) & (true_grid == 0)).sum())
        row["fn"] = int(((grid == 0) & (true_grid > 0)).sum())
        rows.append(row)
        print(name, row["image"], "found" if row["found"] else "NOT FOUND",
              row.get("corner_err_pct", ""), row["cell_acc"])
    return rows


def summary_line(label, rows):
    n = len(rows)
    found = [r for r in rows if r["found"]]
    err = [r["corner_err_pct"] for r in found]
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    acc = np.mean([r["cell_acc"] for r in rows]) * 100
    exact = sum(r["exact"] for r in rows)
    robust = sum(1 for r in rows if not r["crashed"] and r.get("runtime_s", 0) <= 20)
    err_txt = f"{np.mean(err):.2f} | {max(err):.2f}" if err else "- | -"
    return (f"| {label} | {n} | {len(found)}/{n} | {err_txt} | {acc:.2f} | "
            f"{f1:.4f} | {exact}/{n} | {robust}/{n} |")


def write_report(name, rows):
    os.makedirs(OUT, exist_ok=True)

    keys = ["image", "conditions", "found", "crashed", "corner_err_pct", "cell_acc",
            "cell_acc_raw", "exact", "a3_corner_err_px", "a4_rms_px", "runtime_s"]
    with open(os.path.join(OUT, name + "_per_image.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"# Results: {name} set",
        "",
        "| Subset | Images | Found | Corner err mean % | Corner err max % | Cell acc % "
        "| Empty-cell F1 | Exact grids | Robust |",
        "|---|---|---|---|---|---|---|---|---|",
        summary_line("All", rows),
    ]
    for c in ["C1", "C2", "C3", "C4", "C5"]:
        subset = [r for r in rows if c in r["conditions"].split()]
        if subset:
            lines.append(summary_line(c, subset))

    found = [r for r in rows if r["found"]]
    if found:
        lines += [
            "",
            "| OCR | Cell acc % (found images) |",
            "|---|---|",
            f"| With preparation | {np.mean([r['cell_acc'] for r in found]) * 100:.2f} |",
            f"| Raw cells | {np.mean([r['cell_acc_raw'] for r in found]) * 100:.2f} |",
        ]

    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, name + "_summary.md"), "w") as f:
        f.write(text)
    print(text)


def main():
    names = sys.argv[1:] or list(SETS)
    for name in names:
        rows = evaluate(name)
        if rows:
            write_report(name, rows)


if __name__ == "__main__":
    main()
