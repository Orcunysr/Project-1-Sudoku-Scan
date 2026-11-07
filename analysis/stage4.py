import glob
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sudoku_scan.ocr import read_grid

RESULTS_DIR = "out/personal"
ANN_DIR = "data/personal/annotations"
OUT_DIR = "report/stage4"
MODELS = ("A3", "A4", "H4")
IDEAL = np.arange(0, 451, 50)
WIN = 25


def load_results(results_dir, ann_dir):
    rows = []
    for path in sorted(glob.glob(f"{results_dir}/*_result.json")):
        name = os.path.basename(path).replace("_result.json", "")
        r = json.load(open(path))
        if r.get("corners") is None:
            continue
        rows.append({
            "name": name,
            "corners": np.array(r["corners"], dtype=float),
            "a3_err": r["a3_corner_err_px"],
            "a4_rms": r["a4_rms_px"],
            "gt_grid": np.array(json.load(open(f"{ann_dir}/{name}.json"))["grid"]),
            "rect": {m: cv2.imread(f"{results_dir}/{name}_rect_{m}.png", cv2.IMREAD_GRAYSCALE)
                     for m in MODELS},
        })
    return rows


def obliqueness(corners):
    tl, tr, br, bl = corners
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    return max(max(top, bottom) / min(top, bottom), max(left, right) / min(left, right))


def line_positions(img, axis):
    binary = 255 - img
    size = (40, 1) if axis == 1 else (1, 40)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, size)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    profile = opened.sum(axis=axis)
    n = len(profile)
    peaks = []
    for p in IDEAL:
        lo, hi = max(p - WIN, 0), min(p + WIN + 1, n)
        peak = lo + np.argmax(profile[lo:hi])
        if (lo > 0 and peak == lo) or (hi < n and peak == hi - 1):
            peaks.append(np.nan)
        else:
            peaks.append(peak)
    return np.array(peaks, dtype=float)


def line_deviation(positions):
    dev = np.abs(positions - IDEAL)
    lost = int(np.isnan(dev).sum())
    dev[np.isnan(dev)] = WIN
    return dev.mean(), dev.max(), lost


def straightness(img, axis):
    if axis == 1:
        a, b = img[:, :225], img[:, 225:]
    else:
        a, b = img[:225], img[225:]
    return line_positions(a, axis) - line_positions(b, axis)


def ocr_accuracy(img, gt_grid):
    grid, _ = read_grid(img)
    grid[grid < 0] = 0
    wrong = grid != gt_grid
    return 1 - wrong.mean(), wrong


def plot(rows, keys, ylabel, path, hline=None):
    x = [r["obl"] for r in rows]
    colors = {"A3": "tab:blue", "A4": "tab:orange", "H4": "tab:green"}
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4), sharey=True)
    for ax, (model, key) in zip(axes, keys):
        ax.scatter(x, [r[key] for r in rows], color=colors[model])
        for r in rows:
            ax.annotate(r["name"][-2:], (r["obl"], r[key]), textcoords="offset points",
                        xytext=(4, 4), fontsize=8, color="gray")
        if hline:
            ax.axhline(hline, color="gray", linestyle="--")
        ax.set_title(model)
        ax.set_xlabel("obliqueness")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residuals(rows, path):
    plot(rows, [("A3", "a3_err"), ("A4", "a4_rms")], "corner error (px)", path)


def side_by_side_figure(row, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, m in zip(axes, MODELS):
        ax.imshow(row["rect"][m], cmap="gray")
        for p in IDEAL:
            ax.axhline(min(p, 449), color="red", linewidth=0.6)
            ax.axvline(min(p, 449), color="red", linewidth=0.6)
        ax.set_title(f"{m}  max dev {row[m + '_max']:.0f} px  OCR {row[m + '_ocr']}/81")
        ax.axis("off")
    fig.suptitle(f"{row['name']}  obliqueness {row['obl']:.2f}")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_results(RESULTS_DIR, ANN_DIR)
    wrong_count = {m: np.zeros((9, 9), int) for m in MODELS}

    for r in rows:
        print("processing", r["name"], "...", flush=True)
        r["obl"] = obliqueness(r["corners"])
        for m in MODELS:
            img = r["rect"][m]
            mv, xv, lv = line_deviation(line_positions(img, 0))
            mh, xh, lh = line_deviation(line_positions(img, 1))
            r[m + "_mean"] = (mv + mh) / 2
            r[m + "_max"] = max(xv, xh)
            r[m + "_lost"] = lv + lh
            r[m + "_slant"] = np.nanmax(np.abs(np.r_[straightness(img, 0), straightness(img, 1)]))
            acc, wrong = ocr_accuracy(img, r["gt_grid"])
            r[m + "_ocr"] = round(acc * 81)
            wrong_count[m] += wrong

    rows.sort(key=lambda r: r["obl"])

    print("image, obliqueness, A3 err, A4 rms")
    for r in rows:
        print(r["name"], f"{r['obl']:.3f}", f"{r['a3_err']:.1f}", f"{r['a4_rms']:.1f}")

    print("\nimage, model, mean, max, lost, slant")
    for r in rows:
        for m in MODELS:
            print(r["name"], m, f"{r[m + '_mean']:.1f}", f"{r[m + '_max']:.0f}",
                  r[m + "_lost"], f"{r[m + '_slant']:.0f}")

    print("\nimage, A3, A4, H4 (correct of 81)")
    for r in rows:
        print(r["name"], r["A3_ocr"], r["A4_ocr"], r["H4_ocr"])

    for m in MODELS:
        print(f"\n{m} wrong cells\n{wrong_count[m]}")

    plot_residuals(rows, f"{OUT_DIR}/fig1_residual.png")
    plot(rows, [(m, m + "_mean") for m in MODELS], "mean line deviation (px)",
         f"{OUT_DIR}/fig2_lines.png", hline=WIN)
    plot(rows, [(m, m + "_ocr") for m in MODELS], "correct cells (of 81)", f"{OUT_DIR}/fig3_ocr.png")
    side_by_side_figure(rows[-1], f"{OUT_DIR}/fig4_most_oblique.png")


if __name__ == "__main__":
    main()