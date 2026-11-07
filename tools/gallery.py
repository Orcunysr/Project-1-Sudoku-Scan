import glob
import json
import os
import sys

import numpy as np


def grid_table(grid, true_grid):
    rows = ""
    for r in range(9):
        rows += "<tr>"
        for c in range(9):
            v, t = grid[r][c], true_grid[r][c]
            if v == t:
                rows += f"<td>{v or ''}</td>"
            else:
                rows += f"<td class=bad>{v}/{t}</td>"
        rows += "</tr>"
    return f"<table>{rows}</table>"


def image_section(out_dir, ann_dir, result_path):
    res = json.load(open(result_path))
    name = os.path.basename(result_path).replace("_result.json", "")
    ann = json.load(open(os.path.join(ann_dir, name + ".json")))

    info = f"<p>{res['verdict']} | {res['runtime_s']} s | {' '.join(ann['conditions'])}</p>"
    if "corners" in res:
        p, t = np.array(res["corners"]), np.array(ann["corners"])
        side = np.mean([np.linalg.norm(t[i] - t[(i + 1) % 4]) for i in range(4)])
        err = np.linalg.norm(p - t, axis=1).mean() / side * 100
        info += f"<p>corner error {err:.2f} % | A3 {res['a3_corner_err_px']:.1f} px | A4 {res['a4_rms_px']:.1f} px</p>"
        info += grid_table(res["grid"], ann["grid"])

    images = ""
    for kind in ["harris", "rect_A3", "rect_A4", "rect_H4"]:
        if os.path.exists(os.path.join(out_dir, f"{name}_{kind}.png")):
            images += f"<img src='{name}_{kind}.png' title='{kind}'>"

    return f"<section><h2>{name}</h2>{info}{images}</section>"


def main(out_dir, ann_dir):
    sections = [image_section(out_dir, ann_dir, p)
                for p in sorted(glob.glob(os.path.join(out_dir, "*_result.json")))]
    style = ("body{font-family:sans-serif;margin:16px} img{height:250px;margin:4px} "
             "td{width:24px;height:24px;border:1px solid #ccc;text-align:center} "
             "td.bad{background:#fcc} table{border-collapse:collapse}")
    page = f"<!doctype html><meta charset=utf-8><style>{style}</style>" + "".join(sections)
    with open(os.path.join(out_dir, "index.html"), "w") as f:
        f.write(page)
    print("wrote", os.path.join(out_dir, "index.html"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
