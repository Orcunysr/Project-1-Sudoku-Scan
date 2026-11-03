"""Stage 2a: Harris response, candidate extraction and the debug image.

This module turns cv2.cornerHarris output into a small set of discrete
candidate points. Choosing the four puzzle corners from those candidates
is done separately, in corners.py.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from sudokuscan.preprocess import odd_kernel


@dataclass
class HarrisParams:
    block_frac: float = 0.006   # blockSize as a fraction of the longest side
    ksize: int = 3              # Sobel aperture (1, 3, 5 or 7)
    k: float = 0.04             # Harris free parameter
    rel_thresh: float = 0.01    # keep R > rel_thresh * max(R)
    nms_frac: float = 0.012     # NMS radius as a fraction of the longest side
    max_candidates: int = 2000  # strongest local maxima kept before greedy NMS


def harris_response(img, params=HarrisParams()):
    """Harris response map R for a single-channel image."""
    size = max(img.shape[:2])
    block_size = max(2, int(round(params.block_frac * size)))
    return cv2.cornerHarris(np.float32(img), block_size, params.ksize, params.k)


def harris_candidates(R, params=HarrisParams()):
    """Threshold R relative to its maximum and apply non-maximum suppression.

    Returns (points, responses): points is an (N, 2) float array of (x, y)
    in the coordinates of R, sorted by decreasing response.
    """
    size = max(R.shape[:2])
    rmax = float(R.max())
    if rmax <= 0:
        return np.empty((0, 2)), np.empty(0)

    # 1. Local maxima: a pixel survives if it equals the maximum of its window.
    win = odd_kernel(size, params.nms_frac)
    local_max = cv2.dilate(R, cv2.getStructuringElement(cv2.MORPH_RECT, (win, win)))
    mask = (R >= local_max) & (R > params.rel_thresh * rmax)
    ys, xs = np.nonzero(mask)
    resp = R[ys, xs]
    order = np.argsort(-resp)[: params.max_candidates]
    pts = np.stack([xs[order], ys[order]], axis=1).astype(np.float64)
    resp = resp[order]

    # 2. Greedy suppression removes plateaus (several equal maxima in one
    #    window) so that each physical corner gives exactly one point.
    radius = win / 2.0
    keep = []
    for i, p in enumerate(pts):
        if all(np.hypot(*(p - pts[j])) >= radius for j in keep):
            keep.append(i)
    return pts[keep], resp[keep]


def refine_subpixel(gray, pts, window_frac=0.005):
    """Refine corner positions with cv2.cornerSubPix (working coordinates)."""
    if len(pts) == 0:
        return np.asarray(pts, dtype=np.float64)
    size = max(gray.shape[:2])
    w = max(2, int(round(window_frac * size)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2).copy()
    cv2.cornerSubPix(gray, p, (w, w), (-1, -1), criteria)
    return p.reshape(-1, 2).astype(np.float64)


def draw_harris_debug(R, candidates, selected=None):
    """Colour-mapped response map with candidates (green) and the four
    selected corners (red, labelled TL TR BR BL)."""
    Rpos = np.maximum(R, 0)
    vis = np.log1p(Rpos / (Rpos.max() + 1e-12) * 1000.0)
    vis = cv2.normalize(vis, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    vis = cv2.applyColorMap(vis, cv2.COLORMAP_INFERNO)

    size = max(R.shape[:2])
    r_small = max(2, size // 300)
    for x, y in candidates:
        cv2.circle(vis, (int(round(x)), int(round(y))), r_small, (0, 255, 0), -1)
    if selected is not None:
        for label, (x, y) in zip(("TL", "TR", "BR", "BL"), selected):
            c = (int(round(x)), int(round(y)))
            cv2.circle(vis, c, r_small * 5, (0, 0, 255), 2)
            cv2.putText(vis, label, (c[0] + 8, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        size / 1500, (0, 0, 255), 2)
    cv2.putText(vis, f"candidates: {len(candidates)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, size / 1500, (255, 255, 255), 2)
    return vis
