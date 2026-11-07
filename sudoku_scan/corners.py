import cv2
import numpy as np

# Harris parameters (change here for the parameter study)
BLOCK_SIZE = 5     # neighbourhood size for the structure tensor
KSIZE = 3          # Sobel aperture for the image gradients
K = 0.02           # Harris free parameter (typically 0.04-0.06)
THRESH_REL = 0.001  # keep candidates with R > THRESH_REL * max(R)



def order_corners(q):
    """TL, TR, BR, BL. Sort by angle around the centre (clockwise in image
    coordinates), then start at the corner whose next edge is the most
    horizontal: that edge is the top edge. Always gives 4 different points."""
    q = np.asarray(q, np.float32).reshape(4, 2)
    c = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    edge = np.roll(q, -1, axis=0) - q
    start = np.argmin(np.abs(np.arctan2(edge[:, 1], edge[:, 0])))
    return np.roll(q, -start, axis=0)
 
 
def find_corners(norm, binary, block_size=BLOCK_SIZE, ksize=KSIZE, k=K,
                 thresh_rel=THRESH_REL):
    """The 4 corners of the sudoku grid: TL, TR, BR, BL (x, y).
    Returns (corners or None, R, pts): R = Harris response, pts = all candidates
    (both needed for the _harris.png debug image)."""
 
    R = cv2.cornerHarris(np.float32(norm), block_size, ksize, k)
    peak = R == cv2.dilate(R, np.ones((5, 5)))
    ys, xs = np.nonzero(peak & (R > thresh_rel * R.max()))
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
 
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts or len(pts) < 4:
        return None, R, pts                          # not_found instead of crash
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea)).reshape(-1, 2)
    peri = cv2.arcLength(hull, True)
    approx = None
    for frac in np.arange(0.01, 0.105, 0.005):      # epsilon: 1 % ... 10 % of the perimeter
        a = cv2.approxPolyDP(hull, frac * peri, True)
        if len(a) == 4:
            approx = a
            break
    if approx is None:
        return None, R, pts                          # no 4-corner shape: not_found
    rough = order_corners(approx.reshape(4, 2).astype(np.float32))
 
    corners = []
    for p in rough:
        dist = np.linalg.norm(pts - p, axis=1)
        if dist.min() >= 30:
            return None, R, pts                      # no Harris corner nearby: the final
                                                     # corners must come from Harris
        corners.append(pts[dist.argmin()])
    if len({tuple(p) for p in corners}) < 4:
        return None, R, pts                          # two rough corners snapped to one point
    return order_corners(corners), R, pts
 
 
def refine_corners(norm, corners, win_frac=0.004):
    """Sub-pixel refinement of the selected Harris corners (allowed by Stage 2)."""
    W = norm.shape[1]
    w = max(2, int(round(W * win_frac)))
    pts = np.asarray(corners, np.float32).reshape(-1, 1, 2).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    cv2.cornerSubPix(norm, pts, (w, w), (-1, -1), crit)
    return pts.reshape(-1, 2)
 
 
def draw_harris_debug(norm, R, candidates, corners=None):
    """Response map (colour) with all candidates (green) and the 4 selected corners (red)."""
    vis = cv2.normalize(np.maximum(R, 0), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    vis = cv2.applyColorMap(cv2.equalizeHist(vis), cv2.COLORMAP_JET)
    vis = cv2.addWeighted(vis, 0.6, cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR), 0.4, 0)
    for x, y in candidates:
        cv2.circle(vis, (int(x), int(y)), 2, (0, 255, 0), -1)
    if corners is not None:
        for i, (x, y) in enumerate(corners):
            cv2.circle(vis, (int(round(x)), int(round(y))), 8, (0, 0, 255), 2)
            cv2.putText(vis, ("TL", "TR", "BR", "BL")[i], (int(x) + 10, int(y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return vis