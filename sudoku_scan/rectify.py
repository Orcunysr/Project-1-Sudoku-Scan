import cv2
import numpy as np

CELL = 50                 # px per cell
SIZE = 9 * CELL           # 450
A3_POINTS = (0, 1, 3)     # TL, TR, BL  (indices into TL, TR, BR, BL)


def target_corners(size=SIZE):
    # pixel centres at integers -> outer edge at -0.5 and size-0.5
    a, b = -0.5, size - 0.5
    return np.float32([[a, a], [b, a], [b, b], [a, b]])


def rectify(img, corners, size=SIZE, a3_points=A3_POINTS):
    """corners: TL, TR, BR, BL in original-image pixels. Returns None if the
    corners do not form a proper quadrilateral (then the puzzle is not_found)."""
    src = np.float32(corners)
    dst = target_corners(size)
    if not cv2.isContourConvex(src.reshape(-1, 1, 2)) or cv2.contourArea(src) < 100:
        return None

    # A3: affine from 3 points; measure where the unused corner lands
    i = list(a3_points)
    A3 = cv2.getAffineTransform(src[i], dst[i])
    unused = [j for j in range(4) if j not in i][0]
    landed = A3 @ np.append(src[unused], 1.0)
    a3_err = float(np.linalg.norm(landed - dst[unused]))

    # A4: least-squares affine (huge threshold = all 4 points are inliers)
    A4, _ = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
                                 ransacReprojThreshold=1e9, refineIters=100)
    res = (src @ A4[:, :2].T + A4[:, 2]) - dst
    a4_rms = float(np.sqrt((res ** 2).sum(axis=1).mean()))

    # H4: homography, exact on all 4 corners
    H4 = cv2.getPerspectiveTransform(src, dst)
    h4_res = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H4).reshape(-1, 2) - dst
    h4_max = float(np.abs(h4_res).max())

    out = (size, size)
    return {
        "A3": A3, "A4": A4, "H4": H4,
        "rect_A3": cv2.warpAffine(img, A3, out),
        "rect_A4": cv2.warpAffine(img, A4, out),
        "rect_H4": cv2.warpPerspective(img, H4, out),
        "a3_corner_err_px": a3_err,
        "a4_rms_px": a4_rms,
        "h4_max_err_px": h4_max,
    }
