import cv2
import numpy as np

def odd(n):
    n = int(round(n))
    return max(3, n if n % 2 == 1 else n + 1)

def to_original(pts, scale):
    """Working-image pixels -> original-image pixels.
    Pixel centres sit on integer coordinates (OpenCV convention), so the
    +0.5 / -0.5 shift keeps them aligned when the image was resized."""
    return (np.asarray(pts, dtype=np.float64) + 0.5) / scale - 0.5


def preprocess(img_bgr, work_width=1000, C=15):

    h, w = img_bgr.shape[:2]
    scale = work_width / w if w > work_width else 1.0
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA)

  
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    W = gray.shape[1]
 
    blur = cv2.GaussianBlur(gray, (odd(W * 0.003),) * 2, 0)

    
    bg = cv2.GaussianBlur(blur, (odd(W * 0.08),) * 2, 0)
    norm = cv2.divide(blur, bg, scale=255)

    binary = cv2.adaptiveThreshold(
        norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
        odd(W * 0.03), C)   # C=15

    return {"gray": gray, "norm": norm, "binary": binary, "scale": scale}