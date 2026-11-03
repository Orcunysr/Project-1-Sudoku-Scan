"""Stage 1: greyscale, denoising and illumination normalisation.

Every kernel size is a fraction of the working image size, so the same
parameters behave the same on a 1000 px and a 4000 px photograph.
"""
from dataclasses import dataclass

import cv2
import numpy as np

# Large inputs are downscaled so their longest side is WORK_SIZE pixels.
WORK_SIZE = 1000

# Kernel sizes as fractions of the longest side of the working image.
BLUR_FRAC = 0.004        # Gaussian denoising
BACKGROUND_FRAC = 0.04   # closing kernel for the paper-brightness estimate
ADAPTIVE_FRAC = 0.025    # adaptive-threshold neighbourhood
ADAPTIVE_C = 8           # adaptive-threshold offset (grey levels)


@dataclass
class Preprocessed:
    scale: float          # working size / original size
    color: np.ndarray     # downscaled colour image
    gray: np.ndarray      # denoised greyscale
    norm: np.ndarray      # greyscale divided by background (flat illumination)
    binary: np.ndarray    # ink = 255, paper = 0

    def to_original(self, pts):
        """Map (x, y) points from working to original-image pixels."""
        return np.asarray(pts, dtype=np.float64) / self.scale

    def to_working(self, pts):
        """Map (x, y) points from original-image to working pixels."""
        return np.asarray(pts, dtype=np.float64) * self.scale


def odd_kernel(size, frac, minimum=3):
    """An odd kernel size equal to frac * size, at least `minimum`."""
    k = max(minimum, int(round(frac * size)))
    return k if k % 2 == 1 else k + 1


def preprocess(img_bgr, work_size=WORK_SIZE):
    h, w = img_bgr.shape[:2]
    scale = min(1.0, work_size / max(h, w))
    if scale < 1.0:
        color = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        color = img_bgr.copy()
    size = max(color.shape[:2])

    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    k = odd_kernel(size, BLUR_FRAC)
    gray = cv2.GaussianBlur(gray, (k, k), 0)

    # Closing removes thin dark ink and keeps the local paper brightness;
    # dividing by it cancels shadows and gradual lighting changes.
    kb = odd_kernel(size, BACKGROUND_FRAC)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    norm = cv2.divide(gray, np.maximum(background, 1), scale=255)

    ka = odd_kernel(size, ADAPTIVE_FRAC)
    binary = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, ka, ADAPTIVE_C)
    return Preprocessed(scale=scale, color=color, gray=gray, norm=norm, binary=binary)
