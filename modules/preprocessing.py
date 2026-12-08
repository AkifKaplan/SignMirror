"""Image preprocessing and color space conversions (Section 5.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class PreprocessedFrame:
    """Container for all color-space representations produced from a BGR frame."""

    bgr: np.ndarray
    blurred: np.ndarray
    gray: np.ndarray
    hsv: np.ndarray
    ycrcb: np.ndarray
    rgb: np.ndarray


def preprocess_frame(
    frame: np.ndarray,
    blur_kernel: Tuple[int, int] = (5, 5),
    sigma: float = 0.0,
    apply_clahe: bool = False,
) -> PreprocessedFrame:
    """Apply Gaussian smoothing and convert frame to Grayscale, HSV, YCrCb, and RGB.

    Matches Section 5.1 of the SignMirror specification:
      - Gaussian Blur reduces sensor noise for stable edge detection.
      - Grayscale is used for Canny edge analysis.
      - HSV / YCrCb are used for color-assisted segmentation.
      - RGB is used as input to MediaPipe Hand Landmarker.
    """
    if frame is None or frame.size == 0:
        raise ValueError("Input frame is empty.")

    kx = blur_kernel[0] | 1
    ky = blur_kernel[1] | 1

    working_bgr = frame
    if apply_clahe:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_chan = clahe.apply(l_chan)
        working_bgr = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    blurred = cv2.GaussianBlur(working_bgr, (kx, ky), sigma)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2YCrCb)
    rgb = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2RGB)

    return PreprocessedFrame(
        bgr=working_bgr,
        blurred=blurred,
        gray=gray,
        hsv=hsv,
        ycrcb=ycrcb,
        rgb=rgb,
    )
