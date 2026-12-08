"""Hand segmentation and morphological mask cleanup (Sections 5.2 & 5.3)."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from modules.preprocessing import PreprocessedFrame

# MediaPipe 21-landmark hand bone topology
HAND_BONES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)
PALM_POLYGON_INDICES: Tuple[int, ...] = (0, 1, 2, 5, 9, 13, 17)


def clean_mask(
    mask: np.ndarray,
    kernel_size: Tuple[int, int] = (3, 3),
    keep_largest_component: bool = True,
) -> np.ndarray:
    """Clean a binary hand mask with morphological opening and closing (Section 5.3).

    Opening removes isolated speckle noise; closing fills small interior gaps
    while preserving thin finger details when using a small (3, 3) kernel.
    """
    binary = (mask > 0).astype(np.uint8) * 255
    kernel = np.ones(kernel_size, np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    if not keep_largest_component:
        return closed

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return closed

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    result = np.zeros_like(closed)
    result[labels == largest_label] = 255
    return result


def build_landmark_prior_mask(
    shape: Tuple[int, int],
    landmarks_px: np.ndarray,
    thickness_scale: float = 1.0,
) -> np.ndarray:
    """Create an anatomical hand silhouette prior from 21 hand landmarks.

    Draws the palm polygon and proportional finger segments so segmentation
    is strictly anchored to the detected hand region.
    """
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if landmarks_px is None or len(landmarks_px) < 21:
        return mask

    pts = np.round(landmarks_px[:, :2]).astype(np.int32)
    palm_len = float(np.linalg.norm(landmarks_px[9, :2] - landmarks_px[0, :2]))
    base_thick = max(6, int(round(palm_len * 0.22 * thickness_scale)))
    tip_thick = max(4, int(round(palm_len * 0.15 * thickness_scale)))

    # Fill palm core
    palm_poly = pts[list(PALM_POLYGON_INDICES)]
    cv2.fillConvexPoly(mask, palm_poly, 255)

    # Draw finger capsules with slight tapering toward fingertips
    for idx_a, idx_b in HAND_BONES:
        is_distal = idx_b in (4, 8, 12, 16, 20)
        thickness = tip_thick if is_distal else base_thick
        cv2.line(mask, tuple(pts[idx_a]), tuple(pts[idx_b]), 255, thickness=thickness, lineType=cv2.LINE_AA)
        cv2.circle(mask, tuple(pts[idx_b]), max(2, thickness // 2), 255, -1)

    return mask


class HandSegmenter:
    """Multi-mode hand segmenter implementing Section 5.2 & 5.3.

    Modes:
      - 'hybrid': Combines adaptive skin likelihood (sampled from the palm interior
        in HSV + YCrCb so it adapts to any lighting/skin tone) with the landmark prior.
      - 'grabcut': Runs GrabCut initialized from the landmark prior inside a padded
        ROI around the hand for cluttered backgrounds.
      - 'bg_sub': Combines MOG2 background subtraction with the landmark ROI.
      - 'landmark': Uses only the smooth anatomical landmark mask (fastest / deterministic).
    """

    def __init__(
        self,
        mode: str = "hybrid",
        morph_kernel: Tuple[int, int] = (3, 3),
        grabcut_iters: int = 2,
    ) -> None:
        self.mode = mode
        self.morph_kernel = morph_kernel
        self.grabcut_iters = grabcut_iters
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)

    def reset_background(self) -> None:
        """Reset the background model for 'bg_sub' mode."""
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)

    def segment(
        self,
        prep: PreprocessedFrame,
        landmarks_px: Optional[np.ndarray] = None,
        mode: Optional[str] = None,
    ) -> np.ndarray:
        """Return a cleaned binary uint8 mask (0 or 255) for the hand region."""
        active_mode = mode or self.mode
        h, w = prep.bgr.shape[:2]

        if landmarks_px is None or len(landmarks_px) < 21:
            if active_mode == "bg_sub":
                fg = self._bg_sub.apply(prep.blurred)
                return clean_mask(fg, self.morph_kernel, keep_largest_component=True)
            return np.zeros((h, w), dtype=np.uint8)

        if active_mode == "landmark":
            raw = build_landmark_prior_mask((h, w), landmarks_px, thickness_scale=1.0)
            return clean_mask(raw, self.morph_kernel, keep_largest_component=True)

        if active_mode == "grabcut":
            raw = self._segment_grabcut(prep.bgr, landmarks_px)
            return clean_mask(raw, self.morph_kernel, keep_largest_component=True)

        if active_mode == "bg_sub":
            raw = self._segment_bg_sub(prep, landmarks_px)
            return clean_mask(raw, self.morph_kernel, keep_largest_component=True)

        # Default: 'hybrid' adaptive skin + landmark constrained mask
        raw = self._segment_hybrid(prep, landmarks_px)
        return clean_mask(raw, self.morph_kernel, keep_largest_component=True)

    def _segment_hybrid(self, prep: PreprocessedFrame, landmarks_px: np.ndarray) -> np.ndarray:
        """Adaptive palm-sampled HSV+YCrCb segmentation constrained by landmarks."""
        h, w = prep.bgr.shape[:2]
        core_mask = build_landmark_prior_mask((h, w), landmarks_px, thickness_scale=0.82)
        search_mask = build_landmark_prior_mask((h, w), landmarks_px, thickness_scale=1.45)

        # Sample skin color statistics directly from the detected palm center
        pts = np.round(landmarks_px[:, :2]).astype(np.int32)
        palm_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(palm_mask, pts[list(PALM_POLYGON_INDICES)], 255)

        palm_pixels_ycrcb = prep.ycrcb[palm_mask > 0]
        palm_pixels_hsv = prep.hsv[palm_mask > 0]

        if len(palm_pixels_ycrcb) < 20:
            return build_landmark_prior_mask((h, w), landmarks_px, thickness_scale=1.0)

        # Compute robust adaptive thresholds around palm median
        med_ycrcb = np.median(palm_pixels_ycrcb, axis=0)
        std_ycrcb = np.maximum(np.std(palm_pixels_ycrcb, axis=0), np.array([18.0, 10.0, 10.0]))
        lower_ycrcb = np.clip(med_ycrcb - np.array([2.5, 2.2, 2.2]) * std_ycrcb, 0, 255).astype(np.uint8)
        upper_ycrcb = np.clip(med_ycrcb + np.array([2.5, 2.2, 2.2]) * std_ycrcb, 0, 255).astype(np.uint8)
        skin_ycrcb = cv2.inRange(prep.ycrcb, lower_ycrcb, upper_ycrcb)

        med_hsv = np.median(palm_pixels_hsv, axis=0)
        std_hsv = np.maximum(np.std(palm_pixels_hsv, axis=0), np.array([12.0, 22.0, 25.0]))
        lower_hsv = np.clip(med_hsv - np.array([2.0, 2.5, 2.5]) * std_hsv, 0, 255).astype(np.uint8)
        upper_hsv = np.clip(med_hsv + np.array([2.0, 2.5, 2.5]) * std_hsv, 0, 255).astype(np.uint8)
        skin_hsv = cv2.inRange(prep.hsv, lower_hsv, upper_hsv)

        skin_combined = cv2.bitwise_and(skin_ycrcb, skin_hsv)
        skin_in_roi = cv2.bitwise_and(skin_combined, search_mask)

        # Fuse core anatomical silhouette with adaptive skin pixels inside search ROI
        fused = cv2.bitwise_or(core_mask, skin_in_roi)
        return fused

    def _segment_grabcut(self, bgr: np.ndarray, landmarks_px: np.ndarray) -> np.ndarray:
        """Landmark-bounded GrabCut segmentation (Section 5.2)."""
        h, w = bgr.shape[:2]
        xs = landmarks_px[:, 0]
        ys = landmarks_px[:, 1]
        palm_len = max(20.0, float(np.linalg.norm(landmarks_px[9, :2] - landmarks_px[0, :2])))
        pad = int(round(palm_len * 0.65))

        x1 = max(0, int(np.floor(xs.min())) - pad)
        y1 = max(0, int(np.floor(ys.min())) - pad)
        x2 = min(w, int(np.ceil(xs.max())) + pad)
        y2 = min(h, int(np.ceil(ys.max())) + pad)

        if (x2 - x1) < 20 or (y2 - y1) < 20:
            return build_landmark_prior_mask((h, w), landmarks_px, thickness_scale=1.0)

        roi = bgr[y1:y2, x1:x2]
        shifted_lm = landmarks_px[:, :2] - np.array([x1, y1], dtype=np.float32)

        roi_h, roi_w = roi.shape[:2]
        fg_sure = build_landmark_prior_mask((roi_h, roi_w), shifted_lm, thickness_scale=0.55)
        fg_prob = build_landmark_prior_mask((roi_h, roi_w), shifted_lm, thickness_scale=1.35)

        gc_mask = np.full((roi_h, roi_w), cv2.GC_BGD, dtype=np.uint8)
        gc_mask[fg_prob > 0] = cv2.GC_PR_FGD
        gc_mask[fg_sure > 0] = cv2.GC_FGD

        # Ensure both foreground and background seeds exist
        if not np.any(gc_mask == cv2.GC_FGD) or not np.any(gc_mask == cv2.GC_BGD):
            return build_landmark_prior_mask((h, w), landmarks_px, thickness_scale=1.0)

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(roi, gc_mask, None, bgd_model, fgd_model, self.grabcut_iters, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return build_landmark_prior_mask((h, w), landmarks_px, thickness_scale=1.0)

        roi_result = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[y1:y2, x1:x2] = roi_result
        return full_mask

    def _segment_bg_sub(self, prep: PreprocessedFrame, landmarks_px: np.ndarray) -> np.ndarray:
        """Background subtraction constrained to the hand landmark search ROI."""
        h, w = prep.bgr.shape[:2]
        fg = self._bg_sub.apply(prep.blurred)
        search_mask = build_landmark_prior_mask((h, w), landmarks_px, thickness_scale=1.45)
        core_mask = build_landmark_prior_mask((h, w), landmarks_px, thickness_scale=0.75)
        fg_in_roi = cv2.bitwise_and(fg, search_mask)
        return cv2.bitwise_or(core_mask, fg_in_roi)
