"""Geometric image registration aligning reference hand onto live user hand (Section 5.7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from modules.hand_tracking import PALM_STABLE_INDICES


@dataclass
class RegistrationResult:
    """Outputs of partial 2D affine alignment (translation, uniform scale, in-plane rotation)."""

    success: bool
    matrix: Optional[np.ndarray] = None
    aligned_image: Optional[np.ndarray] = None
    aligned_mask: Optional[np.ndarray] = None
    aligned_landmarks: Optional[np.ndarray] = None
    scale: float = 1.0
    rotation_deg: float = 0.0
    translation: Tuple[float, float] = (0.0, 0.0)
    palm_facing_match: bool = True


def compute_palm_facing_sign(landmarks_px: np.ndarray) -> float:
    """Return +1.0 or -1.0 indicating palm facing orientation via 2D cross product.

    Uses vectors (wrist -> index MCP) and (wrist -> pinky MCP). Flipping the hand
    between palm-forward and back-of-hand reverses the sign of the 2D cross product.
    """
    v_index = landmarks_px[5, :2] - landmarks_px[0, :2]
    v_pinky = landmarks_px[17, :2] - landmarks_px[0, :2]
    cross_z = float(v_index[0] * v_pinky[1] - v_index[1] * v_pinky[0])
    return 1.0 if cross_z >= 0.0 else -1.0


def compute_palm_flatness(landmarks_px: np.ndarray) -> float:
    """Return normalized 2D palm projected area (|cross| / palm_len^2).

    Front-facing palms have values ~0.5-1.1; side-profile signs (P, Q, G, H, K)
    project narrowly (< 0.42) so small wrist tilts can flip 2D cross-product sign.
    """
    pts = np.asarray(landmarks_px, dtype=np.float64)[:, :2]
    palm_len = max(float(np.linalg.norm(pts[9] - pts[0])), 1e-6)
    v_index = pts[5] - pts[0]
    v_pinky = pts[17] - pts[0]
    cross_z = abs(float(v_index[0] * v_pinky[1] - v_index[1] * v_pinky[0]))
    return cross_z / (palm_len * palm_len)


def is_palm_facing_compatible(
    ref_landmarks: np.ndarray,
    user_landmarks: np.ndarray,
    flatness_threshold: float = 0.62,
) -> bool:
    """Check palm facing parity, safely tolerating angled/side-profile signs (e.g. G, H, K, P, Q)."""
    ref_flat = compute_palm_flatness(ref_landmarks)
    usr_flat = compute_palm_flatness(user_landmarks)
    if ref_flat < flatness_threshold or usr_flat < flatness_threshold:
        return True
    return compute_palm_facing_sign(ref_landmarks) == compute_palm_facing_sign(user_landmarks)


def transform_landmarks(landmarks_px: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine transformation matrix to (N, 2) landmarks."""
    pts = np.asarray(landmarks_px, dtype=np.float32).reshape(-1, 2)
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    homog = np.hstack([pts, ones])  # (N, 3)
    transformed = homog @ matrix.T  # (N, 2)
    return transformed.astype(np.float32)


def register_reference(
    ref_image: np.ndarray,
    ref_mask: np.ndarray,
    ref_landmarks: np.ndarray,
    user_landmarks: np.ndarray,
    target_size: Tuple[int, int],
    palm_indices: Sequence[int] = PALM_STABLE_INDICES,
    min_scale: float = 0.15,
    max_scale: float = 6.0,
) -> RegistrationResult:
    """Align the reference hand image, mask, and landmarks to the user's hand frame.

    Implements Section 5.7:
      - Estimates a 4-DOF similarity transform (translation, uniform scale, rotation)
        using cv2.estimateAffinePartial2D on stable wrist & palm landmarks only,
        so erroneously bent fingertips do not corrupt registration.
      - Warps the reference image with bilinear interpolation and the binary mask
        with nearest-neighbor interpolation (Section 5.8).
      - Reports the rotation difference and palm facing parity separately.
    """
    if ref_landmarks is None or user_landmarks is None:
        return RegistrationResult(success=False)

    ref_pts = np.asarray(ref_landmarks, dtype=np.float32)
    user_pts = np.asarray(user_landmarks, dtype=np.float32)
    if ref_pts.shape[0] < 21 or user_pts.shape[0] < 21:
        return RegistrationResult(success=False)

    idx = list(palm_indices)
    ref_palm = ref_pts[idx, :2].reshape(-1, 1, 2)
    user_palm = user_pts[idx, :2].reshape(-1, 1, 2)

    matrix, _ = cv2.estimateAffinePartial2D(ref_palm, user_palm, method=cv2.LMEDS)
    if matrix is None or not np.all(np.isfinite(matrix)):
        return RegistrationResult(success=False)

    a, b, tx = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2])
    c, d, ty = float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2])
    scale = float(np.hypot(a, c))
    if not (min_scale <= scale <= max_scale):
        return RegistrationResult(success=False)

    rotation_deg = float(np.degrees(np.arctan2(c, a)))

    width, height = target_size
    aligned_image = cv2.warpAffine(
        ref_image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    # Section 5.8: nearest-neighbor interpolation preserves crisp binary mask boundaries
    aligned_mask = cv2.warpAffine(
        (ref_mask > 0).astype(np.uint8) * 255,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    aligned_landmarks = transform_landmarks(ref_pts[:, :2], matrix)

    palm_facing_match = is_palm_facing_compatible(ref_pts, user_pts)

    return RegistrationResult(
        success=True,
        matrix=matrix,
        aligned_image=aligned_image,
        aligned_mask=aligned_mask,
        aligned_landmarks=aligned_landmarks,
        scale=scale,
        rotation_deg=rotation_deg,
        translation=(tx, ty),
        palm_facing_match=palm_facing_match,
    )
