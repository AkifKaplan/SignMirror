"""Multi-metric geometric similarity analysis and weighted scoring (Sections 6.1, 6.3, 6.4)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from modules.angle_analysis import AngleComparisonResult, compare_angles_and_orientation
from modules.contour_analysis import match_contours_hu
from modules.hand_tracking import FINGER_LANDMARK_GROUPS


@dataclass
class ScoreWeights:
    """Default weights matching Section 6.4: Score = 0.35L + 0.30A + 0.25I + 0.10H."""

    landmark: float = 0.35
    angle: float = 0.30
    iou: float = 0.25
    hu: float = 0.10


@dataclass
class ScoreTolerances:
    """Error-to-score linear tolerances calibrated for 0–100 conversion (Section 6.4)."""

    landmark_norm_dist: float = 0.68
    angle_deg: float = 48.0
    orientation_deg: float = 55.0
    hu_error: float = 1.50


@dataclass
class SimilarityReport:
    """Complete multi-metric geometric alignment report."""

    total_score: float
    landmark_score: float
    angle_score: float
    iou_score: float
    hu_score: float
    normalized_landmark_dist: float
    per_finger_landmark_dist: Dict[str, float] = field(default_factory=dict)
    per_finger_combined_scores: Dict[str, float] = field(default_factory=dict)
    iou: float = 0.0
    hu_error: float = 0.0
    angle_result: AngleComparisonResult = field(default_factory=AngleComparisonResult)
    two_hand_distance_error: Optional[float] = None


def compute_normalized_landmark_distance(
    aligned_ref_landmarks: np.ndarray,
    user_landmarks: np.ndarray,
) -> tuple[float, Dict[str, float]]:
    """Compute palm-normalized Euclidean landmark distance (Section 6.1).

    d_i = sqrt((x_r - x_u)^2 + (y_r - y_u)^2)
    D = (1/21) * sum(d_i) / s   (s: user palm length from wrist 0 to middle MCP 9)
    """
    ref_pts = np.asarray(aligned_ref_landmarks, dtype=np.float64)[:, :2]
    usr_pts = np.asarray(user_landmarks, dtype=np.float64)[:, :2]
    palm_len = max(float(np.linalg.norm(usr_pts[9] - usr_pts[0])), 1e-6)

    dists = np.linalg.norm(ref_pts - usr_pts, axis=1) / palm_len
    mean_dist = float(np.mean(dists))

    per_finger: Dict[str, float] = {}
    for fname, indices in FINGER_LANDMARK_GROUPS.items():
        per_finger[fname] = float(np.mean(dists[list(indices)]))

    return mean_dist, per_finger


def compute_mask_iou(
    aligned_ref_mask: Optional[np.ndarray],
    user_mask: Optional[np.ndarray],
) -> float:
    """Compute Intersection over Union of aligned reference and user hand masks (Section 6.3)."""
    if aligned_ref_mask is None or user_mask is None:
        return 0.0
    if aligned_ref_mask.shape[:2] != user_mask.shape[:2]:
        return 0.0

    ref_bin = aligned_ref_mask > 0
    usr_bin = user_mask > 0
    intersection = int(np.logical_and(ref_bin, usr_bin).sum())
    union = int(np.logical_or(ref_bin, usr_bin).sum())
    if union == 0:
        return 0.0
    return float(intersection / union)


def compute_similarity_report(
    ref_landmarks: np.ndarray,
    aligned_ref_landmarks: np.ndarray,
    user_landmarks: np.ndarray,
    aligned_ref_mask: Optional[np.ndarray],
    user_mask: Optional[np.ndarray],
    ref_contour: Optional[np.ndarray],
    user_contour: Optional[np.ndarray],
    weights: Optional[ScoreWeights] = None,
    tolerances: Optional[ScoreTolerances] = None,
    ignore_palm_facing: bool = False,
    finger_weights: Optional[Dict[str, float]] = None,
) -> SimilarityReport:
    """Compute L, A, I, H sub-scores and weighted total score (Section 6.4).

    When finger_weights is supplied (e.g. for dorsal/back-of-hand signs like G and K where
    tucked fingers behind the palm are occluded from the webcam), visible defining fingers
    carry higher weight while occluded fingers do not unfairly penalize the user.
    """
    w = weights or ScoreWeights()
    tol = tolerances or ScoreTolerances()

    # 6.1 Normalized Euclidean landmark distance (L)
    norm_dist, per_finger_dist = compute_normalized_landmark_distance(
        aligned_ref_landmarks, user_landmarks
    )
    if finger_weights:
        fw_sum = sum(finger_weights.get(f, 1.0) for f in FINGER_LANDMARK_GROUPS)
        weighted_dist = sum(
            per_finger_dist[f] * finger_weights.get(f, 1.0) for f in FINGER_LANDMARK_GROUPS
        ) / max(fw_sum, 1e-6)
        # Blend global palm-included distance (35%) with visible-finger weighted distance (65%)
        effective_dist = 0.35 * norm_dist + 0.65 * weighted_dist
    else:
        effective_dist = norm_dist
    landmark_score = float(100.0 * max(0.0, 1.0 - effective_dist / max(tol.landmark_norm_dist, 1e-6)))

    # 6.2 Joint angles and hand orientation (A)
    angle_res = compare_angles_and_orientation(
        ref_landmarks=ref_landmarks,
        user_landmarks=user_landmarks,
        angle_tolerance_deg=tol.angle_deg,
        orientation_tolerance_deg=tol.orientation_deg,
        ignore_palm_facing=ignore_palm_facing,
        finger_weights=finger_weights,
    )
    angle_score = angle_res.angle_orientation_score

    # 6.3 Silhouette IoU (I) & Hu Moments (H)
    iou = compute_mask_iou(aligned_ref_mask, user_mask)
    iou_score = float(100.0 * np.clip(iou, 0.0, 1.0))

    hu_err = match_contours_hu(ref_contour, user_contour)
    hu_score = float(100.0 * max(0.0, 1.0 - hu_err / max(tol.hu_error, 1e-6)))

    # 6.4 Weighted geometric alignment score
    total_w = w.landmark + w.angle + w.iou + w.hu
    if total_w <= 0:
        total_score = 0.0
    else:
        total_score = (
            w.landmark * landmark_score
            + w.angle * angle_score
            + w.iou * iou_score
            + w.hu * hu_score
        ) / total_w

    # Cap score only if palm facing check is active and mismatched
    if not ignore_palm_facing and not angle_res.palm_facing_match:
        total_score = min(total_score, 55.0)

    # Combine per-finger angle score and per-finger normalized landmark distance
    per_finger_combined: Dict[str, float] = {}
    for fname in FINGER_LANDMARK_GROUPS:
        f_angle = angle_res.finger_scores.get(fname, 0.0)
        f_dist = per_finger_dist.get(fname, 1.0)
        f_lm = float(100.0 * max(0.0, 1.0 - f_dist / max(tol.landmark_norm_dist, 1e-6)))
        per_finger_combined[fname] = float(np.clip(0.55 * f_angle + 0.45 * f_lm, 0.0, 100.0))

    return SimilarityReport(
        total_score=float(np.clip(total_score, 0.0, 100.0)),
        landmark_score=landmark_score,
        angle_score=angle_score,
        iou_score=iou_score,
        hu_score=hu_score,
        normalized_landmark_dist=effective_dist,
        per_finger_landmark_dist=per_finger_dist,
        per_finger_combined_scores=per_finger_combined,
        iou=iou,
        hu_error=hu_err,
        angle_result=angle_res,
    )


def compute_two_hand_relative_error(
    ref_left_landmarks: np.ndarray,
    ref_right_landmarks: np.ndarray,
    user_left_landmarks: np.ndarray,
    user_right_landmarks: np.ndarray,
) -> float:
    """Measure normalized inter-hand relative displacement error for two-hand signs (Section 2)."""
    ref_scale = max(
        0.5 * (
            float(np.linalg.norm(ref_left_landmarks[9, :2] - ref_left_landmarks[0, :2]))
            + float(np.linalg.norm(ref_right_landmarks[9, :2] - ref_right_landmarks[0, :2]))
        ),
        1e-6,
    )
    usr_scale = max(
        0.5 * (
            float(np.linalg.norm(user_left_landmarks[9, :2] - user_left_landmarks[0, :2]))
            + float(np.linalg.norm(user_right_landmarks[9, :2] - user_right_landmarks[0, :2]))
        ),
        1e-6,
    )
    ref_vec = (ref_right_landmarks[0, :2] - ref_left_landmarks[0, :2]) / ref_scale
    usr_vec = (user_right_landmarks[0, :2] - user_left_landmarks[0, :2]) / usr_scale
    return float(np.linalg.norm(usr_vec - ref_vec))
