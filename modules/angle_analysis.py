"""Joint angle and hand orientation analysis (Section 6.2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from modules.image_registration import is_palm_facing_compatible

# Anatomical (A, B, C) joint triplets where angle is measured at vertex B
FINGER_JOINT_TRIPLETS: Dict[str, Tuple[Tuple[int, int, int], ...]] = {
    "thumb": ((0, 1, 2), (1, 2, 3), (2, 3, 4)),
    "index": ((0, 5, 6), (5, 6, 7), (6, 7, 8)),
    "middle": ((0, 9, 10), (9, 10, 11), (10, 11, 12)),
    "ring": ((0, 13, 14), (13, 14, 15), (14, 15, 16)),
    "pinky": ((0, 17, 18), (17, 18, 19), (18, 19, 20)),
}

# Turkish anatomical names for all 21 MediaPipe hand landmarks
JOINT_NAMES_TR: Dict[int, str] = {
    0: "Bilek (0)",
    1: "Başparmak Kök Eklemi (CMC #1)",
    2: "Başparmak Orta Eklemi (MCP #2)",
    3: "Başparmak Uç Eklemi (IP #3)",
    4: "Başparmak Ucu (#4)",
    5: "İşaret Kök Eklemi (MCP #5)",
    6: "İşaret Orta Eklemi (PIP #6)",
    7: "İşaret Uç Eklemi (DIP #7)",
    8: "İşaret Parmağı Ucu (#8)",
    9: "Orta Parmak Kök Eklemi (MCP #9)",
    10: "Orta Parmak Orta Eklemi (PIP #10)",
    11: "Orta Parmak Uç Eklemi (DIP #11)",
    12: "Orta Parmak Ucu (#12)",
    13: "Yüzük Kök Eklemi (MCP #13)",
    14: "Yüzük Orta Eklemi (PIP #14)",
    15: "Yüzük Uç Eklemi (DIP #15)",
    16: "Yüzük Parmağı Ucu (#16)",
    17: "Serçe Kök Eklemi (MCP #17)",
    18: "Serçe Orta Eklemi (PIP #18)",
    19: "Serçe Uç Eklemi (DIP #19)",
    20: "Serçe Parmağı Ucu (#20)",
}


@dataclass
class AngleComparisonResult:
    """Detailed joint angle and hand orientation comparison between reference and user."""

    ref_angles: Dict[str, List[float]] = field(default_factory=dict)
    user_angles: Dict[str, List[float]] = field(default_factory=dict)
    finger_abs_errors: Dict[str, float] = field(default_factory=dict)
    finger_signed_errors: Dict[str, float] = field(default_factory=dict)
    finger_worst_joint: Dict[str, int] = field(default_factory=dict)
    finger_worst_joint_ref_angle: Dict[str, float] = field(default_factory=dict)
    finger_worst_joint_user_angle: Dict[str, float] = field(default_factory=dict)
    finger_worst_joint_error: Dict[str, float] = field(default_factory=dict)
    finger_scores: Dict[str, float] = field(default_factory=dict)
    mean_angle_error: float = 0.0
    orientation_error_deg: float = 0.0
    palm_facing_match: bool = True
    angle_orientation_score: float = 0.0


def compute_joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute angle at vertex B formed by vectors BA and BC in degrees (Section 6.2).

    theta = arccos((BA . BC) / (|BA| |BC|))
    """
    ba = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    bc = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 180.0
    cos_theta = float(np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def extract_all_joint_angles(landmarks: np.ndarray) -> Dict[str, List[float]]:
    """Compute all 15 anatomical finger joint angles from 21 hand landmarks."""
    pts = np.asarray(landmarks, dtype=np.float64)[:, :2]
    angles: Dict[str, List[float]] = {}
    for finger, triplets in FINGER_JOINT_TRIPLETS.items():
        angles[finger] = [compute_joint_angle(pts[a], pts[b], pts[c]) for a, b, c in triplets]
    return angles


def compute_hand_roll_deg(landmarks: np.ndarray) -> float:
    """Compute in-plane orientation angle (degrees) from wrist (0) to middle MCP (9)."""
    vec = np.asarray(landmarks[9, :2], dtype=np.float64) - np.asarray(landmarks[0, :2], dtype=np.float64)
    return float(np.degrees(np.arctan2(vec[1], vec[0])))


def shortest_angle_diff_deg(angle_user: float, angle_ref: float) -> float:
    """Return signed angular difference (user - ref) wrapped into [-180, 180]."""
    diff = (angle_user - angle_ref + 180.0) % 360.0 - 180.0
    return float(diff)


def compare_angles_and_orientation(
    ref_landmarks: np.ndarray,
    user_landmarks: np.ndarray,
    angle_tolerance_deg: float = 45.0,
    orientation_tolerance_deg: float = 45.0,
    orientation_weight: float = 0.25,
    ignore_palm_facing: bool = False,
    finger_weights: Dict[str, float] | None = None,
) -> AngleComparisonResult:
    """Compare finger joint angles and overall hand orientation (Section 6.2)."""
    ref_angles = extract_all_joint_angles(ref_landmarks)
    user_angles = extract_all_joint_angles(user_landmarks)

    finger_abs_errors: Dict[str, float] = {}
    finger_signed_errors: Dict[str, float] = {}
    finger_worst_joint: Dict[str, int] = {}
    finger_worst_joint_ref_angle: Dict[str, float] = {}
    finger_worst_joint_user_angle: Dict[str, float] = {}
    finger_worst_joint_error: Dict[str, float] = {}
    finger_scores: Dict[str, float] = {}

    weighted_err_sum = 0.0
    weight_total = 0.0
    for finger, triplets in FINGER_JOINT_TRIPLETS.items():
        r_list = ref_angles[finger]
        u_list = user_angles[finger]
        signed_diffs = [u - r for u, r in zip(u_list, r_list)]
        abs_diffs = [abs(d) for d in signed_diffs]

        mean_abs = float(np.mean(abs_diffs))
        weighted_signed = float(np.average(signed_diffs, weights=[0.25, 0.50, 0.25]))
        worst_idx_in_finger = int(np.argmax(abs_diffs))
        worst_joint_landmark = triplets[worst_idx_in_finger][1]

        finger_abs_errors[finger] = mean_abs
        finger_signed_errors[finger] = weighted_signed
        finger_worst_joint[finger] = worst_joint_landmark
        finger_worst_joint_ref_angle[finger] = float(r_list[worst_idx_in_finger])
        finger_worst_joint_user_angle[finger] = float(u_list[worst_idx_in_finger])
        finger_worst_joint_error[finger] = float(abs_diffs[worst_idx_in_finger])
        finger_scores[finger] = float(100.0 * max(0.0, 1.0 - mean_abs / max(angle_tolerance_deg, 1e-6)))

        fw = float(finger_weights.get(finger, 1.0)) if finger_weights else 1.0
        weighted_err_sum += mean_abs * fw
        weight_total += fw

    mean_angle_error = weighted_err_sum / max(weight_total, 1e-6)
    joint_score = float(100.0 * max(0.0, 1.0 - mean_angle_error / max(angle_tolerance_deg, 1e-6)))

    ref_roll = compute_hand_roll_deg(ref_landmarks)
    user_roll = compute_hand_roll_deg(user_landmarks)
    orientation_error_deg = shortest_angle_diff_deg(user_roll, ref_roll)
    orientation_score = float(
        100.0 * max(0.0, 1.0 - abs(orientation_error_deg) / max(orientation_tolerance_deg, 1e-6))
    )

    palm_facing_match = True if ignore_palm_facing else is_palm_facing_compatible(ref_landmarks, user_landmarks)
    if not palm_facing_match:
        orientation_score *= 0.25

    combined_a = (1.0 - orientation_weight) * joint_score + orientation_weight * orientation_score

    return AngleComparisonResult(
        ref_angles=ref_angles,
        user_angles=user_angles,
        finger_abs_errors=finger_abs_errors,
        finger_signed_errors=finger_signed_errors,
        finger_worst_joint=finger_worst_joint,
        finger_worst_joint_ref_angle=finger_worst_joint_ref_angle,
        finger_worst_joint_user_angle=finger_worst_joint_user_angle,
        finger_worst_joint_error=finger_worst_joint_error,
        finger_scores=finger_scores,
        mean_angle_error=mean_angle_error,
        orientation_error_deg=orientation_error_deg,
        palm_facing_match=palm_facing_match,
        angle_orientation_score=float(np.clip(combined_a, 0.0, 100.0)),
    )
