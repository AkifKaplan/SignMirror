"""Optical Flow and Dynamic Time Warping (DTW) for dynamic sign analysis (Section 8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from modules.angle_analysis import extract_all_joint_angles


@dataclass
class OpticalFlowResult:
    """Motion summary computed between two consecutive grayscale frames."""

    mean_dx: float = 0.0
    mean_dy: float = 0.0
    magnitude: float = 0.0
    direction_deg: float = 0.0
    flow_map: Optional[np.ndarray] = None
    tracked_prev_pts: Optional[np.ndarray] = None
    tracked_next_pts: Optional[np.ndarray] = None


@dataclass
class DTWResult:
    """Dynamic Time Warping alignment result between reference and user motion sequences."""

    distance: float
    normalized_distance: float
    similarity_score: float
    path: List[Tuple[int, int]] = field(default_factory=list)


class MotionAnalyzer:
    """Computes Optical Flow (Lucas-Kanade or Farneback) and DTW sequence similarity (Section 8).

    Note: Preserves global/torso-relative hand translation in sequence features rather than
    independently re-centering each frame so true spatial motion trajectories remain intact.
    """

    def __init__(self, method: str = "farneback") -> None:
        self.method = method
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_pts = None

    def compute_optical_flow(
        self,
        gray_frame: np.ndarray,
        hand_mask: Optional[np.ndarray] = None,
        landmarks_px: Optional[np.ndarray] = None,
        method: Optional[str] = None,
    ) -> OpticalFlowResult:
        """Compute motion vector and magnitude relative to the previous frame."""
        active_method = method or self.method
        if self._prev_gray is None or self._prev_gray.shape != gray_frame.shape:
            self._prev_gray = gray_frame.copy()
            if landmarks_px is not None and len(landmarks_px) >= 21:
                self._prev_pts = landmarks_px[:, :2].astype(np.float32).reshape(-1, 1, 2)
            return OpticalFlowResult()

        if active_method == "lucas_kanade":
            res = self._lucas_kanade(self._prev_gray, gray_frame, landmarks_px)
        else:
            res = self._farneback(self._prev_gray, gray_frame, hand_mask)

        self._prev_gray = gray_frame.copy()
        if landmarks_px is not None and len(landmarks_px) >= 21:
            self._prev_pts = landmarks_px[:, :2].astype(np.float32).reshape(-1, 1, 2)
        return res

    def _farneback(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        hand_mask: Optional[np.ndarray] = None,
    ) -> OpticalFlowResult:
        # Downscale slightly for fast real-time CPU performance
        scale = 0.5 if min(prev_gray.shape[:2]) >= 320 else 1.0
        if scale < 1.0:
            p_small = cv2.resize(prev_gray, (0, 0), fx=scale, fy=scale)
            c_small = cv2.resize(curr_gray, (0, 0), fx=scale, fy=scale)
        else:
            p_small, c_small = prev_gray, curr_gray

        flow = cv2.calcOpticalFlowFarneback(
            p_small, c_small, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        if scale < 1.0:
            flow = cv2.resize(flow, (curr_gray.shape[1], curr_gray.shape[0])) / scale

        if hand_mask is not None and np.any(hand_mask > 0):
            region = flow[hand_mask > 0]
        else:
            region = flow.reshape(-1, 2)

        mean_dx = float(np.mean(region[:, 0])) if len(region) > 0 else 0.0
        mean_dy = float(np.mean(region[:, 1])) if len(region) > 0 else 0.0
        mag = float(np.hypot(mean_dx, mean_dy))
        direction = float(np.degrees(np.arctan2(mean_dy, mean_dx)))

        return OpticalFlowResult(
            mean_dx=mean_dx,
            mean_dy=mean_dy,
            magnitude=mag,
            direction_deg=direction,
            flow_map=flow,
        )

    def _lucas_kanade(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        landmarks_px: Optional[np.ndarray] = None,
    ) -> OpticalFlowResult:
        p0 = self._prev_pts
        if p0 is None or len(p0) == 0:
            if landmarks_px is not None and len(landmarks_px) >= 21:
                p0 = landmarks_px[:, :2].astype(np.float32).reshape(-1, 1, 2)
            else:
                p0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=40, qualityLevel=0.05, minDistance=7)

        if p0 is None or len(p0) == 0:
            return OpticalFlowResult()

        p1, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, p0, None,
            winSize=(15, 15), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )
        if p1 is None or status is None:
            return OpticalFlowResult()

        valid = status.flatten() == 1
        if not np.any(valid):
            return OpticalFlowResult()

        good_prev = p0[valid].reshape(-1, 2)
        good_next = p1[valid].reshape(-1, 2)
        deltas = good_next - good_prev
        mean_dx = float(np.mean(deltas[:, 0]))
        mean_dy = float(np.mean(deltas[:, 1]))
        mag = float(np.hypot(mean_dx, mean_dy))
        direction = float(np.degrees(np.arctan2(mean_dy, mean_dx)))

        return OpticalFlowResult(
            mean_dx=mean_dx,
            mean_dy=mean_dy,
            magnitude=mag,
            direction_deg=direction,
            tracked_prev_pts=good_prev,
            tracked_next_pts=good_next,
        )

    @staticmethod
    def render_flow_visualization(frame: np.ndarray, flow_result: OpticalFlowResult) -> np.ndarray:
        """Overlay HSV dense optical flow or LK arrows onto a BGR frame."""
        canvas = frame.copy()
        if flow_result.flow_map is not None:
            flow = flow_result.flow_map
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            hsv = np.zeros_like(frame)
            hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
            hsv[..., 1] = 255
            hsv[..., 2] = np.clip(mag * 18.0, 0, 255).astype(np.uint8)
            flow_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            canvas = cv2.addWeighted(canvas, 0.55, flow_bgr, 0.75, 0.0)
        elif flow_result.tracked_prev_pts is not None and flow_result.tracked_next_pts is not None:
            for p_prev, p_next in zip(flow_result.tracked_prev_pts, flow_result.tracked_next_pts):
                a = (int(round(p_prev[0])), int(round(p_prev[1])))
                b = (int(round(p_next[0])), int(round(p_next[1])))
                cv2.arrowedLine(canvas, a, b, (90, 235, 190), 2, tipLength=0.3)

        # Draw global motion vector at frame center
        h, w = canvas.shape[:2]
        cx, cy = w // 2, h // 2
        end = (int(round(cx + flow_result.mean_dx * 8.0)), int(round(cy + flow_result.mean_dy * 8.0)))
        cv2.arrowedLine(canvas, (cx, cy), end, (70, 220, 255), 3, tipLength=0.25)
        return canvas


def extract_motion_feature_vector(
    landmarks_px: np.ndarray,
    frame_shape: Tuple[int, int],
    anchor_origin: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build a motion feature vector combining torso/anchor-relative wrist position and 15 joint angles.

    Preserves true global movement relative to the first frame or torso anchor (Section 8).
    """
    h, w = frame_shape
    pts = np.asarray(landmarks_px, dtype=np.float64)[:, :2]
    palm_len = max(float(np.linalg.norm(pts[9] - pts[0])), 1e-6)

    if anchor_origin is not None:
        wrist_rel = (pts[0] - np.asarray(anchor_origin, dtype=np.float64)) / palm_len
    else:
        wrist_rel = np.array([pts[0, 0] / max(w, 1), pts[0, 1] / max(h, 1)], dtype=np.float64)

    angles_dict = extract_all_joint_angles(pts)
    angles_flat: List[float] = []
    for fname in ("thumb", "index", "middle", "ring", "pinky"):
        angles_flat.extend([a / 180.0 for a in angles_dict[fname]])

    return np.concatenate([wrist_rel, np.array(angles_flat, dtype=np.float64)])


def compute_dtw_similarity(
    ref_sequence: np.ndarray,
    user_sequence: np.ndarray,
    tolerance: float = 1.25,
) -> DTWResult:
    """Align two variable-length motion sequences using Dynamic Time Warping (Section 8).

    Handles speed differences between reference and user executions cleanly.
    """
    seq_r = np.atleast_2d(np.asarray(ref_sequence, dtype=np.float64))
    seq_u = np.atleast_2d(np.asarray(user_sequence, dtype=np.float64))
    n, m = len(seq_r), len(seq_u)
    if n == 0 or m == 0:
        return DTWResult(distance=float("inf"), normalized_distance=float("inf"), similarity_score=0.0)

    cost = cdist(seq_r, seq_u, metric="euclidean")
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    total_dist = float(dp[n, m])

    # Backtrack optimal warping path
    path: List[Tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        prev_vals = (dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1])
        step = int(np.argmin(prev_vals))
        if step == 0:
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()

    norm_dist = total_dist / max(len(path), 1)
    score = float(100.0 * max(0.0, 1.0 - norm_dist / max(tolerance, 1e-6)))

    return DTWResult(
        distance=total_dist,
        normalized_distance=norm_dist,
        similarity_score=float(np.clip(score, 0.0, 100.0)),
        path=path,
    )
