"""Canny edges, contour extraction, Convex Hull, Convexity Defects & Hu Moments (Sections 5.4, 5.5, 6.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ConvexityDefectInfo:
    """Parsed convexity defect representing a valley between open fingers."""

    start: Tuple[int, int]
    end: Tuple[int, int]
    far: Tuple[int, int]
    depth: float
    angle_deg: float


@dataclass
class ContourFeatures:
    """Geometric shape descriptors extracted from a binary hand mask and grayscale image."""

    edges: np.ndarray
    contour: Optional[np.ndarray] = None
    area: float = 0.0
    perimeter: float = 0.0
    bounding_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    centroid: Tuple[float, float] = (0.0, 0.0)
    hull_points: Optional[np.ndarray] = None
    defects: List[ConvexityDefectInfo] = field(default_factory=list)
    hu_moments: Optional[np.ndarray] = None


def analyze_contours(
    gray: np.ndarray,
    mask: np.ndarray,
    canny_low: int = 50,
    canny_high: int = 150,
    min_defect_depth: float = 10.0,
    max_defect_angle: float = 95.0,
) -> ContourFeatures:
    """Compute Canny edges, largest external contour, Convex Hull, defects, and Hu Moments."""
    edges = cv2.Canny(gray, canny_low, canny_high)

    binary = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return ContourFeatures(edges=edges)

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    if area < 50.0:
        return ContourFeatures(edges=edges)

    perimeter = float(cv2.arcLength(largest, True))
    bbox = cv2.boundingRect(largest)
    moments = cv2.moments(largest)
    if moments["m00"] > 1e-6:
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])
    else:
        cx = float(bbox[0] + bbox[2] / 2.0)
        cy = float(bbox[1] + bbox[3] / 2.0)

    hu = cv2.HuMoments(moments).flatten()

    hull_points = cv2.convexHull(largest, returnPoints=True)
    defects_parsed: List[ConvexityDefectInfo] = []

    if len(largest) >= 5:
        hull_indices = cv2.convexHull(largest, returnPoints=False)
        if hull_indices is not None and len(hull_indices) >= 3:
            # Ensure strictly monotonic indices required by cv2.convexityDefects
            try:
                raw_defects = cv2.convexityDefects(largest, hull_indices)
            except cv2.error:
                raw_defects = None

            if raw_defects is not None:
                for row in raw_defects.reshape(-1, 4):
                    s_idx, e_idx, f_idx, d_fixed = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
                    depth = float(d_fixed) / 256.0
                    if depth < min_defect_depth:
                        continue

                    start = largest[s_idx][0]
                    end = largest[e_idx][0]
                    far = largest[f_idx][0]

                    a = float(np.linalg.norm(end - start))
                    b = float(np.linalg.norm(far - start))
                    c = float(np.linalg.norm(end - far))
                    if b < 1e-6 or c < 1e-6:
                        continue

                    cos_val = np.clip((b * b + c * c - a * a) / (2.0 * b * c), -1.0, 1.0)
                    angle_deg = float(np.degrees(np.arccos(cos_val)))
                    if angle_deg <= max_defect_angle:
                        defects_parsed.append(
                            ConvexityDefectInfo(
                                start=(int(start[0]), int(start[1])),
                                end=(int(end[0]), int(end[1])),
                                far=(int(far[0]), int(far[1])),
                                depth=depth,
                                angle_deg=angle_deg,
                            )
                        )

    return ContourFeatures(
        edges=edges,
        contour=largest,
        area=area,
        perimeter=perimeter,
        bounding_box=bbox,
        centroid=(cx, cy),
        hull_points=hull_points,
        defects=defects_parsed,
        hu_moments=hu,
    )


def match_contours_hu(
    ref_contour: Optional[np.ndarray],
    user_contour: Optional[np.ndarray],
) -> float:
    """Compare two contours using Hu Moments (Section 6.3: CONTOURS_MATCH_I1).

    Returns a non-negative shape error where 0.0 denotes identical invariant shape.
    """
    if ref_contour is None or user_contour is None:
        return 10.0
    if len(ref_contour) < 5 or len(user_contour) < 5:
        return 10.0
    return float(cv2.matchShapes(ref_contour, user_contour, cv2.CONTOURS_MATCH_I1, 0.0))
