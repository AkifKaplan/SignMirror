"""End-to-end SignMirror frame processing pipeline (Section 4, Figure 1)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from modules.contour_analysis import ContourFeatures, analyze_contours
from modules.feedback import FeedbackGenerator, FeedbackOutput
from modules.festive_overlay import SantaHatOverlay
from modules.hand_tracking import HandDetection, HandTracker
from modules.image_registration import RegistrationResult, register_reference
from modules.motion_analysis import MotionAnalyzer, OpticalFlowResult
from modules.overlay import draw_reference_skeleton, render_visualization_mode
from modules.preprocessing import preprocess_frame
from modules.reference_manager import (
    ReferenceSign,
    flip_reference_horizontal,
    generate_anatomical_hand_landmarks,
    render_template_hand_image,
)
from modules.segmentation import HandSegmenter
from modules.similarity import (
    ScoreTolerances,
    ScoreWeights,
    SimilarityReport,
    compute_similarity_report,
)


@dataclass
class FrameAnalysisResult:
    """Outputs produced for each processed video frame."""

    display_frame: np.ndarray
    reference_preview: np.ndarray
    hand_detected: bool
    reliable: bool
    unreliable_reason: str
    detection: Optional[HandDetection]
    all_detections: List[HandDetection]
    user_mask: Optional[np.ndarray]
    contour_features: Optional[ContourFeatures]
    registration: Optional[RegistrationResult]
    similarity: Optional[SimilarityReport]
    feedback: FeedbackOutput
    flow_result: Optional[OpticalFlowResult]
    latency_ms: float


# Dorsal / back-of-hand friendly sign profiles:
# In G (and Ğ) and K, users naturally show the back of their hand to a webcam;
# palm_facing parity is ignored, occluded fingers carry reduced weight, and a
# natural dorsal-view geometric candidate is evaluated alongside the studio photo.
DORSAL_SIGN_PROFILES = {
    "SIGN_G": {
        "ignore_palm_facing": True,
        "finger_weights": {"thumb": 1.35, "index": 1.85, "middle": 0.45, "ring": 0.35, "pinky": 0.35},
        "dorsal_pose": {
            "curls": {"thumb": 0.05, "index": 0.0, "middle": 0.85, "ring": 0.88, "pinky": 0.90},
            "angles": {"thumb": -115.0, "index": -92.0},
            "rotation": -82.0,
        },
    },
    "SIGN_K": {
        "ignore_palm_facing": True,
        "finger_weights": {"thumb": 0.40, "index": 1.85, "middle": 1.80, "ring": 0.65, "pinky": 0.65},
        "dorsal_pose": {
            "curls": {"thumb": 0.72, "index": 0.0, "middle": 0.0, "ring": 0.92, "pinky": 0.94},
            "angles": {"index": -104.0, "middle": -72.0},
            "rotation": 0.0,
        },
    },
    "SIGN_H": {
        "ignore_palm_facing": True,
        "finger_weights": {"thumb": 0.55, "index": 1.65, "middle": 1.65, "ring": 0.45, "pinky": 0.45},
    },
    "SIGN_P": {
        "ignore_palm_facing": True,
        "finger_weights": {"thumb": 0.65, "index": 1.75, "middle": 1.65, "ring": 0.40, "pinky": 0.40},
    },
    "SIGN_Q": {
        "ignore_palm_facing": True,
        "finger_weights": {"thumb": 1.50, "index": 1.75, "middle": 0.45, "ring": 0.40, "pinky": 0.40},
    },
}

_DORSAL_CANDIDATE_CACHE: dict[str, ReferenceSign] = {}


def _get_dorsal_reference_variant(reference: ReferenceSign) -> Optional[ReferenceSign]:
    """Build (and cache) a natural back-of-hand (dorsal) geometric reference for G and K."""
    cfg = DORSAL_SIGN_PROFILES.get(reference.sign_id)
    if not cfg or "dorsal_pose" not in cfg:
        return None
    cached = _DORSAL_CANDIDATE_CACHE.get(reference.sign_id)
    if cached is not None:
        return cached

    pose = cfg["dorsal_pose"]
    h, w = reference.image.shape[:2]
    lm = generate_anatomical_hand_landmarks(
        finger_curls=pose["curls"],
        finger_angles_deg=pose.get("angles"),
        hand_rotation_deg=float(pose.get("rotation", 0.0)),
        canvas_size=(w, h),
    )
    img, mask = render_template_hand_image(lm, (w, h))
    # Tint with natural warm hand tone so semi-transparent overlay blends cleanly on webcam
    warm = np.full_like(img, (152, 174, 212))
    img[mask > 0] = (0.72 * warm[mask > 0] + 0.28 * img[mask > 0]).astype(np.uint8)
    cf = analyze_contours(preprocess_frame(img).gray, mask)

    variant = ReferenceSign(
        sign_id=reference.sign_id,
        display_name=reference.display_name,
        description_tr=reference.description_tr,
        category=reference.category,
        source=reference.source,
        handedness=reference.handedness,
        image=img,
        mask=mask,
        landmarks_px=lm,
        char_key=reference.char_key,
        contour=cf.contour,
        folder=reference.folder,
    )
    _DORSAL_CANDIDATE_CACHE[reference.sign_id] = variant
    return variant


class SignMirrorPipeline:
    """Orchestrates the complete image processing & geometric analysis pipeline (Figure 1)."""

    def __init__(
        self,
        tracker: Optional[HandTracker] = None,
        segmenter: Optional[HandSegmenter] = None,
        feedback_gen: Optional[FeedbackGenerator] = None,
        motion_analyzer: Optional[MotionAnalyzer] = None,
        weights: Optional[ScoreWeights] = None,
        tolerances: Optional[ScoreTolerances] = None,
    ) -> None:
        self.tracker = tracker if tracker is not None else HandTracker(max_num_hands=2)
        self.segmenter = segmenter if segmenter is not None else HandSegmenter(mode="hybrid")
        self.feedback_gen = feedback_gen if feedback_gen is not None else FeedbackGenerator()
        self.motion_analyzer = motion_analyzer if motion_analyzer is not None else MotionAnalyzer()
        self.santa_hat = SantaHatOverlay()
        self.weights = weights or ScoreWeights()
        self.tolerances = tolerances or ScoreTolerances()

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        reference: ReferenceSign,
        alpha: float = 0.35,
        viz_mode: str = "overlay",
        seg_mode: str = "hybrid",
        show_skeleton: bool = True,
        show_joint_labels: bool = True,
        apply_clahe: bool = False,
        auto_mirror_hand: bool = True,
        enable_santa_hat: bool = True,
        override_face_box: Optional[tuple[int, int, int, int]] = None,
        override_detections: Optional[List[HandDetection]] = None,
    ) -> FrameAnalysisResult:
        """Run one full SignMirror pipeline iteration on a BGR frame."""
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]

        # 1. Preprocessing & color space conversions (Section 5.1)
        prep = preprocess_frame(frame_bgr, blur_kernel=(5, 5), sigma=0.0, apply_clahe=apply_clahe)

        # Optional festive Santa hat on the person's head (composited onto display base so hand stays on top)
        display_base = (
            self.santa_hat.apply(frame_bgr, gray_frame=prep.gray, override_face_box=override_face_box)
            if enable_santa_hat
            else frame_bgr
        )

        # 2. Hand Landmark Detection (Section 5.6)
        detections = override_detections if override_detections is not None else self.tracker.detect(prep.rgb)
        primary_det = detections[0] if detections else None

        # 3. Reliability gate (Section 3 & 12: never score unreliable / missing hands)
        reliable, reason = HandTracker.is_reliable(primary_det, (h, w))
        if not reliable or primary_det is None:
            ref_preview = reference.image.copy()
            ref_preview[reference.mask == 0] = (15, 17, 18)
            draw_reference_skeleton(
                ref_preview,
                reference.landmarks_px,
                show_joint_labels=show_joint_labels,
                color_by_finger=True,
            )

            flow_res = None
            if viz_mode == "optical_flow":
                flow_res = self.motion_analyzer.compute_optical_flow(prep.gray)
                display = self.motion_analyzer.render_flow_visualization(frame_bgr, flow_res)
            elif viz_mode == "canny":
                cf = analyze_contours(prep.gray, np.zeros((h, w), dtype=np.uint8))
                display = render_visualization_mode(
                    "canny", frame_bgr, None, None, None, cf, None, None, alpha=alpha
                )
            else:
                display = display_base.copy()

            latency_ms = (time.perf_counter() - t0) * 1000.0
            return FrameAnalysisResult(
                display_frame=display,
                reference_preview=ref_preview,
                hand_detected=primary_det is not None,
                reliable=False,
                unreliable_reason=reason,
                detection=primary_det,
                all_detections=detections,
                user_mask=None,
                contour_features=None,
                registration=None,
                similarity=None,
                feedback=FeedbackGenerator.no_hand_feedback(reason),
                flow_result=flow_res,
                latency_ms=latency_ms,
            )

        # 4. Segmentation & Morphological Cleanup (Sections 5.2 & 5.3)
        user_mask = self.segmenter.segment(prep, primary_det.landmarks_px, mode=seg_mode)

        # 5. Canny, Contour, Convex Hull & Convexity Defects (Sections 5.4 & 5.5)
        contour_features = analyze_contours(prep.gray, user_mask)

        # 6 & 7. Geometric Image Registration & Multi-Metric Similarity Analysis (Sections 5.7 & 6)
        # When auto_mirror_hand is enabled, evaluate both the original reference and its horizontal mirror
        # and choose the orientation that geometrically matches the user's hand best. This avoids
        # MediaPipe Left/Right label instability on mirrored webcams and side-profile signs like P/Q/G/H.
        candidates = [reference]
        if auto_mirror_hand:
            candidates.append(flip_reference_horizontal(reference))

        dorsal_variant = _get_dorsal_reference_variant(reference)
        if dorsal_variant is not None:
            candidates.append(dorsal_variant)
            if auto_mirror_hand:
                candidates.append(flip_reference_horizontal(dorsal_variant))

        dorsal_cfg = DORSAL_SIGN_PROFILES.get(reference.sign_id, {})
        ignore_palm = bool(dorsal_cfg.get("ignore_palm_facing", False))
        f_weights = dorsal_cfg.get("finger_weights")

        best_choice = None
        best_rank = -1e9
        for cand_ref in candidates:
            cand_reg = register_reference(
                ref_image=cand_ref.image,
                ref_mask=cand_ref.mask,
                ref_landmarks=cand_ref.landmarks_px,
                user_landmarks=primary_det.landmarks_px,
                target_size=(w, h),
            )
            if not cand_reg.success or cand_reg.aligned_landmarks is None:
                continue
            cand_sim = compute_similarity_report(
                ref_landmarks=cand_ref.landmarks_px,
                aligned_ref_landmarks=cand_reg.aligned_landmarks,
                user_landmarks=primary_det.landmarks_px,
                aligned_ref_mask=cand_reg.aligned_mask,
                user_mask=user_mask,
                ref_contour=cand_ref.contour,
                user_contour=contour_features.contour,
                weights=self.weights,
                tolerances=self.tolerances,
                ignore_palm_facing=ignore_palm,
                finger_weights=f_weights,
            )
            # Prefer higher geometric alignment score and smaller residual orientation mismatch
            rank = cand_sim.total_score - 0.15 * abs(cand_sim.angle_result.orientation_error_deg)
            if rank > best_rank:
                best_rank = rank
                best_choice = (cand_ref, cand_reg, cand_sim)

        if best_choice is None:
            ref_preview = reference.image.copy()
            draw_reference_skeleton(
                ref_preview,
                reference.landmarks_px,
                show_joint_labels=show_joint_labels,
                color_by_finger=True,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            msg = "Hizalama başarısız — elinizi kameraya düz konumlandırın."
            return FrameAnalysisResult(
                display_frame=frame_bgr.copy(),
                reference_preview=ref_preview,
                hand_detected=True,
                reliable=False,
                unreliable_reason=msg,
                detection=primary_det,
                all_detections=detections,
                user_mask=user_mask,
                contour_features=contour_features,
                registration=None,
                similarity=None,
                feedback=FeedbackGenerator.no_hand_feedback(msg),
                flow_result=None,
                latency_ms=latency_ms,
            )

        active_ref, registration, similarity = best_choice

        # 8. Error Diagnosis & Joint-Level Turkish Feedback
        feedback = self.feedback_gen.generate(similarity)

        # Keep the crisp real HD photo on the left reference panel (mirrored if needed to match user direction)
        preview_ref = active_ref
        if active_ref.folder is None or active_ref.image is not reference.image:
            # Determine if horizontal flip aligns closer to user roll than unflipped studio photo
            ref_flip = flip_reference_horizontal(reference)
            from modules.angle_analysis import compute_hand_roll_deg, shortest_angle_diff_deg
            u_roll = compute_hand_roll_deg(primary_det.landmarks_px)
            err_orig = abs(shortest_angle_diff_deg(u_roll, compute_hand_roll_deg(reference.landmarks_px)))
            err_flip = abs(shortest_angle_diff_deg(u_roll, compute_hand_roll_deg(ref_flip.landmarks_px)))
            preview_ref = ref_flip if (auto_mirror_hand and err_flip < err_orig) else reference

        ref_preview = preview_ref.image.copy()
        ref_preview[preview_ref.mask == 0] = (15, 17, 18)
        draw_reference_skeleton(
            ref_preview,
            preview_ref.landmarks_px,
            show_joint_labels=show_joint_labels,
            highlight_joints=feedback.error_joints,
            color_by_finger=True,
        )

        # 9. Optional Optical Flow + Visual Overlay Rendering
        flow_res = None
        if viz_mode == "optical_flow":
            flow_res = self.motion_analyzer.compute_optical_flow(
                prep.gray, hand_mask=user_mask, landmarks_px=primary_det.landmarks_px
            )
            display = self.motion_analyzer.render_flow_visualization(display_base, flow_res)
        else:
            display = render_visualization_mode(
                mode=viz_mode,
                user_frame=display_base,
                aligned_ref=registration.aligned_image,
                aligned_mask=registration.aligned_mask,
                user_mask=user_mask,
                contour_features=contour_features,
                user_landmarks=primary_det.landmarks_px,
                aligned_ref_landmarks=registration.aligned_landmarks,
                alpha=alpha,
                finger_statuses=feedback.finger_statuses,
                error_joints=feedback.error_joints,
                show_skeleton=show_skeleton,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return FrameAnalysisResult(
            display_frame=display,
            reference_preview=ref_preview,
            hand_detected=True,
            reliable=True,
            unreliable_reason="",
            detection=primary_det,
            all_detections=detections,
            user_mask=user_mask,
            contour_features=contour_features,
            registration=registration,
            similarity=similarity,
            feedback=feedback,
            flow_result=flow_res,
            latency_ms=latency_ms,
        )

    def close(self) -> None:
        self.tracker.close()
