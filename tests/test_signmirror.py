"""Unit and integration tests for all SignMirror modules."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from modules.angle_analysis import (
    compare_angles_and_orientation,
    compute_joint_angle,
)
from modules.contour_analysis import analyze_contours, match_contours_hu
from modules.database import PracticeDatabase
from modules.evaluation import run_ablation_benchmark
from modules.feedback import FeedbackGenerator
from modules.hand_tracking import (
    HandTracker,
    compute_hand_detection_from_landmarks,
)
from modules.image_registration import register_reference
from modules.motion_analysis import (
    MotionAnalyzer,
    compute_dtw_similarity,
    extract_motion_feature_vector,
)
from modules.overlay import blend_reference_overlay, render_visualization_mode
from modules.pipeline import SignMirrorPipeline
from modules.preprocessing import preprocess_frame
from modules.reference_manager import (
    CHAR_TO_SIGN_ID,
    ReferenceManager,
    generate_anatomical_hand_landmarks,
    normalize_turkish_word,
    render_template_hand_image,
)
from modules.segmentation import HandSegmenter, clean_mask
from modules.similarity import (
    ScoreWeights,
    compute_mask_iou,
    compute_similarity_report,
    compute_two_hand_relative_error,
)


def _make_pose_bundle(curls=None, rotation_deg=0.0):
    curls = curls or {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0}
    lm = generate_anatomical_hand_landmarks(curls, hand_rotation_deg=rotation_deg)
    img, mask = render_template_hand_image(lm)
    return img, mask, lm


def test_preprocessing_color_spaces_and_clahe():
    img, _, _ = _make_pose_bundle()
    prep = preprocess_frame(img, blur_kernel=(5, 5), apply_clahe=True)
    assert prep.bgr.shape == img.shape
    assert prep.blurred.shape == img.shape
    assert prep.gray.ndim == 2
    assert prep.hsv.shape == img.shape
    assert prep.ycrcb.shape == img.shape
    assert prep.rgb.shape == img.shape
    # Verify RGB channel swap relative to BGR
    assert np.array_equal(prep.rgb[:, :, 0], prep.bgr[:, :, 2])


def test_segmentation_modes_and_morphology():
    img, _, lm = _make_pose_bundle()
    prep = preprocess_frame(img)
    seg = HandSegmenter()

    for mode in ("landmark", "hybrid", "grabcut", "bg_sub"):
        mask = seg.segment(prep, lm, mode=mode)
        assert mask.shape == img.shape[:2]
        assert set(np.unique(mask)).issubset({0, 255})
        assert int((mask > 0).sum()) > 1000

    noisy = np.zeros((100, 100), dtype=np.uint8)
    noisy[20:70, 20:70] = 255
    noisy[5, 5] = 255  # isolated speckle
    cleaned = clean_mask(noisy, kernel_size=(3, 3))
    assert cleaned[5, 5] == 0
    assert cleaned[45, 45] == 255


def test_contour_hull_defects_and_hu_moments():
    img, mask, _ = _make_pose_bundle()  # Open 5 fingers -> clear inter-finger valleys
    prep = preprocess_frame(img)
    cf = analyze_contours(prep.gray, mask)

    assert cf.contour is not None
    assert cf.area > 2000
    assert cf.perimeter > 200
    assert cf.hull_points is not None
    assert cf.hu_moments is not None and cf.hu_moments.shape == (7,)
    assert len(cf.defects) >= 2
    assert match_contours_hu(cf.contour, cf.contour) == pytest.approx(0.0, abs=1e-6)


def test_image_registration_recovers_scale_rotation_translation():
    img, mask, ref_lm = _make_pose_bundle()
    h, w = img.shape[:2]

    # Construct a known similarity transform: scale=0.85, rot=+18 deg, shift=(+35, -20)
    center = ref_lm[0].copy()
    scale = 0.85
    rot_deg = 18.0
    rad = np.radians(rot_deg)
    rot_mat = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]], dtype=np.float32) * scale
    user_lm = (ref_lm - center) @ rot_mat.T + center + np.array([35.0, -20.0], dtype=np.float32)

    reg = register_reference(img, mask, ref_lm, user_lm, target_size=(w, h))
    assert reg.success is True
    assert reg.palm_facing_match is True
    assert reg.scale == pytest.approx(scale, abs=0.02)
    assert reg.rotation_deg == pytest.approx(rot_deg, abs=1.0)
    assert reg.aligned_landmarks is not None
    assert float(np.max(np.linalg.norm(reg.aligned_landmarks - user_lm, axis=1))) < 1.5
    # Binary mask preserved via nearest-neighbor interpolation
    assert set(np.unique(reg.aligned_mask)).issubset({0, 255})


def test_alpha_blending_strictly_masked():
    user = np.full((120, 120, 3), 100, dtype=np.uint8)
    ref = np.full((120, 120, 3), 200, dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[30:80, 30:80] = 255

    out = blend_reference_overlay(user, ref, mask, alpha=0.35)
    # Outside mask must remain untouched (100)
    assert int(out[10, 10, 0]) == 100
    # Inside mask must equal 0.35 * 200 + 0.65 * 100 = 135
    assert abs(int(out[50, 50, 0]) - 135) <= 1

    # Visualization modes render cleanly without error
    cf = analyze_contours(cv2.cvtColor(user, cv2.COLOR_BGR2GRAY), mask)
    for mode in ("overlay", "canny", "mask_iou", "contours"):
        rendered = render_visualization_mode(mode, user, ref, mask, mask, cf, None, None, alpha=0.35)
        assert rendered.shape == user.shape


def test_joint_angles_and_orientation():
    a = np.array([0.0, 0.0])
    b = np.array([1.0, 0.0])
    c_90 = np.array([1.0, 1.0])
    c_180 = np.array([2.0, 0.0])
    assert compute_joint_angle(a, b, c_90) == pytest.approx(90.0, abs=1e-4)
    assert compute_joint_angle(a, b, c_180) == pytest.approx(180.0, abs=1e-4)

    _, _, lm_ref = _make_pose_bundle()
    _, _, lm_rot = _make_pose_bundle(rotation_deg=30.0)
    res = compare_angles_and_orientation(lm_ref, lm_rot)
    assert res.palm_facing_match is True
    assert abs(abs(res.orientation_error_deg) - 30.0) < 2.0
    assert res.mean_angle_error < 1.0


def test_similarity_and_feedback_for_bent_index_finger():
    ref_img, ref_mask, ref_lm = _make_pose_bundle(
        {"thumb": 0.85, "index": 0.0, "middle": 0.0, "ring": 0.92, "pinky": 0.92}
    )
    ref_cf = analyze_contours(cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY), ref_mask)

    # Identical pose should score near 100
    reg_same = register_reference(ref_img, ref_mask, ref_lm, ref_lm, (640, 480))
    rep_same = compute_similarity_report(
        ref_lm, reg_same.aligned_landmarks, ref_lm,
        reg_same.aligned_mask, ref_mask, ref_cf.contour, ref_cf.contour,
    )
    assert rep_same.total_score > 97.0
    assert compute_mask_iou(reg_same.aligned_mask, ref_mask) > 0.98

    # Now bend the index finger significantly
    usr_img, usr_mask, usr_lm = _make_pose_bundle(
        {"thumb": 0.85, "index": 0.78, "middle": 0.0, "ring": 0.92, "pinky": 0.92}
    )
    usr_cf = analyze_contours(cv2.cvtColor(usr_img, cv2.COLOR_BGR2GRAY), usr_mask)
    reg_err = register_reference(ref_img, ref_mask, ref_lm, usr_lm, (640, 480))
    rep_err = compute_similarity_report(
        ref_lm, reg_err.aligned_landmarks, usr_lm,
        reg_err.aligned_mask, usr_mask, ref_cf.contour, usr_cf.contour,
        weights=ScoreWeights(0.35, 0.30, 0.25, 0.10),
    )
    assert rep_err.total_score < rep_same.total_score - 12.0

    fb = FeedbackGenerator().generate(rep_err)
    assert fb.finger_statuses["index"] == "error"
    assert any("İşaret parmağınızı" in msg for msg in fb.warnings)
    assert len(fb.error_joints) >= 1
    assert len(fb.joint_warnings) >= 1
    index_warn = [w for w in fb.joint_warnings if w.finger == "index"][0]
    assert index_warn.joint_index in (5, 6, 7)
    assert "İşaret" in index_warn.joint_name_tr
    assert "Hedef" in index_warn.format_warning_line()

    # Two-hand relative distance error sanity check
    err_zero = compute_two_hand_relative_error(ref_lm, ref_lm + [200, 0], ref_lm, ref_lm + [200, 0])
    assert err_zero == pytest.approx(0.0, abs=1e-5)


def test_turkish_word_normalization_and_full_alphabet_lookup(tmp_path: Path):
    letters = normalize_turkish_word("çiçek quick fox!")
    assert letters == ["Ç", "İ", "Ç", "E", "K", "Q", "U", "İ", "C", "K", "F", "O", "X"]

    ref_mgr = ReferenceManager(tmp_path / "dataset")
    refs = ref_mgr.ensure_starter_references()
    assert len(refs) == 27

    for ch in CHAR_TO_SIGN_ID:
        ref = ref_mgr.get_reference_for_char(ch)
        assert ref is not None, f"Missing reference for character '{ch}'"
        assert ref.landmarks_px.shape == (21, 2)


def test_motion_analysis_optical_flow_and_dtw_speed_invariance():
    # Optical flow detects horizontal translation
    frame1 = np.zeros((160, 160), dtype=np.uint8)
    frame2 = np.zeros((160, 160), dtype=np.uint8)
    cv2.circle(frame1, (60, 80), 25, 255, -1)
    cv2.circle(frame2, (72, 80), 25, 255, -1)

    ma_fb = MotionAnalyzer(method="farneback")
    ma_fb.compute_optical_flow(frame1)
    res_fb = ma_fb.compute_optical_flow(frame2, hand_mask=frame2)
    assert res_fb.mean_dx > 1.0

    # DTW should align the same motion executed at 2x speed with high similarity
    t_ref = np.linspace(0.0, 1.0, 20)
    t_fast = np.linspace(0.0, 1.0, 10)
    seq_ref = np.column_stack([np.sin(t_ref * np.pi), np.cos(t_ref * np.pi)])
    seq_fast = np.column_stack([np.sin(t_fast * np.pi), np.cos(t_fast * np.pi)])
    seq_opposite = np.column_stack([-np.sin(t_fast * np.pi), -np.cos(t_fast * np.pi)])

    dtw_same = compute_dtw_similarity(seq_ref, seq_fast)
    dtw_diff = compute_dtw_similarity(seq_ref, seq_opposite)
    assert dtw_same.similarity_score > 90.0
    assert dtw_same.similarity_score > dtw_diff.similarity_score + 40.0

    _, _, lm = _make_pose_bundle()
    feat = extract_motion_feature_vector(lm, (480, 640), anchor_origin=lm[0])
    assert feat.shape == (17,)  # 2 wrist coords + 15 joint angles


def test_santa_hat_overlay_and_border_clipping():
    from modules.festive_overlay import SantaHatOverlay, build_santa_hat_rgba

    hat = build_santa_hat_rgba(320, 260)
    assert hat.shape == (260, 320, 4)
    assert int(hat[:, :, 3].max()) == 255

    overlay = SantaHatOverlay()
    canvas = np.full((480, 640, 3), 40, dtype=np.uint8)
    # Normal head position + near-top border edge (tests safe clipping without crash)
    out_normal = overlay.apply(canvas, override_face_box=(220, 140, 140, 150))
    out_edge = overlay.apply(canvas, override_face_box=(260, 5, 160, 160))
    assert out_normal.shape == canvas.shape
    assert out_edge.shape == canvas.shape
    # Verify crimson hat pixels were composited above the forehead
    assert not np.array_equal(out_normal, canvas)
    assert not np.array_equal(out_edge, canvas)


def test_hand_tracker_initializes_mediapipe_tasks():
    tracker = HandTracker(max_num_hands=2)
    try:
        assert tracker.is_ready is True, f"Tracker failed to init: {tracker.init_error}"
        assert tracker.backend in ("tasks", "solutions")
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        assert tracker.detect(blank) == []
    finally:
        tracker.close()


def test_end_to_end_pipeline_database_and_evaluation(tmp_path: Path):
    ref_mgr = ReferenceManager(tmp_path / "dataset")
    refs = ref_mgr.ensure_starter_references()
    assert len(refs) == 27

    target_ref = refs[0]
    det = compute_hand_detection_from_landmarks(target_ref.landmarks_px, target_ref.image.shape[:2])
    pipeline = SignMirrorPipeline()
    try:
        res = pipeline.process_frame(
            target_ref.image, target_ref, alpha=0.35, override_detections=[det]
        )
        assert res.reliable is True
        assert res.similarity is not None
        assert res.similarity.total_score > 90.0
    finally:
        pipeline.close()

    # SQLite progress database
    db = PracticeDatabase(tmp_path / "history.db")
    row_id = db.log_attempt(target_ref.sign_id, 94.5, 96.0, 95.0, 92.0, 93.0, "Mükemmel!")
    assert row_id == 1
    assert len(db.get_recent_attempts()) == 1
    assert db.get_summary_by_sign()[0]["sign_id"] == target_ref.sign_id

    # Ablation benchmark generates CSV & plots
    results_dir = tmp_path / "results"
    df = run_ablation_benchmark(tmp_path / "dataset", results_dir)
    assert len(df) == 5
    assert (results_dir / "ablation_summary.csv").exists()
    assert (results_dir / "ablation_metrics.png").exists()
    assert (results_dir / "confusion_matrix.png").exists()
