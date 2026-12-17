"""Çoğaltılmış MediaPipe şablon bankası testleri (K/G gibi el-tersi harfler)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from modules.hand_tracking import compute_hand_detection_from_landmarks
from modules.pipeline import SignMirrorPipeline
from modules.pose_bank import ImageLandmarker, augment_image, hand_frame_3d
from modules.reference_manager import ReferenceManager
from modules.user_templates import UserTemplateStore, build_pose_matcher

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "hand_landmarker.task"


@pytest.fixture(scope="module")
def setup():
    rm = ReferenceManager(ROOT / "dataset")
    refs = rm.ensure_starter_references()
    matcher = build_pose_matcher(refs, MODEL)
    if matcher is None:
        pytest.skip("MediaPipe kullanılamıyor")
    pipe = SignMirrorPipeline()
    pipe.pose_matcher = matcher
    lmk = ImageLandmarker(MODEL)
    yield {r.sign_id: r for r in refs}, pipe, lmk
    lmk.close()
    pipe.close()


def _run(setup, hand, target, aug):
    refs, pipe, lmk = setup
    img = augment_image(refs[hand].image, *aug)
    det = lmk.detect(img)
    assert det is not None
    px, world = det
    h, w = img.shape[:2]
    d = compute_hand_detection_from_landmarks(px, (h, w), confidence=0.95, world_coords=world)
    res = pipe.process_frame(img, refs[target], viz_mode="overlay", enable_santa_hat=False,
                             override_detections=[d], show_skeleton=False)
    return res


def test_hand_frame_is_rotation_invariant():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(21, 3))
    a = np.radians(70)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    assert np.allclose(hand_frame_3d(pts), hand_frame_3d(pts @ rot.T + 5.0), atol=1e-9)


# Bankada olmayan açılar: ±30° döndürme, aynalı + döndürülmüş
@pytest.mark.parametrize("sid", ["SIGN_K", "SIGN_G", "SIGN_P", "SIGN_Q"])
@pytest.mark.parametrize("aug", [(30.0, 1.0, False), (-30.0, 1.0, True)])
def test_back_of_hand_letters_pass_from_unseen_angles(setup, sid, aug):
    res = _run(setup, sid, sid, aug)
    assert res.confused_with is None
    assert res.similarity.total_score >= 70


@pytest.mark.parametrize("hand,target", [("SIGN_V", "SIGN_K"), ("SIGN_U", "SIGN_K"), ("SIGN_H", "SIGN_G"),
                                         ("SIGN_N", "SIGN_S"), ("SIGN_E", "SIGN_S"), ("SIGN_K", "SIGN_P")])
def test_similar_wrong_letter_rejected(setup, hand, target):
    res = _run(setup, hand, target, (30.0, 1.0, True))
    assert res.similarity.total_score < 70


def test_user_store_keeps_world_landmarks(tmp_path):
    store = UserTemplateStore(tmp_path / "ut.json")
    px = np.random.rand(21, 2) * 100
    world = np.random.rand(21, 3) * 0.1
    store.add("SIGN_K", px, world)
    store.add("SIGN_K", px, None)
    again = UserTemplateStore(tmp_path / "ut.json")
    items = list(again.items_full())
    assert len(items) == 2
    assert items[0][2] is not None and items[0][2].shape == (21, 3)
    assert items[1][2] is None
