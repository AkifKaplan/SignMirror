"""Benzer harf ayırıcı ve kişisel şablon testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from modules.hand_tracking import compute_hand_detection_from_landmarks
from modules.pipeline import SignMirrorPipeline
from modules.reference_manager import ReferenceManager
from modules.user_templates import UserTemplateStore, build_discriminator, build_user_variants

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def refs():
    rm = ReferenceManager(PROJECT_ROOT / "dataset")
    return {r.sign_id: r for r in rm.ensure_starter_references()}


@pytest.fixture(scope="module")
def pipeline(refs):
    pipe = SignMirrorPipeline()
    pipe.discriminator = build_discriminator(list(refs.values()))
    pipe.user_variants = build_user_variants(list(refs.values()), None)
    yield pipe
    pipe.close()


def _score(pipe, refs, user_lm, img, target):
    h, w = img.shape[:2]
    det = compute_hand_detection_from_landmarks(user_lm, (h, w), handedness="Right", confidence=0.98)
    res = pipe.process_frame(
        img, refs[target], viz_mode="overlay", enable_santa_hat=False,
        override_detections=[det], show_skeleton=False,
    )
    return res.similarity.total_score, res.confused_with


@pytest.mark.parametrize("hand,target", [("SIGN_N", "SIGN_S"), ("SIGN_E", "SIGN_S"), ("SIGN_S", "SIGN_N"),
                                         ("SIGN_M", "SIGN_N"), ("SIGN_U", "SIGN_R"), ("SIGN_V", "SIGN_K")])
def test_similar_letter_is_rejected(pipeline, refs, hand, target):
    score, confused = _score(pipeline, refs, refs[hand].landmarks_px, refs[hand].image, target)
    assert score < 70
    assert confused is not None


@pytest.mark.parametrize("sid", ["SIGN_S", "SIGN_E", "SIGN_N", "SIGN_K", "SIGN_V", "SIGN_A"])
def test_correct_letter_still_passes(pipeline, refs, sid):
    score, confused = _score(pipeline, refs, refs[sid].landmarks_px, refs[sid].image, sid)
    assert score >= 70 and confused is None


def test_back_of_hand_k_is_recognised(pipeline, refs):
    v = refs["SIGN_V"]
    lm = v.landmarks_px.astype(np.float64).copy()
    tip = 0.5 * (lm[6] + lm[10]) + 0.15 * (lm[5] - lm[6])
    lm[4] = tip
    lm[3] = lm[2] + 0.55 * (tip - lm[2])
    lm[:, 0] = v.image.shape[1] - 1 - lm[:, 0]  # el tersi ≈ 2B ayna görüntüsü
    score, confused = _score(pipeline, refs, lm, v.image, "SIGN_K")
    assert score >= 70 and confused is None


def test_user_template_store_roundtrip(tmp_path, refs):
    store = UserTemplateStore(tmp_path / "ut.json")
    for _ in range(7):
        store.add("SIGN_K", refs["SIGN_K"].landmarks_px)
    assert store.count("SIGN_K") == 5
    again = UserTemplateStore(tmp_path / "ut.json")
    assert again.count("SIGN_K") == 5
    variants = build_user_variants(list(refs.values()), again)
    assert len(variants["SIGN_K"]) >= 5
    again.clear("SIGN_K")
    assert UserTemplateStore(tmp_path / "ut.json").count("SIGN_K") == 0
