"""Kullanıcının kendi eliyle kaydettiği harf pozları (kişisel kalibrasyon).

Stüdyo fotoğrafı ile kullanıcının eli arasındaki fark (ör. K'yı elin tersiyle yapmak, el
anatomisi) puanlamayı bozabilir. Kullanıcı bir harfi doğru yaptığında pozunu kaydedebilir;
kaydedilen landmark'lar hem puanlamada ek referans adayı, hem de harf ayırıcıda şablon olur.
Veri ``dataset/user_templates.json`` dosyasında saklanır.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from modules.letter_discriminator import LetterDiscriminator
from modules.reference_manager import ReferenceSign

MAX_TEMPLATES_PER_LETTER = 5


class UserTemplateStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.templates: Dict[str, List[np.ndarray]] = {}
        self.worlds: Dict[str, List[Optional[np.ndarray]]] = {}   # aynı sırada 3B iskeletler
        self.load()

    def load(self) -> None:
        self.templates = {}
        self.worlds = {}
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for sid, items in raw.items():
            pxs, ws = [], []
            for it in items:
                if isinstance(it, dict):  # yeni biçim: {"px": ..., "world": ...}
                    px = np.asarray(it.get("px"), dtype=np.float32)
                    w = it.get("world")
                    w = None if w is None else np.asarray(w, dtype=np.float32)
                else:                     # eski biçim: yalnızca 2B liste
                    px, w = np.asarray(it, dtype=np.float32), None
                if px.shape == (21, 2):
                    pxs.append(px)
                    ws.append(w if (w is not None and w.shape == (21, 3)) else None)
            self.templates[sid] = pxs
            self.worlds[sid] = ws

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {}
        for sid, arrs in self.templates.items():
            if not arrs:
                continue
            ws = self.worlds.get(sid, [None] * len(arrs))
            data[sid] = [
                {"px": a.round(2).tolist(), "world": None if w is None else np.asarray(w).round(5).tolist()}
                for a, w in zip(arrs, ws)
            ]
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def add(self, sign_id: str, landmarks_px: np.ndarray, world: Optional[np.ndarray] = None) -> int:
        arr = np.asarray(landmarks_px, dtype=np.float32)[:, :2].copy()
        items = self.templates.setdefault(sign_id, [])
        ws = self.worlds.setdefault(sign_id, [None] * len(items))
        items.append(arr)
        ws.append(None if world is None else np.asarray(world, dtype=np.float32)[:, :3].copy())
        del items[:-MAX_TEMPLATES_PER_LETTER]
        del ws[:-MAX_TEMPLATES_PER_LETTER]
        self.save()
        return len(items)

    def clear(self, sign_id: Optional[str] = None) -> None:
        if sign_id is None:
            self.templates = {}
            self.worlds = {}
        else:
            self.templates.pop(sign_id, None)
            self.worlds.pop(sign_id, None)
        self.save()

    def count(self, sign_id: str) -> int:
        return len(self.templates.get(sign_id, []))

    def items(self) -> Iterable[Tuple[str, np.ndarray]]:
        for sid, arrs in self.templates.items():
            for a in arrs:
                yield sid, a

    def items_full(self) -> Iterable[Tuple[str, np.ndarray, Optional[np.ndarray]]]:
        for sid, arrs in self.templates.items():
            ws = self.worlds.get(sid, [None] * len(arrs))
            for a, w in zip(arrs, ws):
                yield sid, a, w


def _thumb_between(lm: np.ndarray) -> np.ndarray:
    """Başparmak ucunu işaret (6) ve orta (10) parmak orta eklemlerinin arasına taşı."""
    out = np.asarray(lm, dtype=np.float32).copy()
    tip = 0.5 * (out[6] + out[10]) + 0.15 * (out[5] - out[6])
    out[4] = tip
    out[3] = out[2] + 0.55 * (tip - out[2])
    return out


# Gerçek stüdyo elinden türetilen ek varyantlar: (hedef harf, kaynak harf, dönüşüm)
# K'yı elin tersiyle yapan kullanıcıda kamera V benzeri bir şekil görür; fark başparmak
# ucunun işaret ve orta parmak arasında durmasıdır. Kaynak olarak gerçek V eli kullanılır,
# böylece parmak oranları V şablonuyla aynı olur ve ayrım yalnızca başparmağa dayanır.
DERIVED_VARIANTS = [("SIGN_K", "SIGN_V", _thumb_between), ("SIGN_K", "SIGN_U", _thumb_between)]


def derived_variant_landmarks(references: Iterable[ReferenceSign]) -> List[Tuple[str, np.ndarray]]:
    by_id = {r.sign_id: r for r in references}
    out: List[Tuple[str, np.ndarray]] = []
    for target, source, fn in DERIVED_VARIANTS:
        if target in by_id and source in by_id:
            out.append((target, fn(by_id[source].landmarks_px)))
    return out


def build_discriminator(
    references: Iterable[ReferenceSign],
    store: Optional[UserTemplateStore] = None,
) -> LetterDiscriminator:
    """Harf referansları + el-tersi varyantları + kullanıcı şablonlarından ayırıcı kur."""
    from modules.pipeline import get_dorsal_reference_variants

    disc = LetterDiscriminator()
    references = list(references)
    for ref in references:
        if not ref.sign_id.startswith("SIGN_") or ref.sign_id == "SIGN_ILY":
            continue
        disc.add_template(ref.sign_id, ref.landmarks_px)
        for v in get_dorsal_reference_variants(ref):
            disc.add_template(ref.sign_id, v.landmarks_px)
    disc.add_templates(derived_variant_landmarks(references))
    if store is not None:
        disc.add_templates(store.items())
    return disc


def build_user_variants(
    references: Iterable[ReferenceSign],
    store: Optional[UserTemplateStore],
) -> Dict[str, List[ReferenceSign]]:
    """Türetilmiş ve kullanıcı şablonlarını puanlamada kullanılabilir ReferenceSign adaylarına çevir."""
    from modules.pipeline import _variant_from_landmarks

    references = list(references)
    by_id = {r.sign_id: r for r in references}
    out: Dict[str, List[ReferenceSign]] = {}
    pairs = derived_variant_landmarks(references) + (list(store.items()) if store is not None else [])
    for sid, lm in pairs:
        ref = by_id.get(sid)
        if ref is None:
            continue
        out.setdefault(sid, []).append(_variant_from_landmarks(ref, lm))
    return out


def build_pose_matcher(
    references: Iterable[ReferenceSign],
    model_path: Path | str,
    store: Optional[UserTemplateStore] = None,
):
    """Referans fotoğraflarının çoğaltılmış MediaPipe bankası + kişisel şablonlardan eşleştirici kur.

    MediaPipe kullanılamazsa None döner (uygulama eski ayırıcıyla devam eder).
    """
    from modules.pose_bank import PoseBankMatcher, build_reference_bank

    try:
        bank = build_reference_bank(list(references), model_path)
    except Exception as exc:  # pragma: no cover - MediaPipe/model yoksa
        print(f"[SignMirror] Şablon bankası kurulamadı: {exc}")
        return None
    if not bank:
        return None
    matcher = PoseBankMatcher()
    for t in bank:
        matcher.add(t.sign_id, t.px, t.world, "bank")
    if store is not None:
        for sid, px, world in store.items_full():
            matcher.add(sid, px, world, "user")
    return matcher
