"""Benzer harfleri ayırt eden hızlı landmark tabanlı harf ayırıcı.

Uyum puanı (L/A/I/H) yalnızca kullanıcının elinin *hedef* harfe ne kadar benzediğini ölçer.
A, E, M, N, S, T gibi yumruk harfleri ya da H, R, U, V gibi iki parmaklı harfler birbirine
o kadar yakındır ki yanlış harf de %70 eşiğini geçebilir. Bu modül kullanıcının elini tüm
harf referanslarıyla (aynalı halleri ve el-tersi varyantlarıyla birlikte) karşılaştırır.
Hedef harf en yakın eşleşmelerden biri değilse "karıştırılan harf" bildirilir.

Karşılaştırma ölçek, öteleme, düzlem içi dönme ve aynalamaya karşı değişmezdir:
  * bilek (0) orijine, bilek → orta parmak kökü (9) yukarı yönlendirilir, avuç boyuna ölçeklenir;
  * başparmak ucu ve parmak uçları, yumruk harflerini ayıran asıl bilgi olduğundan ağırlıklıdır;
  * eklem açısı farkları da (döndürmeden bağımsız) uzaklığa eklenir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from modules.angle_analysis import FINGER_JOINT_TRIPLETS

# Nokta ağırlıkları: başparmak ucu/IP ve parmak uçları en ayırt edici bilgiyi taşır
_POINT_WEIGHTS = np.ones(21, dtype=np.float64)
_POINT_WEIGHTS[[4]] = 3.0
_POINT_WEIGHTS[[3]] = 2.0
_POINT_WEIGHTS[[8, 12, 16, 20]] = 1.6
_POINT_WEIGHTS[[6, 10, 14, 18]] = 1.2
_POINT_WEIGHTS[0] = 0.0  # bilek her zaman orijinde

_TRIPLETS = np.array([t for f in FINGER_JOINT_TRIPLETS.values() for t in f], dtype=np.int64)

# Durağan pozda aynı görünen harfler (J, I'nın hareketli hali) birbirinin rakibi sayılmaz
EQUIVALENT_GROUPS: List[set] = [{"SIGN_I", "SIGN_J"}]

ANGLE_TERM_WEIGHT = 0.45   # açı farkının (radyan) uzaklığa katkısı
DEFAULT_MARGIN = 0.12      # hedef, en yakın başka harften en fazla %12 uzak olabilir


def canonicalize(landmarks: np.ndarray) -> np.ndarray:
    """Bilek orijinde, bilek→MCP9 yukarı (−y) ve avuç boyu = 1 olacak şekilde normalize et."""
    pts = np.asarray(landmarks, dtype=np.float64)[:, :2]
    pts = pts - pts[0]
    v = pts[9]
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return pts
    # v'yi (0, -1) yönüne döndür
    ang = np.arctan2(v[1], v[0]) - (-np.pi / 2)
    c, s = np.cos(-ang), np.sin(-ang)
    rot = np.array([[c, -s], [s, c]])
    return (pts @ rot.T) / n


def joint_angles(landmarks: np.ndarray) -> np.ndarray:
    pts = np.asarray(landmarks, dtype=np.float64)[:, :2]
    a, b, c = pts[_TRIPLETS[:, 0]], pts[_TRIPLETS[:, 1]], pts[_TRIPLETS[:, 2]]
    ba, bc = a - b, c - b
    nba = np.linalg.norm(ba, axis=1)
    nbc = np.linalg.norm(bc, axis=1)
    cos = np.sum(ba * bc, axis=1) / np.maximum(nba * nbc, 1e-9)
    return np.arccos(np.clip(cos, -1.0, 1.0))


@dataclass
class _Template:
    letter: str          # sign_id (ör. SIGN_S)
    shape: np.ndarray    # canonical (21, 2)
    angles: np.ndarray   # (15,)


@dataclass
class DiscriminationResult:
    target: str
    target_distance: float
    best: str
    best_distance: float
    ranking: List[Tuple[str, float]] = field(default_factory=list)
    accepted: bool = True

    @property
    def confused_with(self) -> Optional[str]:
        return None if self.accepted else self.best


class LetterDiscriminator:
    """Tüm harf şablonlarına karşı en yakın komşu karşılaştırması."""

    def __init__(self, margin: float = DEFAULT_MARGIN) -> None:
        self.margin = margin
        self._templates: List[_Template] = []

    # -- şablon yönetimi ------------------------------------------------
    def clear(self) -> None:
        self._templates.clear()

    def add_template(self, sign_id: str, landmarks: np.ndarray) -> None:
        shape = canonicalize(landmarks)
        ang = joint_angles(landmarks)
        self._templates.append(_Template(sign_id, shape, ang))
        mirrored = shape.copy()
        mirrored[:, 0] *= -1.0  # el tersi / diğer el (2B'de ayna görüntüsü)
        self._templates.append(_Template(sign_id, mirrored, ang))

    def add_templates(self, items: Iterable[Tuple[str, np.ndarray]]) -> None:
        for sid, lm in items:
            self.add_template(sid, lm)

    @property
    def letters(self) -> List[str]:
        return sorted({t.letter for t in self._templates})

    def __len__(self) -> int:
        return len(self._templates)

    # -- sınıflandırma --------------------------------------------------
    def distances(self, landmarks: np.ndarray) -> Dict[str, float]:
        """Her harf için (tüm varyantları arasında) en küçük uzaklık."""
        if not self._templates:
            return {}
        shape = canonicalize(landmarks)
        ang = joint_angles(landmarks)
        wsum = float(_POINT_WEIGHTS.sum())
        best: Dict[str, float] = {}
        for t in self._templates:
            pd = float(np.sum(np.linalg.norm(shape - t.shape, axis=1) * _POINT_WEIGHTS) / wsum)
            ad = float(np.mean(np.abs(ang - t.angles)))
            d = pd + ANGLE_TERM_WEIGHT * ad
            if d < best.get(t.letter, np.inf):
                best[t.letter] = d
        return best

    def evaluate(self, landmarks: np.ndarray, target: str) -> Optional[DiscriminationResult]:
        dists = self.distances(landmarks)
        if target not in dists or len(dists) < 2:
            return None
        ranking = sorted(dists.items(), key=lambda kv: kv[1])
        d_target = dists[target]
        same = next((g for g in EQUIVALENT_GROUPS if target in g), {target})
        others = [(k, v) for k, v in ranking if k not in same]
        if not others:
            return None
        best_other, d_other = others[0]
        accepted = d_target <= d_other * (1.0 + self.margin)
        best, d_best = ranking[0]
        return DiscriminationResult(
            target=target,
            target_distance=d_target,
            best=best_other if not accepted else target,
            best_distance=d_best,
            ranking=ranking[:5],
            accepted=accepted,
        )
