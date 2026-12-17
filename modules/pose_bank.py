"""Çoğaltılmış MediaPipe şablon bankası ile bakış açısından bağımsız harf eşleştirme.

Neden?  K ve G gibi harflerde MediaPipe'ın çıkardığı iskelet, elin kameraya hangi yüzle
döndüğüne (avuç içi / el tersi / yan) göre çok değişir: aynı K fotoğrafı yatay çevrilince
MediaPipe U/V'ye yakın bir iskelet üretir. Stüdyo fotoğrafının *tek* iskeletiyle karşılaştırmak
bu yüzden K/G'yi neredeyse imkânsız kılar.

Yöntem:
  1. Her referans fotoğrafı çoğaltılır (aynalama, döndürme, ölçekleme) ve her kopya MediaPipe'tan
     geçirilir; çıkan her iskelet o harf için ayrı bir şablondur. Böylece karşılaştırma,
     MediaPipe'ın o harfi farklı açılardan *gerçekte* nasıl gördüğüyle yapılır.
  2. Uzaklık, elin kendi koordinat sisteminde (bilek orijin, bilek→orta parmak kökü "yukarı",
     işaret kökü→serçe kökü "yan") 3B world landmark'larla ölçülür: avuç içi/el tersi ve sağ/sol
     el farkı ortadan kalkar. H/U, P/K, Q/G gibi yalnızca yönü farklı harfler için elin görüntü
     düzlemindeki yönü ayrı bir terim olarak eklenir.
  3. 3B veri yoksa (demo modu) 2B normalize iskelet kullanılır.

Banka ilk çalıştırmada üretilir ve ``dataset/references/<SIGN>/pose_bank.json`` içine önbelleğe
alınır (görüntü değişirse yeniden üretilir).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from modules.letter_discriminator import EQUIVALENT_GROUPS, canonicalize, joint_angles

BANK_VERSION = 1

# (açı°, ölçek, aynala) — şablon bankası çoğaltmaları
BANK_AUGMENTATIONS: Tuple[Tuple[float, float, bool], ...] = (
    (0.0, 1.0, False), (15.0, 1.0, False), (-15.0, 1.0, False),
    (0.0, 1.0, True), (15.0, 1.0, True), (-15.0, 1.0, True),
    (0.0, 0.85, False), (0.0, 0.85, True),
)

_W3 = np.ones(21, dtype=np.float64)
_W3[4] = 3.0
_W3[3] = 2.0
_W3[[8, 12, 16, 20]] = 1.6
_W3[[6, 10, 14, 18]] = 1.2
_W3[0] = 0.0

ORIENTATION_WEIGHT = 0.25   # radyan başına uzaklık katkısı (H/U, P/K, Q/G ayrımı)
ANGLE_WEIGHT_2D = 0.45
DEFAULT_MARGIN = 0.12
# Uzaklık → 0-100 puan: d <= GOOD_DIST → 100, d >= ZERO_DIST → 0
GOOD_DIST_3D, ZERO_DIST_3D = 0.10, 0.55
GOOD_DIST_2D, ZERO_DIST_2D = 0.08, 0.60
# Karma mod: 3B ve 2B uzaklıklar kendi sıfır noktalarına bölünüp ortalanır
GOOD_DIST_HY, ZERO_DIST_HY = 0.17, 1.0


# ----------------------------------------------------------------------
# Özellikler
# ----------------------------------------------------------------------
def hand_frame_3d(world: np.ndarray) -> Optional[np.ndarray]:
    """3B landmark'ları elin kendi koordinat sistemine taşı (avuç boyu = 1)."""
    p = np.asarray(world, dtype=np.float64)[:, :3]
    p = p - p[0]
    palm = float(np.linalg.norm(p[9]))
    if palm < 1e-9:
        return None
    y = p[9] / palm
    xr = p[17] - p[5]
    x = xr - xr.dot(y) * y
    nx = float(np.linalg.norm(x))
    if nx < 1e-9:
        return None
    x /= nx
    z = np.cross(x, y)
    return np.stack([p @ x, p @ y, p @ z], axis=1) / palm


def image_direction(px: np.ndarray) -> float:
    """Elin görüntü düzlemindeki yönü (bilek → orta parmak kökü), radyan."""
    v = np.asarray(px, dtype=np.float64)[9, :2] - np.asarray(px, dtype=np.float64)[0, :2]
    return float(np.arctan2(v[1], v[0]))


def _ang_diff(a: float, b: float) -> float:
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


@dataclass
class PoseTemplate:
    sign_id: str
    px: np.ndarray                   # (21, 2) görüntü koordinatları
    world: Optional[np.ndarray]      # (21, 3) MediaPipe world landmark'ları
    source: str = "bank"
    frame3d: Optional[np.ndarray] = field(default=None, repr=False)
    canon2d: Optional[np.ndarray] = field(default=None, repr=False)
    angles2d: Optional[np.ndarray] = field(default=None, repr=False)
    direction: float = 0.0

    def __post_init__(self) -> None:
        self.px = np.asarray(self.px, dtype=np.float64)[:, :2]
        if self.world is not None:
            self.world = np.asarray(self.world, dtype=np.float64)[:, :3]
            self.frame3d = hand_frame_3d(self.world)
        self.canon2d = canonicalize(self.px)
        self.angles2d = joint_angles(self.px)
        self.direction = image_direction(self.px)


@dataclass
class PoseMatch:
    target: str
    accepted: bool
    score: float                     # hedef harf için 0-100 poz puanı
    target_distance: float
    best_other: Optional[str]
    best_other_distance: float
    mode: str                        # "3d" | "2d"
    ranking: List[Tuple[str, float]] = field(default_factory=list)

    @property
    def confused_with(self) -> Optional[str]:
        return None if self.accepted else self.best_other


class PoseBankMatcher:
    def __init__(self, margin: float = DEFAULT_MARGIN, mode: str = "hybrid") -> None:
        self.margin = margin
        self.mode = mode            # "hybrid" | "3d" | "2d"
        self.templates: List[PoseTemplate] = []

    def add(self, sign_id: str, px: np.ndarray, world: Optional[np.ndarray] = None, source: str = "bank") -> None:
        self.templates.append(PoseTemplate(sign_id, px, world, source))

    def __len__(self) -> int:
        return len(self.templates)

    @property
    def letters(self) -> List[str]:
        return sorted({t.sign_id for t in self.templates})

    def has_3d(self, sign_id: str) -> bool:
        return any(t.sign_id == sign_id and t.frame3d is not None for t in self.templates)

    # -- uzaklıklar ------------------------------------------------------
    @staticmethod
    def _dist_3d(u: np.ndarray, t: np.ndarray) -> float:
        best = np.inf
        for s in (1.0, -1.0):  # sağ/sol el: avuç normali ters döner
            tt = t.copy()
            tt[:, 2] *= s
            d = float(np.sum(np.linalg.norm(u - tt, axis=1) * _W3) / _W3.sum())
            best = min(best, d)
        return best

    @staticmethod
    def _dist_2d(u_canon: np.ndarray, u_ang: np.ndarray, t: PoseTemplate) -> float:
        best = np.inf
        for mirror in (False, True):
            tc = t.canon2d.copy()
            if mirror:
                tc[:, 0] *= -1.0
            d = float(np.sum(np.linalg.norm(u_canon - tc, axis=1) * _W3) / _W3.sum())
            best = min(best, d)
        return best + ANGLE_WEIGHT_2D * float(np.mean(np.abs(u_ang - t.angles2d)))

    def distances(self, px: np.ndarray, world: Optional[np.ndarray] = None) -> Tuple[Dict[str, float], str]:
        u_dir = image_direction(px)
        u3 = hand_frame_3d(world) if world is not None else None
        has_3d = u3 is not None and any(t.frame3d is not None for t in self.templates)
        mode = "2d" if (self.mode == "2d" or not has_3d) else self.mode
        u_canon = canonicalize(px)
        u_ang = joint_angles(px)
        out: Dict[str, float] = {}
        for t in self.templates:
            # Yön: şablonun kendisi ya da yatay aynası (bankada aynalı kopyalar da var)
            dir_d = ORIENTATION_WEIGHT * min(_ang_diff(u_dir, t.direction), _ang_diff(u_dir, np.pi - t.direction))
            if mode == "2d":
                d = self._dist_2d(u_canon, u_ang, t) + dir_d
            else:
                if t.frame3d is None:
                    continue
                d3 = self._dist_3d(u3, t.frame3d) + dir_d
                if mode == "3d":
                    d = d3
                else:
                    d2 = self._dist_2d(u_canon, u_ang, t) + dir_d
                    d = 0.5 * d3 / ZERO_DIST_3D + 0.5 * d2 / ZERO_DIST_2D
            if d < out.get(t.sign_id, np.inf):
                out[t.sign_id] = d
        return out, mode

    def evaluate(self, px: np.ndarray, world: Optional[np.ndarray], target: str) -> Optional[PoseMatch]:
        dists, mode = self.distances(px, world)
        if target not in dists:
            return None
        same = next((g for g in EQUIVALENT_GROUPS if target in g), {target})
        ranking = sorted(dists.items(), key=lambda kv: kv[1])
        others = [(k, v) for k, v in ranking if k not in same]
        d_t = dists[target]
        if others:
            best_other, d_o = others[0]
            accepted = d_t <= d_o * (1.0 + self.margin)
        else:
            best_other, d_o, accepted = None, np.inf, True
        good, zero = {
            "3d": (GOOD_DIST_3D, ZERO_DIST_3D),
            "2d": (GOOD_DIST_2D, ZERO_DIST_2D),
            "hybrid": (GOOD_DIST_HY, ZERO_DIST_HY),
        }[mode]
        score = float(100.0 * np.clip((zero - d_t) / (zero - good), 0.0, 1.0))
        return PoseMatch(
            target=target, accepted=accepted, score=score, target_distance=d_t,
            best_other=best_other, best_other_distance=d_o, mode=mode, ranking=ranking[:5],
        )


# ----------------------------------------------------------------------
# Banka üretimi (MediaPipe IMAGE modu)
# ----------------------------------------------------------------------
def augment_image(img: np.ndarray, angle: float, scale: float, flip: bool) -> np.ndarray:
    h, w = img.shape[:2]
    out = cv2.flip(img, 1) if flip else img
    if angle != 0.0 or scale != 1.0:
        border = tuple(int(c) for c in np.median(img.reshape(-1, 3), axis=0))
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)
    return out


class ImageLandmarker:
    """Referans fotoğrafları için tek görüntü modunda MediaPipe Hand Landmarker."""

    def __init__(self, model_path: Path | str) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.2,
            min_hand_presence_confidence=0.2,
        )
        self._lmk = vision.HandLandmarker.create_from_options(opts)

    def detect(self, img_bgr: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        res = self._lmk.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        if not res.hand_landmarks or not res.hand_world_landmarks:
            return None
        h, w = img_bgr.shape[:2]
        px = np.array([[lm.x * w, lm.y * h] for lm in res.hand_landmarks[0]], dtype=np.float32)
        world = np.array([[lm.x, lm.y, lm.z] for lm in res.hand_world_landmarks[0]], dtype=np.float32)
        return px, world

    def close(self) -> None:
        try:
            self._lmk.close()
        except Exception:
            pass


def _bank_cache_valid(cache: Path, image_path: Path) -> bool:
    if not cache.exists() or not image_path.exists():
        return False
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return data.get("version") == BANK_VERSION and data.get("image_mtime") == int(image_path.stat().st_mtime)


def build_reference_bank(
    references: Iterable,
    model_path: Path | str,
    augmentations: Sequence[Tuple[float, float, bool]] = BANK_AUGMENTATIONS,
) -> List[PoseTemplate]:
    """Referans fotoğraflarından (önbellekli) şablon bankasını üret."""
    templates: List[PoseTemplate] = []
    landmarker: Optional[ImageLandmarker] = None
    try:
        for ref in references:
            if not ref.sign_id.startswith("SIGN_") or ref.sign_id == "SIGN_ILY" or ref.folder is None:
                continue
            image_path = Path(ref.folder) / "image.png"
            cache = Path(ref.folder) / "pose_bank.json"
            if _bank_cache_valid(cache, image_path):
                data = json.loads(cache.read_text(encoding="utf-8"))
                for it in data["templates"]:
                    templates.append(PoseTemplate(ref.sign_id, np.array(it["px"]), np.array(it["world"]), "bank"))
                continue
            if landmarker is None:
                landmarker = ImageLandmarker(model_path)
            img = ref.image
            items = []
            for angle, scale, flip in augmentations:
                det = landmarker.detect(augment_image(img, angle, scale, flip))
                if det is None:
                    continue
                px, world = det
                templates.append(PoseTemplate(ref.sign_id, px, world, "bank"))
                items.append({"aug": [angle, scale, flip], "px": px.round(2).tolist(), "world": world.round(5).tolist()})
            if image_path.exists():
                cache.write_text(
                    json.dumps({"version": BANK_VERSION, "image_mtime": int(image_path.stat().st_mtime), "templates": items}),
                    encoding="utf-8",
                )
    finally:
        if landmarker is not None:
            landmarker.close()
    return templates
