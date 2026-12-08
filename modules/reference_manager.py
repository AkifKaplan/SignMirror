"""Reference sign storage, chart photo extraction, webcam capture, and dataset annotation."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from modules.contour_analysis import analyze_contours
from modules.preprocessing import preprocess_frame
from modules.segmentation import HAND_BONES, build_landmark_prior_mask, clean_mask

DEFAULT_CANVAS_SIZE: Tuple[int, int] = (640, 480)  # (width, height)
STUDIO_BG_BGR: Tuple[int, int, int] = (46, 34, 22)

TURKISH_UPPER_MAP = str.maketrans({
    "i": "İ",
    "ı": "I",
    "ç": "Ç",
    "ğ": "Ğ",
    "ö": "Ö",
    "ş": "Ş",
    "ü": "Ü",
})

# Maps all 26 chart letters + Turkish accented equivalents directly to the chart sign IDs
CHAR_TO_SIGN_ID: Dict[str, str] = {
    "A": "SIGN_A",
    "B": "SIGN_B",
    "C": "SIGN_C",
    "Ç": "SIGN_C",
    "D": "SIGN_D",
    "E": "SIGN_E",
    "F": "SIGN_F",
    "G": "SIGN_G",
    "Ğ": "SIGN_G",
    "H": "SIGN_H",
    "I": "SIGN_I",
    "İ": "SIGN_I",
    "J": "SIGN_J",
    "K": "SIGN_K",
    "L": "SIGN_L",
    "M": "SIGN_M",
    "N": "SIGN_N",
    "O": "SIGN_O",
    "Ö": "SIGN_O",
    "P": "SIGN_P",
    "Q": "SIGN_Q",
    "R": "SIGN_R",
    "S": "SIGN_S",
    "Ş": "SIGN_S",
    "T": "SIGN_T",
    "U": "SIGN_U",
    "Ü": "SIGN_U",
    "V": "SIGN_V",
    "W": "SIGN_W",
    "X": "SIGN_X",
    "Y": "SIGN_Y",
    "Z": "SIGN_Z",
}

CHART_DESCRIPTIONS_TR: Dict[str, Tuple[str, str]] = {
    "A": ("Harf A", "Dört parmak kapalı yumruk, başparmak yanda yukarı bitişik."),
    "B": ("Harf B", "Dört parmak bitişik ve dik, başparmak avuç içine çapraz katlı."),
    "C": ("Harf C / Ç", "Parmaklar ve başparmak kavisli C şekli oluşturur."),
    "D": ("Harf D", "İşaret parmağı dik açık; başparmak ve diğer parmaklar halka yapar."),
    "E": ("Harf E", "Dört parmak avuç içine bükülü, başparmak parmak uçlarının altında."),
    "F": ("Harf F", "Başparmak ve işaret parmağı halka; orta, yüzük ve serçe dik açık."),
    "G": ("Harf G / Ğ", "El dışı kameraya dönük; işaret ve başparmak yatay paralel, diğerleri kapalı."),
    "H": ("Harf H", "İşaret ve orta parmak bitişik şekilde yatay uzanır."),
    "I": ("Harf I / İ", "Yalnızca serçe parmak dik açık, diğer parmaklar kapalı."),
    "J": ("Harf J", "Serçe parmak açık (hareketli versiyonda J kavisi çizer)."),
    "K": ("Harf K", "El dışı veya içi kameraya dönük; işaret ve orta parmak açık, yüzük ve serçe kapalı."),
    "L": ("Harf L", "İşaret parmağı dik, başparmak yatay L açısı oluşturur."),
    "M": ("Harf M", "Üç parmak başparmağın üzerine katlanarak kapalı yumruk oluşturur."),
    "N": ("Harf N", "İşaret ve orta parmak başparmağın üzerine katlıdır."),
    "O": ("Harf O / Ö", "Tüm parmak uçları başparmakla birleşerek O halkası yapar."),
    "P": ("Harf P", "K harfinin aşağı/yatay yönlü konumu; işaret ileri, orta parmak aşağı."),
    "Q": ("Harf Q", "G harfinin aşağı yönlü konumu; işaret ve başparmak aşağı bakar."),
    "R": ("Harf R", "İşaret ve orta parmak birbirine çapraz sarılı ve dik."),
    "S": ("Harf S / Ş", "Sıkı yumruk, başparmak bükülü parmakların önünden çapraz geçer."),
    "T": ("Harf T", "Yumruk içinde başparmak işaret ve orta parmak arasından görünür."),
    "U": ("Harf U / Ü", "İşaret ve orta parmak bitişik ve dik, diğerleri kapalı."),
    "V": ("Harf V", "İşaret ve orta parmak V şeklinde ayrık ve dik."),
    "W": ("Harf W", "İşaret, orta ve yüzük parmakları ayrık dik; serçe ve başparmak kapalı."),
    "X": ("Harf X", "İşaret parmağı kanca şeklinde bükülü, diğer parmaklar kapalı."),
    "Y": ("Harf Y", "Başparmak ve serçe parmak dışa açık, ortadaki üç parmak kapalı."),
    "Z": ("Harf Z", "İşaret parmağı açık (hareketli versiyonda Z çizer)."),
    "ILY": ("I Love You", "Başparmak, işaret ve serçe parmak açık; orta ve yüzük kapalı."),
}

# High-resolution 3x3 studio sheets (27 uncropped signs: A-Z + I Love You)
STUDIO_SHEET_SPECS: List[Tuple[str, List[str]]] = [
    ("sheet_1_A_I.jpg",   ["A", "B", "C", "D", "E", "F", "G", "H", "I"]),
    ("sheet_2_J_R.jpg",   ["J", "K", "L", "M", "N", "O", "P", "Q", "R"]),
    ("sheet_3_S_ILY.jpg", ["S", "T", "U", "V", "W", "X", "Y", "Z", "ILY"]),
]


def normalize_turkish_word(text: str) -> List[str]:
    """Convert user input text to a clean list of supported letters (Turkish & English A-Z)."""
    upper = text.strip().translate(TURKISH_UPPER_MAP).upper()
    return [ch for ch in upper if ch in CHAR_TO_SIGN_ID]


@dataclass
class ReferenceSign:
    """Precomputed reference sign bundle ready for real-time alignment and scoring."""

    sign_id: str
    display_name: str
    description_tr: str
    category: str
    source: str                     # "photo_reference" | "webcam_verified" | "synthetic_template"
    handedness: str
    image: np.ndarray               # BGR uint8
    mask: np.ndarray                # Binary uint8 (0 or 255)
    landmarks_px: np.ndarray        # (21, 2) float32
    char_key: Optional[str] = None
    contour: Optional[np.ndarray] = None
    folder: Optional[Path] = None


def flip_reference_horizontal(ref: ReferenceSign) -> ReferenceSign:
    """Return a horizontally mirrored copy of a ReferenceSign (for opposite-hand / mirror matching)."""
    h, w = ref.image.shape[:2]
    flipped_img = cv2.flip(ref.image, 1)
    flipped_mask = cv2.flip(ref.mask, 1)
    flipped_lm = ref.landmarks_px.copy()
    flipped_lm[:, 0] = (w - 1) - flipped_lm[:, 0]

    prep = preprocess_frame(flipped_img)
    cf = analyze_contours(prep.gray, flipped_mask)
    new_hand = "Left" if ref.handedness == "Right" else "Right"

    return ReferenceSign(
        sign_id=ref.sign_id,
        display_name=ref.display_name,
        description_tr=ref.description_tr,
        category=ref.category,
        source=ref.source,
        handedness=new_hand,
        image=flipped_img,
        mask=flipped_mask,
        landmarks_px=flipped_lm,
        char_key=ref.char_key,
        contour=cf.contour,
        folder=ref.folder,
    )


def _build_finger_chain(
    mcp: Tuple[float, float],
    direction_deg: float,
    lengths: Tuple[float, float, float],
    curl: float,
    curl_lateral: float = 0.0,
) -> List[Tuple[float, float]]:
    """Generate 3 anatomical joints (PIP, DIP, TIP) from an MCP origin."""
    x0, y0 = mcp
    rad = np.radians(direction_deg)
    dx, dy = float(np.cos(rad)), float(np.sin(rad))
    px, py = -dy, dx

    l1, l2, l3 = lengths
    if curl <= 0.15:
        s1, s2, s3 = 1.0, 1.0, 1.0
        back1, back2, back3 = 0.0, 0.0, 0.0
    elif curl <= 0.55:
        t = (curl - 0.15) / 0.40
        s1, s2, s3 = 1.0 - 0.15 * t, 1.0 - 0.35 * t, 1.0 - 0.55 * t
        back1, back2, back3 = 0.0, 0.20 * t, 0.45 * t
    else:
        t = (curl - 0.55) / 0.45
        s1, s2, s3 = 0.65 - 0.35 * t, -0.35 - 0.25 * t, -0.40 - 0.20 * t
        back1, back2, back3 = 0.0, 0.10 * t, 0.15 * t

    p1 = (
        x0 + dx * l1 * s1 + px * l1 * (curl_lateral + back1 * 0.25),
        y0 + dy * l1 * s1 + py * l1 * (curl_lateral + back1 * 0.25),
    )
    p2 = (
        p1[0] + dx * l2 * s2 + px * l2 * (curl_lateral * 0.8 + back2 * 0.45),
        p1[1] + dy * l2 * s2 + py * l2 * (curl_lateral * 0.8 + back2 * 0.45),
    )
    p3 = (
        p2[0] + dx * l3 * s3 + px * l3 * (curl_lateral * 0.6 + back3 * 0.55),
        p2[1] + dy * l3 * s3 + py * l3 * (curl_lateral * 0.6 + back3 * 0.55),
    )
    return [p1, p2, p3]


def generate_anatomical_hand_landmarks(
    finger_curls: Dict[str, float],
    finger_angles_deg: Optional[Dict[str, float]] = None,
    thumb_spread: float = 0.0,
    hand_rotation_deg: float = 0.0,
    canvas_size: Tuple[int, int] = DEFAULT_CANVAS_SIZE,
) -> np.ndarray:
    """Synthesize a proportional 21-landmark Right hand pose on a (W, H) canvas."""
    w, h = canvas_size
    cx, cy = w * 0.5, h * 0.66
    scale = min(w, h) * 0.28

    default_angles = {
        "thumb": -140.0 + thumb_spread,
        "index": -100.0,
        "middle": -90.0,
        "ring": -80.0,
        "pinky": -68.0,
    }
    if finger_angles_deg:
        default_angles.update(finger_angles_deg)

    wrist = (cx, cy)
    thumb_cmc = (cx - 0.34 * scale, cy - 0.20 * scale)
    index_mcp = (cx - 0.30 * scale, cy - 0.94 * scale)
    middle_mcp = (cx - 0.03 * scale, cy - 1.00 * scale)
    ring_mcp = (cx + 0.22 * scale, cy - 0.93 * scale)
    pinky_mcp = (cx + 0.44 * scale, cy - 0.80 * scale)

    t_curl = finger_curls.get("thumb", 0.0)
    t_ang = default_angles["thumb"]
    if t_curl > 0.55:
        thumb_chain = [
            (cx - 0.42 * scale, cy - 0.46 * scale),
            (cx - 0.18 * scale, cy - 0.62 * scale),
            (cx + 0.06 * scale, cy - 0.66 * scale),
        ]
    else:
        thumb_chain = _build_finger_chain(
            thumb_cmc,
            t_ang,
            (0.32 * scale, 0.28 * scale, 0.24 * scale),
            curl=t_curl,
            curl_lateral=0.22 if t_curl > 0.2 else 0.0,
        )

    index_chain = _build_finger_chain(
        index_mcp, default_angles["index"], (0.38 * scale, 0.27 * scale, 0.21 * scale),
        curl=finger_curls.get("index", 0.0),
    )
    middle_chain = _build_finger_chain(
        middle_mcp, default_angles["middle"], (0.42 * scale, 0.30 * scale, 0.22 * scale),
        curl=finger_curls.get("middle", 0.0),
    )
    ring_chain = _build_finger_chain(
        ring_mcp, default_angles["ring"], (0.38 * scale, 0.27 * scale, 0.21 * scale),
        curl=finger_curls.get("ring", 0.0),
    )
    pinky_chain = _build_finger_chain(
        pinky_mcp, default_angles["pinky"], (0.30 * scale, 0.22 * scale, 0.18 * scale),
        curl=finger_curls.get("pinky", 0.0),
    )

    pts = np.array(
        [
            wrist,
            thumb_cmc, *thumb_chain,
            index_mcp, *index_chain,
            middle_mcp, *middle_chain,
            ring_mcp, *ring_chain,
            pinky_mcp, *pinky_chain,
        ],
        dtype=np.float32,
    )

    if abs(hand_rotation_deg) > 1e-3:
        pivot = np.array([cx, cy - 0.5 * scale], dtype=np.float32)
        rad = np.radians(hand_rotation_deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        pts = (pts - pivot) @ rot.T + pivot

    return pts


def render_template_hand_image(
    landmarks_px: np.ndarray,
    canvas_size: Tuple[int, int] = DEFAULT_CANVAS_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render a shaded anatomical fallback silhouette image and binary mask."""
    w, h = canvas_size
    mask = build_landmark_prior_mask((h, w), landmarks_px, thickness_scale=1.0)
    mask = clean_mask(mask, kernel_size=(3, 3), keep_largest_component=True)

    image = np.full((h, w, 3), STUDIO_BG_BGR, dtype=np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_norm = np.clip(dist / dist.max(), 0.0, 1.0) if dist.max() > 0 else np.zeros_like(dist)

    hand_b = (68 + 52 * dist_norm).astype(np.uint8)
    hand_g = (150 + 62 * dist_norm).astype(np.uint8)
    hand_r = (86 + 50 * dist_norm).astype(np.uint8)
    shaded = cv2.merge([hand_b, hand_g, hand_r])
    image[mask > 0] = shaded[mask > 0]

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(image, contours, -1, (160, 235, 195), 2, cv2.LINE_AA)

    return image, mask


# Fallback geometric specs used only when dataset/source_alphabet_chart.jpg is absent (e.g. unit test tmp_path)
FALLBACK_SPECS: Dict[str, Dict[str, object]] = {
    "A": {"curls": {"thumb": 0.10, "index": 0.94, "middle": 0.95, "ring": 0.95, "pinky": 0.95}},
    "B": {"curls": {"thumb": 0.88, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0}},
    "C": {"curls": {"thumb": 0.25, "index": 0.42, "middle": 0.42, "ring": 0.42, "pinky": 0.42}},
    "D": {"curls": {"thumb": 0.40, "index": 0.0, "middle": 0.55, "ring": 0.80, "pinky": 0.85}},
    "E": {"curls": {"thumb": 0.65, "index": 0.65, "middle": 0.65, "ring": 0.65, "pinky": 0.65}},
    "F": {"curls": {"thumb": 0.38, "index": 0.52, "middle": 0.0, "ring": 0.0, "pinky": 0.0}},
    "G": {"curls": {"thumb": 0.05, "index": 0.0, "middle": 0.92, "ring": 0.94, "pinky": 0.94}, "rotation": -75.0},
    "H": {"curls": {"thumb": 0.85, "index": 0.0, "middle": 0.0, "ring": 0.92, "pinky": 0.94}, "rotation": -75.0},
    "I": {"curls": {"thumb": 0.86, "index": 0.92, "middle": 0.94, "ring": 0.94, "pinky": 0.0}},
    "J": {"curls": {"thumb": 0.86, "index": 0.92, "middle": 0.94, "ring": 0.94, "pinky": 0.0}, "rotation": -25.0},
    "K": {"curls": {"thumb": 0.12, "index": 0.0, "middle": 0.0, "ring": 0.92, "pinky": 0.94}},
    "L": {"curls": {"thumb": 0.0, "index": 0.0, "middle": 0.92, "ring": 0.94, "pinky": 0.94}, "angles": {"thumb": -175.0}},
    "M": {"curls": {"thumb": 0.72, "index": 0.88, "middle": 0.88, "ring": 0.88, "pinky": 0.94}},
    "N": {"curls": {"thumb": 0.72, "index": 0.85, "middle": 0.85, "ring": 0.94, "pinky": 0.94}},
    "O": {"curls": {"thumb": 0.42, "index": 0.52, "middle": 0.52, "ring": 0.52, "pinky": 0.52}},
    "P": {"curls": {"thumb": 0.15, "index": 0.0, "middle": 0.18, "ring": 0.92, "pinky": 0.94}, "rotation": -110.0},
    "Q": {"curls": {"thumb": 0.08, "index": 0.10, "middle": 0.92, "ring": 0.94, "pinky": 0.94}, "rotation": -135.0},
    "R": {"curls": {"thumb": 0.85, "index": 0.0, "middle": 0.05, "ring": 0.92, "pinky": 0.94}},
    "S": {"curls": {"thumb": 0.78, "index": 0.94, "middle": 0.95, "ring": 0.95, "pinky": 0.95}},
    "T": {"curls": {"thumb": 0.32, "index": 0.88, "middle": 0.94, "ring": 0.95, "pinky": 0.95}},
    "U": {"curls": {"thumb": 0.85, "index": 0.0, "middle": 0.0, "ring": 0.92, "pinky": 0.92}, "angles": {"index": -92.0, "middle": -88.0}},
    "V": {"curls": {"thumb": 0.85, "index": 0.0, "middle": 0.0, "ring": 0.92, "pinky": 0.94}, "angles": {"index": -108.0, "middle": -74.0}},
    "W": {"curls": {"thumb": 0.85, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.94}},
    "X": {"curls": {"thumb": 0.82, "index": 0.42, "middle": 0.92, "ring": 0.94, "pinky": 0.94}},
    "Y": {"curls": {"thumb": 0.0, "index": 0.92, "middle": 0.94, "ring": 0.94, "pinky": 0.0}},
    "Z": {"curls": {"thumb": 0.85, "index": 0.0, "middle": 0.92, "ring": 0.94, "pinky": 0.94}},
    "ILY": {"curls": {"thumb": 0.0, "index": 0.0, "middle": 0.92, "ring": 0.94, "pinky": 0.0}},
}


def _rotate_canvas_mask_landmarks(
    image: np.ndarray,
    mask: np.ndarray,
    landmarks_px: np.ndarray,
    angle_deg: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate studio canvas, binary mask, and 21 landmarks cleanly around the hand centroid."""
    h, w = image.shape[:2]
    center = (float(landmarks_px[:, 0].mean()), float(landmarks_px[:, 1].mean()))
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rot_img = cv2.warpAffine(
        image, mat, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=STUDIO_BG_BGR,
    )
    rot_mask = cv2.warpAffine(
        mask, mat, (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    ones = np.ones((landmarks_px.shape[0], 1), dtype=np.float32)
    rot_lm = (np.hstack([landmarks_px[:, :2], ones]) @ mat.T).astype(np.float32)
    return rot_img, rot_mask, rot_lm


def _refine_studio_sign(
    key: str,
    studio_canvas: np.ndarray,
    full_mask: np.ndarray,
    landmarks_px: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply targeted anatomical/orientation fixes for side-profile signs (G, P, Q)."""
    lm = landmarks_px.copy()

    if key == "P" and lm[12, 1] < 290.0:
        # Place hanging middle finger tip accurately onto the downward-pointing middle finger
        ys_m, xs_m = np.where((full_mask > 0) & (np.arange(640)[None, :] < 290) & (np.arange(480)[:, None] > 235))
        if len(ys_m) > 20:
            tip_idx = int(np.argmax(ys_m))
            tip = np.array([float(xs_m[tip_idx]) + 6.0, float(ys_m[tip_idx]) - 4.0], dtype=np.float32)
            mcp = lm[9].copy()
            lm[10] = mcp * 0.62 + tip * 0.38
            lm[11] = mcp * 0.30 + tip * 0.70
            lm[12] = tip

    elif key == "G":
        # Level the upward-tilted G studio photo (~24 deg) so index & thumb point naturally horizontally
        studio_canvas, full_mask, lm = _rotate_canvas_mask_landmarks(studio_canvas, full_mask, lm, angle_deg=24.0)

    elif key == "Q":
        # In Q, middle/ring/pinky are tightly curled into the palm, whereas MediaPipe on the side-profile
        # photo can hallucinate them extended downward. Fold them cleanly back toward the palm core.
        wrist = lm[0]
        for mcp_i, pip_i, dip_i, tip_i in ((9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
            mcp = lm[mcp_i]
            pip = lm[pip_i]
            # Vector from PIP back toward the wrist/palm interior creates a ~60 deg curled PIP joint
            to_palm = wrist - mcp
            to_palm_norm = max(float(np.linalg.norm(to_palm)), 1.0)
            inward = to_palm / to_palm_norm
            seg = float(np.linalg.norm(pip - mcp))
            lm[dip_i] = pip + inward * (seg * 0.70)
            lm[tip_i] = lm[dip_i] + inward * (seg * 0.45)

    return studio_canvas, full_mask, lm


class ReferenceManager:
    """Loads, imports photo chart signs, and records webcam references & dataset samples."""

    def __init__(self, dataset_root: Path | str) -> None:
        self.dataset_root = Path(dataset_root)
        self.references_dir = self.dataset_root / "references"
        self.correct_dir = self.dataset_root / "correct"
        self.incorrect_dir = self.dataset_root / "incorrect"
        self.videos_dir = self.dataset_root / "videos"
        self.annotations_path = self.dataset_root / "annotations.csv"
        self.studio_sheets_dir = self.dataset_root / "studio_sheets"
        self.chart_path = self.dataset_root / "source_alphabet_chart.jpg"

        for d in (self.references_dir, self.correct_dir, self.incorrect_dir, self.videos_dir):
            d.mkdir(parents=True, exist_ok=True)
        if not self.annotations_path.exists():
            self.annotations_path.write_text(
                "sample_id,sign_id,participant_id,label,error_type,condition,image_path,split\n",
                encoding="utf-8",
            )

        self._cache: Dict[str, ReferenceSign] = {}

    def import_studio_sheets(
        self,
        sheets_dir: Optional[Path | str] = None,
        overwrite_non_webcam: bool = True,
    ) -> List[ReferenceSign]:
        """Extract all 27 uncropped HD studio hand photos & 21 MediaPipe landmarks from 3x3 studio sheets."""
        from modules.hand_tracking import HandTracker

        src_dir = Path(sheets_dir) if sheets_dir is not None else self.studio_sheets_dir
        tracker = HandTracker(max_num_hands=1, min_detection_confidence=0.15, min_tracking_confidence=0.15)

        for filename, keys in STUDIO_SHEET_SPECS:
            sheet_path = src_dir / filename
            if not sheet_path.exists():
                raise FileNotFoundError(f"Studio sheet not found: {sheet_path}")

            sheet = cv2.imread(str(sheet_path), cv2.IMREAD_COLOR)
            if sheet is None:
                raise ValueError(f"Could not read studio sheet: {sheet_path}")

            sh, sw = sheet.shape[:2]
            cell_h = sh / 3.0
            cell_w = sw / 3.0

            for idx, key in enumerate(keys):
                sign_id = f"SIGN_{key}"
                folder = self.references_dir / sign_id
                meta_file = folder / "metadata.json"
                if meta_file.exists() and not overwrite_non_webcam:
                    continue
                if meta_file.exists():
                    try:
                        old_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        if old_meta.get("source") == "webcam_verified":
                            continue
                    except Exception:
                        pass

                r_idx, c_idx = divmod(idx, 3)
                y0 = int(round(r_idx * cell_h))
                y1 = int(round((r_idx + 1) * cell_h))
                x0 = int(round(c_idx * cell_w))
                x1 = int(round((c_idx + 1) * cell_w))
                cell_bgr = sheet[y0:y1, x0:x1].copy()

                # Estimate uniform background color from the 4 corners of this cell
                border_pixels = np.vstack([
                    cell_bgr[0:8, :, :].reshape(-1, 3),
                    cell_bgr[-8:, :, :].reshape(-1, 3),
                    cell_bgr[:, 0:8, :].reshape(-1, 3),
                    cell_bgr[:, -8:, :].reshape(-1, 3),
                ])
                bg_est = np.median(border_pixels, axis=0).astype(np.float32)

                # Clean silhouette segmentation from uniform studio background
                diff = np.linalg.norm(cell_bgr.astype(np.float32) - bg_est[None, None, :], axis=2)
                raw_mask = (diff > 16.0).astype(np.uint8) * 255
                cmask = clean_mask(raw_mask, kernel_size=(3, 3), keep_largest_component=True)

                # Tightly crop around the uncropped hand with balanced studio margins
                ys, xs = np.where(cmask > 0)
                if len(xs) < 100:
                    continue
                pad = 8
                cx1, cy1 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
                cx2, cy2 = min(cell_bgr.shape[1], int(xs.max()) + pad + 1), min(cell_bgr.shape[0], int(ys.max()) + pad + 1)
                hand_crop = cell_bgr[cy1:cy2, cx1:cx2]
                mask_crop = cmask[cy1:cy2, cx1:cx2]

                # Scale crisply to fit 640x480 studio frame (~355px tall)
                cw_c, ch_c = hand_crop.shape[1], hand_crop.shape[0]
                scale = min(340.0 / max(cw_c, 1), 360.0 / max(ch_c, 1))
                nw, nh = int(round(cw_c * scale)), int(round(ch_c * scale))
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
                resized_hand = cv2.resize(hand_crop, (nw, nh), interpolation=interp)
                resized_mask = cv2.resize(mask_crop, (nw, nh), interpolation=cv2.INTER_NEAREST)

                ox = (DEFAULT_CANVAS_SIZE[0] - nw) // 2
                oy = (DEFAULT_CANVAS_SIZE[1] - nh) // 2

                full_mask = np.zeros((DEFAULT_CANVAS_SIZE[1], DEFAULT_CANVAS_SIZE[0]), dtype=np.uint8)
                full_mask[oy:oy + nh, ox:ox + nw] = (resized_mask > 0).astype(np.uint8) * 255

                # Run MediaPipe on the light studio background image for maximum landmark accuracy
                bg_u8 = np.clip(bg_est, 0, 255).astype(np.uint8)
                mp_canvas = np.full((DEFAULT_CANVAS_SIZE[1], DEFAULT_CANVAS_SIZE[0], 3), bg_u8, dtype=np.uint8)
                mp_canvas[oy:oy + nh, ox:ox + nw] = resized_hand
                dets = tracker.detect(cv2.cvtColor(mp_canvas, cv2.COLOR_BGR2RGB))

                # Compose clean high-res hand onto dark studio slate background
                studio_canvas = np.full((DEFAULT_CANVAS_SIZE[1], DEFAULT_CANVAS_SIZE[0], 3), STUDIO_BG_BGR, dtype=np.uint8)
                studio_canvas[full_mask > 0] = mp_canvas[full_mask > 0]

                if dets:
                    landmarks_px = dets[0].landmarks_px.copy()
                    handedness = dets[0].handedness
                    studio_canvas, full_mask, landmarks_px = _refine_studio_sign(
                        key, studio_canvas, full_mask, landmarks_px
                    )
                else:
                    spec = FALLBACK_SPECS[key]
                    landmarks_px = generate_anatomical_hand_landmarks(
                        finger_curls=spec["curls"],  # type: ignore[arg-type]
                        finger_angles_deg=spec.get("angles"),  # type: ignore[arg-type]
                        hand_rotation_deg=float(spec.get("rotation", 0.0)),
                    )
                    handedness = "Right"

                display_name, desc_tr = CHART_DESCRIPTIONS_TR[key]
                char_key = key if len(key) == 1 else None
                self._write_reference_files(
                    sign_id=sign_id,
                    display_name=display_name,
                    description_tr=desc_tr,
                    category="HD Stüdyo Referansı" if char_key else "Özel İşaret",
                    source="photo_reference",
                    handedness=handedness,
                    image=studio_canvas,
                    mask=full_mask,
                    landmarks_px=landmarks_px,
                    char_key=char_key,
                )

        # Apply any individual high-res single-sign overrides in studio_sheets/single_<KEY>.jpg
        for key in CHART_DESCRIPTIONS_TR:
            single_path = src_dir / f"single_{key}.jpg"
            if single_path.exists():
                self.import_single_studio_photo(key, single_path, overwrite_non_webcam=overwrite_non_webcam)

        return self.load_all()

    def import_single_studio_photo(
        self,
        key: str,
        image_path: Path | str,
        overwrite_non_webcam: bool = True,
    ) -> Optional[ReferenceSign]:
        """Import a single high-resolution studio hand photo (on uniform light bg) for a specific sign key."""
        from modules.hand_tracking import HandTracker

        sign_id = f"SIGN_{key}"
        folder = self.references_dir / sign_id
        meta_file = folder / "metadata.json"
        if meta_file.exists():
            try:
                old_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if old_meta.get("source") == "webcam_verified":
                    return self.get(sign_id)
                if not overwrite_non_webcam:
                    return self.get(sign_id)
            except Exception:
                pass

        cell_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if cell_bgr is None:
            return None

        border_pixels = np.vstack([
            cell_bgr[0:10, :, :].reshape(-1, 3),
            cell_bgr[-10:, :, :].reshape(-1, 3),
            cell_bgr[:, 0:10, :].reshape(-1, 3),
            cell_bgr[:, -10:, :].reshape(-1, 3),
        ])
        bg_est = np.median(border_pixels, axis=0).astype(np.float32)

        diff = np.linalg.norm(cell_bgr.astype(np.float32) - bg_est[None, None, :], axis=2)
        raw_mask = (diff > 16.0).astype(np.uint8) * 255
        cmask = clean_mask(raw_mask, kernel_size=(3, 3), keep_largest_component=True)

        ys, xs = np.where(cmask > 0)
        if len(xs) < 100:
            return None
        pad = 10
        cx1, cy1 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
        cx2, cy2 = min(cell_bgr.shape[1], int(xs.max()) + pad + 1), min(cell_bgr.shape[0], int(ys.max()) + pad + 1)
        hand_crop = cell_bgr[cy1:cy2, cx1:cx2]
        mask_crop = cmask[cy1:cy2, cx1:cx2]

        cw_c, ch_c = hand_crop.shape[1], hand_crop.shape[0]
        scale = min(340.0 / max(cw_c, 1), 360.0 / max(ch_c, 1))
        nw, nh = int(round(cw_c * scale)), int(round(ch_c * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized_hand = cv2.resize(hand_crop, (nw, nh), interpolation=interp)
        resized_mask = cv2.resize(mask_crop, (nw, nh), interpolation=cv2.INTER_NEAREST)

        ox = (DEFAULT_CANVAS_SIZE[0] - nw) // 2
        oy = (DEFAULT_CANVAS_SIZE[1] - nh) // 2

        full_mask = np.zeros((DEFAULT_CANVAS_SIZE[1], DEFAULT_CANVAS_SIZE[0]), dtype=np.uint8)
        full_mask[oy:oy + nh, ox:ox + nw] = (resized_mask > 0).astype(np.uint8) * 255

        bg_u8 = np.clip(bg_est, 0, 255).astype(np.uint8)
        mp_canvas = np.full((DEFAULT_CANVAS_SIZE[1], DEFAULT_CANVAS_SIZE[0], 3), bg_u8, dtype=np.uint8)
        mp_canvas[oy:oy + nh, ox:ox + nw] = resized_hand

        tracker = HandTracker(max_num_hands=1, min_detection_confidence=0.15, min_tracking_confidence=0.15)
        dets = tracker.detect(cv2.cvtColor(mp_canvas, cv2.COLOR_BGR2RGB))

        studio_canvas = np.full((DEFAULT_CANVAS_SIZE[1], DEFAULT_CANVAS_SIZE[0], 3), STUDIO_BG_BGR, dtype=np.uint8)
        studio_canvas[full_mask > 0] = mp_canvas[full_mask > 0]

        if dets:
            landmarks_px = dets[0].landmarks_px.copy()
            handedness = dets[0].handedness
            studio_canvas, full_mask, landmarks_px = _refine_studio_sign(
                key, studio_canvas, full_mask, landmarks_px
            )
        else:
            spec = FALLBACK_SPECS[key]
            landmarks_px = generate_anatomical_hand_landmarks(
                finger_curls=spec["curls"],  # type: ignore[arg-type]
                finger_angles_deg=spec.get("angles"),  # type: ignore[arg-type]
                hand_rotation_deg=float(spec.get("rotation", 0.0)),
            )
            handedness = "Right"

        display_name, desc_tr = CHART_DESCRIPTIONS_TR[key]
        char_key = key if len(key) == 1 else None
        self._write_reference_files(
            sign_id=sign_id,
            display_name=display_name,
            description_tr=desc_tr,
            category="HD Stüdyo Referansı" if char_key else "Özel İşaret",
            source="photo_reference",
            handedness=handedness,
            image=studio_canvas,
            mask=full_mask,
            landmarks_px=landmarks_px,
            char_key=char_key,
        )
        self.load_all()
        return self._cache.get(sign_id)

    def ensure_starter_references(self) -> List[ReferenceSign]:
        """Ensure all 27 alphabet references exist (preferring HD studio sheets when available)."""
        expected_ids = [f"SIGN_{k}" for k in CHART_DESCRIPTIONS_TR]
        missing = [sid for sid in expected_ids if not (self.references_dir / sid / "metadata.json").exists()]

        has_studio_sheets = all((self.studio_sheets_dir / fn).exists() for fn, _ in STUDIO_SHEET_SPECS)
        if missing and has_studio_sheets:
            return self.import_studio_sheets(self.studio_sheets_dir, overwrite_non_webcam=False)

        if missing:
            for key, spec in FALLBACK_SPECS.items():
                sign_id = f"SIGN_{key}"
                if (self.references_dir / sign_id / "metadata.json").exists():
                    continue
                landmarks = generate_anatomical_hand_landmarks(
                    finger_curls=spec["curls"],  # type: ignore[arg-type]
                    finger_angles_deg=spec.get("angles"),  # type: ignore[arg-type]
                    hand_rotation_deg=float(spec.get("rotation", 0.0)),
                )
                image, mask = render_template_hand_image(landmarks)
                display_name, desc_tr = CHART_DESCRIPTIONS_TR[key]
                self._write_reference_files(
                    sign_id=sign_id,
                    display_name=display_name,
                    description_tr=desc_tr,
                    category="Parmak Alfabesi",
                    source="synthetic_template",
                    handedness="Right",
                    image=image,
                    mask=mask,
                    landmarks_px=landmarks,
                    char_key=key if len(key) == 1 else None,
                )
        return self.load_all()

    def load_all(self) -> List[ReferenceSign]:
        """Load all reference signs from dataset/references/."""
        self._cache.clear()
        signs: List[ReferenceSign] = []
        for folder in sorted(self.references_dir.iterdir()):
            if not folder.is_dir():
                continue
            meta_file = folder / "metadata.json"
            img_file = folder / "image.png"
            mask_file = folder / "mask.png"
            if not (meta_file.exists() and img_file.exists() and mask_file.exists()):
                continue

            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            image = cv2.imread(str(img_file), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None:
                continue

            landmarks_px = np.asarray(meta["landmarks_px"], dtype=np.float32).reshape(21, 2)
            prep = preprocess_frame(image)
            contour_feat = analyze_contours(prep.gray, mask)

            ref = ReferenceSign(
                sign_id=str(meta["sign_id"]),
                display_name=str(meta.get("display_name", meta["sign_id"])),
                description_tr=str(meta.get("description_tr", "")),
                category=str(meta.get("category", "Parmak Alfabesi")),
                source=str(meta.get("source", "photo_reference")),
                handedness=str(meta.get("handedness", "Right")),
                image=image,
                mask=(mask > 0).astype(np.uint8) * 255,
                landmarks_px=landmarks_px,
                char_key=meta.get("char_key"),
                contour=contour_feat.contour,
                folder=folder,
            )
            self._cache[ref.sign_id] = ref
            signs.append(ref)
        return signs

    def get(self, sign_id: str) -> Optional[ReferenceSign]:
        if sign_id not in self._cache:
            self.load_all()
        return self._cache.get(sign_id)

    def get_reference_for_char(self, ch: str) -> Optional[ReferenceSign]:
        """Look up the ReferenceSign corresponding to a single letter."""
        if not ch:
            return None
        norm = ch.translate(TURKISH_UPPER_MAP).upper()
        sign_id = CHAR_TO_SIGN_ID.get(norm)
        if sign_id is None:
            return None
        return self.get(sign_id)

    def save_webcam_reference(
        self,
        sign_id: str,
        display_name: str,
        description_tr: str,
        frame_bgr: np.ndarray,
        mask: np.ndarray,
        landmarks_px: np.ndarray,
        handedness: str = "Right",
        char_key: Optional[str] = None,
    ) -> ReferenceSign:
        """Save a live webcam capture as a verified reference sign."""
        clean_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in sign_id.strip()).upper()
        if not clean_id:
            clean_id = f"REF_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        if char_key is None and clean_id in self._cache:
            char_key = self._cache[clean_id].char_key

        self._write_reference_files(
            sign_id=clean_id,
            display_name=display_name.strip() or clean_id,
            description_tr=description_tr.strip() or "Web kamerası ile kaydedilen doğrulanmış referans.",
            category="Kamera Referansı",
            source="webcam_verified",
            handedness=handedness,
            image=frame_bgr,
            mask=mask,
            landmarks_px=landmarks_px,
            char_key=char_key,
        )
        self.load_all()
        return self._cache[clean_id]

    def save_dataset_sample(
        self,
        sign_id: str,
        participant_id: str,
        is_correct: bool,
        error_type: str,
        condition: str,
        frame_bgr: np.ndarray,
        landmarks_px: np.ndarray,
        mask: np.ndarray,
        split: str = "test",
    ) -> Path:
        """Record a labeled correct/incorrect sample for Section 9 & 10 experiments."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        label = "correct" if is_correct else "incorrect"
        target_dir = self.correct_dir if is_correct else self.incorrect_dir
        sample_id = f"{sign_id}_{participant_id}_{label}_{ts}"

        img_path = target_dir / f"{sample_id}.png"
        mask_path = target_dir / f"{sample_id}_mask.png"
        lm_path = target_dir / f"{sample_id}_landmarks.npy"

        cv2.imwrite(str(img_path), frame_bgr)
        cv2.imwrite(str(mask_path), (mask > 0).astype(np.uint8) * 255)
        np.save(str(lm_path), np.asarray(landmarks_px, dtype=np.float32))

        rel_img = img_path.relative_to(self.dataset_root).as_posix()
        with self.annotations_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                sample_id,
                sign_id,
                participant_id,
                label,
                "none" if is_correct else (error_type or "finger_angle"),
                condition or "normal_light",
                rel_img,
                split,
            ])
        return img_path

    def _write_reference_files(
        self,
        sign_id: str,
        display_name: str,
        description_tr: str,
        category: str,
        source: str,
        handedness: str,
        image: np.ndarray,
        mask: np.ndarray,
        landmarks_px: np.ndarray,
        char_key: Optional[str] = None,
    ) -> None:
        folder = self.references_dir / sign_id
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "image.png"), image)
        cv2.imwrite(str(folder / "mask.png"), (mask > 0).astype(np.uint8) * 255)
        meta = {
            "sign_id": sign_id,
            "display_name": display_name,
            "description_tr": description_tr,
            "category": category,
            "source": source,
            "handedness": handedness,
            "char_key": char_key,
            "landmarks_px": np.asarray(landmarks_px, dtype=float).round(3).tolist(),
        }
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
