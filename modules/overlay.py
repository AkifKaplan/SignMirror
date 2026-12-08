"""Masked Alpha Blending, anatomical reference joint maps, and visual error overlays."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from modules.contour_analysis import ContourFeatures
from modules.hand_tracking import FINGER_LANDMARK_GROUPS, HAND_CONNECTIONS

# BGR color palette
COLOR_REF_GREEN = (128, 210, 88)
COLOR_OK_GREEN = (110, 215, 110)
COLOR_WARN_AMBER = (60, 190, 250)
COLOR_ERROR_RED = (75, 85, 245)
COLOR_HULL_CYAN = (235, 200, 70)
COLOR_DEFECT_MAGENTA = (210, 90, 240)
COLOR_NEUTRAL_GRAY = (185, 198, 210)

# Distinct pastel BGR colors per finger so learners immediately tell fingers & joints apart
FINGER_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "thumb": (95, 215, 255),    # Gold / Amber
    "index": (245, 210, 80),    # Sky Cyan
    "middle": (125, 235, 130),  # Emerald Green
    "ring": (235, 145, 210),    # Soft Lavender
    "pinky": (115, 150, 255),   # Coral Orange
}

FINGERTIP_SHORT_LABELS: Dict[int, str] = {
    0: "Bilek(0)",
    4: "Bas(4)",
    8: "Isr(8)",
    12: "Ort(12)",
    16: "Yzk(16)",
    20: "Src(20)",
}


def _landmark_to_finger_map() -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    for fname, indices in FINGER_LANDMARK_GROUPS.items():
        for idx in indices:
            mapping[idx] = fname
    return mapping


_IDX_TO_FINGER = _landmark_to_finger_map()


def blend_reference_overlay(
    user_frame: np.ndarray,
    aligned_ref: Optional[np.ndarray],
    aligned_mask: Optional[np.ndarray],
    alpha: float = 0.55,
    feather_px: int = 5,
) -> np.ndarray:
    """Blend aligned reference hand onto live user frame strictly inside aligned_mask (Section 5.8).

    Uses soft edge feathering so high-resolution reference hands integrate seamlessly
    over the live camera feed without jagged boundaries.
    """
    output = user_frame.copy()
    if aligned_ref is None or aligned_mask is None:
        return output

    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    if alpha_clamped <= 0.0:
        return output

    mask_f = (aligned_mask > 0).astype(np.float32)
    if feather_px >= 3:
        k = feather_px | 1
        # Keep alpha strictly zero outside mask while softening inner rim
        soft = cv2.GaussianBlur(mask_f, (k, k), 0.0)
        mask_f = np.where(aligned_mask > 0, np.clip(soft * 1.15, 0.0, 1.0), 0.0)

    weight = (mask_f * alpha_clamped)[:, :, None]
    blended = aligned_ref.astype(np.float32) * weight + user_frame.astype(np.float32) * (1.0 - weight)
    return np.clip(blended, 0, 255).astype(np.uint8)


_FONT_CACHE: Dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _load_tr_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [
        Path(r"C:\Windows\Fonts\segoeuib.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for fp in candidates:
        if fp.exists():
            try:
                font = ImageFont.truetype(str(fp), size=size)
                _FONT_CACHE[size] = font
                return font
            except Exception:
                continue
    font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def draw_completed_word_banner(
    frame_bgr: np.ndarray,
    word_text: str,
    reveal_progress: float = 1.0,
    remaining_sec: Optional[float] = None,
) -> np.ndarray:
    """Render an animated Turkish-safe celebration card with the completed word directly over the camera preview."""
    if not word_text:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    progress = float(np.clip(reveal_progress, 0.05, 1.0))

    # Progressive typewriter reveal so the completed word visibly writes itself on screen
    visible_chars = max(1, int(round(len(word_text) * progress)))
    shown_word = word_text[:visible_chars]

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    base_img = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Choose crisp font size scaled to frame width and word length
    base_size = max(24, min(46, int(w * 0.082)))
    if len(word_text) > 9:
        base_size = max(22, int(base_size * 9.0 / len(word_text)))
    word_font = _load_tr_font(base_size)
    sub_font = _load_tr_font(max(13, int(w * 0.025)))

    title_line = shown_word
    if remaining_sec is not None:
        rem_int = max(1, int(np.ceil(remaining_sec)))
        subtitle = f"Kelime tamamlandı · {rem_int} sn sonra temizlenir"
    else:
        subtitle = "Kelime tamamlandı"

    tb = draw.textbbox((0, 0), title_line, font=word_font)
    sb = draw.textbbox((0, 0), subtitle, font=sub_font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    sw, sh = sb[2] - sb[0], sb[3] - sb[1]

    icon_d = max(24, int(th * 0.92))
    icon_gap = 12
    title_total_w = icon_d + icon_gap + tw

    pad_x = 28
    pad_y = 16
    box_w = min(w - 28, max(title_total_w, sw) + pad_x * 2)
    box_h = max(th, icon_d) + sh + pad_y * 2 + 14

    x1 = (w - box_w) // 2
    y1 = max(18, int(h * 0.08))
    x2 = x1 + box_w
    y2 = y1 + box_h

    alpha_bg = int(222 * min(1.0, progress * 2.2))
    alpha_border = int(248 * min(1.0, progress * 2.2))

    # Warm winter charcoal card with quiet pine-emerald hairline & crimson-accented badge (unslop palette)
    draw.rounded_rectangle(
        [(x1, y1), (x2, y2)],
        radius=12,
        fill=(24, 22, 20, alpha_bg),
        outline=(239, 233, 222, int(alpha_border * 0.28)),
        width=2,
    )

    # Vector pine-emerald check badge + warm parchment word text
    row_start_x = x1 + (box_w - title_total_w) // 2
    row_center_y = y1 + pad_y + max(th, icon_d) // 2
    ic_x1 = row_start_x
    ic_y1 = row_center_y - icon_d // 2
    ic_x2 = ic_x1 + icon_d
    ic_y2 = ic_y1 + icon_d
    draw.ellipse([(ic_x1, ic_y1), (ic_x2, ic_y2)], fill=(76, 195, 138, 255))
    p1 = (ic_x1 + int(icon_d * 0.26), ic_y1 + int(icon_d * 0.52))
    p2 = (ic_x1 + int(icon_d * 0.44), ic_y1 + int(icon_d * 0.70))
    p3 = (ic_x1 + int(icon_d * 0.74), ic_y1 + int(icon_d * 0.32))
    draw.line([p1, p2, p3], fill=(22, 21, 19, 255), width=max(3, icon_d // 8), joint="curve")

    tx = ic_x2 + icon_gap
    ty = row_center_y - th // 2 - tb[1]
    draw.text((tx, ty), title_line, font=word_font, fill=(239, 233, 222, 255))

    sx = x1 + (box_w - sw) // 2
    sy = y1 + pad_y + max(th, icon_d) + 12 - sb[1]
    draw.text((sx, sy), subtitle, font=sub_font, fill=(170, 163, 152, 245))

    composed = Image.alpha_composite(base_img, overlay).convert("RGB")
    return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)


def draw_reference_skeleton(
    canvas: np.ndarray,
    landmarks_px: Optional[np.ndarray],
    color: Tuple[int, int, int] = COLOR_REF_GREEN,
    thickness: int = 1,
    show_joint_labels: bool = False,
    highlight_joints: Optional[Sequence[int]] = None,
    color_by_finger: bool = True,
) -> np.ndarray:
    """Draw a clean, thin, uncluttered anatomical joint overlay on the reference hand.

    Uses delicate 1px semi-transparent bone connections and small nodes so the real
    hand photograph stays completely clear and easy to read while joints remain visible.
    """
    if landmarks_px is None or len(landmarks_px) < 21:
        return canvas

    h, w = canvas.shape[:2]
    pts = np.round(landmarks_px[:, :2]).astype(np.int32)
    highlight_set = set(highlight_joints or [])

    # 1. Draw delicate, semi-transparent bone connections so they never clutter the hand photo
    bone_layer = canvas.copy()
    for a, b in HAND_CONNECTIONS:
        fname = _IDX_TO_FINGER.get(b) or _IDX_TO_FINGER.get(a)
        bone_color = FINGER_COLORS_BGR[fname] if (color_by_finger and fname in FINGER_COLORS_BGR) else color
        cv2.line(bone_layer, tuple(pts[a]), tuple(pts[b]), bone_color, max(1, thickness), cv2.LINE_AA)
    cv2.addWeighted(bone_layer, 0.72, canvas, 0.28, 0.0, dst=canvas)

    # 2. Draw small, crisp joint nodes (subtle dark 1px rim + colored dot)
    for idx, pt in enumerate(pts):
        cx, cy = int(pt[0]), int(pt[1])
        fname = _IDX_TO_FINGER.get(idx)
        j_color = FINGER_COLORS_BGR[fname] if (color_by_finger and fname in FINGER_COLORS_BGR) else color

        is_tip_or_wrist = idx in (0, 4, 8, 12, 16, 20)
        radius = 4 if is_tip_or_wrist else 3

        cv2.circle(canvas, (cx, cy), radius + 1, (18, 26, 34), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), radius, j_color, -1, cv2.LINE_AA)
        if is_tip_or_wrist:
            cv2.circle(canvas, (cx, cy), 1, (255, 255, 255), -1, cv2.LINE_AA)

        # Highlight target joint corresponding to an active user error
        if idx in highlight_set:
            cv2.circle(canvas, (cx, cy), radius + 7, COLOR_ERROR_RED, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), radius + 4, COLOR_WARN_AMBER, 1, cv2.LINE_AA)

        if show_joint_labels and idx in FINGERTIP_SHORT_LABELS:
            label = FINGERTIP_SHORT_LABELS[idx]
            ox = -22 if idx == 0 else (-24 if cx > w - 68 else 7)
            oy = 16 if idx == 0 else (-7 if cy > 22 else 14)
            tx = int(np.clip(cx + ox, 4, max(4, w - 64)))
            ty = int(np.clip(cy + oy, 14, max(14, h - 6)))
            cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (12, 18, 24), 2, cv2.LINE_AA)
            cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, j_color, 1, cv2.LINE_AA)

    return canvas


def draw_error_highlighted_hand(
    canvas: np.ndarray,
    user_landmarks: Optional[np.ndarray],
    finger_statuses: Optional[Dict[str, str]] = None,
    error_joints: Optional[Sequence[int]] = None,
    aligned_ref_landmarks: Optional[np.ndarray] = None,
    show_ref_skeleton: bool = True,
) -> np.ndarray:
    """Render user hand skeleton color-coded by per-finger accuracy and highlight error joints (Fig. 2)."""
    if show_ref_skeleton and aligned_ref_landmarks is not None and len(aligned_ref_landmarks) >= 21:
        pts_ref = np.round(aligned_ref_landmarks[:, :2]).astype(np.int32)
        for a, b in HAND_CONNECTIONS:
            cv2.line(canvas, tuple(pts_ref[a]), tuple(pts_ref[b]), COLOR_REF_GREEN, 1, cv2.LINE_AA)
        for pt in pts_ref:
            cv2.circle(canvas, tuple(pt), 2, COLOR_REF_GREEN, -1, cv2.LINE_AA)

    if user_landmarks is None or len(user_landmarks) < 21:
        return canvas

    pts = np.round(user_landmarks[:, :2]).astype(np.int32)
    statuses = finger_statuses or {}

    def _status_color(status: str) -> Tuple[int, int, int]:
        if status == "error":
            return COLOR_ERROR_RED
        if status == "warn":
            return COLOR_WARN_AMBER
        return COLOR_OK_GREEN

    for a, b in HAND_CONNECTIONS:
        fname = _IDX_TO_FINGER.get(b) or _IDX_TO_FINGER.get(a)
        color = COLOR_NEUTRAL_GRAY if fname is None else _status_color(statuses.get(fname, "ok"))
        thickness = 2 if color == COLOR_ERROR_RED else 1
        cv2.line(canvas, tuple(pts[a]), tuple(pts[b]), color, thickness, cv2.LINE_AA)

    for i, pt in enumerate(pts):
        fname = _IDX_TO_FINGER.get(i)
        color = _status_color(statuses.get(fname, "ok")) if fname else COLOR_NEUTRAL_GRAY
        cv2.circle(canvas, tuple(pt), 4, (15, 22, 28), -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pt), 3, color, -1, cv2.LINE_AA)

    # Circle specific joints that need correction and label their joint number (#idx)
    if error_joints:
        for joint_idx in error_joints:
            if 0 <= joint_idx < len(pts):
                cx, cy = int(pts[joint_idx, 0]), int(pts[joint_idx, 1])
                cv2.circle(canvas, (cx, cy), 14, COLOR_ERROR_RED, 2, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), 5, (255, 255, 255), -1, cv2.LINE_AA)
                tag = f"!#{joint_idx}"
                cv2.putText(canvas, tag, (cx + 12, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 20, 26), 3, cv2.LINE_AA)
                cv2.putText(canvas, tag, (cx + 12, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 115, 255), 1, cv2.LINE_AA)

    return canvas


def render_visualization_mode(
    mode: str,
    user_frame: np.ndarray,
    aligned_ref: Optional[np.ndarray],
    aligned_mask: Optional[np.ndarray],
    user_mask: Optional[np.ndarray],
    contour_features: Optional[ContourFeatures],
    user_landmarks: Optional[np.ndarray],
    aligned_ref_landmarks: Optional[np.ndarray],
    alpha: float = 0.35,
    finger_statuses: Optional[Dict[str, str]] = None,
    error_joints: Optional[Sequence[int]] = None,
    show_skeleton: bool = True,
) -> np.ndarray:
    """Produce the display frame for the selected visualization mode."""
    if mode == "canny":
        if contour_features is None:
            return user_frame.copy()
        edges_colored = np.zeros_like(user_frame)
        edges_colored[contour_features.edges > 0] = (90, 235, 190)
        return cv2.addWeighted(user_frame, 0.45, edges_colored, 0.85, 0.0)

    if mode == "mask_iou":
        canvas = (user_frame * 0.35).astype(np.uint8)
        ref_b = (aligned_mask > 0) if aligned_mask is not None else np.zeros(user_frame.shape[:2], dtype=bool)
        usr_b = (user_mask > 0) if user_mask is not None else np.zeros(user_frame.shape[:2], dtype=bool)
        inter = ref_b & usr_b
        ref_only = ref_b & ~usr_b
        usr_only = usr_b & ~ref_b
        canvas[inter] = COLOR_OK_GREEN
        canvas[ref_only] = COLOR_HULL_CYAN
        canvas[usr_only] = COLOR_ERROR_RED
        return canvas

    if mode == "contours":
        canvas = user_frame.copy()
        if contour_features is not None:
            if contour_features.contour is not None:
                cv2.drawContours(canvas, [contour_features.contour], -1, COLOR_OK_GREEN, 2, cv2.LINE_AA)
            if contour_features.hull_points is not None:
                cv2.drawContours(canvas, [contour_features.hull_points], -1, COLOR_HULL_CYAN, 2, cv2.LINE_AA)
            for defect in contour_features.defects:
                cv2.circle(canvas, defect.far, 6, COLOR_DEFECT_MAGENTA, -1, cv2.LINE_AA)
                cv2.line(canvas, defect.start, defect.far, COLOR_DEFECT_MAGENTA, 1, cv2.LINE_AA)
                cv2.line(canvas, defect.end, defect.far, COLOR_DEFECT_MAGENTA, 1, cv2.LINE_AA)
        return canvas

    # Default: 'overlay'
    canvas = blend_reference_overlay(user_frame, aligned_ref, aligned_mask, alpha=alpha)
    if show_skeleton:
        draw_error_highlighted_hand(
            canvas,
            user_landmarks=user_landmarks,
            finger_statuses=finger_statuses,
            error_joints=error_joints,
            aligned_ref_landmarks=aligned_ref_landmarks,
            show_ref_skeleton=True,
        )
    return canvas
