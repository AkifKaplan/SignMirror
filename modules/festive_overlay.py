"""Real-time Santa hat face tracking and RGBA compositing for SignMirror New Year edition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass
class TrackedFace:
    """Smoothed face bounding box in pixel coordinates."""

    cx: float
    cy: float
    width: float
    height: float


def build_santa_hat_rgba(canvas_w: int = 420, canvas_h: int = 340) -> np.ndarray:
    """Render a crafted, softly shaded RGBA Santa hat with velvet crown, fur brim, and pom-pom.

    Returns a BGRA uint8 NumPy array with pre-antialiased alpha channel and subtle forehead drop shadow.
    """
    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    w, h = float(canvas_w), float(canvas_h)

    # 1. Soft neutral shadow directly beneath the fur brim (physical weight on forehead)
    shadow = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow)
    s_draw.rounded_rectangle(
        [int(w * 0.14), int(h * 0.77), int(w * 0.80), int(h * 0.90)],
        radius=int(h * 0.07),
        fill=(18, 12, 10, 95),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=8))
    img = Image.alpha_composite(img, shadow)

    # 2. Velvet crimson hat body (organic curved cone drooping gracefully to the right)
    crown_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    c_draw = ImageDraw.Draw(crown_layer)
    crown_poly = [
        (w * 0.17, h * 0.76),  # Left brim base
        (w * 0.21, h * 0.50),  # Left slope mid
        (w * 0.30, h * 0.24),  # Upper left curve
        (w * 0.45, h * 0.09),  # Crown apex
        (w * 0.63, h * 0.10),  # Top bend right
        (w * 0.78, h * 0.22),  # Drooping upper curve
        (w * 0.89, h * 0.43),  # Tail tip upper
        (w * 0.83, h * 0.50),  # Tail tip lower
        (w * 0.72, h * 0.38),  # Inner droop fold
        (w * 0.74, h * 0.56),  # Right slope mid
        (w * 0.77, h * 0.76),  # Right brim base
    ]
    c_draw.polygon(crown_poly, fill=(176, 36, 40, 255))

    # Apply directional studio velvet shading across the crimson crown
    crown_np = np.array(crown_layer, dtype=np.float32)
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    nx = (xx / w - 0.38) / 0.42
    ny = (yy / h - 0.34) / 0.48
    # Soft warm key light on upper-left, deeper burgundy shadow on right/bottom fold
    shade = np.clip(1.16 - 0.30 * nx - 0.22 * ny - 0.10 * (nx * nx + ny * ny), 0.58, 1.24)
    # Subtle velvet crease shadow where the tail bends
    fold_dist = np.hypot((xx / w - 0.67) * 2.2, (yy / h - 0.36) * 2.5)
    fold_shadow = 1.0 - 0.22 * np.exp(-fold_dist * fold_dist * 3.5)
    total_shade = shade * fold_shadow

    mask_c = crown_np[:, :, 3] > 0
    for ch in range(3):
        crown_np[:, :, ch] = np.where(mask_c, np.clip(crown_np[:, :, ch] * total_shade, 0, 255), 0)
    crown_shaded = Image.fromarray(crown_np.astype(np.uint8), mode="RGBA")
    img = Image.alpha_composite(img, crown_shaded)

    # 3. Plush warm-ivory faux-fur pom-pom at the drooping tip
    pom_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    p_draw = ImageDraw.Draw(pom_layer)
    px, py = w * 0.86, h * 0.50
    pr = w * 0.095
    # Fluffy scalloped silhouette
    for ang_deg in range(0, 360, 30):
        rad = np.radians(ang_deg)
        ox = px + np.cos(rad) * (pr * 0.34)
        oy = py + np.sin(rad) * (pr * 0.34)
        p_draw.ellipse([ox - pr * 0.66, oy - pr * 0.66, ox + pr * 0.66, oy + pr * 0.66], fill=(244, 239, 230, 255))
    p_draw.ellipse([px - pr * 0.78, py - pr * 0.78, px + pr * 0.78, py + pr * 0.78], fill=(250, 246, 240, 255))

    pom_np = np.array(pom_layer, dtype=np.float32)
    p_dist = np.hypot((xx - (px - pr * 0.22)) / max(pr, 1.0), (yy - (py - pr * 0.22)) / max(pr, 1.0))
    p_shade = np.clip(1.06 - 0.20 * p_dist, 0.74, 1.04)
    pm = pom_np[:, :, 3] > 0
    for ch in range(3):
        pom_np[:, :, ch] = np.where(pm, np.clip(pom_np[:, :, ch] * p_shade, 0, 255), 0)
    img = Image.alpha_composite(img, Image.fromarray(pom_np.astype(np.uint8), mode="RGBA"))

    # 4. Warm-ivory plush fur brim cuff across the base
    brim_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    b_draw = ImageDraw.Draw(brim_layer)
    b_x1, b_x2 = w * 0.12, w * 0.82
    b_y1, b_y2 = h * 0.69, h * 0.86
    b_draw.rounded_rectangle([b_x1, b_y1, b_x2, b_y2], radius=int(h * 0.08), fill=(244, 238, 229, 255))

    # Subtle fluffy puffs along top and bottom rim edges
    puff_r = h * 0.062
    for t in np.linspace(0.05, 0.95, 11):
        cx_p = b_x1 + (b_x2 - b_x1) * t
        b_draw.ellipse(
            [cx_p - puff_r, b_y1 - puff_r * 0.35, cx_p + puff_r, b_y1 + puff_r * 1.15],
            fill=(248, 243, 235, 255),
        )
        b_draw.ellipse(
            [cx_p - puff_r, b_y2 - puff_r * 1.05, cx_p + puff_r, b_y2 + puff_r * 0.32],
            fill=(240, 234, 224, 255),
        )

    brim_np = np.array(brim_layer, dtype=np.float32)
    b_ny = np.clip((yy - b_y1) / max(b_y2 - b_y1, 1.0), 0.0, 1.0)
    b_nx = (xx - (b_x1 + b_x2) * 0.5) / max((b_x2 - b_x1) * 0.5, 1.0)
    # Cylindrical pillow shading across the fur band
    b_shade = np.clip(1.04 - 0.16 * (b_ny - 0.30) ** 2 - 0.10 * b_ny - 0.09 * (b_nx ** 2), 0.76, 1.03)
    bm = brim_np[:, :, 3] > 0
    for ch in range(3):
        brim_np[:, :, ch] = np.where(bm, np.clip(brim_np[:, :, ch] * b_shade, 0, 255), 0)
    img = Image.alpha_composite(img, Image.fromarray(brim_np.astype(np.uint8), mode="RGBA"))

    # Convert RGBA -> BGRA for OpenCV compositing
    rgba = np.array(img, dtype=np.uint8)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    return bgra


def composite_bgra_onto_bgr(
    frame_bgr: np.ndarray,
    overlay_bgra: np.ndarray,
    x: int,
    y: int,
) -> np.ndarray:
    """Alpha-blend an RGBA/BGRA sticker onto frame_bgr at top-left (x, y) with safe border clipping."""
    fh, fw = frame_bgr.shape[:2]
    oh, ow = overlay_bgra.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(fw, x + ow)
    y2 = min(fh, y + oh)
    if x1 >= x2 or y1 >= y2:
        return frame_bgr

    ox1 = x1 - x
    oy1 = y1 - y
    ox2 = ox1 + (x2 - x1)
    oy2 = oy1 + (y2 - y1)

    roi = frame_bgr[y1:y2, x1:x2].astype(np.float32)
    patch = overlay_bgra[oy1:oy2, ox1:ox2]
    alpha = (patch[:, :, 3:4].astype(np.float32)) / 255.0
    fg = patch[:, :, :3].astype(np.float32)

    blended = fg * alpha + roi * (1.0 - alpha)
    out = frame_bgr.copy()
    out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


class SantaHatOverlay:
    """Tracks the user's face in real time and places a smoothed Santa hat on top of their head."""

    def __init__(self, smoothing: float = 0.35, hold_frames: int = 14) -> None:
        self.smoothing = smoothing
        self.hold_frames = hold_frames
        self._hat_bgra: np.ndarray = build_santa_hat_rgba(420, 340)
        self._tracked: Optional[TrackedFace] = None
        self._missed_frames: int = 0
        self._cascade = self._load_face_cascade()

    @staticmethod
    def _load_face_cascade() -> Optional[cv2.CascadeClassifier]:
        xml_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(xml_path)
        return cascade if not cascade.empty() else None

    def reset(self) -> None:
        self._tracked = None
        self._missed_frames = 0

    def detect_face(self, gray_frame: np.ndarray) -> Optional[TrackedFace]:
        """Detect the largest frontal face and apply EMA temporal smoothing."""
        if self._cascade is None or gray_frame is None or gray_frame.size == 0:
            return self._tracked

        h, w = gray_frame.shape[:2]
        scale = 0.5 if w >= 480 else 1.0
        small = cv2.resize(gray_frame, (0, 0), fx=scale, fy=scale) if scale < 1.0 else gray_frame
        small_eq = cv2.equalizeHist(small)

        faces = self._cascade.detectMultiScale(
            small_eq,
            scaleFactor=1.12,
            minNeighbors=5,
            minSize=(int(48 * scale), int(48 * scale)),
        )

        if len(faces) > 0:
            fx, fy, fw, fh = max(faces, key=lambda box: box[2] * box[3])
            inv = 1.0 / scale
            meas = TrackedFace(
                cx=(fx + fw * 0.5) * inv,
                cy=(fy + fh * 0.5) * inv,
                width=fw * inv,
                height=fh * inv,
            )
            if self._tracked is None:
                self._tracked = meas
            else:
                a = self.smoothing
                self._tracked = TrackedFace(
                    cx=self._tracked.cx * (1.0 - a) + meas.cx * a,
                    cy=self._tracked.cy * (1.0 - a) + meas.cy * a,
                    width=self._tracked.width * (1.0 - a) + meas.width * a,
                    height=self._tracked.height * (1.0 - a) + meas.height * a,
                )
            self._missed_frames = 0
            return self._tracked

        self._missed_frames += 1
        if self._missed_frames > self.hold_frames:
            self._tracked = None
        return self._tracked

    def apply(
        self,
        frame_bgr: np.ndarray,
        gray_frame: Optional[np.ndarray] = None,
        override_face_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """Overlay the Santa hat onto the detected person's head in frame_bgr."""
        if override_face_box is not None:
            fx, fy, fw, fh = override_face_box
            face = TrackedFace(cx=fx + fw * 0.5, cy=fy + fh * 0.5, width=float(fw), height=float(fh))
        else:
            gray = gray_frame if gray_frame is not None else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            face = self.detect_face(gray)

        if face is None:
            return frame_bgr

        # Scale hat width relative to face width; anchor fur brim comfortably on forehead
        hat_w = max(48, int(round(face.width * 1.62)))
        aspect = self._hat_bgra.shape[0] / float(self._hat_bgra.shape[1])
        hat_h = max(40, int(round(hat_w * aspect)))
        hat_resized = cv2.resize(self._hat_bgra, (hat_w, hat_h), interpolation=cv2.INTER_AREA)

        # Brim center in our asset is around x=0.47*w, y=0.78*h
        top_left_x = int(round(face.cx - hat_w * 0.47))
        forehead_y = face.cy - face.height * 0.46
        top_left_y = int(round(forehead_y - hat_h * 0.77))

        return composite_bgra_onto_bgr(frame_bgr, hat_resized, top_left_x, top_left_y)
