"""MediaPipe Hand Landmarker wrapper with dual API support (Section 5.6)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Anatomical landmark indices (Section 5.6 table)
WRIST = 0
PALM_STABLE_INDICES: Tuple[int, ...] = (0, 1, 5, 9, 13, 17)

FINGER_LANDMARK_GROUPS: Dict[str, Tuple[int, int, int, int]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

FINGER_NAMES_TR: Dict[str, str] = {
    "thumb": "Başparmak",
    "index": "İşaret parmağı",
    "middle": "Orta parmak",
    "ring": "Yüzük parmağı",
    "pinky": "Serçe parmak",
}

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Cache native MediaPipe Tasks HandLandmarker per config to avoid Windows LiteRT handle double-init issues
_SHARED_TASKS_LANDMARKERS: Dict[tuple, object] = {}


@dataclass
class HandDetection:
    """Single detected hand with 21 anatomical landmarks."""

    landmarks_px: np.ndarray        # (21, 2) float32 pixel coordinates
    landmarks_norm: np.ndarray      # (21, 3) float32 normalized coordinates
    handedness: str                 # "Right" or "Left"
    confidence: float               # Detection/handedness confidence [0, 1]
    palm_length: float              # Distance from wrist (0) to middle MCP (9) in pixels
    bbox: Tuple[int, int, int, int] # (x, y, w, h)
    landmarks_world: Optional[np.ndarray] = None  # (21, 3) MediaPipe world landmark'ları (metre)


def compute_hand_detection_from_landmarks(
    landmarks_px: np.ndarray,
    frame_shape: Tuple[int, int],
    handedness: str = "Right",
    confidence: float = 1.0,
    z_coords: Optional[np.ndarray] = None,
    world_coords: Optional[np.ndarray] = None,
) -> HandDetection:
    """Build a HandDetection object from raw (21, 2) pixel landmark coordinates."""
    h, w = frame_shape
    pts = np.asarray(landmarks_px, dtype=np.float32).reshape(21, 2)
    z = np.zeros((21, 1), dtype=np.float32) if z_coords is None else np.asarray(z_coords, dtype=np.float32).reshape(21, 1)
    norm_xy = np.column_stack([pts[:, 0] / max(w, 1), pts[:, 1] / max(h, 1)])
    landmarks_norm = np.hstack([norm_xy, z]).astype(np.float32)

    palm_length = float(np.linalg.norm(pts[9] - pts[0]))
    x_min = max(0, int(np.floor(pts[:, 0].min())))
    y_min = max(0, int(np.floor(pts[:, 1].min())))
    x_max = min(w, int(np.ceil(pts[:, 0].max())))
    y_max = min(h, int(np.ceil(pts[:, 1].max())))

    return HandDetection(
        landmarks_px=pts,
        landmarks_norm=landmarks_norm,
        handedness=handedness,
        confidence=float(confidence),
        palm_length=palm_length,
        bbox=(x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min)),
        landmarks_world=None if world_coords is None else np.asarray(world_coords, dtype=np.float32).reshape(21, 3),
    )


class HandTracker:
    """Tracks up to 2 hands using MediaPipe Hand Landmarker (Tasks API or legacy Solutions API)."""

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.55,
        min_tracking_confidence: float = 0.50,
        model_path: Optional[Path | str] = None,
    ) -> None:
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH

        self._backend: str = "none"
        self._landmarker = None
        self._mp = None
        self._init_error: Optional[str] = None
        self._initialize_backend()

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    @property
    def is_ready(self) -> bool:
        return self._landmarker is not None

    def _initialize_backend(self) -> None:
        try:
            import mediapipe as mp
            self._mp = mp
        except Exception as exc:
            self._init_error = f"MediaPipe import failed: {exc}"
            return

        # 1. Prefer MediaPipe Tasks Vision HandLandmarker (supported across MediaPipe 0.10+ & 1.x)
        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision") and hasattr(mp.tasks.vision, "HandLandmarker"):
            if self.model_path.exists():
                cache_key = (
                    str(self.model_path.resolve()),
                    self.max_num_hands,
                    round(self.min_detection_confidence, 3),
                    round(self.min_tracking_confidence, 3),
                )
                cached = _SHARED_TASKS_LANDMARKERS.get(cache_key)
                if cached is not None:
                    self._landmarker = cached
                    self._backend = "tasks"
                    return
                try:
                    BaseOptions = mp.tasks.BaseOptions
                    HandLandmarker = mp.tasks.vision.HandLandmarker
                    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
                    VisionRunningMode = mp.tasks.vision.RunningMode

                    options = HandLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(self.model_path)),
                        running_mode=VisionRunningMode.IMAGE,
                        num_hands=self.max_num_hands,
                        min_hand_detection_confidence=self.min_detection_confidence,
                        min_hand_presence_confidence=self.min_detection_confidence,
                        min_tracking_confidence=self.min_tracking_confidence,
                    )
                    self._landmarker = HandLandmarker.create_from_options(options)
                    _SHARED_TASKS_LANDMARKERS[cache_key] = self._landmarker
                    self._backend = "tasks"
                    return
                except Exception as exc:
                    self._init_error = f"MediaPipe Tasks HandLandmarker init failed: {exc}"

        # 2. Fallback to legacy mp.solutions.hands if available
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                self._landmarker = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=self.max_num_hands,
                    min_detection_confidence=self.min_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                self._backend = "solutions"
                return
            except Exception as exc:
                self._init_error = f"MediaPipe Solutions Hands init failed: {exc}"

        if self._init_error is None:
            self._init_error = (
                f"Hand landmarker model not found at {self.model_path}. "
                f"Download from {HAND_LANDMARKER_MODEL_URL}."
            )

    def detect(self, rgb_frame: np.ndarray) -> List[HandDetection]:
        """Detect hands and extract 21 landmarks per hand from an RGB frame."""
        if not self.is_ready or rgb_frame is None or rgb_frame.size == 0:
            return []

        h, w = rgb_frame.shape[:2]
        detections: List[HandDetection] = []

        if self._backend == "tasks":
            mp = self._mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
            result = self._landmarker.detect(mp_image)
            if not result.hand_landmarks:
                return []

            for i, lm_list in enumerate(result.hand_landmarks):
                pts_px = np.array([[lm.x * w, lm.y * h] for lm in lm_list], dtype=np.float32)
                z_coords = np.array([lm.z for lm in lm_list], dtype=np.float32)
                world = None
                worlds = getattr(result, "hand_world_landmarks", None)
                if worlds and i < len(worlds):
                    world = np.array([[lm.x, lm.y, lm.z] for lm in worlds[i]], dtype=np.float32)

                handedness = "Right"
                confidence = 0.9
                if result.handedness and i < len(result.handedness) and result.handedness[i]:
                    cat = result.handedness[i][0]
                    handedness = getattr(cat, "category_name", "Right") or "Right"
                    confidence = float(getattr(cat, "score", 0.9))

                detections.append(
                    compute_hand_detection_from_landmarks(
                        pts_px, (h, w), handedness=handedness, confidence=confidence, z_coords=z_coords,
                        world_coords=world,
                    )
                )
            return detections

        if self._backend == "solutions":
            result = self._landmarker.process(rgb_frame)
            if not result.multi_hand_landmarks:
                return []

            for i, hand_lms in enumerate(result.multi_hand_landmarks):
                pts_px = np.array([[lm.x * w, lm.y * h] for lm in hand_lms.landmark], dtype=np.float32)
                z_coords = np.array([lm.z for lm in hand_lms.landmark], dtype=np.float32)
                world = None
                worlds = getattr(result, "multi_hand_world_landmarks", None)
                if worlds and i < len(worlds):
                    world = np.array([[lm.x, lm.y, lm.z] for lm in worlds[i].landmark], dtype=np.float32)

                handedness = "Right"
                confidence = 0.9
                if result.multi_handedness and i < len(result.multi_handedness):
                    cls = result.multi_handedness[i].classification[0]
                    handedness = cls.label
                    confidence = float(cls.score)

                detections.append(
                    compute_hand_detection_from_landmarks(
                        pts_px, (h, w), handedness=handedness, confidence=confidence, z_coords=z_coords,
                        world_coords=world,
                    )
                )
            return detections

        return []

    @staticmethod
    def is_reliable(
        detection: Optional[HandDetection],
        frame_shape: Tuple[int, int],
        min_confidence: float = 0.50,
        min_palm_px: float = 30.0,
    ) -> Tuple[bool, str]:
        """Validate whether a hand detection is reliable enough for scoring (Section 12)."""
        if detection is None:
            return False, "El algılanmadı — elinizi kamera kadrajına getirin."

        if detection.confidence < min_confidence:
            return False, "El tespiti güvenilir değil — elinizi daha net konumlandırın."

        if detection.palm_length < min_palm_px:
            return False, "Eliniz kameraya çok uzak — biraz daha yaklaşın."

        h, w = frame_shape
        margin = 6
        pts = detection.landmarks_px
        out_of_bounds = (
            (pts[:, 0] < -margin).sum()
            + (pts[:, 0] > w + margin).sum()
            + (pts[:, 1] < -margin).sum()
            + (pts[:, 1] > h + margin).sum()
        )
        if out_of_bounds >= 4:
            return False, "Elinizin bir kısmı kadraj dışında — elinizi merkeze alın."

        return True, ""

    def close(self) -> None:
        # Shared Tasks landmarker handles are cleaned up on process exit to avoid Windows LiteRT crashes
        if self._backend != "tasks" and self._landmarker is not None and hasattr(self._landmarker, "close"):
            try:
                self._landmarker.close()
            except Exception:
                pass
        self._landmarker = None
