"""Camera acquisition and frame management for SignMirror."""

from __future__ import annotations

import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class CameraCapture:
    """Manages webcam or video file capture with mirror flip and FPS metrics."""

    def __init__(
        self,
        source: int | str = 0,
        width: int = 640,
        height: int = 480,
        mirror: bool = True,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.mirror = mirror
        self._cap: Optional[cv2.VideoCapture] = None
        self._last_time: float = time.perf_counter()
        self._fps: float = 0.0

    def open(self) -> bool:
        """Open the capture device or video file."""
        self.release()
        if isinstance(self.source, int):
            if sys.platform == "win32":
                # Prefer DirectShow on Windows for faster camera initialization
                self._cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
                if not self._cap.isOpened():
                    self._cap = cv2.VideoCapture(self.source)
            else:
                self._cap = cv2.VideoCapture(self.source)
        else:
            self._cap = cv2.VideoCapture(self.source)

        if not self._cap or not self._cap.isOpened():
            self._cap = None
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        self._last_time = time.perf_counter()
        return True

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def fps(self) -> float:
        return self._fps

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single frame from the camera, optionally horizontally flipped."""
        if not self.is_opened or self._cap is None:
            return False, None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None

        if self.mirror:
            frame = cv2.flip(frame, 1)

        now = time.perf_counter()
        dt = max(now - self._last_time, 1e-6)
        instant_fps = 1.0 / dt
        self._fps = instant_fps if self._fps == 0.0 else (0.85 * self._fps + 0.15 * instant_fps)
        self._last_time = now
        return True, frame

    def release(self) -> None:
        """Release the underlying video capture handle."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
