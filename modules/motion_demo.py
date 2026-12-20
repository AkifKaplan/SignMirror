"""Align two recordings of a hand sign and export a skeleton overlay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from modules.hand_tracking import HAND_CONNECTIONS, HandTracker
from modules.image_registration import transform_landmarks
from modules.motion_analysis import compute_dtw_similarity, extract_motion_feature_vector

REFERENCE_COLOR = (255, 220, 20)
USER_COLOR = (40, 160, 255)


@dataclass
class Sample:
    number: int
    landmarks: np.ndarray | None
    image: np.ndarray | None


def _read_clip(path: Path, tracker: HandTracker, keep_images: bool) -> tuple[list[Sample], float]:
    capture = cv2.VideoCapture(str(path))
    samples = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps < 1:
            raise ValueError(f"Video okunamadı veya kare hızı geçersiz: {path}")
        stride = max(1, int(np.ceil(fps / 15)))
        frame_index = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index > round(fps * 10):
                raise ValueError(f"Video en fazla 10 saniye olmalı: {path}")
            if (frame_index - 1) % stride:
                continue
            height, width = image.shape[:2]
            scale = min(1.0, 640 / max(width, height))
            size = (max(2, round(width * scale) // 2 * 2), max(2, round(height * scale) // 2 * 2))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            detections = tracker.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            hand = detections[0] if detections else None
            reliable, _ = tracker.is_reliable(hand, image.shape[:2], min_palm_px=18)
            landmarks = hand.landmarks_px if reliable else None
            samples.append(Sample(frame_index, landmarks, image if keep_images else None))
    finally:
        capture.release()

    tracked = [i for i, sample in enumerate(samples) if sample.landmarks is not None]
    if not tracked:
        raise ValueError(f"El izlenemedi. Elin tamamı kadrajda kalacak şekilde yeniden çekin: {path.name}")
    # Ignore time spent bringing the hand into the frame or reaching for Stop.
    samples = samples[tracked[0]:tracked[-1] + 1]
    if len(tracked) < 4 or len(tracked) < len(samples) * 0.6:
        raise ValueError(
            f"El hareket boyunca yeterince izlenemedi ({len(tracked)}/{len(samples)} kare). "
            f"Elin tamamı kadrajda kalacak şekilde yeniden çekin: {path.name}"
        )
    return samples, fps / stride


def _palm_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(points[9] - points[0]))


def _features(poses: list[np.ndarray]) -> np.ndarray:
    origin = poses[0][0]
    scale = _palm_length(poses[0])
    features = []
    for pose in poses:
        normalized = (pose - origin) / scale
        angles = extract_motion_feature_vector(normalized, (1, 1))[2:]
        # Preserve wrist and fingertip paths for signs led by different fingers.
        trajectory = normalized[[0, 4, 8, 12, 16, 20]].ravel() / np.sqrt(6)
        features.append(np.concatenate((trajectory, angles)))
    return np.asarray(features)


def _draw_hand(image: np.ndarray, points: np.ndarray, color: tuple[int, int, int]) -> None:
    pixels = np.rint(points).astype(int)
    for start, end in HAND_CONNECTIONS:
        cv2.line(image, tuple(pixels[start]), tuple(pixels[end]), color, 2, cv2.LINE_AA)
    for point in pixels:
        cv2.circle(image, tuple(point), 2, color, -1, cv2.LINE_AA)


def export_motion_demo(normal: Path, slow: Path, output: Path) -> Path:
    """Export an overlay comparing two separate hand-sign recordings."""
    if normal.resolve() == slow.resolve():
        raise ValueError("Karşılaştırmak için iki ayrı video seçin.")
    output = output.resolve()
    if output.suffix.lower() != ".mp4" or output in (normal.resolve(), slow.resolve()):
        raise ValueError("Girdi videolarından farklı bir .mp4 çıktı dosyası seçin.")
    if output.exists():
        raise ValueError(f"Çıktı zaten var. Yeni bir dosya adı seçin: {output}")

    tracker = HandTracker(max_num_hands=1)
    try:
        if not tracker.is_ready:
            raise RuntimeError(tracker.init_error or "El takip modeli yüklenemedi.")
        normal_samples, _ = _read_clip(normal, tracker, keep_images=False)
        slow_samples, fps = _read_clip(slow, tracker, keep_images=True)
    finally:
        tracker.close()

    reference = [sample for sample in normal_samples if sample.landmarks is not None]
    user = [sample for sample in slow_samples if sample.landmarks is not None]
    ref_poses = [sample.landmarks for sample in reference]
    user_poses = [sample.landmarks for sample in user]
    alignment = compute_dtw_similarity(_features(ref_poses), _features(user_poses))
    matches: dict[int, list[int]] = {}
    for ref_index, user_index in alignment.path:
        matches.setdefault(user[user_index].number, []).append(ref_index)

    height, width = slow_samples[0].image.shape[:2]
    header = 52
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / "overlay.mp4"
        writer = cv2.VideoWriter(
            str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height + header)
        )
        try:
            if not writer.isOpened():
                raise RuntimeError("MP4 yazıcı açılamadı.")
            for sample in slow_samples:
                canvas = cv2.copyMakeBorder(sample.image, header, 0, 0, 0, cv2.BORDER_CONSTANT)
                ref_label = "Normal: -- (el izlenemedi)"
                if sample.landmarks is not None:
                    candidates = matches[sample.number]
                    matched = reference[candidates[len(candidates) // 2]]
                    ref_points = matched.landmarks
                    user_points = sample.landmarks
                    scale = _palm_length(user_points) / _palm_length(ref_points)
                    tx, ty = user_points[0] - scale * ref_points[0]
                    transform = np.array([[scale, 0, tx], [0, scale, ty]], dtype=np.float32)
                    aligned_reference = transform_landmarks(ref_points, transform)
                    _draw_hand(canvas[header:], aligned_reference, REFERENCE_COLOR)
                    _draw_hand(canvas[header:], sample.landmarks, USER_COLOR)
                    ref_label = f"Normal: kare {matched.number}"
                cv2.putText(canvas, ref_label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, REFERENCE_COLOR, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"Yavas: kare {sample.number}", (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, USER_COLOR, 1, cv2.LINE_AA)
                writer.write(canvas)
        finally:
            writer.release()
        if output.exists():
            raise ValueError(f"Çıktı zaten var: {output}")
        temporary.rename(output)
    return output
