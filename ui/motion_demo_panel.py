"""Camera recording and playback for the selected reference sign."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np
from PyQt6.QtCore import QProcess, Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QLabel, QPushButton,
    QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from modules.camera import CameraCapture
from modules.hand_tracking import HandTracker
from modules.reference_manager import ReferenceSign


class RecordingEndDetector:
    """Detect a movement followed by a held hand pose."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.initial: np.ndarray | None = None
        self.anchor: np.ndarray | None = None
        self.stable_since = 0.0

    def update(self, points: np.ndarray, elapsed: float) -> bool:
        if self.initial is None or self.anchor is None:
            self.initial = points.copy()
            self.anchor = points.copy()
            self.stable_since = elapsed
            return False

        palm = np.linalg.norm(self.initial[9] - self.initial[0])
        drift = np.sqrt(np.mean(np.sum((points - self.anchor) ** 2, axis=1))) / palm
        if drift > 0.10:
            self.anchor = points.copy()
            self.stable_since = elapsed

        movement = np.sqrt(np.mean(np.sum((self.anchor - self.initial) ** 2, axis=1))) / palm
        return movement >= 0.22 and elapsed - self.stable_since >= 1.4


class MotionDemoPanel(QWidget):
    def __init__(self, camera: CameraCapture, project_root: Path) -> None:
        super().__init__()
        self.camera = camera
        self.project_root = project_root
        self.directory = TemporaryDirectory()
        self.clips: dict[str, Path] = {}
        self.sign_clips: dict[str, dict[str, Path]] = {}
        self.output: Path | None = None
        self.preview_opened_camera = False
        self.recording: str | None = None
        self.recorded_frames: list[np.ndarray] = []
        self.record_started = 0.0
        self.record_tracker: HandTracker | None = None
        self.record_end = RecordingEndDetector()
        self.next_tracking_check = 0.0
        self.player: cv2.VideoCapture | None = None
        self.preview_frame: np.ndarray | None = None
        self.camera_timer = QTimer(self, interval=67)
        self.camera_timer.timeout.connect(self._camera_tick)
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._play_frame)
        self.process = QProcess(self)
        self.process.finished.connect(self._alignment_finished)
        self.process.errorOccurred.connect(self._alignment_error)

        workspace = QHBoxLayout(self)
        layout = QVBoxLayout()
        workspace.addLayout(layout, 1)
        instructions = QLabel(
            "Seçtiğiniz el işaretini aynı el ve kamera açısıyla önce normal, sonra yavaş tempoda yapın. "
            "Her klip en fazla 10 saniye olabilir."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        self.clip_labels: dict[str, QLabel] = {}
        self.input_buttons: list[QPushButton] = []
        for slot in ("Normal", "Yavaş"):
            row = QHBoxLayout()
            label = QLabel(f"{slot} · Video seçilmedi")
            self.clip_labels[slot] = label
            row.addWidget(label, 1)
            select = QPushButton("Video seç")
            select.clicked.connect(lambda _, key=slot: self._select_clip(key))
            record = QPushButton(f"{slot} kaydı başlat")
            record.clicked.connect(lambda _, key=slot: self._start_recording(key))
            for button in (select, record):
                row.addWidget(button)
                self.input_buttons.append(button)
            layout.addLayout(row)

        actions = QHBoxLayout()
        self.camera_button = QPushButton("Kamera önizlemesini aç")
        self.camera_button.clicked.connect(self._toggle_preview)
        self.stop_button = QPushButton("Kaydı bitir")
        self.stop_button.clicked.connect(self._finish_recording)
        self.align_button = QPushButton("Eşleştir ve oynat")
        self.align_button.setObjectName("PrimaryBtn")
        self.align_button.clicked.connect(self._align)
        for button in (self.camera_button, self.stop_button, self.align_button):
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)

        self.screen = QLabel("Kamera önizlemesi ve DTW sonucu burada gösterilir.")
        self.screen.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.screen.setMinimumHeight(240)
        self.screen.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.screen.setStyleSheet("background: #12110f; border-radius: 8px;")
        layout.addWidget(self.screen, 1)
        playback = QHBoxLayout()
        self.play_button = QPushButton("Oynat")
        self.play_button.clicked.connect(self._toggle_playback)
        self.position = QSlider(Qt.Orientation.Horizontal)
        self.position.setRange(0, 0)
        self.position.sliderMoved.connect(self._seek)
        self.save_button = QPushButton("MP4 kaydet")
        self.save_button.clicked.connect(self._save)
        playback.addWidget(self.play_button)
        playback.addWidget(self.position, 1)
        playback.addWidget(self.save_button)
        layout.addLayout(playback)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        reference_box = QGroupBox("İşaret ve ipucu")
        reference_box.setMaximumWidth(300)
        reference_layout = QVBoxLayout(reference_box)
        self.sign_combo = QComboBox()
        self.sign_combo.setAccessibleName("Demo işareti")
        self.sign_combo.currentIndexChanged.connect(self._change_sign)
        reference_layout.addWidget(self.sign_combo)
        self.reference_image = QLabel()
        self.reference_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.reference_image.setFixedSize(250, 220)
        reference_layout.addWidget(self.reference_image)
        self.hint = QLabel()
        self.hint.setTextFormat(Qt.TextFormat.PlainText)
        self.hint.setWordWrap(True)
        reference_layout.addWidget(self.hint)
        self.recording_hint = QLabel()
        self.recording_hint.setTextFormat(Qt.TextFormat.PlainText)
        self.recording_hint.setWordWrap(True)
        reference_layout.addWidget(self.recording_hint)
        reference_layout.addStretch()
        workspace.addWidget(reference_box)
        self._update_controls()

    def set_references(self, references: list[ReferenceSign]) -> None:
        selected = self.sign_combo.currentData()
        selected_id = selected.sign_id if selected is not None else None
        self.sign_combo.blockSignals(True)
        self.sign_combo.clear()
        for reference in references:
            self.sign_combo.addItem(reference.display_name, reference)
            if reference.sign_id == selected_id:
                self.sign_combo.setCurrentIndex(self.sign_combo.count() - 1)
        self.sign_combo.blockSignals(False)
        self._change_sign()

    def _change_sign(self) -> None:
        reference = self.sign_combo.currentData()
        self._clear_player()
        self.clips = self.sign_clips.setdefault(reference.sign_id, {}) if reference is not None else {}
        for slot, label in self.clip_labels.items():
            path = self.clips.get(slot)
            label.setText(f"{slot} · {path.name}" if path else f"{slot} · Video seçilmedi")
            label.setToolTip(str(path) if path else "")
        if reference is not None:
            height, width = reference.image.shape[:2]
            image = QImage(reference.image.data, width, height, reference.image.strides[0], QImage.Format.Format_BGR888)
            self.reference_image.setPixmap(QPixmap.fromImage(image).scaled(
                self.reference_image.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
            self.hint.setText(reference.description_tr)
            if reference.char_key in {"J", "Z"}:
                movement = f"Elini görseldeki konuma getir ve {reference.char_key} işaretinin hareketini yap."
            elif reference.char_key:
                movement = f"Elin açıkken başla ve görseldeki {reference.char_key} pozuna geç."
            else:
                movement = "Elin açıkken başla ve görseldeki el pozuna geç."
            self.recording_hint.setText(
                f"{movement}\n\n"
                "İlk kaydı rahat hızında, ikinci kaydı daha yavaş yap.\n\n"
                "Son pozda elini yaklaşık 1,5 saniye sabit tut. Kayıt otomatik biter. "
                "İstersen Kaydı bitir düğmesine de basabilirsin."
            )
        else:
            self.recording_hint.clear()
        self.status.clear()
        self._update_controls()

    def _update_controls(self) -> None:
        busy = self.process.state() != QProcess.ProcessState.NotRunning
        recording = self.recording is not None
        self.sign_combo.setEnabled(not busy and not recording)
        for button in self.input_buttons:
            button.setEnabled(not busy and not recording and self.sign_combo.currentIndex() >= 0)
        self.camera_button.setEnabled(not recording and not busy)
        self.camera_button.setText(
            "Kamera önizlemesini kapat" if self.camera_timer.isActive() else "Kamera önizlemesini aç"
        )
        self.stop_button.setEnabled(recording)
        self.align_button.setEnabled(len(self.clips) == 2 and not busy and not recording)
        can_play = self.player is not None and not self.camera_timer.isActive() and not busy
        self.play_button.setEnabled(can_play)
        self.position.setEnabled(can_play)
        self.save_button.setEnabled(self.player is not None and not busy)

    def _select_clip(self, slot: str) -> None:
        file, _ = QFileDialog.getOpenFileName(
            self, f"{slot} videoyu seç", "", "Videolar (*.mp4 *.mov *.avi *.mkv *.webm);;Tüm dosyalar (*)"
        )
        if file:
            self._set_clip(slot, Path(file))

    def _set_clip(self, slot: str, path: Path) -> None:
        self._clear_player()
        self.clips[slot] = path
        label = self.clip_labels[slot]
        label.setText(f"{slot} · {path.name}")
        label.setToolTip(str(path))
        self._update_controls()

    def _toggle_preview(self) -> None:
        if self.camera_timer.isActive():
            self._stop_preview()
            self._update_controls()
        else:
            self._start_preview()

    def _start_preview(self) -> bool:
        if not self.camera.is_opened:
            if not self.camera.open():
                self.status.setText("Kamera açılamadı. Bir video dosyası seçebilirsiniz.")
                return False
            self.preview_opened_camera = True
        self.play_timer.stop()
        self.play_button.setText("Oynat")
        self.camera_timer.start()
        self.status.setText("Kamera hazır. Seçtiğiniz işaretin başlangıç konumuna geçin.")
        self._update_controls()
        return True

    def _stop_preview(self) -> None:
        if not self.camera_timer.isActive():
            return
        self.camera_timer.stop()
        if self.preview_opened_camera:
            self.camera.release()
            self.preview_opened_camera = False
        if self.player is not None:
            self._seek(self.position.value())
        else:
            self.preview_frame = None
            self.screen.setText("Kamera önizlemesi kapalı.")

    def _start_recording(self, slot: str) -> None:
        if not self.camera_timer.isActive() and not self._start_preview():
            return
        self.recording = slot
        self.recorded_frames.clear()
        if self.record_tracker is None:
            self.record_tracker = HandTracker(max_num_hands=1)
        self.record_end.reset()
        self.next_tracking_check = 0.0
        self.record_started = time.monotonic()
        self.status.setText(f"{slot} kayıt başladı.")
        self._update_controls()

    def _camera_tick(self) -> None:
        ok, frame = self.camera.read()
        if ok and frame is not None:
            self._show_frame(frame)
            if self.recording is not None:
                self.recorded_frames.append(frame)
        if self.recording is not None:
            elapsed = time.monotonic() - self.record_started
            if elapsed >= 10:
                self._finish_recording()
            elif self._should_finish_recording(frame if ok else None, elapsed):
                self._finish_recording()
            else:
                self.status.setText(
                    f"{self.recording} kayıt · {elapsed:.1f} / 10 sn · "
                    "Son pozda elini sabit tut veya Kaydı bitir’e bas."
                )

    def _should_finish_recording(self, frame: np.ndarray | None, elapsed: float) -> bool:
        tracker = self.record_tracker
        if tracker is None or not tracker.is_ready:
            return False
        if frame is None:
            self.record_end.reset()
            return False
        if elapsed < self.next_tracking_check:
            return False
        self.next_tracking_check = elapsed + 0.18
        hands = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hand = hands[0] if hands else None
        reliable, _ = tracker.is_reliable(hand, frame.shape[:2], min_palm_px=18)
        if not reliable or hand is None:
            self.record_end.reset()
            return False
        return self.record_end.update(hand.landmarks_px, elapsed)

    def _finish_recording(self) -> None:
        if self.recording is None:
            return
        slot, self.recording = self.recording, None
        frames, self.recorded_frames = self.recorded_frames, []
        elapsed = min(10.0, time.monotonic() - self.record_started)
        if len(frames) < 4 or elapsed < 0.5:
            self.status.setText("Kayıt çok kısa. Yeniden çekin veya bir video seçin.")
            self._update_controls()
            return
        height, width = frames[0].shape[:2]
        path = Path(self.directory.name) / f"kayit-{uuid4().hex[:8]}.mp4"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), len(frames) / elapsed, (width, height)
        )
        if writer.isOpened():
            try:
                for frame in frames:
                    writer.write(frame)
            finally:
                writer.release()
            self._set_clip(slot, path)
            self.status.setText(f"{slot} kayıt hazır.")
        else:
            writer.release()
            self.status.setText("Kayıt dosyası oluşturulamadı.")
        self._update_controls()

    def _clear_player(self) -> None:
        self.play_timer.stop()
        self.play_button.setText("Oynat")
        self.position.setRange(0, 0)
        if self.player is not None:
            self.player.release()
            self.player = None
        if self.output is not None:
            self.output.unlink(missing_ok=True)
            self.output = None
        if not self.camera_timer.isActive():
            self.preview_frame = None
            self.screen.setText("Eşleştirme önizlemesi")

    def _align(self) -> None:
        self._stop_preview()
        self._clear_player()
        self.output = Path(self.directory.name) / "eslesme.mp4"
        self.status.setText("El hareketleri çıkarılıyor ve kareler eşleştiriliyor…")
        self.process.start(
            sys.executable,
            ["-X", "utf8", str(self.project_root / "main.py"), "--motion-demo",
             str(self.clips["Normal"]), str(self.clips["Yavaş"]), str(self.output)],
        )
        self._update_controls()

    def _alignment_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.status.setText(f"Eşleştirme başlatılamadı: {self.process.errorString()}")
            self._update_controls()

    def _alignment_finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        errors = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
        self.process.readAllStandardOutput()
        if exit_code or exit_status != QProcess.ExitStatus.NormalExit or self.output is None:
            message = next(
                (line for line in errors.splitlines() if line.startswith("Hareket demosu:")),
                "Videolar eşleştirilemedi. Her iki kayıtta elin kadrajda olduğundan emin olun.",
            )
            self.status.setText(message)
            self._update_controls()
            return
        player = cv2.VideoCapture(str(self.output))
        fps = player.get(cv2.CAP_PROP_FPS)
        if not player.isOpened() or not np.isfinite(fps) or fps <= 0:
            player.release()
            self.status.setText("Eşleştirme videosu açılamadı.")
            self._update_controls()
            return
        self.player = player
        self.position.setRange(0, max(0, int(player.get(cv2.CAP_PROP_FRAME_COUNT)) - 1))
        self.play_timer.setInterval(max(1, round(1000 / fps)))
        self.status.setText("Turkuaz · Normal kayıt   |   Turuncu · Yavaş kayıt")
        self._play_frame()
        if self.isVisible():
            self.play_timer.start()
            self.play_button.setText("Duraklat")
        self._update_controls()

    def _play_frame(self) -> None:
        if self.player is None:
            return
        ok, frame = self.player.read()
        if ok:
            self.position.setValue(int(self.player.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
            self._show_frame(frame)
        else:
            self.play_timer.stop()
            self.play_button.setText("Baştan oynat")

    def _seek(self, index: int) -> None:
        if self.player is not None:
            self.player.set(cv2.CAP_PROP_POS_FRAMES, index)
            self._play_frame()

    def _toggle_playback(self) -> None:
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.play_button.setText("Oynat")
        else:
            if self.position.value() == self.position.maximum():
                self._seek(0)
            self.play_timer.start()
            self.play_button.setText("Duraklat")

    def _save(self) -> None:
        reference = self.sign_combo.currentData()
        default_name = f"{reference.sign_id.lower()}_dtw.mp4" if reference is not None else "hareket_demosu.mp4"
        file, _ = QFileDialog.getSaveFileName(self, "Eşleştirmeyi kaydet", default_name, "MP4 (*.mp4)")
        if file and self.output is not None:
            destination = Path(file)
            if destination.suffix.lower() != ".mp4":
                destination = destination.with_suffix(destination.suffix + ".mp4")
            try:
                shutil.copyfile(self.output, destination)
            except OSError as exc:
                self.status.setText(f"Video kaydedilemedi: {exc}")
            else:
                self.status.setText(f"Video kaydedildi: {destination}")

    def _show_frame(self, frame: np.ndarray) -> None:
        self.preview_frame = frame
        height, width = frame.shape[:2]
        image = QImage(frame.data, width, height, frame.strides[0], QImage.Format.Format_BGR888)
        self.screen.setPixmap(QPixmap.fromImage(image).scaled(
            self.screen.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        ))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self.preview_frame is not None:
            self._show_frame(self.preview_frame)

    def leave(self) -> None:
        self._finish_recording()
        self._stop_preview()
        self.play_timer.stop()
        self.play_button.setText("Oynat")
        self._update_controls()

    def shutdown(self) -> None:
        self.leave()
        if self.record_tracker is not None:
            self.record_tracker.close()
            self.record_tracker = None
        self.process.blockSignals(True)
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished(3000)
        self._clear_player()
        self.directory.cleanup()
