"""PyQt6 desktop interface for SignMirror — clean, simplified, zero-shift layout."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFontMetrics, QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from modules.camera import CameraCapture
from modules.database import PracticeDatabase
from modules.feedback import JointWarningDetail
from modules.hand_tracking import (
    FINGER_NAMES_TR,
    HandDetection,
    compute_hand_detection_from_landmarks,
)
from modules.overlay import draw_completed_word_banner, draw_reference_skeleton
from modules.pipeline import FrameAnalysisResult, SignMirrorPipeline
from modules.reference_manager import (
    TURKISH_UPPER_MAP,
    ReferenceManager,
    ReferenceSign,
    normalize_turkish_word,
    render_template_hand_image,
)

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #102030;
    color: #E8F1F5;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}
QFrame#Card {
    background-color: #172B3E;
    border: 1px solid #284660;
    border-radius: 10px;
}
QFrame#WordBar {
    background-color: #14283B;
    border: 1px solid #2C5573;
    border-radius: 9px;
}
QFrame#WarningBoxOk {
    background-color: #13302A;
    border: 1px solid #2F7D63;
    border-radius: 9px;
}
QFrame#WarningBoxWarn {
    background-color: #342914;
    border: 1px solid #E5A636;
    border-radius: 9px;
}
QFrame#WarningBoxError {
    background-color: #38181F;
    border: 1px solid #E9545C;
    border-radius: 9px;
}
QLabel#TitleLabel {
    font-size: 17px;
    font-weight: 700;
    color: #FFFFFF;
}
QLabel#CardHeader {
    font-size: 13px;
    font-weight: 600;
    color: #9CC2D9;
}
QLabel#ScoreValue {
    font-size: 20px;
    font-weight: 700;
    color: #52E0A1;
}
QLabel#FeedbackPrimary {
    font-size: 13px;
    font-weight: 700;
    color: #F4FAFF;
}
QGroupBox {
    border: 1px solid #284660;
    border-radius: 8px;
    margin-top: 8px;
    padding-top: 10px;
    font-weight: 600;
    color: #9CC2D9;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}
QComboBox, QLineEdit {
    background-color: #1D354C;
    border: 1px solid #355B7C;
    border-radius: 6px;
    padding: 4px 8px;
    color: #FFFFFF;
}
QPushButton {
    background-color: #1F6F78;
    border: none;
    border-radius: 6px;
    padding: 5px 11px;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #268994;
}
QPushButton:pressed {
    background-color: #195960;
}
QPushButton#SecondaryBtn {
    background-color: #294661;
}
QPushButton#SecondaryBtn:hover {
    background-color: #355A7C;
}
QPushButton#DangerBtn {
    background-color: #B8424A;
}
QPushButton#DangerBtn:hover {
    background-color: #D25059;
}
QProgressBar {
    background-color: #0E1A26;
    border: 1px solid #2A4964;
    border-radius: 5px;
    text-align: center;
    height: 16px;
    color: #FFFFFF;
    font-size: 11px;
    font-weight: 600;
}
QProgressBar::chunk {
    background-color: #46C993;
    border-radius: 4px;
}
QTabWidget::pane {
    border: 1px solid #284660;
    border-radius: 8px;
    background-color: #142638;
}
QTabBar::tab {
    background-color: #193045;
    color: #A7C4D8;
    padding: 6px 10px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 3px;
}
QTabBar::tab:selected {
    background-color: #1F6F78;
    color: #FFFFFF;
    font-weight: 600;
}
QTableWidget {
    background-color: #102030;
    alternate-background-color: #162B3F;
    gridline-color: #254159;
    border: 1px solid #284660;
}
QHeaderView::section {
    background-color: #1B344B;
    color: #D6EAF5;
    padding: 5px;
    border: 1px solid #284660;
    font-weight: 600;
}
"""


def _bgr_to_pixmap(frame_bgr: np.ndarray, target_size: tuple[int, int]) -> QPixmap:
    """Convert an OpenCV BGR image into a scaled QPixmap preserving aspect ratio."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
    pixmap = QPixmap.fromImage(qimg)
    tw, th = max(target_size[0], 100), max(target_size[1], 100)
    return pixmap.scaled(
        tw,
        th,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def _set_elided_text(label: QLabel, text: str) -> None:
    """Set single-line text clipped cleanly with '...' so the label never expands or shifts layout."""
    label.setToolTip(text)
    max_w = max(label.width() - 8, 120)
    elided = QFontMetrics(label.font()).elidedText(text, Qt.TextElideMode.ElideRight, max_w)
    label.setText(elided)


class SignMirrorMainWindow(QMainWindow):
    """Simplified, rock-steady PyQt6 GUI for SignMirror."""

    def __init__(
        self,
        project_root: Path,
        camera_index: int = 0,
        start_in_demo: bool = False,
    ) -> None:
        super().__init__()
        self.project_root = Path(project_root)
        self.camera_index = camera_index

        self.setWindowTitle("SignMirror | İşaret Dili Pratik ve Doğruluk Analizi")
        self.resize(1340, 820)
        self.setStyleSheet(DARK_STYLESHEET)

        # Backend services
        self.ref_manager = ReferenceManager(self.project_root / "dataset")
        self.references: List[ReferenceSign] = self.ref_manager.ensure_starter_references()
        self.current_ref: ReferenceSign = self.references[0]

        self.pipeline = SignMirrorPipeline()
        self.database = PracticeDatabase(self.project_root / "results" / "signmirror_history.db")
        self.camera = CameraCapture(source=self.camera_index, width=640, height=480, mirror=True)

        # Runtime state
        self.demo_mode: bool = start_in_demo
        self._demo_phase: float = 0.0
        self._last_frame_bgr: Optional[np.ndarray] = None
        self._last_result: Optional[FrameAnalysisResult] = None
        self._fps_ema: float = 0.0
        self._last_tick: float = time.perf_counter()

        # Word-by-letter practice state
        self.word_letters: List[str] = []
        self.word_index: int = 0
        self.word_completed_indices: set[int] = set()
        self.word_pass_threshold: float = 70.0
        self._hold_elapsed_sec: float = 0.0
        self._hold_target_sec: float = 0.70
        self._letter_chip_buttons: List[QPushButton] = []
        self._completed_word_text: Optional[str] = None
        self._completed_word_anim: float = 0.0
        self._completed_word_elapsed_sec: float = 0.0
        self._completed_word_clear_sec: float = 5.0
        self._popup_active: bool = False

        self._build_ui()
        self._populate_reference_combo()
        self._refresh_history_table()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_timer_tick)

        if start_in_demo:
            self._start_demo_mode()
        else:
            self._start_camera()

    # ------------------------------------------------------------------
    # UI Construction (All text bars fixed-height for 0px layout shift)
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(8)

        # 1. Compact Header Bar (fixed height)
        header_bar = QWidget()
        header_bar.setFixedHeight(34)
        header = QHBoxLayout(header_bar)
        header.setContentsMargins(0, 0, 0, 0)

        title = QLabel("SignMirror")
        title.setObjectName("TitleLabel")
        header.addWidget(title)
        header.addStretch(1)

        header.addWidget(QLabel("İşaret:"))
        self.sign_combo = QComboBox()
        self.sign_combo.setMinimumWidth(190)
        self.sign_combo.currentIndexChanged.connect(self._on_sign_changed)
        header.addWidget(self.sign_combo)

        self.camera_btn = QPushButton("Kamerayı Başlat")
        self.camera_btn.clicked.connect(self._toggle_camera)
        header.addWidget(self.camera_btn)

        self.demo_btn = QPushButton("Demo")
        self.demo_btn.setObjectName("SecondaryBtn")
        self.demo_btn.clicked.connect(self._toggle_demo_mode)
        header.addWidget(self.demo_btn)

        self.perf_label = QLabel("FPS: --")
        self.perf_label.setFixedWidth(118)
        self.perf_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.perf_label.setStyleSheet("color: #9CC2D9; font-size: 12px; font-weight: 600;")
        header.addWidget(self.perf_label)
        root_layout.addWidget(header_bar)

        # 2. Compact Word-by-Letter Bar (strict fixed height -> never shifts!)
        word_bar = QFrame()
        word_bar.setObjectName("WordBar")
        word_bar.setFixedHeight(78)
        word_layout = QVBoxLayout(word_bar)
        word_layout.setContentsMargins(10, 6, 10, 6)
        word_layout.setSpacing(5)

        word_input_row = QHBoxLayout()
        word_input_row.setSpacing(6)
        lbl_word = QLabel("Kelime:")
        lbl_word.setStyleSheet("font-weight: 700; color: #8DE4D0;")
        word_input_row.addWidget(lbl_word)

        self.word_input = QLineEdit()
        self.word_input.setPlaceholderText("Kelime yazın (Örn: MERHABA, KAPAK, ÇİÇEK)...")
        self.word_input.returnPressed.connect(self._start_word_practice)
        word_input_row.addWidget(self.word_input, stretch=1)

        self.start_word_btn = QPushButton("Başla")
        self.start_word_btn.clicked.connect(self._start_word_practice)
        word_input_row.addWidget(self.start_word_btn)

        self.prev_letter_btn = QPushButton("◀")
        self.prev_letter_btn.setObjectName("SecondaryBtn")
        self.prev_letter_btn.setFixedWidth(32)
        self.prev_letter_btn.setEnabled(False)
        self.prev_letter_btn.clicked.connect(self._prev_word_letter)
        word_input_row.addWidget(self.prev_letter_btn)

        self.next_letter_btn = QPushButton("▶")
        self.next_letter_btn.setObjectName("SecondaryBtn")
        self.next_letter_btn.setFixedWidth(32)
        self.next_letter_btn.setEnabled(False)
        self.next_letter_btn.clicked.connect(self._next_word_letter)
        word_input_row.addWidget(self.next_letter_btn)

        self.clear_word_btn = QPushButton("Temizle")
        self.clear_word_btn.setObjectName("SecondaryBtn")
        self.clear_word_btn.setEnabled(False)
        self.clear_word_btn.clicked.connect(self._clear_word_practice)
        word_input_row.addWidget(self.clear_word_btn)

        self.auto_advance_cb = QCheckBox("Otomatik (≥%70)")
        self.auto_advance_cb.setChecked(True)
        self.auto_advance_cb.setToolTip("Aktif harfte uyum puanı %70'i geçtiğinde otomatik sıradaki harfe geçer.")
        word_input_row.addWidget(self.auto_advance_cb)
        word_layout.addLayout(word_input_row)

        stepper_row = QHBoxLayout()
        stepper_row.setSpacing(6)
        self.word_status_label = QLabel("Kelime yazıp 'Başla'ya basın (%70+ uyumda sıradaki harfe geçer).")
        self.word_status_label.setFixedHeight(24)
        self.word_status_label.setStyleSheet("color: #9CC2D9; font-size: 12px;")
        stepper_row.addWidget(self.word_status_label)

        self.chips_container = QWidget()
        self.chips_container.setFixedHeight(26)
        self.chips_layout = QHBoxLayout(self.chips_container)
        self.chips_layout.setContentsMargins(4, 0, 4, 0)
        self.chips_layout.setSpacing(4)
        stepper_row.addWidget(self.chips_container, stretch=1)

        self.hold_progress_bar = QProgressBar()
        self.hold_progress_bar.setRange(0, 100)
        self.hold_progress_bar.setValue(0)
        self.hold_progress_bar.setFixedSize(130, 18)
        self.hold_progress_bar.setFormat("%v%")
        self.hold_progress_bar.setVisible(False)
        stepper_row.addWidget(self.hold_progress_bar)
        word_layout.addLayout(stepper_row)

        root_layout.addWidget(word_bar)

        # 3. Main Splitter: Left = Spacious Video Cards + Fixed Compact Status/Warning Strip; Right = Slim Sidebar
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter, stretch=1)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(8)

        video_row = QHBoxLayout()
        video_row.setSpacing(10)

        # Reference Card
        ref_card = QFrame()
        ref_card.setObjectName("Card")
        ref_card_layout = QVBoxLayout(ref_card)
        ref_card_layout.setContentsMargins(10, 8, 10, 8)
        ref_card_layout.setSpacing(5)

        ref_hdr_row = QHBoxLayout()
        ref_hdr = QLabel("Referans")
        ref_hdr.setObjectName("CardHeader")
        self.ref_source_badge = QLabel("HD Fotoğraf")
        self.ref_source_badge.setStyleSheet(
            "background-color: #20455E; color: #9EDDF0; padding: 2px 7px; border-radius: 4px; font-size: 11px;"
        )
        ref_hdr_row.addWidget(ref_hdr)
        ref_hdr_row.addStretch(1)
        ref_hdr_row.addWidget(self.ref_source_badge)
        ref_card_layout.addLayout(ref_hdr_row)

        self.ref_image_label = QLabel("Referans yükleniyor...")
        self.ref_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ref_image_label.setMinimumSize(340, 300)
        self.ref_image_label.setStyleSheet("background-color: #16222E; border-radius: 6px;")
        ref_card_layout.addWidget(self.ref_image_label, stretch=1)

        self.ref_desc_label = QLabel("")
        self.ref_desc_label.setFixedHeight(18)
        self.ref_desc_label.setStyleSheet("color: #CFE4F0; font-size: 11px;")
        ref_card_layout.addWidget(self.ref_desc_label)

        legend = QLabel(
            "<span style='color:#FFD75F;'>● Başp.</span> &nbsp;"
            "<span style='color:#50D2F5;'>● İşaret</span> &nbsp;"
            "<span style='color:#82EB7D;'>● Orta</span> &nbsp;"
            "<span style='color:#D291EB;'>● Yüzük</span> &nbsp;"
            "<span style='color:#FF9673;'>● Serçe</span>"
        )
        legend.setFixedHeight(16)
        legend.setStyleSheet("font-size: 11px; color: #9CB8CA;")
        ref_card_layout.addWidget(legend)
        video_row.addWidget(ref_card, stretch=1)

        # Camera + Overlay Card
        cam_card = QFrame()
        cam_card.setObjectName("Card")
        cam_card_layout = QVBoxLayout(cam_card)
        cam_card_layout.setContentsMargins(10, 8, 10, 8)
        cam_card_layout.setSpacing(5)

        cam_hdr_row = QHBoxLayout()
        cam_hdr = QLabel("Kamera + Bindirme")
        cam_hdr.setObjectName("CardHeader")
        self.tracker_status_label = QLabel(f"Takip: {self.pipeline.tracker.backend.upper()}")
        self.tracker_status_label.setStyleSheet(
            "background-color: #1E443B; color: #82E6B8; padding: 2px 7px; border-radius: 4px; font-size: 11px;"
        )
        cam_hdr_row.addWidget(cam_hdr)
        cam_hdr_row.addStretch(1)
        cam_hdr_row.addWidget(self.tracker_status_label)
        cam_card_layout.addLayout(cam_hdr_row)

        self.cam_image_label = QLabel("Kamera bekleniyor...")
        self.cam_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cam_image_label.setMinimumSize(340, 300)
        self.cam_image_label.setStyleSheet("background-color: #16222E; border-radius: 6px;")
        cam_card_layout.addWidget(self.cam_image_label, stretch=1)

        self.cam_meta_label = QLabel("Opaklık: %55  •  Kırmızı halka (!#eklem): hatalı eklem")
        self.cam_meta_label.setFixedHeight(39)
        self.cam_meta_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.cam_meta_label.setStyleSheet("color: #93B5C9; font-size: 11px;")
        cam_card_layout.addWidget(self.cam_meta_label)
        video_row.addWidget(cam_card, stretch=1)

        left_layout.addLayout(video_row, stretch=1)

        # 4. Unified Fixed-Height Compact Score & WarningBox Strip (NEVER shifts layout!)
        self.warning_box = QFrame()
        self.warning_box.setObjectName("WarningBoxOk")
        self.warning_box.setFixedHeight(62)
        wb_row = QHBoxLayout(self.warning_box)
        wb_row.setContentsMargins(14, 6, 12, 6)
        wb_row.setSpacing(12)

        self.score_label = QLabel("Uyum: --/100")
        self.score_label.setObjectName("ScoreValue")
        self.score_label.setFixedWidth(135)
        wb_row.addWidget(self.score_label)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: #355873;")
        wb_row.addWidget(sep)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        self.feedback_label = QLabel("Elinizi kamera karşısına getirin.")
        self.feedback_label.setObjectName("FeedbackPrimary")
        self.feedback_label.setFixedHeight(22)
        text_col.addWidget(self.feedback_label)

        self.warning_box_body = QLabel("Eklem uyarıları burada tek satırda sabit görünür.")
        self.warning_box_body.setFixedHeight(18)
        self.warning_box_body.setStyleSheet("color: #BFD7E6; font-size: 11px;")
        text_col.addWidget(self.warning_box_body)
        wb_row.addLayout(text_col, stretch=1)

        self.show_popup_btn = QPushButton("Uyarı Detayı")
        self.show_popup_btn.setObjectName("SecondaryBtn")
        self.show_popup_btn.setFixedHeight(30)
        self.show_popup_btn.clicked.connect(self._show_warning_dialog_now)
        wb_row.addWidget(self.show_popup_btn)

        self.save_attempt_btn = QPushButton("Kaydet")
        self.save_attempt_btn.setFixedHeight(30)
        self.save_attempt_btn.clicked.connect(self._save_current_attempt)
        wb_row.addWidget(self.save_attempt_btn)

        left_layout.addWidget(self.warning_box)
        splitter.addWidget(left_widget)

        # RIGHT SIDE (Slimmer, cleaner sidebar)
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(335)
        self.tabs.setMaximumWidth(385)
        self.tabs.addTab(self._build_analysis_tab(), "Analiz")
        self.tabs.addTab(self._build_dataset_tab(), "Kayıt")
        self.tabs.addTab(self._build_history_tab(), "Geçmiş")
        splitter.addWidget(self.tabs)
        splitter.setSizes([980, 340])

    def _build_analysis_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        ctrl_group = QGroupBox("Ayarlar")
        ctrl_v = QVBoxLayout(ctrl_group)
        ctrl_v.setSpacing(6)

        ctrl_form = QFormLayout()
        ctrl_form.setSpacing(6)

        alpha_row = QHBoxLayout()
        self.alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(55)
        self.alpha_slider.valueChanged.connect(self._on_alpha_changed)
        self.alpha_value_label = QLabel("%55")
        self.alpha_value_label.setFixedWidth(34)
        alpha_row.addWidget(self.alpha_slider)
        alpha_row.addWidget(self.alpha_value_label)
        ctrl_form.addRow("Opaklık:", alpha_row)

        self.viz_combo = QComboBox()
        self.viz_combo.addItem("Bindirme (Alpha)", "overlay")
        self.viz_combo.addItem("Maske IoU", "mask_iou")
        self.viz_combo.addItem("Canny Kenarlar", "canny")
        self.viz_combo.addItem("Kontur + Hull", "contours")
        self.viz_combo.addItem("Optical Flow", "optical_flow")
        ctrl_form.addRow("Görünüm:", self.viz_combo)

        self.seg_combo = QComboBox()
        self.seg_combo.addItem("Hibrit (Hızlı)", "hybrid")
        self.seg_combo.addItem("GrabCut", "grabcut")
        self.seg_combo.addItem("Arka Plan (MOG2)", "bg_sub")
        self.seg_combo.addItem("Landmark Maske", "landmark")
        ctrl_form.addRow("Segment:", self.seg_combo)
        ctrl_v.addLayout(ctrl_form)

        # Compact 2x2 checkbox grid
        cb_grid = QGridLayout()
        cb_grid.setSpacing(4)
        self.skeleton_cb = QCheckBox("İskelet")
        self.skeleton_cb.setChecked(True)
        self.mirror_cb = QCheckBox("Ayna Modu")
        self.mirror_cb.setChecked(True)
        self.mirror_cb.toggled.connect(self._on_mirror_toggled)
        self.auto_hand_cb = QCheckBox("Oto El Yönü")
        self.auto_hand_cb.setChecked(True)
        self.joint_labels_cb = QCheckBox("Uç Etiketleri")
        self.joint_labels_cb.setChecked(False)
        self.joint_labels_cb.toggled.connect(lambda _: self._render_static_reference_preview())

        cb_grid.addWidget(self.skeleton_cb, 0, 0)
        cb_grid.addWidget(self.mirror_cb, 0, 1)
        cb_grid.addWidget(self.auto_hand_cb, 1, 0)
        cb_grid.addWidget(self.joint_labels_cb, 1, 1)
        ctrl_v.addLayout(cb_grid)
        layout.addWidget(ctrl_group)

        # Metric breakdown (L, A, I, H)
        metrics_group = QGroupBox("Geometrik Metrikler")
        metrics_grid = QGridLayout(metrics_group)
        metrics_grid.setSpacing(5)
        self.metric_bars: Dict[str, QProgressBar] = {}
        for row_idx, (key, label_text) in enumerate([
            ("L", "Landmark (35%)"),
            ("A", "Açı/Yön (30%)"),
            ("I", "Silüet IoU (25%)"),
            ("H", "Hu Shape (10%)"),
        ]):
            metrics_grid.addWidget(QLabel(label_text), row_idx, 0)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFormat("%v")
            self.metric_bars[key] = bar
            metrics_grid.addWidget(bar, row_idx, 1)

        self.raw_metrics_label = QLabel("D: --  •  Açı: --°  •  IoU: --")
        self.raw_metrics_label.setFixedHeight(16)
        self.raw_metrics_label.setStyleSheet("color: #93B5C9; font-size: 11px;")
        metrics_grid.addWidget(self.raw_metrics_label, 4, 0, 1, 2)
        layout.addWidget(metrics_group)

        # Per-finger scores
        fingers_group = QGroupBox("Parmak Uyumu")
        fingers_grid = QGridLayout(fingers_group)
        fingers_grid.setSpacing(5)
        self.finger_bars: Dict[str, QProgressBar] = {}
        for row_idx, fname in enumerate(("thumb", "index", "middle", "ring", "pinky")):
            fingers_grid.addWidget(QLabel(FINGER_NAMES_TR[fname]), row_idx, 0)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFormat("%v%")
            self.finger_bars[fname] = bar
            fingers_grid.addWidget(bar, row_idx, 1)
        layout.addWidget(fingers_group)

        layout.addStretch(1)
        return tab

    def _build_dataset_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        ref_box = QGroupBox("Kameradan Referans Kaydet")
        ref_form = QFormLayout(ref_box)

        self.new_ref_id_input = QLineEdit()
        self.new_ref_id_input.setPlaceholderText("Örn: SIGN_K veya SIGN_G")
        ref_form.addRow("Kod:", self.new_ref_id_input)

        self.new_ref_name_input = QLineEdit()
        self.new_ref_name_input.setPlaceholderText("Örn: Harf K (Kamera)")
        ref_form.addRow("Ad:", self.new_ref_name_input)

        self.new_ref_desc_input = QLineEdit()
        self.new_ref_desc_input.setPlaceholderText("Kısa açıklama...")
        ref_form.addRow("Not:", self.new_ref_desc_input)

        self.record_ref_btn = QPushButton("Mevcut Pozu Referans Kaydet")
        self.record_ref_btn.clicked.connect(self._record_webcam_reference)
        ref_form.addRow("", self.record_ref_btn)
        layout.addWidget(ref_box)

        ds_box = QGroupBox("Deney Verisi (Bölüm 9)")
        ds_form = QFormLayout(ds_box)

        self.participant_input = QLineEdit("P01")
        ds_form.addRow("Katılımcı:", self.participant_input)

        self.condition_combo = QComboBox()
        self.condition_combo.addItems(["normal_light", "low_light", "cluttered_bg", "far_distance"])
        ds_form.addRow("Koşul:", self.condition_combo)

        self.error_type_combo = QComboBox()
        self.error_type_combo.addItems(["wrong_finger", "insufficient_bend", "wrong_orientation", "occlusion"])
        ds_form.addRow("Hata:", self.error_type_combo)

        self.split_combo = QComboBox()
        self.split_combo.addItems(["val", "test"])
        ds_form.addRow("Split:", self.split_combo)

        btn_row = QHBoxLayout()
        save_correct_btn = QPushButton("Doğru")
        save_correct_btn.clicked.connect(lambda: self._record_dataset_sample(is_correct=True))
        save_incorrect_btn = QPushButton("Hatalı")
        save_incorrect_btn.setObjectName("DangerBtn")
        save_incorrect_btn.clicked.connect(lambda: self._record_dataset_sample(is_correct=False))
        btn_row.addWidget(save_correct_btn)
        btn_row.addWidget(save_incorrect_btn)
        ds_form.addRow("", btn_row)

        self.dataset_status_label = QLabel("dataset/annotations.csv dosyasına kaydedilir.")
        self.dataset_status_label.setFixedHeight(20)
        self.dataset_status_label.setStyleSheet("color: #9CC2D9; font-size: 11px;")
        ds_form.addRow("", self.dataset_status_label)
        layout.addWidget(ds_box)

        layout.addStretch(1)
        return tab

    def _build_history_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)

        self.history_table = QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(["Zaman", "İşaret", "Uyum", "Not"])
        self.history_table.setAlternatingRowColors(True)
        header = self.history_table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.history_table)

        refresh_btn = QPushButton("Yenile")
        refresh_btn.setObjectName("SecondaryBtn")
        refresh_btn.clicked.connect(self._refresh_history_table)
        layout.addWidget(refresh_btn)
        return tab

    # ------------------------------------------------------------------
    # Word-by-Letter Practice Controls
    # ------------------------------------------------------------------
    def _start_word_practice(self) -> None:
        raw_text = self.word_input.text()
        letters = normalize_turkish_word(raw_text)
        if not letters:
            QMessageBox.warning(
                self,
                "Kelime Pratiği",
                "Lütfen harf (A–Z, Ç, Ğ, İ, Ö, Ş, Ü) içeren bir kelime yazın.",
            )
            return

        self.word_letters = letters
        self.word_index = 0
        self.word_completed_indices.clear()
        self._completed_word_text = None
        self._completed_word_anim = 0.0
        self._completed_word_elapsed_sec = 0.0
        self._hold_elapsed_sec = 0.0

        self.prev_letter_btn.setEnabled(True)
        self.next_letter_btn.setEnabled(True)
        self.clear_word_btn.setEnabled(True)
        self.hold_progress_bar.setVisible(True)
        self.hold_progress_bar.setValue(0)

        self._rebuild_letter_chips()
        self._select_word_letter(0)

    def _clear_word_practice(self) -> None:
        self.word_letters = []
        self.word_index = 0
        self.word_completed_indices.clear()
        self._completed_word_text = None
        self._completed_word_anim = 0.0
        self._completed_word_elapsed_sec = 0.0
        self._hold_elapsed_sec = 0.0
        self.word_input.clear()
        self.prev_letter_btn.setEnabled(False)
        self.next_letter_btn.setEnabled(False)
        self.clear_word_btn.setEnabled(False)
        self.hold_progress_bar.setVisible(False)
        self.hold_progress_bar.setValue(0)
        self._rebuild_letter_chips()
        self.word_status_label.setText(
            "Kelime yazıp 'Başla'ya basın (%70+ uyumda sıradaki harfe geçer)."
        )

    def _rebuild_letter_chips(self) -> None:
        while self.chips_layout.count():
            item = self.chips_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._letter_chip_buttons.clear()

        for idx, ch in enumerate(self.word_letters):
            btn = QPushButton(ch)
            btn.setFixedHeight(24)
            btn.setMinimumWidth(28)
            btn.clicked.connect(lambda _checked=False, i=idx: self._select_word_letter(i))
            self.chips_layout.addWidget(btn)
            self._letter_chip_buttons.append(btn)

        self.chips_layout.addStretch(1)
        self._refresh_letter_chip_styles()

    def _refresh_letter_chip_styles(self) -> None:
        for idx, btn in enumerate(self._letter_chip_buttons):
            ch = self.word_letters[idx]
            if idx == self.word_index:
                btn.setText(f"▶ {ch}")
                btn.setStyleSheet(
                    "background-color: #1F8A9C; border: 2px solid #72F2E2; "
                    "color: #FFFFFF; font-weight: 700; border-radius: 5px; padding: 1px 6px; font-size: 12px;"
                )
            elif idx in self.word_completed_indices:
                btn.setText(f"{ch} ✓")
                btn.setStyleSheet(
                    "background-color: #1E6B52; border: 1px solid #4EE0A8; "
                    "color: #E8FFF5; font-weight: 700; border-radius: 5px; padding: 1px 6px; font-size: 12px;"
                )
            else:
                btn.setText(ch)
                btn.setStyleSheet(
                    "background-color: #1E3448; border: 1px solid #355875; "
                    "color: #AFC8D8; font-weight: 600; border-radius: 5px; padding: 1px 6px; font-size: 12px;"
                )

    def _select_word_letter(self, index: int) -> None:
        if not self.word_letters:
            return
        index = max(0, min(index, len(self.word_letters) - 1))
        self.word_index = index
        self._hold_elapsed_sec = 0.0
        self.hold_progress_bar.setValue(0)

        ch = self.word_letters[index]
        ref = self.ref_manager.get_reference_for_char(ch)
        if ref is not None:
            self._select_reference_by_id(ref.sign_id)

        self.word_status_label.setText(f"Harf {index + 1}/{len(self.word_letters)}: '{ch}'")
        self._refresh_letter_chip_styles()

    def _prev_word_letter(self) -> None:
        if self.word_letters and self.word_index > 0:
            self._select_word_letter(self.word_index - 1)

    def _next_word_letter(self) -> None:
        if self.word_letters and self.word_index < len(self.word_letters) - 1:
            self._select_word_letter(self.word_index + 1)

    def _update_word_progress(self, result: FrameAnalysisResult, dt_sec: float) -> None:
        if self._completed_word_text is not None:
            self._completed_word_anim = min(1.0, self._completed_word_anim + dt_sec * 1.4)
            self._completed_word_elapsed_sec += dt_sec
            if self._completed_word_elapsed_sec >= self._completed_word_clear_sec:
                self._clear_word_practice()
            return

        if not self.word_letters or not self.auto_advance_cb.isChecked():
            return

        if result.similarity is not None and result.similarity.total_score >= self.word_pass_threshold:
            self._hold_elapsed_sec += dt_sec
        else:
            self._hold_elapsed_sec = max(0.0, self._hold_elapsed_sec - dt_sec * 1.5)

        pct = int(min(100.0, (self._hold_elapsed_sec / self._hold_target_sec) * 100.0))
        self.hold_progress_bar.setValue(pct)

        if self._hold_elapsed_sec >= self._hold_target_sec:
            self.word_completed_indices.add(self.word_index)
            self._hold_elapsed_sec = 0.0
            self.hold_progress_bar.setValue(0)

            if self.word_index + 1 < len(self.word_letters):
                self._select_word_letter(self.word_index + 1)
            else:
                self._refresh_letter_chip_styles()
                word_str = self.word_input.text().strip().translate(TURKISH_UPPER_MAP).upper() or "".join(self.word_letters)
                self._completed_word_text = word_str
                self._completed_word_anim = 0.15
                self._completed_word_elapsed_sec = 0.0
                self.hold_progress_bar.setValue(100)
                self.word_status_label.setText(f"✓ '{word_str}' tamamlandı (5 sn)")

    # ------------------------------------------------------------------
    # Reference & Camera Controls
    # ------------------------------------------------------------------
    def _populate_reference_combo(self, select_id: Optional[str] = None) -> None:
        self.sign_combo.blockSignals(True)
        self.sign_combo.clear()
        target_idx = 0
        for idx, ref in enumerate(self.references):
            tag = "Kamera" if ref.source == "webcam_verified" else ("HD" if ref.source == "photo_reference" else "Şablon")
            self.sign_combo.addItem(f"{ref.display_name} [{tag}]", ref.sign_id)
            if select_id and ref.sign_id == select_id:
                target_idx = idx
        self.sign_combo.setCurrentIndex(target_idx)
        self.sign_combo.blockSignals(False)
        self._apply_selected_reference()

    def _select_reference_by_id(self, sign_id: str) -> None:
        for idx in range(self.sign_combo.count()):
            if self.sign_combo.itemData(idx) == sign_id:
                self.sign_combo.blockSignals(True)
                self.sign_combo.setCurrentIndex(idx)
                self.sign_combo.blockSignals(False)
                self._apply_selected_reference()
                return

    def _apply_selected_reference(self) -> None:
        sign_id = self.sign_combo.currentData()
        ref = self.ref_manager.get(str(sign_id)) if sign_id else None
        if ref is None and self.references:
            ref = self.references[0]
        if ref is None:
            return

        self.current_ref = ref
        _set_elided_text(self.ref_desc_label, ref.description_tr)
        if ref.source == "webcam_verified":
            self.ref_source_badge.setText("Kamera Referansı")
        elif ref.source == "photo_reference":
            self.ref_source_badge.setText("HD Fotoğraf")
        else:
            self.ref_source_badge.setText("Şablon")
        self._render_static_reference_preview()

    def _render_static_reference_preview(self) -> None:
        preview = self.current_ref.image.copy()
        draw_reference_skeleton(
            preview,
            self.current_ref.landmarks_px,
            show_joint_labels=self.joint_labels_cb.isChecked(),
            color_by_finger=True,
        )
        self.ref_image_label.setPixmap(
            _bgr_to_pixmap(preview, (self.ref_image_label.width(), self.ref_image_label.height()))
        )

    def _on_sign_changed(self) -> None:
        self._apply_selected_reference()

    def _on_alpha_changed(self, value: int) -> None:
        self.alpha_value_label.setText(f"%{value}")
        self.cam_meta_label.setText(f"Opaklık: %{value}  •  Kırmızı halka (!#eklem): hatalı eklem")

    def _on_mirror_toggled(self, checked: bool) -> None:
        self.camera.mirror = checked

    def _start_camera(self) -> None:
        self.demo_mode = False
        if self.camera.open():
            self.camera_btn.setText("Kamerayı Durdur")
            self.demo_btn.setText("Demo")
            self.timer.start(33)
        else:
            self.camera_btn.setText("Kamerayı Başlat")
            _set_elided_text(self.feedback_label, "Web kamerası açılamadı — Demo modu başlatıldı.")
            self._start_demo_mode()

    def _toggle_camera(self) -> None:
        if self.camera.is_opened:
            self.timer.stop()
            self.camera.release()
            self.camera_btn.setText("Kamerayı Başlat")
            self.cam_image_label.setText("Kamera durduruldu.")
        else:
            self._start_camera()

    def _start_demo_mode(self) -> None:
        self.camera.release()
        self.demo_mode = True
        self.camera_btn.setText("Kamerayı Başlat")
        self.demo_btn.setText("Demo Durdur")
        self.timer.start(45)

    def _toggle_demo_mode(self) -> None:
        if self.demo_mode:
            self.demo_mode = False
            self.timer.stop()
            self.demo_btn.setText("Demo")
            self.cam_image_label.setText("Demo durduruldu.")
        else:
            self._start_demo_mode()

    # ------------------------------------------------------------------
    # Real-Time Frame Loop & Fixed-Height WarningBox Updates
    # ------------------------------------------------------------------
    def _build_synthetic_demo_frame(self) -> tuple[np.ndarray, List[HandDetection]]:
        self._demo_phase += 0.08
        ref_lm = self.current_ref.landmarks_px.copy()
        h, w = self.current_ref.image.shape[:2]

        scale = 0.94 + 0.06 * math.sin(self._demo_phase * 0.7)
        angle_rad = math.radians(6.0 * math.sin(self._demo_phase * 0.5))
        tx = 20.0 * math.cos(self._demo_phase * 0.4)
        ty = 10.0 * math.sin(self._demo_phase * 0.6)

        center = ref_lm[0].copy()
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32) * scale
        user_lm = (ref_lm - center) @ rot.T + center + np.array([tx, ty], dtype=np.float32)

        bend_wave = max(0.0, math.sin(self._demo_phase))
        if bend_wave > 0.20:
            mcp = user_lm[5]
            for idx, weight in ((6, 0.20), (7, 0.50), (8, 0.76)):
                user_lm[idx] = user_lm[idx] * (1.0 - bend_wave * weight) + mcp * (bend_wave * weight)
                user_lm[idx, 0] += 18.0 * bend_wave * weight

        frame, _ = render_template_hand_image(user_lm, (w, h))
        gray_sil = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bg = np.full((h, w, 3), (52, 42, 30), dtype=np.uint8)
        bg[gray_sil > 48] = (145, 175, 215)
        cv2.putText(bg, "DEMO MODU", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 215, 235), 2, cv2.LINE_AA)

        det = compute_hand_detection_from_landmarks(user_lm, (h, w), handedness="Right", confidence=0.98)
        return bg, [det]

    def _on_timer_tick(self) -> None:
        now = time.perf_counter()
        dt = max(now - self._last_tick, 1e-6)
        self._last_tick = now
        inst_fps = 1.0 / dt
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)

        override_dets: Optional[List[HandDetection]] = None
        if self.demo_mode:
            frame_bgr, override_dets = self._build_synthetic_demo_frame()
        else:
            ok, frame_bgr = self.camera.read()
            if not ok or frame_bgr is None:
                return

        self._last_frame_bgr = frame_bgr
        result = self.pipeline.process_frame(
            frame_bgr=frame_bgr,
            reference=self.current_ref,
            alpha=self.alpha_slider.value() / 100.0,
            viz_mode=str(self.viz_combo.currentData()),
            seg_mode=str(self.seg_combo.currentData()),
            show_skeleton=self.skeleton_cb.isChecked(),
            show_joint_labels=self.joint_labels_cb.isChecked(),
            apply_clahe=False,
            auto_mirror_hand=self.auto_hand_cb.isChecked(),
            override_detections=override_dets,
        )
        self._last_result = result
        self._update_display(result, dt)

    def _update_display(self, result: FrameAnalysisResult, dt_sec: float) -> None:
        self.perf_label.setText(f"{self._fps_ema:4.1f} FPS • {result.latency_ms:3.0f}ms")
        self._update_word_progress(result, dt_sec)

        cam_frame = result.display_frame
        if self._completed_word_text:
            remaining = max(0.0, self._completed_word_clear_sec - self._completed_word_elapsed_sec)
            cam_frame = draw_completed_word_banner(
                cam_frame,
                self._completed_word_text,
                reveal_progress=self._completed_word_anim,
                remaining_sec=remaining,
            )

        self.ref_image_label.setPixmap(
            _bgr_to_pixmap(
                result.reference_preview,
                (self.ref_image_label.width(), self.ref_image_label.height()),
            )
        )
        self.cam_image_label.setPixmap(
            _bgr_to_pixmap(
                cam_frame,
                (self.cam_image_label.width(), self.cam_image_label.height()),
            )
        )

        if result.similarity is None:
            self.score_label.setText("Uyum: --/100")
            self.score_label.setStyleSheet("font-size: 20px; font-weight: 700; color: #9BB5C7;")
            for bar in self.metric_bars.values():
                bar.setValue(0)
            for bar in self.finger_bars.values():
                bar.setValue(0)
            self.raw_metrics_label.setText("D: --  •  Açı: --°  •  IoU: --")
            self._update_warning_box([], primary=result.feedback.primary_message, no_hand_reason=result.unreliable_reason)
            return

        sim = result.similarity
        score_int = int(round(sim.total_score))
        self.score_label.setText(f"Uyum: {score_int}/100")
        score_color = "#52E0A1" if score_int >= 70 else ("#F5B74F" if score_int >= 50 else "#F25F5C")
        self.score_label.setStyleSheet(f"font-size: 20px; font-weight: 700; color: {score_color};")

        self.metric_bars["L"].setValue(int(round(sim.landmark_score)))
        self.metric_bars["A"].setValue(int(round(sim.angle_score)))
        self.metric_bars["I"].setValue(int(round(sim.iou_score)))
        self.metric_bars["H"].setValue(int(round(sim.hu_score)))

        self.raw_metrics_label.setText(
            f"D: {sim.normalized_landmark_dist:.2f}  •  Açı: {sim.angle_result.mean_angle_error:.1f}°  •  IoU: {sim.iou:.2f}"
        )

        for fname, bar in self.finger_bars.items():
            val = int(round(result.feedback.finger_scores.get(fname, 0.0)))
            status = result.feedback.finger_statuses.get(fname, "ok")
            bar.setValue(val)
            chunk_color = "#46C993" if status == "ok" else ("#F5B74F" if status == "warn" else "#F25F5C")
            bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {chunk_color}; border-radius: 4px; }}")

        self._update_warning_box(result.feedback.joint_warnings, primary=result.feedback.primary_message, no_hand_reason=None)

    def _update_warning_box(
        self,
        joint_warnings: List[JointWarningDetail],
        primary: str,
        no_hand_reason: Optional[str],
    ) -> None:
        """Update the fixed-height compact WarningBox without altering any widget geometry."""
        if no_hand_reason:
            self._set_warning_box_state("WarningBoxWarn", "#F7CA65", primary, "Elinizi net biçimde kamera kadrajına alın.")
            return

        if not joint_warnings:
            self._set_warning_box_state("WarningBoxOk", "#7EE8B8", primary, "Tüm eklemler referansla uyumlu.")
            return

        top = joint_warnings[0]
        extra = f" (+{len(joint_warnings) - 1} diğer eklem)" if len(joint_warnings) > 1 else ""
        detail_line = f"{top.format_warning_line()}{extra}"
        has_error = any(w.severity == "error" for w in joint_warnings)
        if has_error:
            self._set_warning_box_state("WarningBoxError", "#FF858C", f"⚠ {primary}", detail_line)
        else:
            self._set_warning_box_state("WarningBoxWarn", "#F7CA65", f"⚠ {primary}", detail_line)

    def _set_warning_box_state(self, object_name: str, title_color: str, primary_text: str, detail_text: str) -> None:
        if self.warning_box.objectName() != object_name:
            self.warning_box.setObjectName(object_name)
            style = self.warning_box.style()
            if style is not None:
                style.unpolish(self.warning_box)
                style.polish(self.warning_box)
        self.feedback_label.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {title_color};")
        _set_elided_text(self.feedback_label, primary_text)
        _set_elided_text(self.warning_box_body, detail_text)

    def _show_warning_dialog_now(self) -> None:
        if self._popup_active:
            return
        self._popup_active = True
        try:
            if self._last_result is None or not self._last_result.feedback.joint_warnings:
                QMessageBox.information(
                    self,
                    "Eklem Analizi",
                    f"Aktif işaret: {self.current_ref.display_name}\n\n"
                    "Şu anda düzeltme gerektiren bir eklem uyarısı bulunmuyor.",
                )
                return
            lines = [w.format_warning_line() for w in self._last_result.feedback.joint_warnings]
            QMessageBox.warning(
                self,
                f"Eklem Uyarısı — {self.current_ref.display_name}",
                "Tespit edilen eklem farkları:\n\n" + "\n\n".join(lines),
            )
        finally:
            self._popup_active = False

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _save_current_attempt(self) -> None:
        if self._last_result is None or self._last_result.similarity is None:
            QMessageBox.information(self, "Kayıt", "Kaydedilecek geçerli bir ölçüm bulunmuyor.")
            return
        sim = self._last_result.similarity
        self.database.log_attempt(
            sign_id=self.current_ref.sign_id,
            total_score=sim.total_score,
            landmark_score=sim.landmark_score,
            angle_score=sim.angle_score,
            iou_score=sim.iou_score,
            hu_score=sim.hu_score,
            primary_feedback=self._last_result.feedback.primary_message,
        )
        self._refresh_history_table()

    def _record_webcam_reference(self) -> None:
        if (
            self._last_frame_bgr is None
            or self._last_result is None
            or not self._last_result.reliable
            or self._last_result.detection is None
            or self._last_result.user_mask is None
        ):
            QMessageBox.warning(self, "Referans Kaydı", "Referans kaydetmek için elinizin net algılanması gerekir.")
            return

        sign_id = self.new_ref_id_input.text().strip() or f"{self.current_ref.sign_id}_CAM"
        display_name = self.new_ref_name_input.text().strip() or sign_id
        desc = self.new_ref_desc_input.text().strip() or "Web kamerası ile kaydedilen referans."

        saved = self.ref_manager.save_webcam_reference(
            sign_id=sign_id,
            display_name=display_name,
            description_tr=desc,
            frame_bgr=self._last_frame_bgr,
            mask=self._last_result.user_mask,
            landmarks_px=self._last_result.detection.landmarks_px,
            handedness=self._last_result.detection.handedness,
        )
        self.references = self.ref_manager.load_all()
        self._populate_reference_combo(select_id=saved.sign_id)
        QMessageBox.information(self, "Kaydedildi", f"'{saved.display_name}' kaydedildi.")

    def _record_dataset_sample(self, is_correct: bool) -> None:
        if (
            self._last_frame_bgr is None
            or self._last_result is None
            or not self._last_result.reliable
            or self._last_result.detection is None
            or self._last_result.user_mask is None
        ):
            QMessageBox.warning(self, "Veri Kaydı", "Örnek kaydetmek için elinizin net algılanması gerekir.")
            return

        path = self.ref_manager.save_dataset_sample(
            sign_id=self.current_ref.sign_id,
            participant_id=self.participant_input.text().strip() or "P01",
            is_correct=is_correct,
            error_type=self.error_type_combo.currentText(),
            condition=self.condition_combo.currentText(),
            frame_bgr=self._last_frame_bgr,
            landmarks_px=self._last_result.detection.landmarks_px,
            mask=self._last_result.user_mask,
            split=self.split_combo.currentText(),
        )
        kind = "Doğru" if is_correct else "Hatalı"
        _set_elided_text(self.dataset_status_label, f"Kaydedildi ({kind}): {path.name}")

    def _refresh_history_table(self) -> None:
        rows = self.database.get_recent_attempts(limit=40)
        self.history_table.setRowCount(len(rows))
        for r_idx, attempt in enumerate(rows):
            self.history_table.setItem(r_idx, 0, QTableWidgetItem(attempt.timestamp.split(" ")[-1]))
            self.history_table.setItem(r_idx, 1, QTableWidgetItem(attempt.sign_id))
            self.history_table.setItem(r_idx, 2, QTableWidgetItem(f"{attempt.total_score:.1f}"))
            self.history_table.setItem(r_idx, 3, QTableWidgetItem(attempt.primary_feedback))

    def closeEvent(self, event) -> None:  # noqa: N802
        self.timer.stop()
        self.camera.release()
        self.pipeline.close()
        super().closeEvent(event)
