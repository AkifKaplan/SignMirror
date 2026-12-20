"""PyQt6 desktop interface for SignMirror — New Year Winter Edition.

Visual direction follows unslop by Damir Sokolovsky (@heydamir, CC BY 4.0):
  - Warm Dark neutral ramp (#12110F / #161513 / #1C1A18 / #262421), quiet 8% hairlines
  - Single winter crimson accent (#B93836), toned semantic colors, zero emojis, zero glows
  - Strict 4px spacing grid, nested radii, fixed-height warning strip (0px layout shift)
  - Real-time Santa hat tracked onto the learner's head as the bright seasonal moment
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPen, QPixmap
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
from ui.motion_demo_panel import MotionDemoPanel
from modules.database import PracticeDatabase
from modules.feedback import JointWarningDetail
from modules.hand_tracking import (
    FINGER_NAMES_TR,
    HandDetection,
    compute_hand_detection_from_landmarks,
)
from modules.overlay import draw_completed_word_banner, draw_reference_skeleton
from modules.pipeline import FrameAnalysisResult, SignMirrorPipeline
from modules.user_templates import (
    UserTemplateStore,
    build_discriminator,
    build_pose_matcher,
    build_user_variants,
)
from modules.reference_manager import (
    TURKISH_UPPER_MAP,
    ReferenceManager,
    ReferenceSign,
    normalize_turkish_word,
    render_template_hand_image,
)

# Warm Dark ramp (unslop tokens) + single restrained winter crimson accent (#B93836)
WINTER_UNSLOP_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #161513;
    color: #EFE9DE;
    font-family: "Segoe UI", "DejaVu Sans", sans-serif;
    font-size: 13px;
    font-weight: 400;
}
QFrame#Card {
    background-color: #1C1A18;
    border: 1px solid #2C2925;
    border-radius: 12px;
}
QFrame#WordBar {
    background-color: #1C1A18;
    border: 1px solid #2C2925;
    border-radius: 12px;
}
QFrame#WarningBoxOk {
    background-color: #1C1A18;
    border: 1px solid #2C2925;
    border-left: 3px solid #4CC38A;
    border-radius: 10px;
}
QFrame#WarningBoxWarn {
    background-color: #211D17;
    border: 1px solid #352E22;
    border-left: 3px solid #D9A441;
    border-radius: 10px;
}
QFrame#WarningBoxError {
    background-color: #241919;
    border: 1px solid #3D2525;
    border-left: 3px solid #E5484D;
    border-radius: 10px;
}
QLabel#Wordmark {
    font-size: 17px;
    font-weight: 600;
    color: #EFE9DE;
}
QLabel#SeasonStamp {
    font-family: "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 12px;
    color: #8A847A;
}
QLabel#CardHeader {
    font-size: 13px;
    font-weight: 500;
    color: #AAA398;
}
QLabel#MetaMuted {
    font-family: "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 11px;
    color: #8A847A;
}
QLabel#ScoreValue {
    font-family: "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 20px;
    font-weight: 600;
    color: #4CC38A;
}
QLabel#FeedbackPrimary {
    font-size: 13px;
    font-weight: 500;
    color: #EFE9DE;
}
QGroupBox {
    background-color: #1C1A18;
    border: 1px solid #2C2925;
    border-radius: 10px;
    margin-top: 12px;
    padding: 12px 12px 10px 12px;
    font-weight: 500;
    color: #AAA398;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QComboBox, QLineEdit {
    background-color: #262421;
    border: 1px solid #34302B;
    border-radius: 8px;
    padding: 4px 10px;
    color: #EFE9DE;
    min-height: 22px;
}
QComboBox:focus, QLineEdit:focus {
    border: 1px solid #B93836;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #1C1A18;
    border: 1px solid #34302B;
    selection-background-color: #2E2B27;
    color: #EFE9DE;
}
QPushButton {
    background-color: #262421;
    border: 1px solid #35312C;
    border-radius: 8px;
    padding: 5px 12px;
    color: #EFE9DE;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #302D29;
}
QPushButton:pressed {
    background-color: #201E1B;
}
QPushButton:disabled {
    color: #6B655D;
    background-color: #1C1A18;
    border-color: #262421;
}
QPushButton#PrimaryBtn {
    background-color: #EFE9DE;
    border: 1px solid #EFE9DE;
    color: #161513;
    font-weight: 600;
}
QPushButton#PrimaryBtn:hover {
    background-color: #F7F3EB;
}
QPushButton#AccentBtn {
    background-color: #B93836;
    border: 1px solid #C84542;
    color: #EFE9DE;
    font-weight: 500;
}
QPushButton#AccentBtn:hover {
    background-color: #C94340;
}
QPushButton#DangerBtn {
    background-color: #3A1F1F;
    border: 1px solid #592C2C;
    color: #EFE9DE;
}
QPushButton#DangerBtn:hover {
    background-color: #4D2727;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #2C2925;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #B93836;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #EFE9DE;
    border: 1px solid #35312C;
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QCheckBox {
    color: #AAA398;
    spacing: 6px;
}
QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border-radius: 4px;
    border: 1px solid #403B35;
    background: #262421;
}
QCheckBox::indicator:checked {
    background: #B93836;
    border-color: #C84542;
}
QProgressBar {
    background-color: #12110F;
    border: 1px solid #2C2925;
    border-radius: 5px;
    text-align: center;
    height: 16px;
    color: #EFE9DE;
    font-family: "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 11px;
}
QProgressBar::chunk {
    background-color: #4CC38A;
    border-radius: 4px;
}
QTabWidget::pane {
    border: 1px solid #2C2925;
    border-radius: 10px;
    background-color: #161513;
}
QTabBar::tab {
    background-color: transparent;
    color: #8A847A;
    padding: 6px 12px;
    border: none;
    border-bottom: 2px solid transparent;
    margin-right: 4px;
    font-weight: 500;
}
QTabBar::tab:selected {
    color: #EFE9DE;
    border-bottom: 2px solid #B93836;
}
QTableWidget {
    background-color: #12110F;
    alternate-background-color: #191715;
    gridline-color: #262421;
    border: 1px solid #2C2925;
    border-radius: 6px;
}
QHeaderView::section {
    background-color: #1C1A18;
    color: #AAA398;
    padding: 6px;
    border: none;
    border-bottom: 1px solid #2C2925;
    font-weight: 500;
}
"""


class WinterStarMark(QWidget):
    """Flat 1.5px vector 6-point winter star mark — restrained seasonal signature detail."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(20, 20)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor("#C84340"))
        pen.setWidthF(1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)

        cx, cy, r = 10.0, 10.0, 7.0
        for deg in (0, 60, 120):
            rad = math.radians(deg)
            dx, dy = math.cos(rad) * r, math.sin(rad) * r
            painter.drawLine(int(round(cx - dx)), int(round(cy - dy)), int(round(cx + dx)), int(round(cy + dy)))
        # Tiny center pin in warm parchment
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#EFE9DE"))
        painter.drawEllipse(8, 8, 4, 4)


def _bgr_to_pixmap(frame_bgr: np.ndarray, target_size: tuple[int, int]) -> QPixmap:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    pixmap = QPixmap.fromImage(qimg)
    tw, th = max(target_size[0], 100), max(target_size[1], 100)
    return pixmap.scaled(
        tw,
        th,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def _set_elided_text(label: QLabel, text: str) -> None:
    label.setToolTip(text)
    max_w = max(label.width() - 8, 120)
    elided = QFontMetrics(label.font()).elidedText(text, Qt.TextElideMode.ElideRight, max_w)
    label.setText(elided)


class SignMirrorMainWindow(QMainWindow):
    """Unslop-crafted Winter/New Year desktop GUI for SignMirror."""

    def __init__(
        self,
        project_root: Path,
        camera_index: int = 0,
        start_in_demo: bool = False,
    ) -> None:
        super().__init__()
        self.project_root = Path(project_root)
        self.camera_index = camera_index

        self.setWindowTitle("SignMirror · Aralık 2026")
        self.resize(1340, 820)
        self.setStyleSheet(WINTER_UNSLOP_STYLESHEET)

        # Core services
        self.ref_manager = ReferenceManager(self.project_root / "dataset")
        self.references: List[ReferenceSign] = self.ref_manager.ensure_starter_references()
        self.current_ref: ReferenceSign = self.references[0]

        self.pipeline = SignMirrorPipeline()
        self.database = PracticeDatabase(self.project_root / "results" / "signmirror_history.db")
        self.camera = CameraCapture(source=self.camera_index, width=640, height=480, mirror=True)
        self.user_templates = UserTemplateStore(self.project_root / "dataset" / "user_templates.json")
        self._rebuild_letter_models()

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
        self._hold_target_sec: float = 0.50
        self._score_ema: Optional[float] = None   # titreşimi bastırmak için yumuşatılmış skor
        self._no_hand_sec: float = 0.0             # elin kısa süreli kaybolma toleransı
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
    # UI Construction (4px spacing grid, warm dark ramp, 0px shift)
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        workspace = QTabWidget(self)
        self.setCentralWidget(workspace)
        central = QWidget(workspace)
        workspace.addTab(central, "Pratik")
        self.motion_demo_panel = MotionDemoPanel(self.camera, self.project_root)
        workspace.addTab(self.motion_demo_panel, "Hareket Demosu")
        workspace.currentChanged.connect(self._on_workspace_changed)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(16, 12, 16, 12)
        root_layout.setSpacing(12)

        # 1. Quiet Header Bar (fixed 36px)
        header_bar = QWidget()
        header_bar.setFixedHeight(36)
        header = QHBoxLayout(header_bar)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        header.addWidget(WinterStarMark())
        title = QLabel("SignMirror")
        title.setObjectName("Wordmark")
        header.addWidget(title)

        season = QLabel("Aralık 2026")
        season.setObjectName("SeasonStamp")
        header.addWidget(season)
        header.addStretch(1)

        sign_lbl = QLabel("İşaret")
        sign_lbl.setStyleSheet("color: #8A847A;")
        header.addWidget(sign_lbl)

        self.sign_combo = QComboBox()
        self.sign_combo.setMinimumWidth(192)
        self.sign_combo.currentIndexChanged.connect(self._on_sign_changed)
        header.addWidget(self.sign_combo)

        self.camera_btn = QPushButton("Kamerayı başlat")
        self.camera_btn.setObjectName("PrimaryBtn")
        self.camera_btn.clicked.connect(self._toggle_camera)
        header.addWidget(self.camera_btn)

        self.demo_btn = QPushButton("Demo")
        self.demo_btn.clicked.connect(self._toggle_demo_mode)
        header.addWidget(self.demo_btn)

        self.perf_label = QLabel("-- FPS")
        self.perf_label.setObjectName("MetaMuted")
        self.perf_label.setFixedWidth(112)
        self.perf_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.perf_label)
        root_layout.addWidget(header_bar)

        # 2. Compact Word Practice Bar (fixed 80px)
        word_bar = QFrame()
        word_bar.setObjectName("WordBar")
        word_bar.setFixedHeight(80)
        word_layout = QVBoxLayout(word_bar)
        word_layout.setContentsMargins(12, 8, 12, 8)
        word_layout.setSpacing(8)

        word_input_row = QHBoxLayout()
        word_input_row.setSpacing(8)
        lbl_word = QLabel("Kelime")
        lbl_word.setStyleSheet("color: #AAA398; font-weight: 500;")
        word_input_row.addWidget(lbl_word)

        self.word_input = QLineEdit()
        self.word_input.setPlaceholderText("Kelime yazın")
        self.word_input.returnPressed.connect(self._on_start_word_clicked)
        word_input_row.addWidget(self.word_input, stretch=1)

        self.start_word_btn = QPushButton("Başla")
        self.start_word_btn.setObjectName("AccentBtn")
        self.start_word_btn.clicked.connect(self._on_start_word_clicked)
        word_input_row.addWidget(self.start_word_btn)

        self.prev_letter_btn = QPushButton("Önceki")
        self.prev_letter_btn.setEnabled(False)
        self.prev_letter_btn.clicked.connect(self._prev_word_letter)
        word_input_row.addWidget(self.prev_letter_btn)

        self.next_letter_btn = QPushButton("Sonraki")
        self.next_letter_btn.setEnabled(False)
        self.next_letter_btn.clicked.connect(self._next_word_letter)
        word_input_row.addWidget(self.next_letter_btn)

        self.clear_word_btn = QPushButton("Temizle")
        self.clear_word_btn.setEnabled(False)
        self.clear_word_btn.clicked.connect(self._clear_word_practice)
        word_input_row.addWidget(self.clear_word_btn)

        self.auto_advance_cb = QCheckBox("Otomatik (%70)")
        self.auto_advance_cb.setChecked(True)
        self.auto_advance_cb.setToolTip("Uyum %70 üstüne çıkınca sıradaki harfe geçer")
        word_input_row.addWidget(self.auto_advance_cb)
        word_layout.addLayout(word_input_row)

        stepper_row = QHBoxLayout()
        stepper_row.setSpacing(8)
        self.word_status_label = QLabel("Kelime yazıp Başla seçin")
        self.word_status_label.setFixedHeight(24)
        self.word_status_label.setStyleSheet("color: #8A847A; font-size: 12px;")
        stepper_row.addWidget(self.word_status_label)

        self.chips_container = QWidget()
        self.chips_container.setFixedHeight(24)
        self.chips_layout = QHBoxLayout(self.chips_container)
        self.chips_layout.setContentsMargins(4, 0, 4, 0)
        self.chips_layout.setSpacing(4)
        stepper_row.addWidget(self.chips_container, stretch=1)

        self.hold_progress_bar = QProgressBar()
        self.hold_progress_bar.setRange(0, 100)
        self.hold_progress_bar.setValue(0)
        self.hold_progress_bar.setFixedSize(120, 16)
        self.hold_progress_bar.setFormat("%v%")
        self.hold_progress_bar.setVisible(False)
        stepper_row.addWidget(self.hold_progress_bar)
        word_layout.addLayout(stepper_row)

        root_layout.addWidget(word_bar)

        # 3. Main Workspace Splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter, stretch=1)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(12)

        video_row = QHBoxLayout()
        video_row.setSpacing(12)

        # Reference Card (12px outer radius, 12px pad -> 6px inner well)
        ref_card = QFrame()
        ref_card.setObjectName("Card")
        ref_card_layout = QVBoxLayout(ref_card)
        ref_card_layout.setContentsMargins(12, 10, 12, 10)
        ref_card_layout.setSpacing(8)

        ref_hdr_row = QHBoxLayout()
        ref_hdr = QLabel("Referans")
        ref_hdr.setObjectName("CardHeader")
        self.ref_source_badge = QLabel("Stüdyo fotoğrafı")
        self.ref_source_badge.setObjectName("MetaMuted")
        ref_hdr_row.addWidget(ref_hdr)
        ref_hdr_row.addStretch(1)
        ref_hdr_row.addWidget(self.ref_source_badge)
        ref_card_layout.addLayout(ref_hdr_row)

        self.ref_image_label = QLabel("Referans yükleniyor")
        self.ref_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ref_image_label.setMinimumSize(340, 296)
        self.ref_image_label.setStyleSheet("background-color: #12110F; border-radius: 6px;")
        ref_card_layout.addWidget(self.ref_image_label, stretch=1)

        self.ref_desc_label = QLabel("")
        self.ref_desc_label.setFixedHeight(18)
        self.ref_desc_label.setStyleSheet("color: #AAA398; font-size: 12px;")
        ref_card_layout.addWidget(self.ref_desc_label)

        legend = QLabel(
            "<span style='color:#D9B35F;'>●</span> Başp. &nbsp;"
            "<span style='color:#58BFD6;'>●</span> İşaret &nbsp;"
            "<span style='color:#69C98A;'>●</span> Orta &nbsp;"
            "<span style='color:#C08AD6;'>●</span> Yüzük &nbsp;"
            "<span style='color:#DF8A6B;'>●</span> Serçe"
        )
        legend.setFixedHeight(16)
        legend.setStyleSheet("font-size: 11px; color: #8A847A;")
        ref_card_layout.addWidget(legend)
        video_row.addWidget(ref_card, stretch=1)

        # Live Camera + Santa Hat + Overlay Card
        cam_card = QFrame()
        cam_card.setObjectName("Card")
        cam_card_layout = QVBoxLayout(cam_card)
        cam_card_layout.setContentsMargins(12, 10, 12, 10)
        cam_card_layout.setSpacing(8)

        cam_hdr_row = QHBoxLayout()
        cam_hdr = QLabel("Kamera ve bindirme")
        cam_hdr.setObjectName("CardHeader")
        self.tracker_status_label = QLabel(f"Takip · {self.pipeline.tracker.backend}")
        self.tracker_status_label.setObjectName("MetaMuted")
        cam_hdr_row.addWidget(cam_hdr)
        cam_hdr_row.addStretch(1)
        cam_hdr_row.addWidget(self.tracker_status_label)
        cam_card_layout.addLayout(cam_hdr_row)

        self.cam_image_label = QLabel("Kamera bekleniyor")
        self.cam_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cam_image_label.setMinimumSize(340, 296)
        self.cam_image_label.setStyleSheet("background-color: #12110F; border-radius: 6px;")
        cam_card_layout.addWidget(self.cam_image_label, stretch=1)

        self.cam_meta_label = QLabel("Opaklık %55 · Kırmızı halka hatalı eklemi gösterir")
        self.cam_meta_label.setFixedHeight(42)
        self.cam_meta_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.cam_meta_label.setStyleSheet("color: #8A847A; font-size: 11px;")
        cam_card_layout.addWidget(self.cam_meta_label)
        video_row.addWidget(cam_card, stretch=1)

        left_layout.addLayout(video_row, stretch=1)

        # 4. Fixed-Height Compact Score & Warning Strip (64px — zero layout shift)
        self.warning_box = QFrame()
        self.warning_box.setObjectName("WarningBoxOk")
        self.warning_box.setFixedHeight(64)
        wb_row = QHBoxLayout(self.warning_box)
        wb_row.setContentsMargins(16, 8, 12, 8)
        wb_row.setSpacing(12)

        self.score_label = QLabel("-- / 100")
        self.score_label.setObjectName("ScoreValue")
        self.score_label.setFixedWidth(104)
        wb_row.addWidget(self.score_label)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: #2C2925;")
        wb_row.addWidget(sep)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        self.feedback_label = QLabel("Elinizi kamera karşısına getirin")
        self.feedback_label.setObjectName("FeedbackPrimary")
        self.feedback_label.setFixedHeight(20)
        text_col.addWidget(self.feedback_label)

        self.warning_box_body = QLabel("Eklem farkları burada tek satırda görünür")
        self.warning_box_body.setFixedHeight(18)
        self.warning_box_body.setStyleSheet("color: #8A847A; font-size: 12px;")
        text_col.addWidget(self.warning_box_body)
        wb_row.addLayout(text_col, stretch=1)

        self.show_popup_btn = QPushButton("Detay")
        self.show_popup_btn.setFixedHeight(32)
        self.show_popup_btn.clicked.connect(self._show_warning_dialog_now)
        wb_row.addWidget(self.show_popup_btn)

        self.save_attempt_btn = QPushButton("Kaydet")
        self.save_attempt_btn.setFixedHeight(32)
        self.save_attempt_btn.clicked.connect(self._save_current_attempt)
        wb_row.addWidget(self.save_attempt_btn)

        left_layout.addWidget(self.warning_box)
        splitter.addWidget(left_widget)

        # RIGHT SIDE (Quiet 320px sidebar)
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(316)
        self.tabs.setMaximumWidth(368)
        from ui.tutorial_panel import TutorialPanel

        self.tutorial_panel = TutorialPanel(self)
        self.tabs.addTab(self.tutorial_panel, "Öğretici")
        self.tabs.addTab(self._build_analysis_tab(), "Analiz")
        self.tabs.addTab(self._build_dataset_tab(), "Kayıt")
        self.tabs.addTab(self._build_history_tab(), "Geçmiş")
        splitter.addWidget(self.tabs)
        splitter.setSizes([980, 328])

    def _build_analysis_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        ctrl_group = QGroupBox("Ayarlar")
        ctrl_v = QVBoxLayout(ctrl_group)
        ctrl_v.setSpacing(8)

        ctrl_form = QFormLayout()
        ctrl_form.setSpacing(8)

        alpha_row = QHBoxLayout()
        alpha_row.setSpacing(8)
        self.alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setRange(0, 100)
        self.alpha_slider.setValue(55)
        self.alpha_slider.valueChanged.connect(self._on_alpha_changed)
        self.alpha_value_label = QLabel("%55")
        self.alpha_value_label.setObjectName("MetaMuted")
        self.alpha_value_label.setFixedWidth(32)
        alpha_row.addWidget(self.alpha_slider)
        alpha_row.addWidget(self.alpha_value_label)
        ctrl_form.addRow("Opaklık", alpha_row)

        self.viz_combo = QComboBox()
        self.viz_combo.addItem("Bindirme", "overlay")
        self.viz_combo.addItem("Maske IoU", "mask_iou")
        self.viz_combo.addItem("Canny kenarlar", "canny")
        self.viz_combo.addItem("Kontur ve zarf", "contours")
        self.viz_combo.addItem("Optical Flow", "optical_flow")
        ctrl_form.addRow("Görünüm", self.viz_combo)

        self.seg_combo = QComboBox()
        self.seg_combo.addItem("Hibrit", "hybrid")
        self.seg_combo.addItem("GrabCut", "grabcut")
        self.seg_combo.addItem("Arka plan (MOG2)", "bg_sub")
        self.seg_combo.addItem("Landmark maske", "landmark")
        ctrl_form.addRow("Segment", self.seg_combo)
        ctrl_v.addLayout(ctrl_form)

        # Clean aligned 2-column checkbox grid
        cb_grid = QGridLayout()
        cb_grid.setSpacing(6)
        self.santa_hat_cb = QCheckBox("Yılbaşı şapkası")
        self.santa_hat_cb.setChecked(True)
        self.skeleton_cb = QCheckBox("İskelet")
        self.skeleton_cb.setChecked(True)
        self.mirror_cb = QCheckBox("Ayna modu")
        self.mirror_cb.setChecked(True)
        self.mirror_cb.toggled.connect(self._on_mirror_toggled)
        self.auto_hand_cb = QCheckBox("Oto el yönü")
        self.auto_hand_cb.setChecked(True)
        self.joint_labels_cb = QCheckBox("Uç etiketleri")
        self.joint_labels_cb.setChecked(False)
        self.joint_labels_cb.toggled.connect(lambda _: self._render_static_reference_preview())

        cb_grid.addWidget(self.santa_hat_cb, 0, 0)
        cb_grid.addWidget(self.skeleton_cb, 0, 1)
        cb_grid.addWidget(self.mirror_cb, 1, 0)
        cb_grid.addWidget(self.auto_hand_cb, 1, 1)
        cb_grid.addWidget(self.joint_labels_cb, 2, 0)
        self.discriminator_cb = QCheckBox("Benzer harf kontrolü")
        self.discriminator_cb.setChecked(True)
        self.discriminator_cb.setToolTip(
            "Eliniz çoğaltılmış MediaPipe şablon bankasıyla tüm harflere karşı karşılaştırılır.\n"
            "Başka bir harfe (ör. S yerine N) daha çok benziyorsa puan %60 ile sınırlanır;\n"
            "K/G gibi el-tersi/yan profil harflerinde 2B skor düşükse banka poz puanı kullanılır."
        )
        self.discriminator_cb.toggled.connect(self._on_discriminator_toggled)
        cb_grid.addWidget(self.discriminator_cb, 2, 1)
        ctrl_v.addLayout(cb_grid)
        layout.addWidget(ctrl_group)

        # Metric breakdown (L, A, I, H) — muted neutral ramp with single green fill
        metrics_group = QGroupBox("Geometrik metrikler")
        metrics_grid = QGridLayout(metrics_group)
        metrics_grid.setSpacing(6)
        self.metric_bars: Dict[str, QProgressBar] = {}
        for row_idx, (key, label_text) in enumerate([
            ("L", "Landmark (35%)"),
            ("A", "Açı ve yön (30%)"),
            ("I", "Silüet IoU (25%)"),
            ("H", "Hu şekil (10%)"),
        ]):
            lbl = QLabel(label_text)
            lbl.setStyleSheet("color: #AAA398; font-size: 12px;")
            metrics_grid.addWidget(lbl, row_idx, 0)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFormat("%v")
            self.metric_bars[key] = bar
            metrics_grid.addWidget(bar, row_idx, 1)

        self.raw_metrics_label = QLabel("D -- · Açı --° · IoU --")
        self.raw_metrics_label.setObjectName("MetaMuted")
        self.raw_metrics_label.setFixedHeight(16)
        metrics_grid.addWidget(self.raw_metrics_label, 4, 0, 1, 2)
        layout.addWidget(metrics_group)

        # Per-finger alignment
        fingers_group = QGroupBox("Parmak uyumu")
        fingers_grid = QGridLayout(fingers_group)
        fingers_grid.setSpacing(6)
        self.finger_bars: Dict[str, QProgressBar] = {}
        for row_idx, fname in enumerate(("thumb", "index", "middle", "ring", "pinky")):
            lbl = QLabel(FINGER_NAMES_TR[fname])
            lbl.setStyleSheet("color: #AAA398; font-size: 12px;")
            fingers_grid.addWidget(lbl, row_idx, 0)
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
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        ref_box = QGroupBox("Kameradan referans")
        ref_form = QFormLayout(ref_box)
        ref_form.setSpacing(8)

        self.new_ref_id_input = QLineEdit()
        self.new_ref_id_input.setPlaceholderText("SIGN_K")
        ref_form.addRow("Kod", self.new_ref_id_input)

        self.new_ref_name_input = QLineEdit()
        self.new_ref_name_input.setPlaceholderText("Harf K")
        ref_form.addRow("Ad", self.new_ref_name_input)

        self.new_ref_desc_input = QLineEdit()
        self.new_ref_desc_input.setPlaceholderText("Kısa açıklama")
        ref_form.addRow("Not", self.new_ref_desc_input)

        self.record_ref_btn = QPushButton("Pozu kaydet")
        self.record_ref_btn.clicked.connect(self._record_webcam_reference)
        ref_form.addRow("", self.record_ref_btn)
        layout.addWidget(ref_box)

        ds_box = QGroupBox("Deney verisi")
        ds_form = QFormLayout(ds_box)
        ds_form.setSpacing(8)

        self.participant_input = QLineEdit("P01")
        ds_form.addRow("Katılımcı", self.participant_input)

        self.condition_combo = QComboBox()
        self.condition_combo.addItems(["normal_light", "low_light", "cluttered_bg", "far_distance"])
        ds_form.addRow("Koşul", self.condition_combo)

        self.error_type_combo = QComboBox()
        self.error_type_combo.addItems(["wrong_finger", "insufficient_bend", "wrong_orientation", "occlusion"])
        ds_form.addRow("Hata", self.error_type_combo)

        self.split_combo = QComboBox()
        self.split_combo.addItems(["val", "test"])
        ds_form.addRow("Bölüm", self.split_combo)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        save_correct_btn = QPushButton("Doğru")
        save_correct_btn.clicked.connect(lambda: self._record_dataset_sample(is_correct=True))
        save_incorrect_btn = QPushButton("Hatalı")
        save_incorrect_btn.setObjectName("DangerBtn")
        save_incorrect_btn.clicked.connect(lambda: self._record_dataset_sample(is_correct=False))
        btn_row.addWidget(save_correct_btn)
        btn_row.addWidget(save_incorrect_btn)
        ds_form.addRow("", btn_row)

        self.dataset_status_label = QLabel("dataset/annotations.csv")
        self.dataset_status_label.setObjectName("MetaMuted")
        self.dataset_status_label.setFixedHeight(20)
        ds_form.addRow("", self.dataset_status_label)
        layout.addWidget(ds_box)

        layout.addStretch(1)
        return tab

    def _build_history_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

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
        refresh_btn.clicked.connect(self._refresh_history_table)
        layout.addWidget(refresh_btn)
        return tab

    def _rebuild_letter_models(self) -> None:
        """Benzer harf ayırıcıyı ve kişisel harf varyantlarını (yeniden) kur."""
        self._discriminator = build_discriminator(self.references, self.user_templates)
        self._pose_matcher = build_pose_matcher(
            self.references, self.project_root / "models" / "hand_landmarker.task", self.user_templates
        )
        self.pipeline.user_variants = build_user_variants(self.references, self.user_templates)
        enabled = getattr(self, "discriminator_cb", None)
        self._on_discriminator_toggled(enabled is None or enabled.isChecked())

    def _on_discriminator_toggled(self, checked: bool) -> None:
        self.pipeline.discriminator = self._discriminator if checked else None
        self.pipeline.pose_matcher = self._pose_matcher if checked else None

    def record_user_template(self) -> tuple[bool, str]:
        """Kameradaki mevcut el pozunu aktif harf için kişisel şablon olarak kaydet."""
        res = self._last_result
        if res is None or not res.reliable or res.detection is None:
            return False, "Elinizin net algılanması gerekiyor — elinizi kadraja alın."
        sid = self.current_ref.sign_id
        n = self.user_templates.add(sid, res.detection.landmarks_px, res.detection.landmarks_world)
        self._rebuild_letter_models()
        return True, f"{sid.replace('SIGN_', '')} için kişisel poz kaydedildi ({n}/5)."

    def clear_user_templates(self, sign_id: Optional[str] = None) -> None:
        self.user_templates.clear(sign_id)
        self._rebuild_letter_models()

    # ------------------------------------------------------------------
    # Word-by-Letter Practice Controls
    # ------------------------------------------------------------------
    def _on_start_word_clicked(self) -> None:
        """Kullanıcının kendi yazdığı kelimeyle serbest pratik (öğretici sorusundan bağımsız)."""
        if hasattr(self, "tutorial_panel"):
            self.tutorial_panel.detach_for_free_practice()
        self._start_word_practice()
        self._render_static_reference_preview()

    def _start_word_practice(self) -> None:
        raw_text = self.word_input.text()
        letters = normalize_turkish_word(raw_text)
        if not letters:
            QMessageBox.warning(
                self,
                "Kelime pratiği",
                "Türkçe veya İngilizce harf (A–Z, Ç, Ğ, İ, Ö, Ş, Ü) içeren bir kelime yazın",
            )
            return

        self.word_letters = letters
        self.word_index = 0
        self.word_completed_indices.clear()
        self._completed_word_text = None
        self._completed_word_anim = 0.0
        self._completed_word_elapsed_sec = 0.0
        self._hold_elapsed_sec = 0.0
        self._score_ema = None
        self._no_hand_sec = 0.0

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
        self._score_ema = None
        self._no_hand_sec = 0.0
        self.word_input.clear()
        self.prev_letter_btn.setEnabled(False)
        self.next_letter_btn.setEnabled(False)
        self.clear_word_btn.setEnabled(False)
        self.hold_progress_bar.setVisible(False)
        self.hold_progress_bar.setValue(0)
        self._rebuild_letter_chips()
        self.word_status_label.setText("Kelime yazıp Başla seçin")
        if hasattr(self, "tutorial_panel"):
            self.tutorial_panel.on_word_practice_cleared()
            self._render_static_reference_preview()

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
                btn.setText(ch)
                btn.setStyleSheet(
                    "background-color: #B93836; border: 1px solid #D45450; "
                    "color: #EFE9DE; font-weight: 600; border-radius: 6px; padding: 1px 8px; font-size: 12px;"
                )
            elif idx in self.word_completed_indices:
                btn.setText(ch)
                btn.setStyleSheet(
                    "background-color: #1F342A; border: 1px solid #35664E; "
                    "color: #4CC38A; font-weight: 500; border-radius: 6px; padding: 1px 8px; font-size: 12px;"
                )
            else:
                btn.setText(ch)
                btn.setStyleSheet(
                    "background-color: #262421; border: 1px solid #34302B; "
                    "color: #AAA398; font-weight: 400; border-radius: 6px; padding: 1px 8px; font-size: 12px;"
                )

    def _select_word_letter(self, index: int) -> None:
        if not self.word_letters:
            return
        index = max(0, min(index, len(self.word_letters) - 1))
        self.word_index = index
        self._hold_elapsed_sec = 0.0
        self._score_ema = None
        self._no_hand_sec = 0.0
        self.hold_progress_bar.setValue(0)

        ch = self.word_letters[index]
        ref = self.ref_manager.get_reference_for_char(ch)
        if ref is not None:
            self._select_reference_by_id(ref.sign_id)

        self.word_status_label.setText(f"Harf {index + 1}/{len(self.word_letters)} · {ch}")
        self._refresh_letter_chip_styles()
        if hasattr(self, "tutorial_panel"):
            self.tutorial_panel.on_letter_changed(index)
            self._render_static_reference_preview()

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

        # Kare başına skor 68–76 arasında oynar; ham skorla karar vermek geçişi saniyelerce
        # geciktiriyordu. Yumuşatılmış skor kullanılır, eşik altına düşüşte birikim yavaş azalır,
        # elin bir anlık kaybolması (güvenilmez kare) birikimi silmez.
        dt = min(dt_sec, 0.2)
        if result.similarity is not None:
            self._no_hand_sec = 0.0
            raw = result.similarity.total_score
            self._score_ema = raw if self._score_ema is None else 0.6 * self._score_ema + 0.4 * raw
            if self._score_ema >= self.word_pass_threshold - 0.5:
                self._hold_elapsed_sec += dt
            else:
                self._hold_elapsed_sec = max(0.0, self._hold_elapsed_sec - dt * 0.5)
        else:
            self._no_hand_sec += dt
            if self._no_hand_sec > 0.6:
                self._score_ema = None
                self._hold_elapsed_sec = max(0.0, self._hold_elapsed_sec - dt)

        pct = int(min(100.0, (self._hold_elapsed_sec / self._hold_target_sec) * 100.0))
        self.hold_progress_bar.setValue(pct)

        if self._hold_elapsed_sec >= self._hold_target_sec:
            self.word_completed_indices.add(self.word_index)
            self._hold_elapsed_sec = 0.0
            self._score_ema = None
            self._no_hand_sec = 0.0
            self.hold_progress_bar.setValue(0)

            if self.word_index + 1 < len(self.word_letters):
                self._select_word_letter(self.word_index + 1)
            else:
                self._refresh_letter_chip_styles()
                word_str = (
                    self.word_input.text().strip().translate(TURKISH_UPPER_MAP).upper()
                    or "".join(self.word_letters)
                )
                self._completed_word_text = word_str
                self._completed_word_anim = 0.15
                self._completed_word_elapsed_sec = 0.0
                self.hold_progress_bar.setValue(100)
                self.word_status_label.setText(f"{word_str} tamamlandı · 5 sn")
                if hasattr(self, "tutorial_panel"):
                    self.tutorial_panel.on_word_completed()
                    self._render_static_reference_preview()

    # ------------------------------------------------------------------
    # Reference & Camera Controls
    # ------------------------------------------------------------------
    def _populate_reference_combo(self, select_id: Optional[str] = None) -> None:
        self.sign_combo.blockSignals(True)
        self.sign_combo.clear()
        target_idx = 0
        for idx, ref in enumerate(self.references):
            self.sign_combo.addItem(ref.display_name, ref.sign_id)
            if select_id and ref.sign_id == select_id:
                target_idx = idx
        self.sign_combo.setCurrentIndex(target_idx)
        self.sign_combo.blockSignals(False)
        self._apply_selected_reference()
        self.motion_demo_panel.set_references(self.references)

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
        _set_elided_text(self.ref_desc_label, ref.description_tr.rstrip("."))
        if ref.source == "webcam_verified":
            self.ref_source_badge.setText("Kamera referansı")
        elif ref.source == "photo_reference":
            self.ref_source_badge.setText("Stüdyo fotoğrafı")
        else:
            self.ref_source_badge.setText("Şablon")
        self._render_static_reference_preview()

    def _tutorial_reference_override(self) -> bool:
        """Öğretici aktifse referans kartını ona göre çizer; çizdiyse True döner."""
        panel = getattr(self, "tutorial_panel", None)
        if panel is None:
            return False
        read = panel.read_preview()
        if read is not None:
            img, caption = read
            self.ref_image_label.setText("")
            self.ref_image_label.setPixmap(
                _bgr_to_pixmap(img, (self.ref_image_label.width(), self.ref_image_label.height()))
            )
            self.ref_source_badge.setText("Öğretici · İşaret → Kelime")
            _set_elided_text(self.ref_desc_label, caption)
            return True
        if panel.sign_board_active():
            self.ref_image_label.setText("")
            self.ref_image_label.setPixmap(
                panel.render_sign_board(self.ref_image_label.width() - 4, self.ref_image_label.height() - 4)
            )
            self.ref_source_badge.setText("Öğretici · bildikçe açılır")
            if panel.description_hidden():
                _set_elided_text(self.ref_desc_label, f"{self.current_ref.display_name} · tarif gizli")
            else:
                _set_elided_text(self.ref_desc_label, self.current_ref.description_tr.rstrip("."))
            return True
        return False

    def _restore_reference_labels(self) -> None:
        _set_elided_text(self.ref_desc_label, self.current_ref.description_tr.rstrip("."))
        if self.current_ref.source == "webcam_verified":
            self.ref_source_badge.setText("Kamera referansı")
        elif self.current_ref.source == "photo_reference":
            self.ref_source_badge.setText("Stüdyo fotoğrafı")
        else:
            self.ref_source_badge.setText("Şablon")

    def _render_static_reference_preview(self) -> None:
        if self._tutorial_reference_override():
            return
        self._restore_reference_labels()
        preview = self.current_ref.image.copy()
        preview[self.current_ref.mask == 0] = (15, 17, 18)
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
        self.cam_meta_label.setText(f"Opaklık %{value} · Kırmızı halka hatalı eklemi gösterir")

    def _on_mirror_toggled(self, checked: bool) -> None:
        self.camera.mirror = checked

    def _start_camera(self) -> None:
        self.demo_mode = False
        self.pipeline.santa_hat.reset()
        if self.camera.open():
            self.camera_btn.setText("Kamerayı durdur")
            self.demo_btn.setText("Demo")
            self.timer.start(33)
        else:
            self.camera_btn.setText("Kamerayı başlat")
            _set_elided_text(self.feedback_label, "Web kamerası bulunamadı, demo modu açıldı")
            self._start_demo_mode()

    def _toggle_camera(self) -> None:
        if self.camera.is_opened:
            self.timer.stop()
            self.camera.release()
            self.camera_btn.setText("Kamerayı başlat")
            self.cam_image_label.setText("Kamera durduruldu")
        else:
            self._start_camera()

    def _start_demo_mode(self) -> None:
        self.camera.release()
        self.demo_mode = True
        self.camera_btn.setText("Kamerayı başlat")
        self.demo_btn.setText("Demoyu durdur")
        self.timer.start(45)

    def _toggle_demo_mode(self) -> None:
        if self.demo_mode:
            self.demo_mode = False
            self.timer.stop()
            self.demo_btn.setText("Demo")
            self.cam_image_label.setText("Demo durduruldu")
        else:
            self._start_demo_mode()

    # ------------------------------------------------------------------
    # Real-Time Frame Loop & Fixed-Height WarningBox Updates
    # ------------------------------------------------------------------
    def _build_synthetic_demo_frame(
        self,
    ) -> tuple[np.ndarray, List[HandDetection], tuple[int, int, int, int]]:
        """Render a warm-studio demo frame with a subtle head silhouette (for Santa hat preview) + hand."""
        self._demo_phase += 0.08
        ref_lm = self.current_ref.landmarks_px.copy()
        h, w = self.current_ref.image.shape[:2]

        scale = 0.94 + 0.06 * math.sin(self._demo_phase * 0.7)
        angle_rad = math.radians(6.0 * math.sin(self._demo_phase * 0.5))
        tx = 18.0 * math.cos(self._demo_phase * 0.4)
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

        # Warm dark charcoal studio canvas matching #12110F
        bg = np.full((h, w, 3), (20, 22, 24), dtype=np.uint8)

        # Subtle person silhouette on upper-left so Santa hat sits visibly on the head in Demo Mode
        head_cx, head_cy = 152, 188
        face_w, face_h = 112, 130
        cv2.ellipse(bg, (head_cx, head_cy + 148), (118, 92), 0, 180, 360, (34, 36, 40), -1, cv2.LINE_AA)
        cv2.ellipse(bg, (head_cx, head_cy), (face_w // 2, face_h // 2), 0, 0, 360, (44, 48, 54), -1, cv2.LINE_AA)
        demo_face_box = (head_cx - face_w // 2, head_cy - face_h // 2, face_w, face_h)

        # Shift demo hand slightly right so head + Santa hat and hand both read cleanly
        user_lm[:, 0] += 76.0
        frame_h, _ = render_template_hand_image(user_lm, (w, h))
        gray_sil = cv2.cvtColor(frame_h, cv2.COLOR_BGR2GRAY)
        bg[gray_sil > 48] = (148, 174, 210)
        cv2.putText(bg, "DEMO", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (152, 163, 170), 1, cv2.LINE_AA)

        det = compute_hand_detection_from_landmarks(user_lm, (h, w), handedness="Right", confidence=0.98)
        return bg, [det], demo_face_box

    def _on_timer_tick(self) -> None:
        now = time.perf_counter()
        dt = max(now - self._last_tick, 1e-6)
        self._last_tick = now
        inst_fps = 1.0 / dt
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)

        override_dets: Optional[List[HandDetection]] = None
        override_face: Optional[tuple[int, int, int, int]] = None
        if self.demo_mode:
            frame_bgr, override_dets, override_face = self._build_synthetic_demo_frame()
        else:
            ok, frame_bgr = self.camera.read()
            if not ok or frame_bgr is None:
                return

        self._last_frame_bgr = frame_bgr
        ref_hidden = hasattr(self, "tutorial_panel") and self.tutorial_panel.reference_hidden()
        result = self.pipeline.process_frame(
            frame_bgr=frame_bgr,
            reference=self.current_ref,
            alpha=0.0 if ref_hidden else self.alpha_slider.value() / 100.0,
            viz_mode="overlay" if ref_hidden else str(self.viz_combo.currentData()),
            seg_mode=str(self.seg_combo.currentData()),
            show_skeleton=self.skeleton_cb.isChecked() and not ref_hidden,
            show_joint_labels=self.joint_labels_cb.isChecked(),
            apply_clahe=False,
            auto_mirror_hand=self.auto_hand_cb.isChecked(),
            enable_santa_hat=self.santa_hat_cb.isChecked(),
            override_face_box=override_face,
            override_detections=override_dets,
        )
        self._last_result = result
        self._update_display(result, dt)

    def _update_display(self, result: FrameAnalysisResult, dt_sec: float) -> None:
        self.perf_label.setText(f"{self._fps_ema:4.1f} FPS · {result.latency_ms:3.0f}ms")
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

        if not self._tutorial_reference_override():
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
            self.score_label.setText("-- / 100")
            self.score_label.setStyleSheet(
                'font-family: "Consolas", "DejaVu Sans Mono", monospace; font-size: 20px; font-weight: 600; color: #8A847A;'
            )
            for bar in self.metric_bars.values():
                bar.setValue(0)
            for bar in self.finger_bars.values():
                bar.setValue(0)
            self.raw_metrics_label.setText("D -- · Açı --° · IoU --")
            self._update_warning_box([], primary=result.feedback.primary_message.rstrip("."), no_hand_reason=result.unreliable_reason)
            return

        sim = result.similarity
        score_int = int(round(sim.total_score))
        self.score_label.setText(f"{score_int} / 100")
        score_color = "#4CC38A" if score_int >= 70 else ("#D9A441" if score_int >= 50 else "#E5484D")
        self.score_label.setStyleSheet(
            f'font-family: "Consolas", "DejaVu Sans Mono", monospace; font-size: 20px; font-weight: 600; color: {score_color};'
        )

        self.metric_bars["L"].setValue(int(round(sim.landmark_score)))
        self.metric_bars["A"].setValue(int(round(sim.angle_score)))
        self.metric_bars["I"].setValue(int(round(sim.iou_score)))
        self.metric_bars["H"].setValue(int(round(sim.hu_score)))

        self.raw_metrics_label.setText(
            f"D {sim.normalized_landmark_dist:.2f} · Açı {sim.angle_result.mean_angle_error:.1f}° · IoU {sim.iou:.2f}"
            + (f" · Poz {result.pose_score:.0f}" if result.pose_score is not None else "")
        )

        for fname, bar in self.finger_bars.items():
            val = int(round(result.feedback.finger_scores.get(fname, 0.0)))
            status = result.feedback.finger_statuses.get(fname, "ok")
            bar.setValue(val)
            chunk_color = "#4CC38A" if status == "ok" else ("#D9A441" if status == "warn" else "#E5484D")
            bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {chunk_color}; border-radius: 4px; }}")

        self._update_warning_box(
            result.feedback.joint_warnings,
            primary=result.feedback.primary_message.rstrip("."),
            no_hand_reason=None,
        )

    def _update_warning_box(
        self,
        joint_warnings: List[JointWarningDetail],
        primary: str,
        no_hand_reason: Optional[str],
    ) -> None:
        if no_hand_reason:
            self._set_warning_box_state("WarningBoxWarn", "#D9A441", primary, "Elinizi kamera kadrajına alın")
            return

        if not joint_warnings:
            self._set_warning_box_state("WarningBoxOk", "#4CC38A", primary, "Tüm eklemler referansla uyumlu")
            return

        top = joint_warnings[0]
        extra = f" (+{len(joint_warnings) - 1} eklem)" if len(joint_warnings) > 1 else ""
        detail_line = f"{top.format_warning_line()}{extra}"
        has_error = any(w.severity == "error" for w in joint_warnings)
        if has_error:
            self._set_warning_box_state("WarningBoxError", "#E5484D", primary, detail_line)
        else:
            self._set_warning_box_state("WarningBoxWarn", "#D9A441", primary, detail_line)

    def _set_warning_box_state(self, object_name: str, title_color: str, primary_text: str, detail_text: str) -> None:
        if self.warning_box.objectName() != object_name:
            self.warning_box.setObjectName(object_name)
            style = self.warning_box.style()
            if style is not None:
                style.unpolish(self.warning_box)
                style.polish(self.warning_box)
        self.feedback_label.setStyleSheet(f"font-size: 13px; font-weight: 500; color: {title_color};")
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
                    "Eklem analizi",
                    f"Aktif işaret: {self.current_ref.display_name}\n\n"
                    "Düzeltme gerektiren eklem uyarısı bulunmuyor.",
                )
                return
            lines = [w.format_warning_line() for w in self._last_result.feedback.joint_warnings]
            QMessageBox.warning(
                self,
                f"Eklem uyarısı · {self.current_ref.display_name}",
                "Tespit edilen eklem farkları:\n\n" + "\n\n".join(lines),
            )
        finally:
            self._popup_active = False

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _save_current_attempt(self) -> None:
        if self._last_result is None or self._last_result.similarity is None:
            QMessageBox.information(self, "Kayıt", "Kaydedilecek geçerli bir ölçüm yok.")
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
            QMessageBox.warning(self, "Referans kaydı", "Referans kaydetmek için elinizin net algılanması gerekir.")
            return

        sign_id = self.new_ref_id_input.text().strip() or f"{self.current_ref.sign_id}_CAM"
        display_name = self.new_ref_name_input.text().strip() or sign_id
        desc = self.new_ref_desc_input.text().strip() or "Web kamerası referansı"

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
        QMessageBox.information(self, "Kaydedildi", f"{saved.display_name} kaydedildi.")

    def _record_dataset_sample(self, is_correct: bool) -> None:
        if (
            self._last_frame_bgr is None
            or self._last_result is None
            or not self._last_result.reliable
            or self._last_result.detection is None
            or self._last_result.user_mask is None
        ):
            QMessageBox.warning(self, "Veri kaydı", "Örnek kaydetmek için elinizin net algılanması gerekir.")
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
        _set_elided_text(self.dataset_status_label, f"{kind}: {path.name}")

    def _refresh_history_table(self) -> None:
        rows = self.database.get_recent_attempts(limit=40)
        self.history_table.setRowCount(len(rows))
        for r_idx, attempt in enumerate(rows):
            self.history_table.setItem(r_idx, 0, QTableWidgetItem(attempt.timestamp.split(" ")[-1]))
            self.history_table.setItem(r_idx, 1, QTableWidgetItem(attempt.sign_id))
            self.history_table.setItem(r_idx, 2, QTableWidgetItem(f"{attempt.total_score:.1f}"))
            self.history_table.setItem(r_idx, 3, QTableWidgetItem(attempt.primary_feedback))

    def _on_workspace_changed(self, index: int) -> None:
        if index == 1:
            self.timer.stop()
            return
        self.motion_demo_panel.leave()
        self._last_tick = time.perf_counter()
        if self.demo_mode or self.camera.is_opened:
            self.timer.start(45 if self.demo_mode else 33)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.timer.stop()
        self.motion_demo_panel.shutdown()
        self.camera.release()
        self.pipeline.close()
        super().closeEvent(event)
