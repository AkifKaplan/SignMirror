"""Öğretici sekmesi — iki yönlü kelime alıştırması ve ipucu sistemi.

  * Kelime → İşaret: program kelimeyi otomatik verir, kullanıcı kamerada harf harf işaretler.
    Referans el gizlidir; İpucu önce harfin tarifini, sonra referans eli gösterir.
  * İşaret → Kelime: program kelimeyi el işareti görselleriyle verir, kullanıcı yazılı halini girer.
    İpucu sıradaki harfi açar; yanlış cevapta doğru/yanlış harfler renklendirilir.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import cv2
import numpy as np
from PyQt6.QtCore import QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from modules.overlay import draw_reference_skeleton
from modules.reference_manager import ReferenceSign
from modules.tutorial import (
    DIFFICULTY_LABELS,
    MAX_SIGN_HINT_LEVEL,
    MODE_READ,
    MODE_SIGN,
    TutorialChallenge,
    TutorialEngine,
)

if TYPE_CHECKING:  # pragma: no cover
    from ui.main_window import SignMirrorMainWindow

THUMB_PX = 62
GRID_COLS = 4


def render_sign_crop(ref: ReferenceSign, with_skeleton: bool = True, pad_ratio: float = 0.12) -> np.ndarray:
    """Referans eli maskesinin sınır kutusuna kırpar (koyu arka plan + isteğe bağlı iskelet)."""
    img = ref.image.copy()
    img[ref.mask == 0] = (15, 17, 18)
    if with_skeleton:
        draw_reference_skeleton(img, ref.landmarks_px, show_joint_labels=False, color_by_finger=True)
    ys, xs = np.where(ref.mask > 0)
    if len(xs) == 0:
        return img
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * (1.0 + 2 * pad_ratio))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    h, w = img.shape[:2]
    canvas = np.full((side, side, 3), (15, 17, 18), dtype=np.uint8)
    sx0, sy0 = cx - side // 2, cy - side // 2
    ix0, iy0 = max(sx0, 0), max(sy0, 0)
    ix1, iy1 = min(sx0 + side, w), min(sy0 + side, h)
    canvas[iy0 - sy0 : iy1 - sy0, ix0 - sx0 : ix1 - sx0] = img[iy0:iy1, ix0:ix1]
    return canvas


class TutorialPanel(QWidget):
    """Sağ kenar çubuğundaki 'Öğretici' sekmesi."""

    def __init__(self, window: "SignMirrorMainWindow") -> None:
        super().__init__()
        self.win = window
        self.engine = TutorialEngine()
        self._read_refs: List[ReferenceSign] = []
        self._read_selected: int = 0
        self._thumb_buttons: List[QPushButton] = []
        self._thumb_letters: List[QLabel] = []
        self._letter_marks: List[Optional[bool]] = []
        self._crop_cache: dict = {}
        # Kelime çubuğundaki pratik öğreticiye mi ait? (Kullanıcı kendi kelimesini yazarsa False)
        self._owns_practice: bool = False
        self._board_visible: bool = False
        self._build()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        setup = QGroupBox("Öğretici")
        sv = QVBoxLayout(setup)
        sv.setSpacing(8)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Kelime → İşaret (kamera)", MODE_SIGN)
        self.mode_combo.addItem("İşaret → Kelime (yazı)", MODE_READ)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        sv.addWidget(self.mode_combo)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.diff_combo = QComboBox()
        for key, label in DIFFICULTY_LABELS.items():
            self.diff_combo.addItem(label, key)
        row.addWidget(self.diff_combo, stretch=1)
        self.new_btn = QPushButton("Yeni kelime")
        self.new_btn.setObjectName("AccentBtn")
        self.new_btn.clicked.connect(self.start_new_challenge)
        row.addWidget(self.new_btn)
        sv.addLayout(row)

        self.mode_help = QLabel()
        self.mode_help.setWordWrap(True)
        self.mode_help.setStyleSheet("color: #8A847A; font-size: 12px;")
        sv.addWidget(self.mode_help)
        layout.addWidget(setup)

        # Soru kartı
        q_box = QGroupBox("Soru")
        qv = QVBoxLayout(q_box)
        qv.setSpacing(8)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_sign_page())
        self.stack.addWidget(self._build_read_page())
        qv.addWidget(self.stack)

        # İpucu alanı
        self.hint_frame = QFrame()
        self.hint_frame.setStyleSheet(
            "QFrame { background-color: #211D17; border: 1px solid #352E22; "
            "border-left: 3px solid #D9A441; border-radius: 8px; }"
            "QLabel { border: none; background: transparent; }"
        )
        hf = QVBoxLayout(self.hint_frame)
        hf.setContentsMargins(10, 6, 10, 6)
        hint_title = QLabel("İpucu")
        hint_title.setStyleSheet("color: #D9A441; font-weight: 600; font-size: 12px;")
        hf.addWidget(hint_title)
        self.hint_label = QLabel("")
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color: #EFE9DE; font-size: 12px;")
        hf.addWidget(self.hint_label)
        self.hint_frame.setVisible(False)
        qv.addWidget(self.hint_frame)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.hint_btn = QPushButton("İpucu")
        self.hint_btn.clicked.connect(self.use_hint)
        self.skip_btn = QPushButton("Cevabı göster")
        self.skip_btn.clicked.connect(self.skip_challenge)
        btns.addWidget(self.hint_btn)
        btns.addWidget(self.skip_btn)
        qv.addLayout(btns)

        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        self.result_label.setMinimumHeight(20)
        qv.addWidget(self.result_label)
        layout.addWidget(q_box)

        self.stats_label = QLabel(self.engine.stats.summary_line())
        self.stats_label.setObjectName("MetaMuted")
        self.stats_label.setWordWrap(True)
        layout.addWidget(self.stats_label)

        layout.addStretch(1)
        self._on_mode_changed(initial=True)

    def _build_sign_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        cap = QLabel("Bu kelimeyi işaretleyin")
        cap.setStyleSheet("color: #8A847A; font-size: 12px;")
        v.addWidget(cap)
        self.sign_word_label = QLabel("—")
        self.sign_word_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sign_word_label.setStyleSheet(
            "font-size: 28px; font-weight: 700; letter-spacing: 4px; color: #EFE9DE; "
            "background-color: #12110F; border-radius: 8px; padding: 10px;"
        )
        v.addWidget(self.sign_word_label)
        self.sign_progress_label = QLabel("")
        self.sign_progress_label.setStyleSheet("color: #AAA398; font-size: 12px;")
        v.addWidget(self.sign_progress_label)

        calib = QHBoxLayout()
        calib.setSpacing(8)
        self.calib_btn = QPushButton("Bu harfi kendi elimle kaydet")
        self.calib_btn.setToolTip(
            "Harfi doğru yaptığınız halde tanınmıyorsa (ör. K'yı elin tersiyle yapmak) "
            "pozunuzu kaydedin; bu harf için ek referans olarak kullanılır."
        )
        self.calib_btn.clicked.connect(self._record_calibration)
        self.calib_reset_btn = QPushButton("Sıfırla")
        self.calib_reset_btn.setToolTip("Bu harf için kaydedilmiş kişisel pozları siler")
        self.calib_reset_btn.clicked.connect(self._reset_calibration)
        calib.addWidget(self.calib_btn, stretch=1)
        calib.addWidget(self.calib_reset_btn)
        v.addLayout(calib)
        self.calib_label = QLabel("")
        self.calib_label.setObjectName("MetaMuted")
        self.calib_label.setWordWrap(True)
        v.addWidget(self.calib_label)
        return page

    def _record_calibration(self) -> None:
        ok, msg = self.win.record_user_template()
        self.calib_label.setStyleSheet(f"color: {'#4CC38A' if ok else '#D9A441'}; font-size: 11px;")
        self.calib_label.setText(msg)
        self._refresh_calib_state()

    def _reset_calibration(self) -> None:
        sid = self.win.current_ref.sign_id
        self.win.clear_user_templates(sid)
        self.calib_label.setStyleSheet("color: #8A847A; font-size: 11px;")
        self.calib_label.setText(f"{sid.replace('SIGN_', '')} için kişisel pozlar silindi.")
        self._refresh_calib_state()

    def _refresh_calib_state(self) -> None:
        sid = self.win.current_ref.sign_id
        n = self.win.user_templates.count(sid)
        letter = sid.replace("SIGN_", "")
        self.calib_btn.setText(f"{letter} harfini kendi elimle kaydet" + (f" ({n})" if n else ""))
        self.calib_reset_btn.setEnabled(n > 0)

    def _build_read_page(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        cap = QLabel("İşaretlerle verilen kelimeyi yazın (büyütmek için tıklayın)")
        cap.setWordWrap(True)
        cap.setStyleSheet("color: #8A847A; font-size: 12px;")
        v.addWidget(cap)

        self.thumb_host = QWidget()
        self.thumb_grid = QGridLayout(self.thumb_host)
        self.thumb_grid.setContentsMargins(0, 0, 0, 0)
        self.thumb_grid.setHorizontalSpacing(6)
        self.thumb_grid.setVerticalSpacing(2)
        v.addWidget(self.thumb_host)

        self.masked_label = QLabel("")
        self.masked_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.masked_label.setStyleSheet(
            'font-family: "Consolas", "DejaVu Sans Mono", monospace; font-size: 18px; color: #EFE9DE;'
        )
        v.addWidget(self.masked_label)

        ans_row = QHBoxLayout()
        ans_row.setSpacing(8)
        self.answer_input = QLineEdit()
        self.answer_input.setPlaceholderText("Cevabınız")
        self.answer_input.returnPressed.connect(self.check_answer)
        ans_row.addWidget(self.answer_input, stretch=1)
        self.check_btn = QPushButton("Kontrol et")
        self.check_btn.setObjectName("PrimaryBtn")
        self.check_btn.clicked.connect(self.check_answer)
        ans_row.addWidget(self.check_btn)
        v.addLayout(ans_row)
        return page

    # ------------------------------------------------------------------
    # Durum sorguları (ana pencere kullanır)
    # ------------------------------------------------------------------
    @property
    def mode(self) -> str:
        return str(self.mode_combo.currentData())

    @property
    def challenge(self) -> Optional[TutorialChallenge]:
        return self.engine.current

    def _active(self, mode: str) -> bool:
        ch = self.engine.current
        if ch is None or ch.mode != mode or ch.finished:
            return False
        return self._owns_practice if mode == MODE_SIGN else True

    def detach_for_free_practice(self) -> None:
        """Kullanıcı kendi kelimesini başlattı: öğretici kelime çubuğunu bırakır."""
        ch = self.engine.current
        was_active = self._active(MODE_SIGN)
        self._owns_practice = False
        self._board_visible = False
        if ch is not None and ch.mode == MODE_SIGN:
            if was_active:
                self.engine.skip_current()
                self._set_result(f"Serbest pratik başladı — öğretici sorusu atlandı (cevap: {ch.word})", "#D9A441")
                self._refresh_stats()
            self.hint_btn.setEnabled(False)
            self.skip_btn.setEnabled(False)
            self.hint_frame.setVisible(False)
            self.sign_progress_label.setText("Serbest pratik · yeni soru için Yeni kelime")

    def reference_hidden(self) -> bool:
        """Kelime → İşaret sorusunda, ipucu seviyesi 2'nin altındaysa referans el gizlenir."""
        if not self._active(MODE_SIGN):
            return False
        return self.engine.current.sign_hint_level(self.win.word_index) < MAX_SIGN_HINT_LEVEL

    def description_hidden(self) -> bool:
        if not self._active(MODE_SIGN):
            return False
        return self.engine.current.sign_hint_level(self.win.word_index) < 1

    # ------------------------------------------------------------------
    # Kelime → İşaret panosu (referans kartında)
    # ------------------------------------------------------------------
    def sign_board_active(self) -> bool:
        ch = self.engine.current
        return ch is not None and ch.mode == MODE_SIGN and self._board_visible

    def _letter_revealed(self, idx: int) -> bool:
        ch = self.engine.current
        if ch is None:
            return False
        if ch.finished:
            return True
        if idx in self.win.word_completed_indices:
            return True
        return ch.sign_hint_level(idx) >= MAX_SIGN_HINT_LEVEL

    def _crop_qimage(self, letter: str) -> Optional[QImage]:
        ref = self.win.ref_manager.get_reference_for_char(letter)
        if ref is None:
            return None
        key = (ref.sign_id, self.win.skeleton_cb.isChecked())
        if key not in self._crop_cache:
            crop = cv2.cvtColor(render_sign_crop(ref, with_skeleton=key[1]), cv2.COLOR_BGR2RGB)
            h, w = crop.shape[:2]
            self._crop_cache[key] = QImage(crop.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        return self._crop_cache[key]

    def render_sign_board(self, width: int, height: int) -> QPixmap:
        """Kelimenin harflerini üstte, el işaretlerini altta gösteren pano.

        Bir harfin eli, o harf doğru işaretlenince (ya da 'eli göster' ipucuyla) açılır.
        """
        ch = self.engine.current
        width, height = max(width, 200), max(height, 160)
        pm = QPixmap(width, height)
        pm.fill(QColor("#12110F"))
        if ch is None or not ch.letters:
            return pm
        n = len(ch.letters)
        cols = n if n <= 4 else (3 if n <= 6 else 4)
        rows = (n + cols - 1) // cols
        pad, gap, label_h = 12, 10, 30
        cell_w = (width - 2 * pad - (cols - 1) * gap) / cols
        cell_h = (height - 2 * pad - (rows - 1) * gap) / rows
        tile = max(24.0, min(cell_w, cell_h - label_h))

        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        letter_font = QFont(painter.font())
        letter_font.setPixelSize(22)
        letter_font.setBold(True)
        q_font = QFont(painter.font())
        q_font.setPixelSize(int(max(18, tile * 0.32)))
        q_font.setBold(True)

        total_h = rows * (label_h + tile) + (rows - 1) * gap
        y0 = (height - total_h) / 2
        current = -1 if ch.finished else self.win.word_index
        for i, letter in enumerate(ch.letters):
            r, c = divmod(i, cols)
            in_row = min(cols, n - r * cols)
            row_w = in_row * tile + (in_row - 1) * gap
            x = (width - row_w) / 2 + c * (tile + gap)
            y = y0 + r * (label_h + tile + gap)
            done = ch.finished or i in self.win.word_completed_indices

            # Harf etiketi (her zaman görünür)
            painter.setFont(letter_font)
            color = "#4CC38A" if done else ("#EFE9DE" if i == current else "#AAA398")
            painter.setPen(QColor(color))
            painter.drawText(QRectF(x, y, tile, label_h), Qt.AlignmentFlag.AlignCenter, letter)

            # El karosu
            rect = QRectF(x, y + label_h, tile, tile)
            if self._letter_revealed(i):
                img = self._crop_qimage(letter)
                if img is not None:
                    painter.drawImage(rect, img)
            else:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#1C1A18"))
                painter.drawRoundedRect(rect, 8, 8)
                painter.setFont(q_font)
                painter.setPen(QColor("#6B655D"))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "?")
            border = "#4CC38A" if done else ("#B93836" if i == current else "#34302B")
            pen = QPen(QColor(border))
            pen.setWidthF(2.5 if (done or i == current) else 1.0)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, 8, 8)
        painter.end()
        return pm

    def read_preview(self) -> Optional[tuple[np.ndarray, str]]:
        """İşaret → Kelime modunda referans kartında büyük gösterilecek görsel ve alt yazı."""
        ch = self.engine.current
        if ch is None or ch.mode != MODE_READ or not self._read_refs:
            return None
        idx = min(self._read_selected, len(self._read_refs) - 1)
        img = render_sign_crop(self._read_refs[idx], with_skeleton=self.win.skeleton_cb.isChecked())
        if ch.finished or idx in ch.revealed:
            caption = f"İşaret {idx + 1}/{len(ch.letters)} · {ch.letters[idx]}"
        else:
            caption = f"İşaret {idx + 1}/{len(ch.letters)} · Bu hangi harf?"
        return img, caption

    # ------------------------------------------------------------------
    # Akış
    # ------------------------------------------------------------------
    def _on_mode_changed(self, *_args, initial: bool = False) -> None:
        owned = self._active(MODE_SIGN)
        if self.engine.current is not None and not self.engine.current.finished:
            self.engine.skip_current()
        self._owns_practice = False
        self._board_visible = False
        if owned:
            self.win._clear_word_practice()
        self.engine.current = None
        is_sign = self.mode == MODE_SIGN
        self.stack.setCurrentIndex(0 if is_sign else 1)
        if is_sign:
            self.mode_help.setText(
                "Program bir kelime verir; kamerada harf harf işaretleyin. "
                "Harfler referans kartında görünür; eller siz doğru işaretledikçe açılır. "
                "Takılırsanız İpucu'na basın."
            )
        else:
            self.mode_help.setText(
                "Program kelimeyi el işaretleriyle gösterir; yazılı halini girin. "
                "Ç/C, Ğ/G, İ/I, Ö/O, Ş/S, Ü/U aynı işaretle gösterilir."
            )
        self._reset_question_view()
        self._refresh_stats()
        if not initial:
            self.win._render_static_reference_preview()

    def _reset_question_view(self) -> None:
        self.sign_word_label.setText("—")
        self.sign_progress_label.setText("Başlamak için Yeni kelime'ye basın")
        self._clear_thumbs()
        self.masked_label.setText("")
        self.answer_input.clear()
        self.hint_frame.setVisible(False)
        self.hint_label.setText("")
        self.result_label.setText("")
        self.hint_btn.setEnabled(False)
        self.skip_btn.setEnabled(False)
        self.check_btn.setEnabled(False)
        self.answer_input.setEnabled(False)
        self._update_hint_button_text()
        self.calib_label.setText("")
        self._refresh_calib_state()

    def start_new_challenge(self) -> None:
        if self._active(MODE_SIGN):
            self.win._clear_word_practice()
        ch = self.engine.new_challenge(self.mode, str(self.diff_combo.currentData()))
        self._reset_question_view()
        self.hint_btn.setEnabled(True)
        self.skip_btn.setEnabled(True)

        if ch.mode == MODE_SIGN:
            self.sign_word_label.setText(ch.word)
            self.win.auto_advance_cb.setChecked(True)
            self.win.word_input.setText(ch.word)
            self._owns_practice = True
            self._board_visible = True
            self.win._start_word_practice()
            self.on_letter_changed(self.win.word_index)
        else:
            self._read_refs = [self.win.ref_manager.get_reference_for_char(c) for c in ch.letters]
            self._read_refs = [r for r in self._read_refs if r is not None]
            self._read_selected = 0
            self._letter_marks = [None] * len(ch.letters)
            self._build_thumbs()
            self.masked_label.setText(ch.masked_word())
            self.answer_input.setEnabled(True)
            self.check_btn.setEnabled(True)
            self.answer_input.setFocus()
            self.win._render_static_reference_preview()
        self._refresh_stats()

    def use_hint(self) -> None:
        ch = self.engine.current
        if ch is None or ch.finished:
            return
        if ch.mode == MODE_SIGN:
            idx = self.win.word_index
            before = ch.sign_hint_level(idx)
            level = ch.escalate_sign_hint(idx)
            if level != before:
                self.engine.use_hint()
            self._show_sign_hint(idx)
            self.win._render_static_reference_preview()
        else:
            idx = ch.reveal_next_letter()
            if idx is None:
                self._show_hint("Tüm harfler zaten açık.")
            else:
                self.engine.use_hint()
                self._read_selected = idx
                self._show_hint(f"{idx + 1}. işaret '{ch.letters[idx]}' harfidir.")
                self._refresh_thumbs()
                self.masked_label.setText(ch.masked_word())
                self.win._render_static_reference_preview()
        self._update_hint_button_text()
        self._refresh_stats()

    def skip_challenge(self) -> None:
        ch = self.engine.current
        if ch is None or ch.finished:
            return
        self.engine.skip_current()
        if ch.mode == MODE_SIGN:
            self.win._clear_word_practice()
            self.sign_progress_label.setText("Atlandı")
        else:
            ch.revealed = set(range(len(ch.letters)))
            self._refresh_thumbs()
            self.masked_label.setText(ch.masked_word())
            self.answer_input.setEnabled(False)
            self.check_btn.setEnabled(False)
        self._set_result(f"Cevap: {ch.word}", "#D9A441")
        self.hint_btn.setEnabled(False)
        self.skip_btn.setEnabled(False)
        self._refresh_stats()
        self.win._render_static_reference_preview()

    def check_answer(self) -> None:
        ch = self.engine.current
        if ch is None or ch.mode != MODE_READ or ch.finished:
            return
        answer = self.answer_input.text()
        if not answer.strip():
            return
        if ch.check_answer(answer):
            pts = self.engine.complete_current()
            ch.revealed = set(range(len(ch.letters)))
            self._letter_marks = [True] * len(ch.letters)
            self._refresh_thumbs()
            self.masked_label.setText(ch.masked_word())
            self._set_result(f"Doğru! {ch.word} · +{pts} puan", "#4CC38A")
            self.answer_input.setEnabled(False)
            self.check_btn.setEnabled(False)
            self.hint_btn.setEnabled(False)
            self.skip_btn.setEnabled(False)
            self.win._render_static_reference_preview()
        else:
            self._letter_marks = ch.compare_letters(answer)
            self._refresh_thumbs()
            n_ok = sum(1 for m in self._letter_marks if m)
            msg = f"Yanlış — {n_ok}/{len(ch.letters)} harf yerinde"
            if len(answer.strip().replace(" ", "")) != len(ch.letters):
                msg += f" · kelime {len(ch.letters)} harfli"
            self._set_result(msg, "#E5484D")
            self.answer_input.selectAll()
        self._refresh_stats()

    # ------------------------------------------------------------------
    # Ana pencere geri çağrıları (Kelime → İşaret)
    # ------------------------------------------------------------------
    def on_letter_changed(self, index: int) -> None:
        ch = self.engine.current
        if not self._active(MODE_SIGN) or index >= len(ch.letters):
            return
        done = len(self.win.word_completed_indices)
        self.sign_progress_label.setText(
            f"Harf {index + 1}/{len(ch.letters)} · {ch.letters[index]}  ·  tamamlanan {done}"
        )
        self._show_sign_hint(index)
        self._update_hint_button_text()
        self.calib_label.setText("")
        self._refresh_calib_state()

    def on_word_completed(self) -> None:
        ch = self.engine.current
        if not self._active(MODE_SIGN):
            return
        self._owns_practice = False
        pts = self.engine.complete_current()
        self.sign_progress_label.setText(f"Tüm harfler tamamlandı ({len(ch.letters)}/{len(ch.letters)})")
        self._set_result(f"Tebrikler! {ch.word} · +{pts} puan", "#4CC38A")
        self.hint_btn.setEnabled(False)
        self.skip_btn.setEnabled(False)
        self._refresh_stats()

    def on_word_practice_cleared(self) -> None:
        """Kullanıcı kelime pratiğini elle temizlerse soruyu atlanmış say."""
        ch = self.engine.current
        owned = self._active(MODE_SIGN)
        self._owns_practice = False
        if owned:
            self.engine.skip_current()
            self.sign_progress_label.setText("Kelime pratiği temizlendi")
            self._set_result(f"Cevap: {ch.word}", "#D9A441")
            self.hint_btn.setEnabled(False)
            self.skip_btn.setEnabled(False)
            self._refresh_stats()

    # ------------------------------------------------------------------
    # Yardımcılar
    # ------------------------------------------------------------------
    def _show_sign_hint(self, idx: int) -> None:
        ch = self.engine.current
        if ch is None:
            return
        level = ch.sign_hint_level(idx)
        if level == 0:
            self.hint_frame.setVisible(False)
            return
        ref = self.win.ref_manager.get_reference_for_char(ch.letters[idx])
        desc = ref.description_tr if ref is not None else "Tarif bulunamadı."
        text = f"<b>{ch.letters[idx]}</b>: {desc}"
        if level >= MAX_SIGN_HINT_LEVEL:
            text += "<br><span style='color:#AAA398;'>Referans el soldaki kartta ve kamerada gösteriliyor.</span>"
        self._show_hint(text)

    def _show_hint(self, html: str) -> None:
        self.hint_label.setText(html)
        self.hint_frame.setVisible(True)

    def _update_hint_button_text(self) -> None:
        ch = self.engine.current
        if ch is None or ch.finished:
            self.hint_btn.setText("İpucu")
            return
        if ch.mode == MODE_SIGN:
            level = ch.sign_hint_level(self.win.word_index)
            labels = {0: "İpucu: tarif", 1: "İpucu: el"}
            self.hint_btn.setText(labels.get(level, "İpucu kullanıldı"))
            self.hint_btn.setEnabled(level < MAX_SIGN_HINT_LEVEL)
        else:
            remaining = len(ch.letters) - len(ch.revealed)
            self.hint_btn.setText(f"İpucu ({remaining})")
            self.hint_btn.setEnabled(remaining > 0)

    def _set_result(self, text: str, color: str) -> None:
        self.result_label.setStyleSheet(f"color: {color}; font-weight: 600;")
        self.result_label.setText(text)

    def _refresh_stats(self) -> None:
        self.stats_label.setText(self.engine.stats.summary_line())

    def _clear_thumbs(self) -> None:
        while self.thumb_grid.count():
            item = self.thumb_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._thumb_buttons.clear()
        self._thumb_letters.clear()

    def _build_thumbs(self) -> None:
        self._clear_thumbs()
        from ui.main_window import _bgr_to_pixmap  # geç içe aktarma (döngüsel import önlemi)

        for i, ref in enumerate(self._read_refs):
            crop = cv2.resize(render_sign_crop(ref), (THUMB_PX * 2, THUMB_PX * 2), interpolation=cv2.INTER_AREA)
            btn = QPushButton()
            btn.setIcon(QIcon(_bgr_to_pixmap(crop, (THUMB_PX, THUMB_PX))))
            btn.setIconSize(QSize(THUMB_PX - 6, THUMB_PX - 6))
            btn.setFixedSize(THUMB_PX, THUMB_PX)
            btn.setToolTip(f"{i + 1}. işareti büyüt")
            btn.clicked.connect(lambda _c=False, k=i: self._select_thumb(k))
            lbl = QLabel("?")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            r, c = divmod(i, GRID_COLS)
            self.thumb_grid.addWidget(btn, r * 2, c)
            self.thumb_grid.addWidget(lbl, r * 2 + 1, c)
            self._thumb_buttons.append(btn)
            self._thumb_letters.append(lbl)
        self._refresh_thumbs()

    def _select_thumb(self, idx: int) -> None:
        self._read_selected = idx
        self._refresh_thumbs()
        self.win._render_static_reference_preview()

    def _refresh_thumbs(self) -> None:
        ch = self.engine.current
        if ch is None:
            return
        for i, (btn, lbl) in enumerate(zip(self._thumb_buttons, self._thumb_letters)):
            mark = self._letter_marks[i] if i < len(self._letter_marks) else None
            border = "#B93836" if i == self._read_selected else "#34302B"
            if mark is True:
                border = "#4CC38A"
            elif mark is False:
                border = "#E5484D"
            width = 2 if (i == self._read_selected or mark is not None) else 1
            btn.setStyleSheet(
                f"QPushButton {{ background-color: #12110F; border: {width}px solid {border}; "
                f"border-radius: 8px; padding: 2px; }}"
            )
            shown = ch.finished or i in ch.revealed
            lbl.setText(ch.letters[i] if shown else "?")
            lbl.setStyleSheet(
                f"font-weight: 600; font-size: 13px; color: {'#EFE9DE' if shown else '#6B655D'};"
            )
