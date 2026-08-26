# =====================================================================
# live_view.py
# ---------------------------------------------------------------------
# Canli izleme sayfasi: kaynak sec (webcam/dosya) -> Baslat/Durdur ->
# CaptureWorker'in yaydigi kareleri QLabel'e basar. Video karesinin
# uzerine ARTIK istatistik yazisi basilmiyor (pipeline.show_stats_overlay
# =False, bkz. capture_worker.py) -- tum sayilar bu sayfadaki kartlarda:
#   - "Canli" satiri: o an kadrajda kim var / bu oturumda ne oldu.
#   - "Veritabani" satiri: identity_store.db'deki TUM ZAMANLARIN ozeti
#     (toplam kisi / isimli / onay bekleyen), birkaç saniyede bir tazelenir.
# =====================================================================

from pathlib import Path

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy, QVBoxLayout,
    QWidget,
)

from src.ui.capture_worker import CaptureWorker
from src.ui.db_access import get_identity_store
from src.ui.theme import ACCENT

VIDEOS_DIR = Path("data/raw_videos")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
WEBCAM_LABEL = "Webcam (0)"
PICK_FILE_LABEL = "Dosya Seç..."
DB_REFRESH_INTERVAL_MS = 3000


def _fmt_mmss(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class LiveViewPage(QWidget):
    capturing_changed = Signal(bool)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.worker = None
        self._custom_source = None   # QFileDialog ile secilen tam yol (varsa)

        self._db_timer = QTimer(self)
        self._db_timer.setInterval(DB_REFRESH_INTERVAL_MS)
        self._db_timer.timeout.connect(self._refresh_db_stats)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 24, 24, 24)
        root.setSpacing(16)

        header = QLabel("Canlı İzleme")
        header.setProperty("role", "h1")
        root.addWidget(header)

        root.addWidget(self._build_controls())
        root.addWidget(self._build_section("CANLI", self._build_live_stats_row(), ACCENT))
        root.addWidget(self._build_section("VERİTABANI · TÜM ZAMANLAR", self._build_db_stats_row(), "#3ecf8e"))
        root.addWidget(self._build_video_panel(), stretch=1)

        self._refresh_db_stats()

    def showEvent(self, event):
        # Kullanici baska bir sayfada (Onay Bekleyenler/Veritabani) bir
        # kaydi isimlendirip/silip buraya donduğunde kartlar bayat
        # kalmasin -- sayfa her GORUNUR oldugunda tazelenir (capture
        # calisirken zaten _db_timer bunu 3sn'de bir yapiyor).
        super().showEvent(event)
        self._refresh_db_stats()

    # ---------------- UI kurulumu ----------------

    def _build_controls(self):
        card = QFrame()
        card.setProperty("role", "card")
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(12)

        layout.addWidget(QLabel("Kaynak:"))
        self.source_combo = QComboBox()
        self.source_combo.addItem(WEBCAM_LABEL)
        for path in sorted(VIDEOS_DIR.glob("*")):
            if path.suffix.lower() in VIDEO_EXTENSIONS:
                self.source_combo.addItem(path.name)
        self.source_combo.addItem(PICK_FILE_LABEL)
        self._preselect_from_config()
        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        layout.addWidget(self.source_combo, stretch=1)

        self.save_checkbox = QCheckBox("Kaydet (video + CSV)")
        self.save_checkbox.setChecked(bool(self.config.get("video.save_output", False)))
        layout.addWidget(self.save_checkbox)

        self.start_stop_btn = QPushButton("Başlat")
        self.start_stop_btn.setProperty("variant", "primary")
        self.start_stop_btn.setMinimumWidth(120)
        self.start_stop_btn.clicked.connect(self._on_start_stop_clicked)
        layout.addWidget(self.start_stop_btn)

        return card

    def _build_section(self, title, content_widget, accent_color):
        container = QFrame()
        container.setProperty("role", "card")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(16, 14, 16, 16)
        layout.setSpacing(10)

        header = QLabel(title)
        header.setStyleSheet(f"color: {accent_color}; font-size: 11px; font-weight: 700; letter-spacing: 1px;")
        layout.addWidget(header)
        layout.addWidget(content_widget)
        return container

    def _build_live_stats_row(self):
        row = QWidget()
        grid = QGridLayout(row)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(12)

        self._live_labels = {}
        specs = [
            ("in_frame", "Kadrajda"),
            ("session_new", "Bu Oturumda Kaydedilen"),
            ("fps", "FPS"),
            ("elapsed_sec", "Süre"),
        ]
        for col, (key, title) in enumerate(specs):
            card, value_label = self._make_stat_card(title, ACCENT)
            grid.addWidget(card, 0, col)
            self._live_labels[key] = value_label
        return row

    def _build_db_stats_row(self):
        row = QWidget()
        grid = QGridLayout(row)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(12)

        self._db_labels = {}
        specs = [
            ("total", "Toplam Kişi"),
            ("named", "İsimli"),
            ("pending", "Onay Bekleyen"),
        ]
        for col, (key, title) in enumerate(specs):
            card, value_label = self._make_stat_card(title, "#3ecf8e")
            grid.addWidget(card, 0, col)
            self._db_labels[key] = value_label
        return row

    @staticmethod
    def _make_stat_card(title, accent_color):
        card = QFrame()
        card.setProperty("role", "statcard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(2)

        value_label = QLabel("—")
        value_label.setStyleSheet(f"font-size: 24px; font-weight: 700; color: {accent_color};")
        title_label = QLabel(title)
        title_label.setProperty("role", "subtle")

        layout.addWidget(value_label)
        layout.addWidget(title_label)
        return card, value_label

    def _build_video_panel(self):
        frame = QFrame()
        frame.setProperty("role", "card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(4, 4, 4, 8)
        layout.setSpacing(6)

        toolbar = QHBoxLayout()
        toolbar.addStretch()
        self.enlarge_btn = QPushButton("⛶ Büyüt")
        self.enlarge_btn.setToolTip("Videoyu ayrı, daha büyük bir pencerede aç.")
        self.enlarge_btn.clicked.connect(self._on_enlarge_clicked)
        toolbar.addWidget(self.enlarge_btn)
        layout.addLayout(toolbar)

        self.video_label = QLabel("🎥\nBaşlatmak için “Başlat”a tıklayın")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("color: #5f6773; font-size: 14px; line-height: 200%;")
        self.video_label.setMinimumSize(480, 320)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.video_label)

        self._popup = None
        self._popup_label = None
        return frame

    def _on_enlarge_clicked(self):
        if self._popup is not None:
            self._popup.raise_()
            self._popup.activateWindow()
            return

        self._popup = QDialog(self)
        self._popup.setWindowTitle("Canlı İzleme — Büyük Görünüm")
        self._popup.resize(1180, 760)
        pop_layout = QVBoxLayout(self._popup)
        self._popup_label = QLabel()
        self._popup_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._popup_label.setStyleSheet("color: #5f6773; font-size: 16px;")
        if not self.video_label.pixmap().isNull():
            self._popup_label.setPixmap(self.video_label.pixmap())
        else:
            self._popup_label.setText(self.video_label.text())
        pop_layout.addWidget(self._popup_label)
        self._popup.finished.connect(self._on_popup_closed)
        self._popup.show()

    def _on_popup_closed(self):
        self._popup = None
        self._popup_label = None

    # ---------------- Veritabani ozeti ----------------

    def _refresh_db_stats(self):
        store = get_identity_store(self.config)
        try:
            named = len(store.list_by_status("named"))
            pending = len(store.list_by_status("pending_review"))
        finally:
            store.close()
        self._db_labels["total"].setText(str(named + pending))
        self._db_labels["named"].setText(str(named))
        self._db_labels["pending"].setText(str(pending))

    # ---------------- Kaynak secimi ----------------

    def _preselect_from_config(self):
        configured = str(self.config.get("video.source", 0))
        name = Path(configured).name
        idx = self.source_combo.findText(name)
        if idx >= 0:
            self.source_combo.setCurrentIndex(idx)

    def _on_source_changed(self, text):
        if text != PICK_FILE_LABEL:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Video dosyası seç", str(VIDEOS_DIR),
                                               "Video dosyaları (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self._custom_source = path
            self.source_combo.blockSignals(True)
            if self.source_combo.findText(Path(path).name) < 0:
                self.source_combo.insertItem(self.source_combo.count() - 1, Path(path).name)
            self.source_combo.setCurrentText(Path(path).name)
            self.source_combo.blockSignals(False)
        else:
            self.source_combo.setCurrentIndex(0)

    def _resolve_source(self):
        text = self.source_combo.currentText()
        if text == WEBCAM_LABEL:
            return 0
        if self._custom_source is not None and Path(self._custom_source).name == text:
            return self._custom_source
        return str(VIDEOS_DIR / text)

    # ---------------- Baslat/Durdur ----------------

    def _on_start_stop_clicked(self):
        if self.worker is None:
            self._start_capture()
        else:
            self._stop_capture()

    def _start_capture(self):
        source = self._resolve_source()
        self.worker = CaptureWorker(self.config, source, self.save_checkbox.isChecked())
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.failed.connect(self._on_failed)
        # QThread'in HAZIR finished sinyali -- thread GERCEKTEN bittikten
        # sonra yayilir, bkz. capture_worker.py dosya basi NOT.
        self.worker.finished.connect(self._on_stopped)
        self.worker.start()

        self.source_combo.setEnabled(False)
        self.save_checkbox.setEnabled(False)
        self.start_stop_btn.setText("Durdur")
        self.start_stop_btn.setProperty("variant", "danger")
        self._refresh_button_style()
        self.video_label.setText("⏳\nYükleniyor (modeller hazırlanıyor)...")
        self._db_timer.start()
        self.capturing_changed.emit(True)

    def _stop_capture(self):
        if self.worker is not None:
            self.start_stop_btn.setEnabled(False)
            self.start_stop_btn.setText("Durduruluyor...")
            self.worker.stop()

    def _on_failed(self, message):
        QMessageBox.critical(self, "Hata", f"Takip sırasında bir hata oluştu:\n{message}")

    def _on_stopped(self):
        if self.worker is not None:
            # finished sinyali zaten thread bittikten sonra geldigi icin
            # burada anlik doner -- son referansi birakmadan once C++
            # tarafinin da tam kapandigindan emin olmanin standart yolu.
            self.worker.wait()
        self.worker = None
        self._db_timer.stop()
        self.source_combo.setEnabled(True)
        self.save_checkbox.setEnabled(True)
        self.start_stop_btn.setEnabled(True)
        self.start_stop_btn.setText("Başlat")
        self.start_stop_btn.setProperty("variant", "primary")
        self._refresh_button_style()
        self.video_label.setPixmap(QPixmap())
        self.video_label.setText("🎥\nBaşlatmak için “Başlat”a tıklayın")
        if self._popup_label is not None:
            self._popup_label.setPixmap(QPixmap())
            self._popup_label.setText("🎥\nBaşlatmak için “Başlat”a tıklayın")
        for label in self._live_labels.values():
            label.setText("—")
        self._refresh_db_stats()
        self.capturing_changed.emit(False)

    def _refresh_button_style(self):
        self.start_stop_btn.style().unpolish(self.start_stop_btn)
        self.start_stop_btn.style().polish(self.start_stop_btn)

    def _on_frame_ready(self, qimage, stats):
        pixmap = QPixmap.fromImage(qimage)
        self.video_label.setPixmap(pixmap.scaled(
            self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))
        if self._popup_label is not None:
            self._popup_label.setPixmap(pixmap.scaled(
                self._popup_label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))

        self._live_labels["in_frame"].setText(str(stats["in_frame"]))
        self._live_labels["session_new"].setText(str(stats["pending"]))
        self._live_labels["fps"].setText(f"{stats['fps']:.0f}")
        self._live_labels["elapsed_sec"].setText(_fmt_mmss(stats["elapsed_sec"]))
