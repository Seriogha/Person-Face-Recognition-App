# =====================================================================
# add_person.py
# ---------------------------------------------------------------------
# "Yeni Kişi Ekle" sekmesi: isim + fotograf(lar) sec -> enroll_faces.
# add_person() arka plan thread'inde calisir (data/known_faces/<Isim>/
# altina kopyalar + embedding cikarip Chroma/identity_store'a yazar).
# Basarili olunca on_added callback'i (bkz. database_hub.py) cagrilir --
# "Kayıtlı Kişiler" sekmesi tazelensin diye.
# =====================================================================

import contextlib
import io
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from enroll_faces import add_person

THUMB_SIZE = 96


class _AddPersonWorker(QThread):
    finished_ok = Signal(str, int, str)
    failed = Signal(str, str)

    def __init__(self, name, photo_paths, parent=None):
        super().__init__(parent)
        self.name = name
        self.photo_paths = photo_paths

    def run(self):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                count = add_person(self.name, self.photo_paths)
            self.finished_ok.emit(self.name, count, buf.getvalue())
        except Exception as exc:   # noqa: BLE001
            self.failed.emit(str(exc), buf.getvalue())


class AddPersonPage(QWidget):
    def __init__(self, config, on_added=None, parent=None):
        super().__init__(parent)
        self.config = config
        self.on_added = on_added
        self._photo_paths = []
        self._worker = None

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(14)

        subtitle = QLabel(
            "Yeni bir kişiyi galeriye ekle -- fotoğraflar data/known_faces/<İsim>/ "
            "altına kopyalanır ve kalıcı olarak eklenir (elle silinmez, yeniden "
            "oluşturma sırasında da kullanılır)."
        )
        subtitle.setProperty("role", "subtle")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        form_card = QFrame()
        form_card.setProperty("role", "card")
        form_layout = QVBoxLayout(form_card)
        form_layout.setContentsMargins(18, 16, 18, 16)
        form_layout.setSpacing(10)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Ad Soyad:"))
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("ör. Server Ahıskalı")
        name_row.addWidget(self.name_input, stretch=1)
        form_layout.addLayout(name_row)

        photo_toolbar = QHBoxLayout()
        add_photos_btn = QPushButton("Fotoğraf Ekle...")
        add_photos_btn.clicked.connect(self._on_add_photos)
        photo_toolbar.addWidget(add_photos_btn)
        clear_btn = QPushButton("Listeyi Temizle")
        clear_btn.clicked.connect(self._on_clear_photos)
        photo_toolbar.addWidget(clear_btn)
        photo_toolbar.addStretch()
        form_layout.addLayout(photo_toolbar)

        self.preview_scroll = QScrollArea()
        self.preview_scroll.setWidgetResizable(True)
        self.preview_scroll.setMinimumHeight(160)
        self.preview_scroll.setMaximumHeight(220)
        self._preview_content = QWidget()
        self._preview_grid = QGridLayout(self._preview_content)
        self._preview_grid.setSpacing(8)
        self.preview_scroll.setWidget(self._preview_content)
        form_layout.addWidget(self.preview_scroll)

        self.save_btn = QPushButton("Kişiyi Ekle")
        self.save_btn.setProperty("variant", "primary")
        self.save_btn.clicked.connect(self._on_save)
        form_layout.addWidget(self.save_btn)

        root.addWidget(form_card)

        log_label = QLabel("Günlük")
        log_label.setProperty("role", "subtle")
        root.addWidget(log_label)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        root.addWidget(self.log_view, stretch=1)

        self._render_previews()

    # ---------------- Fotograf secimi ----------------

    def _on_add_photos(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Fotoğraf seç", "", "Görseller (*.jpg *.jpeg *.png *.bmp)")
        if not paths:
            return
        self._photo_paths.extend(p for p in paths if p not in self._photo_paths)
        self._render_previews()

    def _on_clear_photos(self):
        self._photo_paths = []
        self._render_previews()

    def _render_previews(self):
        while self._preview_grid.count():
            item = self._preview_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        if not self._photo_paths:
            empty = QLabel("Henüz fotoğraf seçilmedi.")
            empty.setProperty("role", "subtle")
            self._preview_grid.addWidget(empty, 0, 0)
            return

        cols = 6
        for i, path in enumerate(self._photo_paths):
            pixmap = QPixmap(path)
            cell = QLabel()
            if not pixmap.isNull():
                cell.setPixmap(pixmap.scaled(
                    THUMB_SIZE, THUMB_SIZE, Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation))
            cell.setStyleSheet("border: 1px solid #2a313d; border-radius: 6px; padding: 2px;")
            cell.setToolTip(Path(path).name)
            self._preview_grid.addWidget(cell, i // cols, i % cols)

    # ---------------- Kaydet ----------------

    def _on_save(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Eksik bilgi", "Lütfen bir ad soyad girin.")
            return
        if not self._photo_paths:
            QMessageBox.warning(self, "Eksik bilgi", "Lütfen en az bir fotoğraf seçin.")
            return

        self.save_btn.setEnabled(False)
        self.save_btn.setText("Ekleniyor...")
        self.log_view.setPlainText(f"{name} için {len(self._photo_paths)} fotoğraf işleniyor...")

        self._worker = _AddPersonWorker(name, list(self._photo_paths))
        self._worker.finished_ok.connect(self._on_save_done)
        self._worker.failed.connect(self._on_save_failed)
        self._worker.start()

    def _on_save_done(self, name, count, log_text):
        self.log_view.setPlainText(log_text or f"{name} eklendi.")
        self._reset_save_button()
        if count > 0:
            self.name_input.clear()
            self._photo_paths = []
            self._render_previews()
            if self.on_added is not None:
                self.on_added()
            QMessageBox.information(self, "Eklendi", f"\"{name}\" galeriye eklendi.")

    def _on_save_failed(self, message, log_text):
        self.log_view.setPlainText((log_text + "\n" if log_text else "") + f"[HATA] {message}")
        self._reset_save_button()
        QMessageBox.critical(self, "Hata", message)

    def _reset_save_button(self):
        self.save_btn.setEnabled(True)
        self.save_btn.setText("Kişiyi Ekle")
