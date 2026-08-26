# =====================================================================
# enrolled_people.py
# ---------------------------------------------------------------------
# Isimli (status='named') kisilerin listesi + "Yuz Embeddinglerini
# Yeniden Olustur" -- enroll_faces.run_enroll()'u (data/known_faces'i
# tarayip Chroma'ya yeniden yazan CLI mantigi) arka plan thread'inde
# calistirir, cikti (print) yakalanip kucuk bir log paneline basilir.
# =====================================================================

import contextlib
import io

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from enroll_faces import run_enroll
from src.ui.db_access import get_face_collection, get_identity_store
from src.ui.history_dialog import show_history_dialog
from src.ui.thumbnail_dialog import show_thumbnails_dialog

COLUMNS = ["ID", "İsim", "Vektör Sayısı", "Son Görülme"]


def _fmt_ts(iso_str):
    return iso_str.replace("T", " ")[:16] if iso_str else ""


class _EnrollWorker(QThread):
    finished_ok = Signal(int, str)
    failed = Signal(str, str)

    def run(self):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                count = run_enroll()
            self.finished_ok.emit(count, buf.getvalue())
        except Exception as exc:   # noqa: BLE001
            self.failed.emit(str(exc), buf.getvalue())


class EnrolledPeoplePage(QWidget):
    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self._worker = None

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)

        subtitle = QLabel("İsim verilmiş kişiler ve data/known_faces galerisinden yeniden oluşturma.")
        subtitle.setProperty("role", "subtle")
        root.addWidget(subtitle)

        self._locked_banner = QLabel("Canlı izleme çalışıyor -- önce durdurun, veritabanı bu sırada değiştirilemez.")
        self._locked_banner.setStyleSheet("color: #f5a623; padding: 8px 0;")
        self._locked_banner.hide()
        root.addWidget(self._locked_banner)

        self.content = QWidget()
        content_layout = QVBoxLayout(self.content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(12)

        toolbar = QHBoxLayout()
        toolbar.addStretch()
        refresh_btn = QPushButton("Yenile")
        refresh_btn.clicked.connect(self.refresh)
        toolbar.addWidget(refresh_btn)
        self.rebuild_btn = QPushButton("Yüz Embeddinglerini Yeniden Oluştur")
        self.rebuild_btn.setProperty("variant", "primary")
        self.rebuild_btn.clicked.connect(self._on_rebuild_clicked)
        toolbar.addWidget(self.rebuild_btn)
        content_layout.addLayout(toolbar)

        self.table = QTableWidget(0, len(COLUMNS) + 1)
        self.table.setHorizontalHeaderLabels(COLUMNS + ["Aksiyonlar"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(42)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 60)
        self.table.setColumnWidth(2, 130)
        self.table.setColumnWidth(3, 150)
        self.table.setColumnWidth(4, 210)
        content_layout.addWidget(self.table, stretch=1)

        log_label = QLabel("Son çalıştırma günlüğü")
        log_label.setProperty("role", "subtle")
        content_layout.addWidget(log_label)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(140)
        content_layout.addWidget(self.log_view)

        root.addWidget(self.content, stretch=1)

        self.refresh()

    def set_capturing(self, capturing):
        self._locked_banner.setVisible(capturing)
        self.content.setEnabled(not capturing)
        if not capturing:
            self.refresh()

    # ---------------- Veri ----------------

    def refresh(self):
        store = get_identity_store(self.config)
        collection = get_face_collection(self.config)
        try:
            rows = store.list_by_status("named")
        finally:
            store.close()

        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            count = len(collection.get(where={"identity_id": row["identity_id"]})["ids"])
            self.table.setItem(i, 0, QTableWidgetItem(str(row["identity_id"])))
            self.table.setItem(i, 1, QTableWidgetItem(row["label"]))
            self.table.setItem(i, 2, QTableWidgetItem(str(count)))
            self.table.setItem(i, 3, QTableWidgetItem(_fmt_ts(row["last_seen_at"])))
            self.table.setCellWidget(i, 4, self._make_action_cell(row["identity_id"], row["label"]))

    def _make_action_cell(self, identity_id, label):
        cell = QWidget()
        layout = QHBoxLayout(cell)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(6)

        photos_btn = QPushButton("Fotoğraflar")
        photos_btn.setToolTip("Bu kişi için kameradan otomatik öğrenilmiş yüz fotoğraflarını göster "
                               "(elle eklenen kayıt fotoğrafları burada görünmez).")
        photos_btn.clicked.connect(lambda: show_thumbnails_dialog(self, self.config, identity_id, label))
        layout.addWidget(photos_btn)

        history_btn = QPushButton("Geçmiş")
        history_btn.setToolTip("Bu kişinin giriş/çıkış zamanlarını göster.")
        history_btn.clicked.connect(lambda: show_history_dialog(self, self.config, identity_id, label))
        layout.addWidget(history_btn)
        return cell

    # ---------------- Yeniden olusturma ----------------

    def _on_rebuild_clicked(self):
        self.rebuild_btn.setEnabled(False)
        self.rebuild_btn.setText("Çalışıyor...")
        self.log_view.setPlainText("Galeri yeniden oluşturuluyor, bu birkaç dakika sürebilir...")

        self._worker = _EnrollWorker()
        self._worker.finished_ok.connect(self._on_rebuild_done)
        self._worker.failed.connect(self._on_rebuild_failed)
        self._worker.start()

    def _on_rebuild_done(self, count, log_text):
        self.log_view.setPlainText(log_text or f"{count} kişi işlendi.")
        self._reset_rebuild_button()
        self.refresh()

    def _on_rebuild_failed(self, message, log_text):
        self.log_view.setPlainText((log_text + "\n" if log_text else "") + f"[HATA] {message}")
        self._reset_rebuild_button()

    def _reset_rebuild_button(self):
        self.rebuild_btn.setEnabled(True)
        self.rebuild_btn.setText("Yüz Embeddinglerini Yeniden Oluştur")
