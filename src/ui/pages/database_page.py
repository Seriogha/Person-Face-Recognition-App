# =====================================================================
# database_page.py
# ---------------------------------------------------------------------
# reset_database.py'nin --keep-named / --backup / tam sifirlama
# fonksiyonlarini DOGRUDAN cagirir (ayni fonksiyonlar, subprocess YOK).
# Hepsi yikici oldugu icin her aksiyon onay diyaloguyla korunur, canli
# izleme calisirken sayfa tamamen devre disi.
# =====================================================================

import contextlib
import io

from PySide6.QtWidgets import (
    QCheckBox, QFrame, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
    QPushButton, QVBoxLayout, QWidget,
)

import reset_database as rdb


class DatabasePage(QWidget):
    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)

        subtitle = QLabel("identity_store.db ve yüz galerisini (Chroma) sıfırlar. Bu işlemler geri alınamaz.")
        subtitle.setProperty("role", "subtle")
        root.addWidget(subtitle)

        self._locked_banner = QLabel("Canlı izleme çalışıyor -- önce durdurun, veritabanı bu sırada değiştirilemez.")
        self._locked_banner.setStyleSheet("color: #f5a623; padding: 8px 0;")
        self._locked_banner.hide()
        root.addWidget(self._locked_banner)

        self.content = QWidget()
        content_layout = QVBoxLayout(self.content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(16)

        card = QFrame()
        card.setProperty("role", "card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(20, 16, 20, 16)
        card_layout.setSpacing(12)

        self.backup_checkbox = QCheckBox("İşlemden önce yedekle (models/faces_backup_<zaman>/)")
        self.backup_checkbox.setChecked(True)
        card_layout.addWidget(self.backup_checkbox)

        btn_row = QHBoxLayout()
        backup_only_btn = QPushButton("Şimdi Yedekle")
        backup_only_btn.clicked.connect(self._on_backup_only)
        btn_row.addWidget(backup_only_btn)

        keep_named_btn = QPushButton("Sadece Onay Bekleyenleri Sil (İsimlileri Koru)")
        keep_named_btn.clicked.connect(self._on_keep_named_reset)
        btn_row.addWidget(keep_named_btn)

        full_reset_btn = QPushButton("Tam Sıfırla")
        full_reset_btn.setProperty("variant", "danger")
        full_reset_btn.clicked.connect(self._on_full_reset)
        btn_row.addWidget(full_reset_btn)

        card_layout.addLayout(btn_row)
        content_layout.addWidget(card)

        log_label = QLabel("Son işlem günlüğü")
        log_label.setProperty("role", "subtle")
        content_layout.addWidget(log_label)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        content_layout.addWidget(self.log_view, stretch=1)

        root.addWidget(self.content, stretch=1)

    def set_capturing(self, capturing):
        self._locked_banner.setVisible(capturing)
        self.content.setEnabled(not capturing)

    # ---------------- Aksiyonlar ----------------

    def _confirm(self, text):
        result = QMessageBox.warning(
            self, "Emin misiniz?", text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        return result == QMessageBox.StandardButton.Yes

    def _run(self, *funcs):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                for func in funcs:
                    func()
        except Exception as exc:   # noqa: BLE001
            self.log_view.setPlainText(buf.getvalue() + f"\n[HATA] {exc}")
            QMessageBox.critical(self, "Hata", str(exc))
            return
        self.log_view.setPlainText(buf.getvalue())

    def _on_backup_only(self):
        self._run(rdb._backup)

    def _on_keep_named_reset(self):
        if not self._confirm("Onay bekleyen/otomatik kayıtlar silinecek, isimli kişiler korunacak. "
                              "Bu işlem geri alınamaz. Devam edilsin mi?"):
            return
        funcs = [rdb._keep_named_reset]
        if self.backup_checkbox.isChecked():
            funcs.insert(0, rdb._backup)
        self._run(*funcs)

    def _on_full_reset(self):
        if not self._confirm("TÜM kişiler (isimliler dahil) ve yüz galerisi tamamen silinecek. "
                              "Bu işlem geri alınamaz. Devam edilsin mi?"):
            return
        funcs = [rdb._full_reset]
        if self.backup_checkbox.isChecked():
            funcs.insert(0, rdb._backup)
        self._run(*funcs)
