# =====================================================================
# pending_review.py
# ---------------------------------------------------------------------
# Yuzle otomatik kaydedilen ("Kişi_NNN", status='pending_review') kisileri
# isimlendirme/birlestirme/silme -- review_identities.py'nin (list-pending/
# rename/merge/delete) CLI mantiginin AYNISI, sadece Qt tablo uzerinden.
# Canli izleme calisirken SQLite dosya kilidi riski nedeniyle devre disi
# birakilir (bkz. plan dosyasindaki NOT / diger sayfalarla ayni desen).
# =====================================================================

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from src.ui.db_access import get_face_collection, get_identity_store
from src.ui.history_dialog import show_history_dialog
from src.ui.thumbnail_dialog import show_thumbnails_dialog

COLUMNS = ["ID", "Etiket", "İlk Görülme", "Son Görülme"]


def _fmt_ts(iso_str):
    # "2026-08-21T06:24:32+00:00" -> "2026-08-21 06:24" -- saniye/UTC ofseti
    # tablo icin gereksiz detay, kisaltilmis hali daha okunur.
    return iso_str.replace("T", " ")[:16] if iso_str else ""


class PendingReviewPage(QWidget):
    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(12)

        subtitle = QLabel("Yüzle otomatik kaydedilen ama henüz gerçek isim verilmemiş kişiler.")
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
        content_layout.addLayout(toolbar)

        self.table = QTableWidget(0, len(COLUMNS) + 1)
        self.table.setHorizontalHeaderLabels(COLUMNS + ["Aksiyonlar"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(46)
        self.table.setAlternatingRowColors(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 60)
        self.table.setColumnWidth(2, 150)
        self.table.setColumnWidth(3, 150)
        self.table.setColumnWidth(4, 460)
        content_layout.addWidget(self.table)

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
        try:
            rows = store.list_by_status("pending_review")
        finally:
            store.close()

        # "Bos" durumunda asagida setSpan ile TUM satiri birlestiriyoruz --
        # bu span bir SONRAKI refresh'te (artik satir varken) temizlenmezse
        # Qt eski birlesmis hucreyi yeni icerigin UZERINE tasiyor, ilk satir
        # bozuk/dev butonlar olarak gorunuyordu (gozlemlendi). Her refresh
        # ONCE tum span'leri temizler.
        self.table.clearSpans()
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            self.table.setItem(i, 0, QTableWidgetItem(str(row["identity_id"])))
            self.table.setItem(i, 1, QTableWidgetItem(row["label"]))
            self.table.setItem(i, 2, QTableWidgetItem(_fmt_ts(row["created_at"])))
            self.table.setItem(i, 3, QTableWidgetItem(_fmt_ts(row["last_seen_at"])))
            self.table.setCellWidget(i, 4, self._make_action_cell(row["identity_id"], row["label"]))

        if not rows:
            self.table.setRowCount(1)
            placeholder = QTableWidgetItem("Onay bekleyen kişi yok.")
            placeholder.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(0, 0, placeholder)
            self.table.setSpan(0, 0, 1, len(COLUMNS) + 1)

    def _make_action_cell(self, identity_id, label):
        cell = QWidget()
        layout = QHBoxLayout(cell)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(6)

        photos_btn = QPushButton("Fotoğraflar")
        photos_btn.setToolTip("Bu kişi için kaydedilmiş yüz fotoğraflarını göster -- gerçekten aynı kişi mi kontrol et.")
        photos_btn.setMinimumWidth(88)
        photos_btn.clicked.connect(lambda: show_thumbnails_dialog(self, self.config, identity_id, label))
        layout.addWidget(photos_btn)

        history_btn = QPushButton("Geçmiş")
        history_btn.setToolTip("Bu kişinin giriş/çıkış zamanlarını göster.")
        history_btn.setMinimumWidth(72)
        history_btn.clicked.connect(lambda: show_history_dialog(self, self.config, identity_id, label))
        layout.addWidget(history_btn)

        rename_btn = QPushButton("İsimlendir")
        rename_btn.setToolTip("Bu kişiye gerçek adını ver, \"onaylı\" hale gelir.")
        rename_btn.setMinimumWidth(88)
        rename_btn.clicked.connect(lambda: self._rename(identity_id))

        merge_btn = QPushButton("Birleştir")
        merge_btn.setToolTip("Aynı kişi yanlışlıkla iki kayda bölünmüşse, bu kaydı başka bir kayda taşı.")
        merge_btn.setMinimumWidth(80)
        merge_btn.clicked.connect(lambda: self._merge(identity_id))

        delete_btn = QPushButton("Sil")
        delete_btn.setToolTip("Bu kaydı ve yüz vektörlerini kalıcı olarak sil.")
        delete_btn.setProperty("variant", "danger")
        delete_btn.setMinimumWidth(56)
        delete_btn.clicked.connect(lambda: self._delete(identity_id))

        layout.addWidget(rename_btn)
        layout.addWidget(merge_btn)
        layout.addWidget(delete_btn)
        return cell

    # ---------------- Aksiyonlar (review_identities.py ile ayni mantik) ----------------

    def _rename(self, identity_id):
        name, ok = QInputDialog.getText(self, "İsim Ver", "Bu kişinin gerçek adı:")
        name = name.strip()
        if not ok or not name:
            return
        store = get_identity_store(self.config)
        collection = get_face_collection(self.config)
        try:
            store.rename(identity_id, name)
            matches = collection.get(where={"identity_id": identity_id})
            if matches["ids"]:
                new_metadatas = []
                for md in matches["metadatas"]:
                    md = dict(md)
                    md["name"] = name
                    md["status"] = "named"
                    new_metadatas.append(md)
                collection.update(ids=matches["ids"], metadatas=new_metadatas)
        finally:
            store.close()
        self.refresh()

    def _merge(self, identity_id):
        store = get_identity_store(self.config)
        try:
            candidates = store.list_by_status("pending_review") + store.list_by_status("named")
        finally:
            store.close()
        candidates = [c for c in candidates if c["identity_id"] != identity_id]
        if not candidates:
            QMessageBox.information(self, "Birleştir", "Birleştirilecek başka bir kayıt yok.")
            return
        options = [f"{c['identity_id']} - {c['label']}" for c in candidates]
        choice, ok = QInputDialog.getItem(self, "Birleştir", "Hangi kayıtla birleştirilsin:",
                                           options, editable=False)
        if not ok:
            return
        target_id = int(choice.split(" - ", 1)[0])

        store = get_identity_store(self.config)
        collection = get_face_collection(self.config)
        try:
            matches = collection.get(where={"identity_id": identity_id})
            if matches["ids"]:
                new_metadatas = []
                for md in matches["metadatas"]:
                    md = dict(md)
                    md["identity_id"] = target_id
                    new_metadatas.append(md)
                collection.update(ids=matches["ids"], metadatas=new_metadatas)
            store.mark_merged(identity_id, target_id)
        finally:
            store.close()
        self.refresh()

    def _delete(self, identity_id):
        confirm = QMessageBox.question(
            self, "Sil", f"identity_id={identity_id} kaydı silinsin mi? Bu işlem geri alınamaz.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if confirm != QMessageBox.StandardButton.Yes:
            return
        store = get_identity_store(self.config)
        collection = get_face_collection(self.config)
        try:
            matches = collection.get(where={"identity_id": identity_id})
            if matches["ids"]:
                collection.delete(ids=matches["ids"])
            store.mark_deleted(identity_id)
        finally:
            store.close()
        self.refresh()
