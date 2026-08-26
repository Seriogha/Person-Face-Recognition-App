# =====================================================================
# thumbnail_dialog.py
# ---------------------------------------------------------------------
# Bir identity_id icin kaydedilmis kucuk yuz fotograflarini (bkz.
# src/core/face_thumbnails.py) basit bir izgara halinde gosteren dialog --
# pending_review.py/enrolled_people.py'nin PAYLASTIGi tek yer, "bu kisi
# gercekten ayni mi" gozle kontrolu icin.
# =====================================================================

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QDialog, QGridLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from src.core import face_thumbnails

THUMB_SIZE = 110
COLUMNS = 4


def show_thumbnails_dialog(parent, config, identity_id, label):
    chroma_path = config.get("face.chroma_path", "models/faces/chroma_db")
    paths = face_thumbnails.list_thumbnails(chroma_path, identity_id)

    dialog = QDialog(parent)
    dialog.setWindowTitle(f"{label} — Fotoğraflar")
    dialog.resize(560, 440)
    layout = QVBoxLayout(dialog)

    if not paths:
        empty = QLabel(
            "Bu kişi için henüz kaydedilmiş bir fotoğraf yok.\n"
            "(Fotoğraflar sadece kişi otomatik büyüme/öğrenme sırasında eklenmiş "
            "yüzler için tutulur -- elle eklenen kayıt fotoğrafları burada görünmez.)"
        )
        empty.setProperty("role", "subtle")
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.setWordWrap(True)
        layout.addWidget(empty)
        dialog.exec()
        return

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    content = QWidget()
    grid = QGridLayout(content)
    grid.setSpacing(8)

    for i, path in enumerate(paths):
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            continue
        pixmap = pixmap.scaled(THUMB_SIZE, THUMB_SIZE, Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation)
        img_label = QLabel()
        img_label.setPixmap(pixmap)
        img_label.setStyleSheet("border: 1px solid #2a313d; border-radius: 6px; padding: 2px;")
        img_label.setToolTip(path.name)
        grid.addWidget(img_label, i // COLUMNS, i % COLUMNS,
                        alignment=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

    grid.setRowStretch((len(paths) - 1) // COLUMNS + 1, 1)
    grid.setColumnStretch(COLUMNS, 1)
    scroll.setWidget(content)
    layout.addWidget(scroll)

    count_label = QLabel(f"{len(paths)} fotoğraf, eskiden yeniye sıralı")
    count_label.setProperty("role", "subtle")
    layout.addWidget(count_label)

    dialog.exec()
