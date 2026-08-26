# =====================================================================
# history_dialog.py
# ---------------------------------------------------------------------
# Bir identity_id'nin giris/cikis GECMISINI gosteren dialog --
# tracking_pipeline.py zaten HER kare identity_store.log_event() ile
# 'giris'/'cikis' yaziyor (bkz. src/core/identity_store.py events
# tablosu), burasi SADECE bu veriyi okuyup okunur hale getiriyor --
# yeni bir veri toplama mekanizmasi YOK.
#
# giris/cikis ciftlerini "oturum" (ne zaman girdi -> ne zaman cikti)
# haline getirip sure hesaplar, istege bagli tarih araligina gore
# filtreler (bkz. _pair_sessions/_parse_ts).
#
# Ustte ayrica ilk/son gorulme anindaki TAM sahne goruntusu (bkz.
# src/core/scene_snapshots.py, tracking_pipeline.py'de yazilir) gosterilir
# -- "nerede/ne baglamda" goruldugunu gozle gormek icin, sadece yuz
# kirpimi degil.
# =====================================================================

from datetime import datetime

from PySide6.QtCore import QDate, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QDateEdit, QDialog, QFrame, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from src.core import scene_snapshots
from src.ui.db_access import get_identity_store

COLUMNS = ["Giriş", "Çıkış", "Süre"]
SNAPSHOT_WIDTH = 320


def _parse_ts(ts):
    # identity_store.py ISO 8601 formatinda yaziyor (bkz. _now()) -- 'Z' yerine
    # '+00:00' de olabilecegi icin fromisoformat oncesi normalize edilmiyor,
    # zaten hep '+00:00' ile yaziliyor (ayni fonksiyon).
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def _fmt_dt(dt):
    return dt.strftime("%Y-%m-%d %H:%M:%S") if dt else "—"


def _fmt_duration(seconds):
    if seconds is None:
        return "—"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}s {m:02d}dk"
    if m:
        return f"{m}dk {s:02d}sn"
    return f"{s}sn"


def _pair_sessions(events):
    """events: [{"event_type", "timestamp"}, ...] zaman sirali (bkz.
    IdentityStore.get_events). Doner: [(giris_dt, cikis_dt_veya_None), ...] --
    cikis_dt None ise oturum KAPANMAMIS (ör. uygulama video bitmeden
    kapatildi, ya da hala aktif)."""
    sessions = []
    open_start = None
    for e in events:
        dt = _parse_ts(e["timestamp"])
        if dt is None:
            continue
        if e["event_type"] == "giris":
            if open_start is not None:
                sessions.append((open_start, None))
            open_start = dt
        elif e["event_type"] == "cikis":
            sessions.append((open_start, dt))
            open_start = None
    if open_start is not None:
        sessions.append((open_start, None))
    return sessions


def _make_snapshot_card(title, path):
    card = QFrame()
    card.setProperty("role", "card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(6)

    title_label = QLabel(title)
    title_label.setProperty("role", "h2")
    layout.addWidget(title_label)

    image_label = QLabel()
    image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    if path is not None:
        pixmap = QPixmap(str(path))
        if not pixmap.isNull():
            image_label.setPixmap(pixmap.scaledToWidth(
                SNAPSHOT_WIDTH, Qt.TransformationMode.SmoothTransformation))
    if image_label.pixmap() is None or image_label.pixmap().isNull():
        image_label.setText("Henüz görüntü yok.")
        image_label.setProperty("role", "subtle")
        image_label.setMinimumSize(SNAPSHOT_WIDTH, 180)
        image_label.setStyleSheet("border: 1px dashed #2a313d; border-radius: 8px;")
    layout.addWidget(image_label)
    return card


def show_history_dialog(parent, config, identity_id, label):
    store = get_identity_store(config)
    try:
        all_events = store.get_events(identity_id)
    finally:
        store.close()

    chroma_path = config.get("face.chroma_path", "models/faces/chroma_db")
    first_path = scene_snapshots.get_first_seen_path(chroma_path, identity_id)
    last_path = scene_snapshots.get_last_seen_path(chroma_path, identity_id)

    dialog = QDialog(parent)
    dialog.setWindowTitle(f"{label} — Giriş/Çıkış Geçmişi")
    dialog.resize(700, 780)
    root = QVBoxLayout(dialog)

    snapshots_row = QHBoxLayout()
    snapshots_row.addWidget(_make_snapshot_card("İlk Görülme", first_path))
    snapshots_row.addWidget(_make_snapshot_card("Son Görülme", last_path))
    root.addLayout(snapshots_row)

    # --- Tarih araligi filtresi ---
    filter_row = QHBoxLayout()
    filter_row.addWidget(QLabel("Başlangıç:"))
    start_edit = QDateEdit(calendarPopup=True)
    start_edit.setDisplayFormat("yyyy-MM-dd")
    filter_row.addWidget(start_edit)
    filter_row.addWidget(QLabel("Bitiş:"))
    end_edit = QDateEdit(calendarPopup=True)
    end_edit.setDisplayFormat("yyyy-MM-dd")
    filter_row.addWidget(end_edit)
    filter_btn = QPushButton("Filtrele")
    filter_row.addWidget(filter_btn)
    reset_btn = QPushButton("Tümünü Göster")
    filter_row.addWidget(reset_btn)
    filter_row.addStretch()
    root.addLayout(filter_row)

    parsed_all = [dt for dt in (_parse_ts(e["timestamp"]) for e in all_events) if dt is not None]
    if parsed_all:
        start_edit.setDate(QDate(min(parsed_all).year, min(parsed_all).month, min(parsed_all).day))
        end_edit.setDate(QDate(max(parsed_all).year, max(parsed_all).month, max(parsed_all).day))
    else:
        today = QDate.currentDate()
        start_edit.setDate(today)
        end_edit.setDate(today)

    # --- Ozet kartlari ---
    summary_row = QHBoxLayout()
    stat_labels = {}
    for key, title in [("visits", "Toplam Ziyaret"), ("duration", "Toplam Süre"),
                        ("first", "İlk Görülme"), ("last", "Son Görülme")]:
        card = QFrame()
        card.setProperty("role", "statcard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 8, 12, 8)
        card_layout.setSpacing(2)
        value_label = QLabel("—")
        value_label.setStyleSheet("font-size: 15px; font-weight: 700;")
        title_label = QLabel(title)
        title_label.setProperty("role", "subtle")
        card_layout.addWidget(value_label)
        card_layout.addWidget(title_label)
        summary_row.addWidget(card)
        stat_labels[key] = value_label
    root.addLayout(summary_row)

    # --- Tablo ---
    table = QTableWidget(0, len(COLUMNS))
    table.setHorizontalHeaderLabels(COLUMNS)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.verticalHeader().setVisible(False)
    table.setAlternatingRowColors(True)
    header = table.horizontalHeader()
    for col in range(len(COLUMNS)):
        header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
    root.addWidget(table, stretch=1)

    def render(date_from=None, date_to=None):
        events = all_events
        if date_from is not None and date_to is not None:
            events = [e for e in all_events
                      if (dt := _parse_ts(e["timestamp"])) is not None
                      and date_from <= dt.date() <= date_to]

        sessions = _pair_sessions(events)
        table.setRowCount(len(sessions))
        total_seconds = 0
        for i, (giris, cikis) in enumerate(sessions):
            duration = (cikis - giris).total_seconds() if cikis else None
            if duration is not None:
                total_seconds += duration
            table.setItem(i, 0, QTableWidgetItem(_fmt_dt(giris)))
            table.setItem(i, 1, QTableWidgetItem(_fmt_dt(cikis) if cikis else "Kapanmadı"))
            table.setItem(i, 2, QTableWidgetItem(_fmt_duration(duration)))

        stat_labels["visits"].setText(str(len(sessions)))
        stat_labels["duration"].setText(_fmt_duration(total_seconds) if sessions else "—")
        starts = [g for g, _ in sessions]
        stat_labels["first"].setText(_fmt_dt(min(starts)) if starts else "—")
        stat_labels["last"].setText(_fmt_dt(max(starts)) if starts else "—")

    def on_filter():
        render(start_edit.date().toPython(), end_edit.date().toPython())

    def on_reset():
        if parsed_all:
            start_edit.setDate(QDate(min(parsed_all).year, min(parsed_all).month, min(parsed_all).day))
            end_edit.setDate(QDate(max(parsed_all).year, max(parsed_all).month, max(parsed_all).day))
        render()

    filter_btn.clicked.connect(on_filter)
    reset_btn.clicked.connect(on_reset)

    if not all_events:
        empty = QLabel("Bu kişi için henüz giriş/çıkış kaydı yok.")
        empty.setProperty("role", "subtle")
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(empty)

    render()
    dialog.exec()
