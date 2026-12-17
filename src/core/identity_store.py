# =====================================================================
# identity_store.py
# ---------------------------------------------------------------------
# ISIMLI ve OTOMATIK-KAYDEDILEN (pending_review) kisiler icin KALICI
# kimlik defteri (SQLite) -- identity_registry.py'nin aksine process
# yeniden baslasa bile ID'ler ayni kalir; registry bunun RAM onbellegi.
#
# Chroma SADECE embedding tutar, kimlik ID'sini hicbir zaman kendisi
# uretmez -- ID'yi HER ZAMAN burasi (AUTOINCREMENT) uretir, Chroma
# metadata'sina disaridan damgalanir ("identity_id" alani).
#
# status ve source AYRI: source ('enrolled'|'auto') DEGISMEZ provenance,
# status ('pending_review'|'named'|'merged'|'deleted') kisinin yasam
# dongusu -- bu ayrim "otomatik kesfedildi ama sonradan isim verildi"
# (source=auto, status=named) gibi durumlari dogru temsil eder.
#
# merged/deleted YUMUSAK silme -- satir silinmez, sadece status degisir;
# events tablosundaki identity_id FK'si her zaman gecerli kalsin diye.
#
# camera_id su an hep DEFAULT_CAMERA_ID (coklu kamera kapsam disi, bilerek).
# =====================================================================

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

IDENTITY_DB_PATH = "models/faces/identity_store.db"   # chroma_db ile ayni klasorde -- ikisi
                                                         # de "yuz kimligi" kalici verisi
DEFAULT_CAMERA_ID = "default"
PENDING_LABEL_PREFIX = "Kişi_"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS identities (
    identity_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    label           TEXT NOT NULL,
    status          TEXT NOT NULL,
    source          TEXT NOT NULL,
    merged_into_id  INTEGER REFERENCES identities(identity_id),
    created_at      TEXT NOT NULL,
    last_seen_at    TEXT NOT NULL,
    camera_id       TEXT NOT NULL DEFAULT 'default'
);

CREATE TABLE IF NOT EXISTS events (
    event_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    identity_id  INTEGER NOT NULL REFERENCES identities(identity_id),
    event_type   TEXT NOT NULL,
    timestamp    TEXT NOT NULL,
    camera_id    TEXT NOT NULL DEFAULT 'default'
);
CREATE INDEX IF NOT EXISTS idx_events_identity ON events(identity_id);
"""

_IDENTITY_COLUMNS = (
    "identity_id", "label", "status", "source",
    "merged_into_id", "created_at", "last_seen_at", "camera_id",
)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class IdentityStore:
    def __init__(self, db_path=IDENTITY_DB_PATH, camera_id=DEFAULT_CAMERA_ID):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.camera_id = camera_id
        self._conn = sqlite3.connect(db_path)
        # WAL: enroll_faces.py/main.py'deki gibi AYNI ANDA yazma yine
        # yasak (review_identities.py de buna dahil, bkz. dosya yorumlari)
        # ama WAL en azindan salt-okunur komutlarin (list-pending, show)
        # main.py acikken kilitlenmeden calismasina izin veriyor.
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ---------------- ISIMLI ----------------

    def get_or_create_named(self, name):
        """
        AYNI isim HER ZAMAN ayni identity_id'yi dondurur (process
        yeniden baslasa bile) -- enroll_faces.py'nin elle kaydettigi
        VEYA daha once otomatik kaydedilip review_identities.py ile
        isimlendirilmis kisiler icin gecerli.
        """
        row = self._conn.execute(
            "SELECT identity_id FROM identities WHERE label = ? AND status = 'named'",
            (name,),
        ).fetchone()
        if row:
            return row[0]

        now = _now()
        cur = self._conn.execute(
            "INSERT INTO identities (label, status, source, created_at, last_seen_at, camera_id) "
            "VALUES (?, 'named', 'enrolled', ?, ?, ?)",
            (name, now, now, self.camera_id),
        )
        self._conn.commit()
        return cur.lastrowid

    # ---------------- OTOMATIK/ONAY-BEKLEYEN ----------------

    def create_pending(self):
        """
        Galeride eslesmeyen ama kalite kapisindan gecen bir yuz icin
        yeni bir "Kişi_NNN" kimligi acar -- status='pending_review',
        source='auto'. Etiket, kendi identity_id'sinden turetiliyor
        (once satir ekleniyor, ID belli olunca etiket yaziliyor).
        """
        now = _now()
        cur = self._conn.execute(
            "INSERT INTO identities (label, status, source, created_at, last_seen_at, camera_id) "
            "VALUES ('', 'pending_review', 'auto', ?, ?, ?)",
            (now, now, self.camera_id),
        )
        identity_id = cur.lastrowid
        label = f"{PENDING_LABEL_PREFIX}{identity_id:03d}"
        self._conn.execute(
            "UPDATE identities SET label = ? WHERE identity_id = ?", (label, identity_id)
        )
        self._conn.commit()
        return identity_id, label

    # ---------------- Bakim / sorgu ----------------

    def touch_last_seen(self, identity_id, ts=None):
        self._conn.execute(
            "UPDATE identities SET last_seen_at = ? WHERE identity_id = ?",
            (ts or _now(), identity_id),
        )
        self._conn.commit()

    def log_event(self, identity_id, event_type, ts=None):
        """event_type: 'giris' | 'cikis'"""
        self._conn.execute(
            "INSERT INTO events (identity_id, event_type, timestamp, camera_id) VALUES (?, ?, ?, ?)",
            (identity_id, event_type, ts or _now(), self.camera_id),
        )
        self._conn.commit()

    def get_identity(self, identity_id):
        row = self._conn.execute(
            f"SELECT {', '.join(_IDENTITY_COLUMNS)} FROM identities WHERE identity_id = ?",
            (identity_id,),
        ).fetchone()
        return dict(zip(_IDENTITY_COLUMNS, row)) if row else None

    def list_by_status(self, status):
        rows = self._conn.execute(
            f"SELECT {', '.join(_IDENTITY_COLUMNS)} FROM identities "
            "WHERE status = ? ORDER BY last_seen_at DESC",
            (status,),
        ).fetchall()
        return [dict(zip(_IDENTITY_COLUMNS, row)) for row in rows]

    def get_events(self, identity_id):
        rows = self._conn.execute(
            "SELECT event_type, timestamp FROM events WHERE identity_id = ? ORDER BY timestamp",
            (identity_id,),
        ).fetchall()
        return [{"event_type": r[0], "timestamp": r[1]} for r in rows]

    # ---------------- Inceleme (review_identities.py) ----------------

    def rename(self, identity_id, new_label):
        """pending_review -> named. Gercek isim atandiginda cagrilir."""
        self._conn.execute(
            "UPDATE identities SET label = ?, status = 'named' WHERE identity_id = ?",
            (new_label, identity_id),
        )
        self._conn.commit()

    def mark_merged(self, source_id, into_id):
        """
        Birlestirmeden sonra source_id kullanilmiyor sayilir -- gecmis events satirlari
        (FK gecerliligi icin) SILINMIYOR, sadece identities.status
        'merged' oluyor. Chroma tarafindaki embedding tasima islemi
        (identity_id metadata'sini into_id'ye guncelleme) BURADA
        DEGIL, review_identities.py'de yapiliyor -- burasi sadece
        SQLite yarisindan sorumlu.
        """
        self._conn.execute(
            "UPDATE identities SET status = 'merged', merged_into_id = ? WHERE identity_id = ?",
            (into_id, source_id),
        )
        self._conn.commit()

    def mark_deleted(self, identity_id):
        self._conn.execute(
            "UPDATE identities SET status = 'deleted' WHERE identity_id = ?", (identity_id,)
        )
        self._conn.commit()

    def close(self):
        self._conn.close()
