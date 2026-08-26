# =====================================================================
# reset_database.py
# ---------------------------------------------------------------------
# identity_store.db + chroma_db'yi sifirlar -- test/gelistirme sirasinda
# tekrar tekrar "temiz" baslamak icin. VARSAYILAN OLARAK YEDEK ALMAZ
# (sik kullanildigi icin bilerek) -- istersen --backup ile models/
# faces_backup_<zaman damgasi>/ altina kopyalatabilirsin. main.py/
# enroll_faces.py/review_identities.py ile AYNI ANDA calistirma (SQLite
# dosya kilidi).
#
# TEK GOREVI SILMEK -- kimseyi otomatik geri EKLEMEZ (bilerek, enroll_
# faces.py'nin isine karismasin diye). Sifirladiktan sonra isimli
# kisileri geri istiyorsan ayrica `python enroll_faces.py` calistir.
# =====================================================================

import argparse
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

import chromadb
from chromadb.api.client import SharedSystemClient

FACES_DIR = Path("models/faces")
IDENTITY_DB_PATH = FACES_DIR / "identity_store.db"
CHROMA_PATH = FACES_DIR / "chroma_db"
COLLECTION_NAME = "face_gallery"


def _release_chroma_clients():
    """
    Chroma, ayni path icin acilan PersistentClient'lari surec-genelinde
    paylasilan bir "sistem onbelleginde" tutuyor (bkz. GUI'nin pending_
    review.py/enrolled_people.py sayfalarinin actigi client'lar) -- SADECE
    onbellek sozlugunu bosaltmak (clear_system_cache) YETERSIZ kaliyordu
    (gozlemlendi): chromadb 1.5.9 Rust bindings kullaniyor, System.stop()
    cagrilmadan referans dusurulunce dosya tutamaclari acik kalabiliyor,
    bu da Windows'ta "WinError 32: dosya baska bir islem tarafindan
    kullaniliyor" hatasina yol aciyordu. Once her sistemi durdurup SONRA
    onbellegi temizlemek dosya kilidini gercekten birakiyor.
    """
    for system in list(SharedSystemClient._identifier_to_system.values()):
        system.stop()
    SharedSystemClient.clear_system_cache()


def _backup():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = FACES_DIR.parent / f"faces_backup_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    copied = []
    for name in ("identity_store.db", "identity_store.db-shm", "identity_store.db-wal"):
        src = FACES_DIR / name
        if src.exists():
            shutil.copy2(src, backup_dir / name)
            copied.append(name)
    if CHROMA_PATH.exists():
        shutil.copytree(CHROMA_PATH, backup_dir / "chroma_db")
        copied.append("chroma_db")

    if copied:
        print(f"[BİLGİ] Yedeklendi -> {backup_dir} ({', '.join(copied)})")
    else:
        print("[BİLGİ] Yedeklenecek bir şey yoktu (veritabanı zaten boştu).")


def _full_reset():
    _release_chroma_clients()
    for name in ("identity_store.db", "identity_store.db-shm", "identity_store.db-wal"):
        (FACES_DIR / name).unlink(missing_ok=True)
    if CHROMA_PATH.exists():
        shutil.rmtree(CHROMA_PATH)
    print("[BİLGİ] identity_store.db ve chroma_db tamamen boşaltıldı.")


def _keep_named_reset():
    _release_chroma_clients()
    conn = sqlite3.connect(IDENTITY_DB_PATH)
    count = conn.execute("SELECT COUNT(*) FROM identities WHERE status != 'named'").fetchone()[0]
    conn.execute("DELETE FROM events WHERE identity_id IN "
                 "(SELECT identity_id FROM identities WHERE status != 'named')")
    conn.execute("DELETE FROM identities WHERE status != 'named'")
    conn.commit()
    conn.close()

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_or_create_collection(
        COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}},
    )
    collection.delete(where={"source": "auto"})
    print(f"[BİLGİ] {count} otomatik/onay bekleyen kayıt silindi, isimli kişiler korundu.")


def main():
    parser = argparse.ArgumentParser(
        description="identity_store.db + chroma_db'yi sıfırlar (varsayılan: yedeksiz)."
    )
    parser.add_argument("--keep-named", action="store_true",
                         help="Sadece otomatik/onay bekleyen kayıtları sil, isimli kişileri koru.")
    parser.add_argument("--backup", action="store_true",
                         help="Sıfırlamadan önce models/faces_backup_<zaman damgası>/ altına kopyala.")
    args = parser.parse_args()

    if args.backup:
        _backup()

    if args.keep_named:
        _keep_named_reset()
        return

    _full_reset()
    print("[BİLGİ] İsimli kişileri geri eklemek için ayrıca çalıştır: python enroll_faces.py")


if __name__ == "__main__":
    main()
