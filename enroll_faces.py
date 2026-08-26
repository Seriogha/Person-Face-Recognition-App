# =====================================================================
# enroll_faces.py
# ---------------------------------------------------------------------
# data/known_faces/<Isim>/*.jpg altindaki fotograflardan yuz embedding'i
# cikarip Chroma'nin kalici koleksiyonuna (models/faces/chroma_db)
# kaydeder -- face_identifier.py calisma zamaninda collection.query()
# ile buna karsi karsilastirma yapar.
#
# Her kisi kendi ID'leriyle ("Isim::dosyaadi") koleksiyonda ayri duruyor
# -- --person ile SADECE o kisi (yeniden) enroll edilebilir. Birden fazla
# foto varsa HEPSININ embedding'i ayri eklenir (ortalama alinmaz, az
# fotoyla ortalama ayrimi zayiflatir) -- collection.query() zaten en
# yakin tek vektoru (en iyi esken foto) bulur.
#
# Her kisi icin kalici identity_id (src/core/identity_store.py, SQLite)
# damgalanir -- canli kamerada otomatik kaydedilen "Kişi_NNN" kimlikleriyle
# AYNI numaralandirma uzayini paylasir. Ayni ismi tekrar enroll etmek ayni
# identity_id'yi bulur, yeni kayit ACMAZ.
#
# DIKKAT: main.py (tracking pipeline) ya da review_identities.py ile AYNI
# ANDA calistirma -- ucu de identity_store.db/Chroma'ya yazar, SQLite
# dosya kilidi kullanir.
# =====================================================================

import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

import chromadb
import cv2
import numpy as np
import torch
from insightface.app import FaceAnalysis

from src.core.identity_store import IdentityStore, IDENTITY_DB_PATH


def imread_unicode(path: Path):
    """
    cv2.imread(str(path)) Windows'ta dosya yolunda Turkce karakter (i, s,
    g, c, o, u vb.) oldugunda dosyayi BULAMIYOR (bilinen bir OpenCV/Windows
    sorunu) -- np.fromfile + cv2.imdecode, dosyayi Python'un kendi (Unicode
    destekli) dosya acma yontemiyle okuyup OpenCV'ye ham byte olarak veriyor,
    boylece yol adindaki karakterler sorun olmuyor.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# --- Ayarlar ---
KNOWN_FACES_DIR = Path("data/known_faces")   # <Isim>/*.jpg
CHROMA_PATH = "models/faces/chroma_db"       # Chroma'nin kalici veri klasoru
COLLECTION_NAME = "face_gallery"
MODEL_PACK = "buffalo_l"
# Kayit offline/tek seferlik oldugu icin gecikme onemli degil -- calisma
# zamanindaki (320,320) yerine daha buyuk/hassas (640,640) kullaniliyor.
DET_SIZE = (640, 640)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def _get_collection():
    # DIKKAT: PersistentClient AYNI ANDA birden fazla PROCESS'ten
    # yazilamiyor (Chroma'nin kendi kisitlamasi, SQLite dosya kilidi
    # kullaniyor). enroll_faces.py calisirken main.py'yi (tracking
    # pipeline) AYNI ANDA calistirma.
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )


def _enroll_person(app, collection, identity_store, person_dir: Path):
    name = person_dir.name
    images = sorted(p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        print(f"[UYARI] {person_dir} içinde hiç görsel yok, atlanıyor.")
        return 0

    # Kisi basina BIR kere -- ayni isim daha once (elle veya otomatik/
    # sonradan isimlendirilmis olarak) kayitliysa AYNI identity_id
    # bulunur, yeni kayit ACILMAZ (bkz. identity_store.get_or_create_named).
    identity_id = identity_store.get_or_create_named(name)

    ids, embeddings, metadatas = [], [], []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for img_path in images:
        img = imread_unicode(img_path)
        if img is None:
            print(f"[UYARI] {img_path} okunamadı, atlanıyor.")
            continue

        faces = app.get(img)
        if not faces:
            print(f"[UYARI] {img_path} içinde yüz bulunamadı, atlanıyor.")
            continue
        if len(faces) > 1:
            print(f"[UYARI] {img_path} içinde {len(faces)} yüz bulundu, "
                  f"en yüksek güvenlisi kullanılıyor.")
        best_face = max(faces, key=lambda f: f.det_score)

        # ID = "Isim::dosyaadi" -- ayni fotografi tekrar enroll edersen ayni
        # ID'ye upsert olur (guncellenir), yeni bir kayit ACILMAZ.
        ids.append(f"{name}::{img_path.name}")
        embeddings.append(best_face.normed_embedding.tolist())
        metadatas.append({
            "name": name, "identity_id": identity_id, "status": "named", "source": "enrolled",
            "source_photo": str(img_path), "enrolled_at": now, "hits": 0,
        })

    if not embeddings:
        print(f"[UYARI] {name} için hiçbir fotoğraftan embedding çıkarılamadı, atlanıyor.")
        return 0

    # Bu kisi icin ESKI kayitlari once sil -- klasorden bir foto SILINMISSE
    # (upsert bunu yakalamaz, sadece var olan ID'leri gunceller) koleksiyonda
    # "hayalet" bir kayit kalmasin diye. Sonra GUNCEL foto listesini ekle.
    collection.delete(where={"name": name})
    collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas)
    print(f"[BİLGİ] {name:20s} -> {len(embeddings)}/{len(images)} fotoğraftan embedding çıkarıldı "
          f"(identity_id={identity_id})")
    return len(embeddings)


def run_enroll(person_names=None):
    """
    Asil is burada -- CLI (main() -> argparse) VE src/ui (GUI'nin "Galeriyi
    Yeniden Oluştur" butonu) AYNI fonksiyonu cagirir, kod tekrarlanmasin diye.
    person_names: None ise data/known_faces altindaki HERKES, aksi halde
    sadece verilen isimler islenir. Doner: islenen kisi sayisi (int).
    """
    if not KNOWN_FACES_DIR.exists():
        raise FileNotFoundError(
            f"[HATA] {KNOWN_FACES_DIR} bulunamadi. Once data/known_faces/<Isim>/ "
            f"altina fotograflari koy."
        )

    if person_names:
        person_dirs = [KNOWN_FACES_DIR / name for name in person_names]
        missing = [p for p in person_dirs if not p.is_dir()]
        if missing:
            raise FileNotFoundError(f"[HATA] Klasor bulunamadi: {', '.join(str(p) for p in missing)}")
    else:
        person_dirs = [p for p in KNOWN_FACES_DIR.iterdir() if p.is_dir()]
        if not person_dirs:
            raise RuntimeError(f"[HATA] {KNOWN_FACES_DIR} altinda hic kisi klasoru yok.")

    ctx_id = 0 if torch.cuda.is_available() else -1
    print(f"[BİLGİ] {MODEL_PACK} yükleniyor (detection + recognition, "
          f"ctx_id={ctx_id}/{'CUDA' if ctx_id >= 0 else 'CPU'})...")
    app = FaceAnalysis(name=MODEL_PACK, allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=ctx_id, det_size=DET_SIZE)

    collection = _get_collection()
    identity_store = IdentityStore(IDENTITY_DB_PATH)

    enrolled_people = 0
    try:
        for person_dir in sorted(person_dirs):
            if _enroll_person(app, collection, identity_store, person_dir) > 0:
                enrolled_people += 1
    finally:
        identity_store.close()

    if enrolled_people == 0:
        raise RuntimeError("[HATA] Hiçbir kişi için embedding çıkarılamadı, koleksiyon güncellenmedi.")

    total = collection.count()
    print(f"\n[BİLGİ] Koleksiyon güncellendi: {CHROMA_PATH} "
          f"({enrolled_people} kişi işlendi, koleksiyonda toplam {total} yüz vektörü)")
    return enrolled_people


def add_person(name, photo_paths):
    """
    GUI'nin "Yeni Kişi Ekle" sayfasi icin -- disaridan (QFileDialog ile)
    secilen fotograflari data/known_faces/<Isim>/ altina KOPYALAR, sonra
    run_enroll([name]) ile TAM OLARAK ayni embedding/kayit mantigini
    calistirir. Boylece data/known_faces TEK dogru kaynak olarak kalir --
    ileride "Yeniden Oluştur" calistirilinca bu kisi de dogru sekilde
    dahil olur, ayri bir kod yolu/mantik tekrari OLMAZ.
    Doner: run_enroll'un donduğu islenen kisi sayisi (0 ya da 1).
    """
    name = name.strip()
    if not name:
        raise ValueError("[HATA] Kişi adı boş olamaz.")
    if not photo_paths:
        raise ValueError("[HATA] En az bir fotoğraf seçilmeli.")

    person_dir = KNOWN_FACES_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)
    for src in photo_paths:
        src = Path(src)
        shutil.copy2(src, person_dir / src.name)

    return run_enroll([name])


def main():
    parser = argparse.ArgumentParser(description="Yuz galerisini Chroma koleksiyonuna kaydeder.")
    parser.add_argument(
        "--person", action="append", default=None,
        help="Sadece bu kisiyi (yeniden) enroll et -- birden fazla kez verilebilir. "
             "Verilmezse data/known_faces altindaki HERKES islenir.",
    )
    args = parser.parse_args()
    run_enroll(args.person)


if __name__ == "__main__":
    main()