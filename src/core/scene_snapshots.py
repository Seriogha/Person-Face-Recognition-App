# =====================================================================
# scene_snapshots.py
# ---------------------------------------------------------------------
# Bir kisinin ILK ve (surekli guncellenen) SON gorulme anindaki TAM
# kare (yuz kirpimi DEGIL, tum sahne -- kutu/etiketler cizilmis) goruntusunu
# saklar. face_thumbnails.py'den FARKLI amac: o "bu kisi gercekten ayni mi"
# (yuz karsilastirma) icin kucuk yuz kirpimlari biriktirir (COK sayida,
# kisi basina en fazla 8), burasi ise "ne zaman/nerede/hangi baglamda
# goruldu" icin SADECE 2 dosya tutar (ilk_gorulme.jpg + son_gorulme.jpg,
# kisi basina) -- ilki YAZILDIKTAN SONRA bir daha DEGISMEZ, ikincisi
# kisi aktif oldugu surece UZERINE yazilir (bkz. tracking_pipeline.py
# SCENE_SNAPSHOT_MIN_INTERVAL_SEC).
# =====================================================================

from pathlib import Path

import cv2

SCENE_SNAPSHOTS_DIRNAME = "scene_snapshots"
FIRST_SEEN_FILENAME = "ilk_gorulme.jpg"
LAST_SEEN_FILENAME = "son_gorulme.jpg"


def _dir_for(chroma_path, identity_id):
    return Path(chroma_path).parent / SCENE_SNAPSHOTS_DIRNAME / str(identity_id)


def save_first_seen(chroma_path, identity_id, frame):
    """Sadece dosya HENUZ yoksa yazar -- "ilk gorulme" tanimi geregi bir
    kere yazilip bir daha DEGISMEMELI."""
    directory = _dir_for(chroma_path, identity_id)
    path = directory / FIRST_SEEN_FILENAME
    if path.exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])


def save_last_seen(chroma_path, identity_id, frame):
    """Her cagrida UZERINE yazar -- "son gorulme" tanimi geregi hep en
    guncel kareyi yansitmali."""
    directory = _dir_for(chroma_path, identity_id)
    directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(directory / LAST_SEEN_FILENAME), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])


def get_first_seen_path(chroma_path, identity_id):
    path = _dir_for(chroma_path, identity_id) / FIRST_SEEN_FILENAME
    return path if path.exists() else None


def get_last_seen_path(chroma_path, identity_id):
    path = _dir_for(chroma_path, identity_id) / LAST_SEEN_FILENAME
    return path if path.exists() else None
