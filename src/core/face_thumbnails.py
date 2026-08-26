# =====================================================================
# face_thumbnails.py
# ---------------------------------------------------------------------
# face_identifier.py'nin galeriye (Chroma) her 'auto' embedding EKLEDIGI/
# CIKARDIGI yerde kucuk bir yuz fotografi da saklamasi/silmesi icin ince
# bir yardimci -- kullanicinin "Kişi_005 gercekten ayni kisi mi" diye
# gozle kontrol edebilmesi icin (bkz. src/ui/pages/pending_review.py
# "Fotoğraflar" butonu). Chroma'nin KENDISI resim tutmuyor (sadece
# embedding+metadata), bu yuzden dosyalar chroma_db'nin YANINA, ayni
# vector_id ile (dosya adinda kullanilamayan ':' -> '_' donusturulerek)
# kaydediliyor -- silme/eviction ile birebir senkron kalsin diye.
# =====================================================================

from pathlib import Path

import cv2

THUMBNAILS_DIRNAME = "thumbnails"


def _safe_name(vector_id):
    return vector_id.replace(":", "_")


def _dir_for(chroma_path, identity_id):
    return Path(chroma_path).parent / THUMBNAILS_DIRNAME / str(identity_id)


def save_thumbnail(chroma_path, identity_id, vector_id, face_image):
    """face_image: yuz bolgesinin BGR kirpimi -- None/bos ise sessizce
    atlanir (ör. kalitesiz kare, kalici referans olarak saklanmaz)."""
    if face_image is None or face_image.size == 0:
        return
    directory = _dir_for(chroma_path, identity_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{_safe_name(vector_id)}.jpg"
    cv2.imwrite(str(path), face_image, [cv2.IMWRITE_JPEG_QUALITY, 85])


def delete_thumbnail(chroma_path, identity_id, vector_id):
    """_maybe_add_embedding tavana ulasinca en zayif 'auto' vektoru
    SILDIGINDE (bkz. face_identifier.py) eslesen fotograf da silinsin diye
    -- yoksa disk zamanla artik var olmayan vektorlerin fotograflariyla
    dolar."""
    path = _dir_for(chroma_path, identity_id) / f"{_safe_name(vector_id)}.jpg"
    path.unlink(missing_ok=True)


def list_thumbnails(chroma_path, identity_id):
    """En eskiden en yeniye sirali dosya yollari -- bos liste = hic
    fotograf yok (ör. enrolled/isimli kisiler icin, ya da henuz hic
    buyume olmadiysa)."""
    directory = _dir_for(chroma_path, identity_id)
    if not directory.exists():
        return []
    return sorted(directory.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
