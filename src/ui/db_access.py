# =====================================================================
# db_access.py
# ---------------------------------------------------------------------
# pending_review.py + enrolled_people.py'nin PAYLASTIGI kucuk yardimcilar
# -- IdentityStore/Chroma koleksiyon acma sekli review_identities.py ile
# AYNI (hnsw/cosine), tekrar yazilmasin diye tek yerde.
# =====================================================================

import chromadb

from src.core.identity_store import IdentityStore

COLLECTION_NAME = "face_gallery"


def get_identity_store(config):
    db_path = config.get("face.identity_db_path", "models/faces/identity_store.db")
    camera_id = config.get("face.camera_id", "default")
    return IdentityStore(db_path, camera_id)


def get_face_collection(config):
    chroma_path = config.get("face.chroma_path", "models/faces/chroma_db")
    client = chromadb.PersistentClient(path=chroma_path)
    return client.get_or_create_collection(
        COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}},
    )
