# =====================================================================
# review_identities.py
# ---------------------------------------------------------------------
# face_identifier.py'nin canli kamerada kendi kaydettigi (status=
# 'pending_review') kisileri incelemek -- isim vermek (rename), yanlislikla
# ikiye bolunmus ayni kisiyi birlestirmek (merge), hatali kaydi silmek
# (delete). Sistem yari-otomatik: kayit hemen taninmaya baslar (rename
# beklemez), her otomatik kayit "onay bekliyor" damgasiyla acilir.
# rename/merge/delete hem SQLite hem Chroma metadata'sini birlikte
# gunceller, ikisi tutarli kalsin diye.
#
# list-pending/show salt-okunur, main.py acikken de calistirilabilir.
# rename/merge/delete YAZAR -- main.py acikken calistirma (SQLite dosya
# kilidi, enroll_faces.py'deki uyariyla ayni kural).
# =====================================================================

import argparse

import chromadb

from src.core.identity_store import IdentityStore, IDENTITY_DB_PATH

CHROMA_PATH = "models/faces/chroma_db"
COLLECTION_NAME = "face_gallery"


def _get_collection():
    # enroll_faces.py'deki _get_collection ile AYNI yapilandirma (hnsw/cosine).
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )


def cmd_list_pending(args, store, collection):
    rows = store.list_by_status("pending_review")
    if not rows:
        print("[BİLGİ] Onay bekleyen kişi yok.")
        return
    print(f"[BİLGİ] {len(rows)} onay bekleyen kişi:")
    for r in rows:
        print(f"  id={r['identity_id']:<4} {r['label']:<12} "
              f"ilk_gorulme={r['created_at']}  son_gorulme={r['last_seen_at']}")


def cmd_show(args, store, collection):
    row = store.get_identity(args.id)
    if row is None:
        print(f"[HATA] identity_id={args.id} bulunamadı.")
        return
    print(f"[BİLGİ] identity_id={row['identity_id']}  label=\"{row['label']}\"  "
          f"status={row['status']}  source={row['source']}")
    print(f"[BİLGİ] ilk_gorulme={row['created_at']}  son_gorulme={row['last_seen_at']}")

    events = store.get_events(args.id)
    print(f"[BİLGİ] {len(events)} giriş-çıkış olayı:")
    for e in events:
        print(f"  {e['timestamp']}  {e['event_type']}")

    matches = collection.get(where={"identity_id": args.id})
    print(f"[BİLGİ] Chroma'da {len(matches['ids'])} embedding kayıtlı.")


def cmd_rename(args, store, collection):
    if store.get_identity(args.id) is None:
        print(f"[HATA] identity_id={args.id} bulunamadı.")
        return

    store.rename(args.id, args.name)

    matches = collection.get(where={"identity_id": args.id})
    if matches["ids"]:
        new_metadatas = []
        for md in matches["metadatas"]:
            md = dict(md)
            md["name"] = args.name
            md["status"] = "named"
            new_metadatas.append(md)
        collection.update(ids=matches["ids"], metadatas=new_metadatas)

    print(f"[BİLGİ] identity_id={args.id} -> \"{args.name}\" olarak isimlendirildi "
          f"({len(matches['ids'])} embedding güncellendi).")


def cmd_merge(args, store, collection):
    src_id, dst_id = args.src_id, args.into
    if store.get_identity(src_id) is None or store.get_identity(dst_id) is None:
        print(f"[HATA] identity_id={src_id} ya da {dst_id} bulunamadı.")
        return
    if src_id == dst_id:
        print("[HATA] Bir kimlik kendisiyle birleştirilemez.")
        return

    matches = collection.get(where={"identity_id": src_id})
    if matches["ids"]:
        new_metadatas = []
        for md in matches["metadatas"]:
            md = dict(md)
            md["identity_id"] = dst_id
            new_metadatas.append(md)
        collection.update(ids=matches["ids"], metadatas=new_metadatas)

    store.mark_merged(src_id, dst_id)
    print(f"[BİLGİ] identity_id={src_id} -> identity_id={dst_id} içine birleştirildi "
          f"({len(matches['ids'])} embedding taşındı). Geçmiş giriş-çıkış olayları "
          f"identity_id={src_id} altında izlenebilir kalmaya devam ediyor.")


def cmd_delete(args, store, collection):
    if store.get_identity(args.id) is None:
        print(f"[HATA] identity_id={args.id} bulunamadı.")
        return

    matches = collection.get(where={"identity_id": args.id})
    if matches["ids"]:
        collection.delete(ids=matches["ids"])

    store.mark_deleted(args.id)
    print(f"[BİLGİ] identity_id={args.id} silindi ({len(matches['ids'])} embedding kaldırıldı).")


def main():
    parser = argparse.ArgumentParser(
        description="Otomatik kaydedilen (onay bekleyen) kişileri inceler, "
                     "isimlendirir, birleştirir ya da siler."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-pending", help="Onay bekleyen tüm kişileri listeler.")

    p_show = sub.add_parser("show", help="Bir kişinin detayını (olaylar dahil) gösterir.")
    p_show.add_argument("id", type=int)

    p_rename = sub.add_parser("rename", help="Bekleyen bir kişiye gerçek isim verir (onaylar).")
    p_rename.add_argument("id", type=int)
    p_rename.add_argument("name")

    p_merge = sub.add_parser("merge", help="İki kaydın aynı kişi olduğunu belirtip birleştirir.")
    p_merge.add_argument("src_id", type=int)
    p_merge.add_argument("--into", type=int, required=True, help="Hedef identity_id")

    p_delete = sub.add_parser("delete", help="Hatalı/gereksiz bir kaydı siler.")
    p_delete.add_argument("id", type=int)

    args = parser.parse_args()

    store = IdentityStore(IDENTITY_DB_PATH)
    collection = _get_collection()

    commands = {
        "list-pending": cmd_list_pending,
        "show": cmd_show,
        "rename": cmd_rename,
        "merge": cmd_merge,
        "delete": cmd_delete,
    }
    try:
        commands[args.command](args, store, collection)
    finally:
        store.close()


if __name__ == "__main__":
    main()
