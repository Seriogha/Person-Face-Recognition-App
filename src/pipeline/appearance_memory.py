# =====================================================================
# appearance_memory.py
# ---------------------------------------------------------------------
# face_identifier.py'nin isimle taniyamadigi kisiler icin, govde
# gorunumune (ReID embedding) bakarak ayni person_id'yi geri vermeye
# calisan, isimden bagimsiz ikinci bir katman -- ham track_id BoT-SORT'un
# kendi track_buffer suresini asip silindikten sonra bile.
#
# person_id burada UretilMEZ -- TrackingPipeline'dan face_identifier.py
# ile PAYLASILAN tek bir IdentityRegistry'den gelir (src/core/
# identity_registry.py), iki numaralandirma cakismaz. Burada sadece
# RAM'de tutulanlar: track_to_stable {track_id: person_id} ve
# active_embeddings {track_id: son embedding} -- kalici eslestirme
# mantigi tamamen registry'de.
#
# Encoder: BoT-SORT'un kullandigi ayni model (yolo26n-reid.onnx,
# configs/botsort_custom.yaml), tracker'in ic durumundan bagimsiz
# cagrilir -- ByteTrack/BoT-SORT hangisi secili olursa calisir.
#
# Bir track'in "kayip" sayilmasi icin src/core/track_liveness.py'deki
# paylasilan grace period kullanilir (APPEARANCE_GRACE_PERIOD_FRAMES,
# face_identifier.py/botsort_custom.yaml track_buffer ile senkron) --
# tek karelik yokluk YETMEZ, BoT-SORT ayni track_id'yi uzun bir aradan
# sonra geri getirebiliyor.
#
# Yuz+govde farkindaligi (enable_named_match, varsayilan KAPALI --
# app_config.yaml video.appearance_named_matching): yuzle taninan bir
# track'in govdesi de (registry'deki kalici OLMAYAN "isimli govde-
# profili") beslenir; isimle taninmayan bir track ilk gordugunde once bu
# profillerle karsilastirilir. Gercek bir aday cikarsa AYRI bir
# throttle'la (NAMED_MATCH_CONFIRM_INTERVAL_SEC) zaman-ayrilmis taze bir
# ikinci gozlemle dogrulanir; dogrulanamazsa SONSUZA KADAR beklemek
# yerine o gozlemle hemen resolve_unknown'a dusulur.
#
# Esik=0.70'te olculen tek-denemelik yanlis-pozitif orani %0.4 (bkz.
# identity_registry.py NAMED_BODY_MATCH_THRESHOLD). Cift-dogrulamanin
# bunu karesine indirdigi varsayimi YANLIS cikti -- gercek olculen
# bilesik oran %0.35 (iki "vurus" bagimsiz degil, ayni kiyafetli kisi
# cifti ikinci denemede de ayni hatayi tekrarlar). Guvenlik asil
# MIN_NAMED_BODY_MATCH_HITS'ten degil esigin yuksekliginden geliyor --
# ozellik bu yuzden varsayilan kapali.
#
# 2026-08-20: gercek veride 0.70 esigi neredeyse HIC tetiklenmiyordu
# (85sn/8 kisilik kalabalikta 1735 denemeden 0 eslesme) -- ayni-kisi
# benzerliginin MEDYANI (0.649) esigin ALTINDAYDI. Kiyafet rengi (HSV
# histogrami, bkz. _color_histogram) ReID'den BAGIMSIZ ikinci bir kanit
# olarak eklendi -- esigin 0.55-0.70 arasindaki "yumusak bolgesinde"
# renk de tutarsa kabul edilir (bkz. identity_registry.py
# NAMED_BODY_SOFT_THRESHOLD/NAMED_BODY_COLOR_THRESHOLD).
# =====================================================================

import time

import cv2
import numpy as np
import torch
from ultralytics.trackers.utils.reid import ReID, smooth_feature

from src.core.track_liveness import evict_stale_tracks

REID_MODEL_PATH = "models/pretrained/yolo26n-reid.onnx"
REFRESH_INTERVAL_SEC = 1.0
SMOOTH_ALPHA = 0.9
APPEARANCE_GRACE_PERIOD_FRAMES = 120   # botsort_custom.yaml track_buffer ile birebir ayni

MIN_NAMED_BODY_MATCH_HITS = 2   # face_identifier.py MIN_MATCH_HITS_BEFORE_LOCK ile ayni desen
# DENEYSEL, olculmedi -- REFRESH_INTERVAL_SEC/FACE_REFRESH_INTERVAL_SEC emsaliyle
# secildi. Amac iki dogrulama denemesinin GERCEKTEN farkli poz/isikta olmasi --
# ardisik iki kare bagimsiz sayilmaz, ayni yanlis eslesme ikinci denemede tekrar eder.
NAMED_MATCH_CONFIRM_INTERVAL_SEC = 1.5

# --- Devamlilik dogrulamasi: ham tracker'in KENDI ID-switch hatasini yakalamak ---
# Iki kisi yan yana/carpisarak gectiginde BoT-SORT'un KENDI ic kutu-ID
# eslestirmesi bazen YANLIS yapilir -- ayni ham track_id ANSIZIN farkli bir
# GERCEK kisiye ait olmaya baslar, ama biz o track_id icin ONCEDEN cozulmus
# eslesmeye (track_to_stable) korkusuzca guvenmeye devam ederdik -- ekranda
# "iki kisinin ismi/etiketi karisti" gibi gorunur (gozlemlendi). Periyodik
# tazelemede taze embedding, o track'in ONCEKI embedding'iyle karsilastirilir.
# Gercek veride (bkz. identity_registry.py NAMED_BODY_MATCH_THRESHOLD yorumu,
# AYNI yolo26n-reid.onnx modeli) intra/inter dagilimlari CAKISIYOR (intra min
# 0.120, inter medyan 0.190) -- TEK dusuk-benzerlik gozlemi TEK BASINA yeterli
# kanit degil, bu yuzden CONSISTENCY_MISS_STREAK ile UST USTE tutarli dusukluk
# gerekir (tek karelik gurultuye/poz degisimine karsi). Tetiklenirse eski
# eslesme ATILIR, track SIFIRDAN cozulur (resolve_unknown mevcut kayitlarla
# yeniden karsilastirip GERCEK sahibini bulur).
CONSISTENCY_THRESHOLD = 0.30
CONSISTENCY_MISS_STREAK = 2
PRIORITY_REFRESH_INTERVAL_SEC = 0.3   # yakin temas sonrasi -- REFRESH_INTERVAL_SEC'ten (1.0s) cok daha sik


def _xyxy_to_xywh(box):
    x1, y1, x2, y2 = box
    return [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1]


def _color_histogram(frame, box):
    """
    Kiyafet rengi icin ucuz bir "imza" -- ReID embedding'inden BAGIMSIZ
    ikinci kanit (bkz. identity_registry.py NAMED_BODY_COLOR_THRESHOLD
    NOT). Segmentasyon YOK, sadece kutu ici oranlama: kutunun ust ~%15'i
    (bas/sac) ve alt ~%15'i (ayak/zemin) disarida birakilir -- arka plan
    (zemin/duvar) kontaminasyonunu azaltan ucuz bir yaklasim. HSV'de H+S
    kanallarindan histogram (V/parlaklik isik degisimine cok duyarli,
    bilerek disarida) cikarilip L2-normalize edilir -- diger embedding'lerle
    AYNI sekilde (np.dot ile) kosinüs benzerligi olarak karsilastirilabilsin.
    """
    x1, y1, x2, y2 = map(int, box)
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    box_w, box_h = x2 - x1, y2 - y1
    if box_w <= 0 or box_h <= 0:
        return None
    cx1 = x1 + int(box_w * 0.15)
    cx2 = x2 - int(box_w * 0.15)
    cy1 = y1 + int(box_h * 0.15)
    cy2 = y2 - int(box_h * 0.15)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    vec = hist.flatten().astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return None
    return vec / norm


class AppearanceMemory:
    def __init__(self, registry, model_path=REID_MODEL_PATH, device=None, enable_named_match=False):
        print("\n[BİLGİ] Görünüm hafızası (ReID) modeli yükleniyor...")
        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.encoder = ReID(model_path, device=device)

        # registry: TrackingPipeline'dan gelen, FaceIdentifier ile PAYLASILAN
        # tek kimlik defteri. Kalici eslestirme/hafiza/silme mantigi orada.
        self.registry = registry
        self.enable_named_match = enable_named_match   # bkz. dosya basi NOT, varsayilan KAPALI

        self.track_to_stable = {}    # {ham track_id: person_id} -- aktif, cozulmus (isimsiz) track'ler
        self.active_embeddings = {}  # {ham track_id: normalize edilmis embedding}
        self.last_seen_frame = {}    # {ham track_id: son goruldugu kare no} -- bkz. track_liveness.py
        self._frame_no = 0
        self._rr_pointer = 0
        self.last_refresh_time = 0.0
        self.last_priority_refresh_time = 0.0  # yakin-temas oncelikli kontrol icin AYRI zamanlayici
        self._priority_rr_pointer = 0          # yakin-temas oncelikli kontrol icin AYRI round-robin
        self._consistency_miss_streak = {}  # {ham track_id: ust uste kac kez dusuk benzerlik} --
                                              # bkz. CONSISTENCY_THRESHOLD/CONSISTENCY_MISS_STREAK

        # Isimli govde-profili icin AYRI durum -- isimsiz track mantigiyla
        # HICBIR butce/pointer PAYLASMAZ (bkz. dosya basi NOT).
        self.named_active_embeddings = {}   # {ham track_id: son embedding} -- isimle taninan track'ler
        self.last_named_refresh_time = 0.0
        self._named_rr_pointer = 0

        self._named_match_candidates = {}   # {ham track_id: {"identity_id","embedding","hits"}}
        self.last_named_confirm_time = 0.0
        self._named_confirm_rr_pointer = 0

    def resolve(self, frame, boxes, track_ids, names, identity_ids, priority_tids=None):
        """
        {ham track_id: person_id} seklinde override sozlugu doner -- SADECE
        names[i] is None olan (yuzle taninmayan) track'ler icin.

        identity_ids: names ile AYNI sirada -- names[i] is not None ise
        identity_ids[i] o track'in GERCEK identity_id'si (face_identifier'in
        display_id'si), names[i] is None ise degeri onemsiz. enable_named_match
        ACIKSA, isimle taninan track'lerin govdesi de (registry'deki isimli
        profillere) beslenir VE isimle taninmayan track'ler once bu
        profillerle denenir (bkz. dosya basi NOT).
        priority_tids: yakin zamanda baska bir kutuyla cakismis track_id'ler
        (bkz. tracking_pipeline.py) -- devamlilik dogrulamasinda (bkz.
        CONSISTENCY_THRESHOLD) normal butceyi beklemez, cok daha sik
        kontrol edilir (face_identifier.py'deki AYNI desen).
        """
        priority_tids = priority_tids or set()
        self._frame_no += 1

        box_by_tid = {}
        active_unnamed = set()
        active_named = {}   # {ham track_id: identity_id}
        for box, tid, name, identity_id in zip(boxes, track_ids, names, identity_ids):
            box_by_tid[tid] = box
            self.last_seen_frame[tid] = self._frame_no
            if name is None:
                active_unnamed.add(tid)
            else:
                active_named[tid] = identity_id

        self._forget_inactive()

        if self.enable_named_match:
            self._update_named_profiles(frame, box_by_tid, active_named)

        # Ilk kez gorulen (henuz cozulmemis) her isimsiz track icin BIR KERE,
        # throttle'siz kontrol -- bu olay track basina nadir (dogumda) oldugu
        # icin ucuz. enable_named_match ACIKSA, once isimli profillerle
        # denenir -- GERCEK bir aday cikarsa resolve_unknown'a HENUZ
        # DUSULMEZ (bkz. _confirm_named_matches).
        for tid in active_unnamed:
            if tid in self.track_to_stable or tid in self._named_match_candidates:
                continue
            embedding = self._embed(frame, box_by_tid[tid])
            if embedding is None:
                continue
            if self.enable_named_match:
                color_hist = _color_histogram(frame, box_by_tid[tid])
                match = self.registry.match_named_body(embedding, color_hist)
                if match is not None:
                    self._named_match_candidates[tid] = {
                        "identity_id": match[0], "embedding": embedding, "hits": 1,
                    }
                    continue
            person_id = self.registry.resolve_unknown(embedding)
            self.track_to_stable[tid] = person_id
            self.active_embeddings[tid] = embedding

        if self.enable_named_match:
            self._confirm_named_matches(frame, box_by_tid, active_unnamed)

        # Halihazirda cozulmus (isimsiz) track'lerden birini (round-robin)
        # periyodik tazele -- poz/isik degistikce embedding guncel kalsin,
        # registry'deki kayit da taze kalsin (bu, expire suresini de
        # sifirlar -- bkz. identity_registry.py). track_to_stable ARTIK
        # (enable_named_match ile) pozitif id de tutabiliyor -- isaretine
        # gore DOGRU registry metoduna yonlendiriliyor (2026-08-18 duzeltmesi:
        # eskiden hep update_unknown_embedding cagrilirdi, pozitif id icin
        # bu SESSIZCE hicbir sey yapmiyordu, dogrulanmis bir eslesme zamanla
        # "bayatlardi").
        now = time.time()
        ongoing = [t for t in active_unnamed if t in self.track_to_stable]
        priority_ongoing = [t for t in ongoing if t in priority_tids]

        tid = None
        if priority_ongoing and now - self.last_priority_refresh_time >= PRIORITY_REFRESH_INTERVAL_SEC:
            # Yakin temas gordu -- normal REFRESH_INTERVAL_SEC butcesini
            # BEKLEMEZ, cok daha sik dogrulanir (bkz. dosya basi NOT).
            self.last_priority_refresh_time = now
            tid = priority_ongoing[self._priority_rr_pointer % len(priority_ongoing)]
            self._priority_rr_pointer += 1
        elif ongoing and now - self.last_refresh_time >= REFRESH_INTERVAL_SEC:
            self.last_refresh_time = now
            tid = ongoing[self._rr_pointer % len(ongoing)]
            self._rr_pointer += 1

        if tid is not None:
            embedding = self._embed(frame, box_by_tid[tid])
            if embedding is not None:
                prior = self.active_embeddings.get(tid)
                raw_similarity = float(np.dot(embedding, prior)) if prior is not None else 1.0
                if raw_similarity < CONSISTENCY_THRESHOLD:
                    self._consistency_miss_streak[tid] = self._consistency_miss_streak.get(tid, 0) + 1
                else:
                    self._consistency_miss_streak[tid] = 0

                if self._consistency_miss_streak.get(tid, 0) >= CONSISTENCY_MISS_STREAK:
                    # Ham track_id ARTIK farkli birine ait gibi -- eski
                    # eslesme atilir, SIFIRDAN cozulur (bkz. dosya basi NOT).
                    old_person_id = self.track_to_stable[tid]
                    self._consistency_miss_streak[tid] = 0
                    new_person_id = self.registry.resolve_unknown(embedding)
                    self.track_to_stable[tid] = new_person_id
                    self.active_embeddings[tid] = embedding
                    print(f"[BİLGİ] Görünüm tutarsızlığı yakalandı: ham track {tid} "
                          f"{old_person_id} -> {new_person_id} olarak yeniden çözüldü "
                          f"(muhtemel tracker ID-switch).")
                else:
                    _, smoothed = smooth_feature(embedding, prior, SMOOTH_ALPHA)
                    if smoothed is not None:
                        self.active_embeddings[tid] = smoothed
                        person_id = self.track_to_stable[tid]
                        if person_id > 0:
                            self.registry.update_named_body(person_id, smoothed)
                        else:
                            self.registry.update_unknown_embedding(person_id, smoothed)

        return {tid: self.track_to_stable[tid] for tid in active_unnamed if tid in self.track_to_stable}

    def _update_named_profiles(self, frame, box_by_tid, active_named):
        """
        Yuzle taninan track'lerin govde profilini besler -- ILK gorulen
        hemen (dogum, throttle'siz -- ucuz, track basina nadir), zaten
        beslenmislerden biri periyodik (round-robin, isimsiz-track
        tazelemesiyle AYNI REFRESH_INTERVAL_SEC ama TAMAMEN AYRI durum/
        pointer -- iki butce asla yarismaz).
        """
        for tid, identity_id in active_named.items():
            if tid not in self.named_active_embeddings:
                embedding = self._embed(frame, box_by_tid[tid])
                if embedding is not None:
                    self.named_active_embeddings[tid] = embedding
                    color_hist = _color_histogram(frame, box_by_tid[tid])
                    self.registry.update_named_body(identity_id, embedding, color_hist)

        now = time.time()
        if now - self.last_named_refresh_time >= REFRESH_INTERVAL_SEC:
            ongoing_named = [t for t in active_named if t in self.named_active_embeddings]
            if ongoing_named:
                self.last_named_refresh_time = now
                tid = ongoing_named[self._named_rr_pointer % len(ongoing_named)]
                self._named_rr_pointer += 1
                embedding = self._embed(frame, box_by_tid[tid])
                if embedding is not None:
                    _, smoothed = smooth_feature(embedding, self.named_active_embeddings.get(tid), SMOOTH_ALPHA)
                    if smoothed is not None:
                        self.named_active_embeddings[tid] = smoothed
                        color_hist = _color_histogram(frame, box_by_tid[tid])
                        self.registry.update_named_body(active_named[tid], smoothed, color_hist)

    def _confirm_named_matches(self, frame, box_by_tid, active_unnamed):
        """
        _named_match_candidates'taki bekleyen adaylari, AYRI bir throttle ile
        (NAMED_MATCH_CONFIRM_INTERVAL_SEC) TAZE bir gozlemle dogrular -- iki
        denemenin GERCEKTEN zaman-ayrilmis (farkli poz/isik) olmasi icin
        bilerek isimsiz-track'in ilk-gorus/tazeleme butcelerinden AYRI.
        Aday dogrulanirsa (AYNI kimlik + esik ustu) kilitlenir; dogrulanmazsa
        HEMEN (beklemeden) o taze embedding'le resolve_unknown'a dusulur --
        yeni/taninmayan birinin cozumu asla sinirsiz gecikmez.
        """
        now = time.time()
        if now - self.last_named_confirm_time < NAMED_MATCH_CONFIRM_INTERVAL_SEC:
            return
        pending = [t for t in self._named_match_candidates if t in active_unnamed]
        if not pending:
            return
        self.last_named_confirm_time = now
        tid = pending[self._named_confirm_rr_pointer % len(pending)]
        self._named_confirm_rr_pointer += 1

        embedding = self._embed(frame, box_by_tid[tid])
        if embedding is None:
            return

        candidate = self._named_match_candidates[tid]
        color_hist = _color_histogram(frame, box_by_tid[tid])
        match = self.registry.match_named_body(embedding, color_hist)
        if match is not None and match[0] == candidate["identity_id"]:
            candidate["hits"] += 1
            candidate["embedding"] = embedding
            if candidate["hits"] >= MIN_NAMED_BODY_MATCH_HITS:
                del self._named_match_candidates[tid]
                self.track_to_stable[tid] = candidate["identity_id"]
                self.active_embeddings[tid] = embedding
                # Bu olay ONCEDEN sessizdi -- ekranda/CSV'de gorunse bile
                # NEDEN oldugu belli olmuyordu (bkz. tracking_pipeline.py
                # ekran-etiketi duzeltmesi). face_identifier.py'deki mekansal
                # yeniden-baglanti loguyla AYNI desen.
                resolved_name = self.registry.get_name(candidate["identity_id"]) or f"identity_id={candidate['identity_id']}"
                print(f"[BİLGİ] Gövdeyle isimli eşleşme: ham track {tid} -> \"{resolved_name}\" "
                      f"({candidate['hits']} tutarlı gözlem, yüz görülmeden).")
        else:
            # Farkli/hic aday cikmadi -- SINIRSIZ beklemek yerine bu taze
            # gozlemle hemen anonim cozume dus (bkz. dosya basi NOT).
            del self._named_match_candidates[tid]
            person_id = self.registry.resolve_unknown(embedding)
            self.track_to_stable[tid] = person_id
            self.active_embeddings[tid] = embedding

    def _embed(self, frame, box):
        dets = np.array([_xyxy_to_xywh(box)], dtype=np.float32)
        feat = self.encoder(frame, dets)[0]
        if feat is None:
            return None
        normalized, _ = smooth_feature(feat, None, SMOOTH_ALPHA)
        return normalized

    def _forget_inactive(self):
        """Sadece bu sinifin yerel (RAM) onbellegini temizler -- registry'deki
        kalici kayit SILINMEZ, geri donerse yine eslesebilsin diye.
        last_seen_frame hem isimli hem isimsiz track'ler icin guncellenir,
        yoksa isimli-profil sozlukleri hic temizlenmez (sizinti riski)."""
        evict_stale_tracks(self.last_seen_frame, self._frame_no,
                            APPEARANCE_GRACE_PERIOD_FRAMES,
                            self.track_to_stable, self.active_embeddings,
                            self.named_active_embeddings, self._named_match_candidates,
                            self._consistency_miss_streak)
