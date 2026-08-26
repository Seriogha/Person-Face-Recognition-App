# =====================================================================
# face_identifier.py
# ---------------------------------------------------------------------
# enroll_faces.py'nin doldurdugu kalici Chroma koleksiyonuna (models/
# faces/chroma_db) karsi: gorunumu embed et -> en yakin komsuyu ara ->
# esik ustundeyse hatirla. Chroma HNSW index kullanir, elle numpy.dot
# taramasi yok. Bir isim koleksiyonda SILINMEDEN kalir -- ayni anda
# birden fazla track'e eslesebilmeli (ör. ayni kisi iki kez tespit).
#
# Deneme butcesi: karede kac kisi taninmamis olursa olsun toplamda
# CHECK_INTERVAL_SEC'te bir deneme (round-robin) -- CUDA'da deneme
# basina ~19ms oldugu icin (CPU'da ~0.4-0.5s) esik 1.0 -> 0.1 kucultuldu.
#
# GPU: onnxruntime (CPU) ve onnxruntime-gpu ayni import alanini
# paylasip cakistigi icin CPU surumu requirements'tan cikarildi (bkz.
# requirements.txt notu). ctx_id CUDA varsa 0 yoksa -1 (guvenli CPU
# fallback). allowed_modules=['detection','recognition'] disindaki
# modulleri (yas/cinsiyet/3D-landmark) atlayarak CPU'da bile crop
# basina 2.8-8.2s yerine ~0.4-0.5s'ye indirir.
#
# OTOMATIK KAYIT: galeride eslesmeyen ama kalite kapisindan (asagidaki
# MIN_*/MAX_* sabitleri) gecen bir yuz "Kişi_NNN" olarak KAYDEDILIR
# (status='pending_review', bkz. src/core/identity_store.py) -- ekstra
# model yok, insightface'in zaten urettigi det_score/bbox/kps ve ucuz
# bir Laplacian bulaniklik hesabi kullanilir. Esikler DENEYSEL.
#
# Bir track'in "gorulmedi" -> "kayip" sayilmasi icin src/core/
# track_liveness.py'deki paylasilan kare-sayacli grace period kullanilir
# (FACE_GRACE_PERIOD_FRAMES) -- tek karelik bosluk YETERSIZ, BoT-SORT
# ayni ham track_id'yi uzun bir aradan sonra geri getirebiliyor; bu
# senkron appearance_memory.py'deki AYNI grace period ve botsort_
# custom.yaml'daki track_buffer ile tutarli olmali.
# =====================================================================

import time
from datetime import datetime, timezone
from uuid import uuid4

import chromadb
import cv2
import numpy as np
import torch
from insightface.app import FaceAnalysis

from src.core import face_thumbnails
from src.core.track_liveness import evict_stale_tracks
from src.core.utils import foot_point

CHROMA_PATH = "models/faces/chroma_db"
COLLECTION_NAME = "face_gallery"
# Bu esigin ustundeki benzerlik "ayni kisi" sayilir. Gercek galeriden
# olculdu (3 kisi): intra min 0.471 max 0.681, inter min -0.071 max 0.152.
# 0.30 secildi -- inter max'in ~2 kati altinda (guvenli marj), canli
# videodan kirpilan dusuk kaliteli yuzlere de tolerans birakiyor (intra
# min'den daha rahat). Chroma cosine mesafesi = 1 - benzerlik, normalize
# vektorde eski numpy.dot ile matematiksel olarak ayni.
SIMILARITY_THRESHOLD = 0.30
DET_SIZE = (320, 320)
CHECK_INTERVAL_SEC = 0.1
FACE_GRACE_PERIOD_FRAMES = 120   # appearance_memory.py/botsort_custom.yaml track_buffer ile senkron

# --- Kalabalik sahnede deneme butcesi ---
# Eskiden CHECK_INTERVAL_SEC'te (100ms) SADECE 1 deneme yapilirdi, kadrajdaki
# taninmamis kisi sayisindan BAGIMSIZ -- 7-8 kisilik kalabalikta round-robin
# herkese ~700-800ms'de bir sira veriyordu (gozlemlendi: birileri kadrajda
# sadece birkac saniye kalinca 3-4 deneme sansi buluyor, o anlarin hepsinde
# acisi kotuyse HIC taninmadan cikabiliyordu). CUDA'da deneme basina ~19ms
# oldugu icin (bkz. dosya basi NOT) bir turda birden fazla deneme
# CHECK_INTERVAL_SEC'in (100ms) icine hala rahat sigiyor -- CPU'da
# (~0.4-0.5s/deneme) bu FPS'i cokertir, o yuzden CPU'da eskisi gibi 1'de kalir.
MAX_ATTEMPTS_PER_TICK_CUDA = 4
MAX_ATTEMPTS_PER_TICK_CPU = 1

# --- Isimli kisiler icin "yumusak" esik -- tutarli tekrarla kabul ---
# Kayit fotograflari (yakin/net portre) ile GERCEK guvenlik kamerasi
# acisi/mesafesi arasinda GERCEK bir bosluk olabiliyor -- gercek veride
# olculdu (kamera4.mp4, 1608 gozlem): bir kisinin EN yuksek skoru sadece
# 0.301 (SIMILARITY_THRESHOLD'u BIR KEZ geciyor), 27 gozlem 0.20-0.30
# arasinda kaliyor. Bu KISI YANLIS DEGIL, sadece dusuk benzerlikte --
# tek karede reddetmek yerine, otomatik kayitlarda zaten kullanilan
# "AYNI aday BIRDEN FAZLA kez, GERCEKTEN farkli anlarda tutarli cikarsa
# kabul et" mantigi burada da uygulanir (bkz. _confirm_soft_named_match).
# UC KATMANLI guvenlik (biri delinse digerleri tutar): (1) taban esik
# 0.20, eski inter-max olcumunun (0.152) UZERINDE; (2) MIN_SOFT_MARGIN --
# en yakin komsu FARKLI bir kimlige en yakin 2. adaydan yeterince onde
# olmali (iki isimli kisi karisik cikarsa KABUL ETME); (3) MIN_SOFT_
# MATCH_HITS -- rastgele bir yabancinin sanla BIRDEN FAZLA kez ayni yanlis
# kimlige, farkli zamanlarda, hem margin hem esigi gecerek denk gelmesi
# cok dusuk ihtimal. Kabul edilince embedding GALERIYE eklenir (bkz.
# _growth_eligible) -- bu kameranin gercek acisi ARTIK galeride de var,
# sonraki gorunusler cogunlukla DOGRUDAN 0.30 esigini gecer.
SOFT_SIMILARITY_THRESHOLD = 0.20
# MIN_SOFT_MARGIN sadece bu yumusak dalda DEGIL, _match()'teki HER UC
# komsu-tabanli eslesme (isimli-sert, isimli-yumusak, auto) icin de
# kullanilir -- track kaybolup GERI DONDUGUNDE (ör. yakin temas sonrasi
# tracker'in kendi ID-switch'i) iki aday birbirine yeterince yakinsa
# KILITLENMEZ, ayni track'in gercekte kim oldugu belirsizken yanlis
# (ama "gecerli gorunen") baska bir kisiye atlamaz.
MIN_SOFT_MARGIN = 0.05
MIN_SOFT_MATCH_HITS = 3
SOFT_MATCH_MIN_GAP_SEC = 0.8   # MIN_ENROLL_OBSERVATION_GAP_SEC ile AYNI gerekce

# --- Otomatik kayit kalite kapisi ---
# Tek kotu kareyle (bulanik/yan/uzak) sahte kimlik acilmasin diye. Gercek
# CCTV goruntusunden olculdu (4 kamera, ~425 yuz gozlemi): det_score
# medyan 0.576, yuz boyutu medyan 38px, yaw medyan 0.033, Laplacian medyan
# 875. Webcam/on-yuz varsayimiyla secilen ilk degerler (det>=0.65,
# boyut>=60px) bu acida %0 geciyordu -- asagidakiler gercek dagilimdan.
MIN_DET_SCORE_FOR_ENROLL = 0.55    # eslesmede kullanilan esikten AYRI, kayit icin daha siki taban
MIN_FACE_SIZE_PX = 30              # bbox min kenar (px) -- kucuk/uzak yuzde embedding guvenilmez
MAX_YAW_RATIO = 0.35               # kps goz-burun mesafe asimetrisi -- ucuz yan-bakis proxy'si
MIN_LAPLACIAN_VAR = 80.0           # cv2.Laplacian(gray).var() -- bulanik yuzden kayit acilmaz
MIN_QUALITY_HITS_BEFORE_ENROLL = 2 # tek iyi karede degil, track basina bu kadar birikince kaydet
                                    # (TUMU ayri vektor olarak kaydedilir, bkz. _maybe_auto_enroll)
MIN_ENROLL_OBSERVATION_GAP_SEC = 0.8   # sayilan gozlemler arasi min sure -- ardisik ~ayni pozu
                                        # tekrar saymak yerine gercekten farkli bir andan/aciden
                                        # ikinci bir gozlem zorlar (bkz. dosya basi NOT)

# --- Otomatik ('auto') kayitlara eslesme -- yanlis-birlesme onleme ---
# _match() eskiden kalite kontrolsuzdu -- 23 gercek auto-kayit birbirleriyle
# en fazla 0.289 benzerlik veriyordu, dusuk kaliteli bir sorgu bu tavanin
# hemen ustunde SANSLA yanlis bir auto-kayda carpip iki farkli kisiyi ayni
# "Kişi_NNN" etiketi altinda birlestirebiliyordu (gozlemlendi). Elle-
# kaydedilenler (source='enrolled') icin SIMILARITY_THRESHOLD degismedi --
# sadece 'auto' kaynakli eslesme sikilastirildi.
AUTO_SIMILARITY_THRESHOLD = 0.40   # olculen 0.289 tavanindan marjli, MIN_MATCH_HITS ile birlikte
MIN_MATCH_HITS_BEFORE_LOCK = 2     # ayni track AYNI aday identity_id'yi 2 ayri denemede tutturmali

# --- Sinirli, guvenli buyume (kendi kendine ogrenme) -- ISIMLI DAHIL ---
# Dogrulanan her eslesme (isimli/enrolled dahil, sadece auto DEGIL --
# bkz. _match'teki source=='enrolled' dalinin da _growth_eligible'a
# yazmasi), kaliteli VE zaten depolanmislardan yeterince FARKLIYSA (yakin
# kopya degilse) o kimlige yeni bir vektor olarak eklenir. Amac: kayit
# fotograflari genelde yakin/net/on-yuzken, bu kameranin GERCEK acisi/
# uzakligi cok farkli olabiliyor (gozlemlendi: isimli biri portre
# fotograflarindan taninip once eslesse bile, kamera acisindan tekrar
# gorununce SIMILARITY_THRESHOLD'u tutturamayabiliyor) -- galeri zamanla
# bu kameranin GERCEK gorunumune uyum saglasin diye.
# AUTO_DIVERSITY_CEILING, elle-kaydedilenlerin kendi-ici benzerlik max'ina
# (0.681) yakin -- sadece birebir-ayni kareleri eler, poz/isik farkini
# ELEMEZ. Kisi basina vektor sayisi arttikca yanlis-eslesme riski de arttigi
# icin MAX_LEARNED_EMBEDDINGS_PER_IDENTITY sert bir TOPLAM tavan koyar
# (kayit fotograflari + ogrenilenler birlikte) -- dolunca EN AZ ISE YARAYAN
# 'auto' vektor YENISIYLE DEGISTIRILIR (bkz. _record_hit/_maybe_add_embedding),
# sessizce atlanmaz -- aksi halde galeri, tavana ilk ulasan (gerekirse kotu/
# nadir) vektorlerde SONSUZA KADAR donup kalirdi. Her vektorun metadata'sinda
# bir "hits" sayaci tutulur (o vektor bir sorguda en yakin komsu olarak
# KAZANDIGINDA +1, bkz. _record_hit) -- eviction sadece source='auto'
# vektorler arasindan en dusuk hits'e sahip olani secer, 'enrolled'
# (kullanicinin elle sectigi referans fotograflar) HICBIR ZAMAN silinmez.
MAX_LEARNED_EMBEDDINGS_PER_IDENTITY = 8
AUTO_DIVERSITY_CEILING = 0.65

# Tek oturumda coklu-aci ogrenme (burst capture) -- CHECK_INTERVAL_SEC'ten
# TAMAMEN AYRI butce/pointer, henuz taninmamis birini cozme onceligini
# etkilemesin diye. Yuz cikarma appearance ReID'den pahali oldugu icin
# appearance'in REFRESH_INTERVAL_SEC'inden (1.0s) daha yavas secildi.
FACE_REFRESH_INTERVAL_SEC = 2.0

# --- Devamlilik dogrulamasi: ham tracker'in KENDI ID-switch hatasini yakalamak ---
# Iki kisi yan yana/carpisarak gectiginde BoT-SORT'un KENDI ic kutu-ID
# eslestirmesi bazen YANLIS yapilir -- ayni ham track_id ANSIZIN farkli bir
# GERCEK kisiye ait olmaya baslar, ama self.identified[track_id] SONSUZA
# KADAR ilk cozulen etikette KALIRDI (gozlemlendi: iki kisi yan yana gecince
# etiketleri karisti). Burst-refresh sirasinda taze yuz embedding'i,
# GALERIDE (chroma) baska bir kimlige SIMILARITY_THRESHOLD'un UZERINDE
# eslesirse -- ve bu IDENTITY_MISMATCH_STREAK kez UST USTE tekrarlanirsa
# (tek karelik yanlis-tespit/kotu acidan degil) -- eski etiket ATILIR,
# track SIFIRDAN cozulur (bkz. _check_identity_mismatch).
IDENTITY_MISMATCH_STREAK = 2
PRIORITY_REFRESH_INTERVAL_SEC = 0.3   # yakin temas sonrasi -- FACE_REFRESH_INTERVAL_SEC'ten (2.0s) cok daha sik

# --- Mekansal yeniden-baglanti: konum sureklidigini bir kimlik sinyali olarak kullan ---
# Gercek veride bulundu: IDENTITY_MISMATCH_STREAK/duplicate-guard/MIN_SOFT_
# MARGIN UCU birden BOSTA kalabiliyor -- cunku track kaybolup DONDUGUNDE
# yeniden sorgu, GALERI GENELINDE en yakin komsuyu ariyor ve bazen baska
# birine KARARLI (belirsiz DEGIL, marj kontrolunun yakalayamayacagi kadar
# net) sekilde yanlislikla kilitleniyor. Ama gozden kacan BEDAVA bir ipucu
# var: bir track TAM O NOKTADA kayboluyorsa ve kisa sure sonra baska bir
# track TAM O NOKTADA (ya da cok yakininda) douyorsa, bu neredeyse kesin
# AYNI kisi -- rastgele bir yabancinin TAM o pikselde, o kadar kisa surede
# belirmesi ihtimal disi. Bu yuzden yeni bir track ilk gorulduğunde, once
# GALERI GENELINDE degil, SADECE bu "mekansal aday"in kendi embedding'lerine
# karsi (daha DUSUK bir esikle, SOFT_SIMILARITY_THRESHOLD -- guclu bagimsiz
# kanit oldugu icin) kontrol edilir; tutarsa GLOBAL aramaya hic gerek kalmaz.
SPATIAL_RELINK_MAX_FRAMES = 60      # ~2.5s @ 23fps -- bu kadar kare icinde AYNI yerde donerse aday sayilir
SPATIAL_RELINK_MAX_DIST_PX = 80     # ayak noktalari arasi max mesafe (px)


def _box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _face_quality_ok(face, crop):
    """
    Otomatik kayit icin yuzun yeterince "temiz" olup olmadigina bakar --
    hepsi zaten hesaplanmis (face.det_score/bbox/kps) veya ucuz (Laplacian,
    kucuk kirpim uzerinde) sinyaller, yeni bir model YOK.
    """
    if face.det_score < MIN_DET_SCORE_FOR_ENROLL:
        return False

    x1, y1, x2, y2 = face.bbox
    if (x2 - x1) < MIN_FACE_SIZE_PX or (y2 - y1) < MIN_FACE_SIZE_PX:
        return False

    kps = face.kps
    if kps is None or len(kps) < 3:
        return False
    left_eye, right_eye, nose = kps[0], kps[1], kps[2]
    d_l = np.linalg.norm(nose - left_eye)
    d_r = np.linalg.norm(nose - right_eye)
    yaw_ratio = abs(d_l - d_r) / (d_l + d_r + 1e-6)
    if yaw_ratio > MAX_YAW_RATIO:
        return False

    fx1, fy1, fx2, fy2 = map(int, face.bbox)
    fx1, fy1 = max(0, fx1), max(0, fy1)
    face_crop = crop[fy1:fy2, fx1:fx2]
    if face_crop.size == 0:
        return False
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < MIN_LAPLACIAN_VAR:
        return False

    return True


def _face_crop(face, crop):
    """box-kirpimi (crop) icinden SADECE yuz dikdortgenini keser --
    kucuk resim (thumbnail) olarak saklamak icin, tum govdeyi degil.
    _face_quality_ok'taki AYNI sinir-kirpma deseni."""
    fx1, fy1, fx2, fy2 = map(int, face.bbox)
    h, w = crop.shape[:2]
    fx1, fy1 = max(0, fx1), max(0, fy1)
    fx2, fy2 = min(w, fx2), min(h, fy2)
    return crop[fy1:fy2, fx1:fx2]


class FaceIdentifier:
    def __init__(self, registry, chroma_path=CHROMA_PATH, identity_store=None, auto_enroll_enabled=True):
        ctx_id = 0 if torch.cuda.is_available() else -1
        print(f"\n[BİLGİ] Yüz Tanıma Modeli Yükleniyor (buffalo_l, detection+recognition, "
              f"{'CUDA' if ctx_id >= 0 else 'CPU'})...")
        self.app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"])
        self.app.prepare(ctx_id=ctx_id, det_size=DET_SIZE)
        # bkz. MAX_ATTEMPTS_PER_TICK_* NOT -- kalabalik sahnede tur basina
        # kac deneme yapilabilecegi donanima gore degisir.
        self._max_attempts_per_tick = MAX_ATTEMPTS_PER_TICK_CUDA if ctx_id >= 0 else MAX_ATTEMPTS_PER_TICK_CPU
        self.chroma_path = chroma_path   # face_thumbnails.py -- kucuk resimler chroma_db'nin YANINA yazilir
        self.collection = self._load_collection(chroma_path)
        # count() her karede tekrar tekrar sormamak icin BIR KERE olculup
        # onbelleklendi -- ama otomatik kayit koleksiyonu OTURUM ICINDE
        # buyutebiliyor artik (bkz. _maybe_auto_enroll), o yuzden orada
        # elle True'ya cekiliyor. enroll_faces.py/review_identities.py hala
        # AYNI ANDA calismamasi gereken AYRI process'ler (bkz. o dosyalardaki not).
        self.has_gallery = self.collection.count() > 0

        # registry: TrackingPipeline'dan gelen, AppearanceMemory ile PAYLASILAN
        # tek kimlik defteri (bkz. src/core/identity_registry.py). Ayni isim
        # HER ZAMAN ayni person_id'yi alir, appearance_memory'nin verdigi
        # id'lerle AYNI sayacdan geldigi icin ikisi arasinda cakisma olmaz.
        self.registry = registry
        # identity_store: registry'nin de kullandigi AYNI kalici depo (bkz.
        # src/core/identity_store.py) -- burada DOGRUDAN kullaniliyor cunku
        # registry sadece ISIMLI/onay-bekleyen kisiler icin ince bir RAM
        # onbellegi, pending kayit acmak/last_seen guncellemek gibi islemler
        # onbellege girmeden dogrudan kalici depoya yazilmali.
        self.identity_store = identity_store
        self.auto_enroll_enabled = auto_enroll_enabled and identity_store is not None

        self.identified = {}   # {track_id: (identity_id, etiket, status)} -- track omru boyunca kalici
        self._enroll_candidates = {}  # {track_id: {"embedding","det_score","hits"}} -- bkz. _maybe_auto_enroll
        self._match_candidates = {}   # {track_id: {"identity_id","embedding","det_score","hits"}} --
                                        # otomatik esleme dogrulamasi, bkz. _match/MIN_MATCH_HITS_BEFORE_LOCK
        self._soft_match_candidates = {}  # {track_id: {"identity_id","embedding","det_score","hits",
                                            # "last_hit_time"}} -- isimli "yumusak" esik dogrulamasi,
                                            # bkz. _confirm_soft_named_match/SOFT_SIMILARITY_THRESHOLD
        self._growth_eligible = {}    # {track_id: True} -- self.identified'daki hangi girislerin
                                        # burst-refresh ile YENI ogrenilmis embedding alabilecegini
                                        # isaretler (bkz. resolve() burst-refresh blogu). ISIMLI VE
                                        # auto ESLEsmeler ICIN doldurulur (_match'teki iki dal da
                                        # yazar) -- galeri, kamera acisina zamanla uyum saglasin diye.
                                        # SOZLUK, set DEGIL -- evict_stale_tracks .pop(tid, None)
                                        # cagiriyor, set.pop() bunu kabul etmez.
        self.last_seen_frame = {}     # {track_id: son goruldugu kare no} -- bkz. track_liveness.py
        self._frame_no = 0
        self.last_check_time = 0.0
        self._rr_pointer = 0   # ayni anda birden fazla taninmamis kisi varsa hangisinin sirasi geldi
        self.last_refresh_time = 0.0   # burst-refresh icin AYRI zamanlayici, bkz. FACE_REFRESH_INTERVAL_SEC
        self._refresh_rr_pointer = 0   # burst-refresh icin AYRI round-robin, _rr_pointer'i PAYLASMAZ
        self.last_priority_refresh_time = 0.0  # yakin-temas oncelikli kontrol icin AYRI zamanlayici
        self._priority_rr_pointer = 0          # yakin-temas oncelikli kontrol icin AYRI round-robin
        self._active_identity_ids_this_frame = set()  # bkz. resolve()/_match() basindaki NOT
        self._last_box = {}       # {track_id: son gorulen kutu} -- TUM track'ler icin (cozulmus/cozulmemis)
        self._recently_lost = {}  # {track_id: (kutu, identity_id, etiket, status, kaybolma_karesi)} --
                                    # bkz. SPATIAL_RELINK_*/dosya basi NOT
        self._identity_mismatch_streak = {}  # {track_id: ust uste kac kez tutarsiz} -- bkz.
                                               # IDENTITY_MISMATCH_STREAK/_check_identity_mismatch

    @staticmethod
    def _load_collection(chroma_path):
        # get_or_create: enroll_faces.py hic calistirilmamis olsa BILE
        # (koleksiyon hic yoksa) otomatik kayit sifirdan baslayabilsin diye
        # -- eskiden get_collection() ile "yoksa None don" davranisi vardi,
        # o zaman auto-enroll icin de koleksiyon lazim oldugundan artik
        # gecerli degil. enroll_faces.py'deki _get_collection ile AYNI
        # yapilandirma (hnsw/cosine).
        client = chromadb.PersistentClient(path=chroma_path)
        collection = client.get_or_create_collection(
            COLLECTION_NAME,
            configuration={"hnsw": {"space": "cosine"}},
        )
        count = collection.count()
        if count == 0:
            print(f"[UYARI] Yüz koleksiyonu boş: {chroma_path} -- önce enroll_faces.py "
                  f"çalıştır ya da otomatik kaydın kendiliğinden dolmasını bekle. "
                  f"Şimdilik kimse tanınmayacak.")
        else:
            print(f"[BİLGİ] Yüz koleksiyonu yüklendi: {chroma_path} ({count} yüz vektörü)")
        return collection

    def resolve(self, frame, boxes, track_ids, priority_tids=None):
        """
        boxes/track_ids ile AYNI sirada (display_ids, names, statuses) doner.
        display_ids: taninan/onay-bekleyen kisi icin identity_store'dan gelen
        KALICI identity_id (kadraja her giris-cikista, hatta ham track_id
        degisse bile, HATTA process yeniden baslasa bile ayni kalir);
        taninmayan icin ham track_id (elimizdeki tek bilgi o, appearance_memory
        devreye girene kadar).
        names: taninmiyorsa/kaydedilmediyse None, aksi halde gercek isim ya
        da "Kişi_NNN" gibi gecici etiket.
        statuses: 'named' | 'pending_review' | None (henuz hic cozulmedi).
        Zaten taninmis track'ler icin tekrar kontrol YAPILMAZ. Bu karede
        toplamda EN FAZLA BIR deneme yapilir (throttle, yukaridaki not (1)).
        priority_tids: yakin zamanda baska bir kutuyla cakismis track_id'ler
        (bkz. tracking_pipeline.py) -- bunlar devamlilik dogrulamasinda
        normal butceyi beklemez, cok daha sik kontrol edilir.
        """
        self._frame_no += 1
        for tid in track_ids:
            self.last_seen_frame[tid] = self._frame_no
        self._clean_lost()

        # Mekansal yeniden-baglanti defteri (bkz. SPATIAL_RELINK_* / dosya
        # basi NOT): bu karede artik gorunmeyen ama daha once cozulmus
        # track'lerin son konumu/kimligi kaydedilir, cok eskiyenler silinir.
        current_tid_set = set(track_ids)
        for old_tid, (identity_id, name, status) in self.identified.items():
            if old_tid not in current_tid_set and old_tid not in self._recently_lost:
                last_box = self._last_box.get(old_tid)
                if last_box is not None:
                    self._recently_lost[old_tid] = (last_box, identity_id, name, status, self._frame_no)
        stale = [tid for tid, entry in self._recently_lost.items()
                 if self._frame_no - entry[4] > SPATIAL_RELINK_MAX_FRAMES]
        for tid in stale:
            del self._recently_lost[tid]
        for box, tid in zip(boxes, track_ids):
            self._last_box[tid] = box

        # resolved[i]: (identity_id, etiket, status) ya da None (henuz cozulmedi)
        resolved = [self.identified.get(tid) for tid in track_ids]

        # Bir kisi AYNI ANDA iki yerde OLAMAZ -- su an baska bir GORUNEN
        # track'e atanmis bir identity_id'ye yeni bir eslesme (bkz. _match/
        # _confirm_auto_match/_confirm_soft_named_match) izin verilmez
        # (bkz. dosya basi NOT: gozlemlendi, iki farkli kisi ayni anda ayni
        # "Kişi_NNN" etiketini almisti).
        self._active_identity_ids_this_frame = {r[0] for r in resolved if r is not None}

        if self.has_gallery or self.auto_enroll_enabled:
            now = time.time()
            if now - self.last_check_time >= CHECK_INTERVAL_SEC:
                pending = [i for i, r in enumerate(resolved) if r is None]
                if pending:
                    # Buyukten kucuge sirala -- kameraya yakin/buyuk kisinin yuzu
                    # net cikma ihtimali daha yuksek, throttle butcesi ona once
                    # harcansin (round-robin hala adil, sadece sira boyuta gore).
                    pending.sort(key=lambda i: _box_area(boxes[i]), reverse=True)
                    self.last_check_time = now
                    # bkz. MAX_ATTEMPTS_PER_TICK_* NOT -- kalabalik sahnede
                    # (pending buyukse) tek deneme yetersiz kalirdi.
                    attempts = min(len(pending), self._max_attempts_per_tick)
                    for _ in range(attempts):
                        idx = pending[self._rr_pointer % len(pending)]
                        self._rr_pointer += 1
                        if resolved[idx] is not None:
                            continue   # bu turda zaten cozuldu

                        track_id = track_ids[idx]
                        match = self._try_spatial_relink(frame, boxes[idx], track_id)
                        if match is None:
                            match = self._match(frame, boxes[idx], track_id)
                        if match is not None:
                            self.identified[track_id] = match
                            resolved[idx] = match

        # Tek oturumda coklu-aci ogrenme + devamlilik dogrulamasi: zaten
        # cozulmus track'lerden birini (round-robin, CHECK_INTERVAL_SEC'ten
        # AYRI butce/pointer) periyodik yeniden dener. Guvenlik esikleri
        # _maybe_add_embedding'de degismiyor, sadece deneme sikligi burada.
        # AYRICA: taze embedding hala AYNI kimlige mi ait kontrol edilir --
        # bkz. IDENTITY_MISMATCH_STREAK/dosya basi NOT (ham tracker'in
        # KENDI ID-switch hatasini yakalamak icin, appearance_memory.py'deki
        # AYNI desen/gerekce).
        now_refresh = time.time()
        priority_tids = priority_tids or set()
        eligible = [i for i, tid in enumerate(track_ids) if tid in self._growth_eligible]
        priority_eligible = [i for i in eligible if track_ids[i] in priority_tids]

        refresh_idx = None
        if priority_eligible and now_refresh - self.last_priority_refresh_time >= PRIORITY_REFRESH_INTERVAL_SEC:
            # Yakin temas gordu (bkz. tracking_pipeline.py dosya basi NOT) --
            # normal FACE_REFRESH_INTERVAL_SEC butcesini BEKLEMEZ, cok daha
            # sik (PRIORITY_REFRESH_INTERVAL_SEC) dogrulanir.
            self.last_priority_refresh_time = now_refresh
            refresh_idx = priority_eligible[self._priority_rr_pointer % len(priority_eligible)]
            self._priority_rr_pointer += 1
        elif eligible and now_refresh - self.last_refresh_time >= FACE_REFRESH_INTERVAL_SEC:
            self.last_refresh_time = now_refresh
            refresh_idx = eligible[self._refresh_rr_pointer % len(eligible)]
            self._refresh_rr_pointer += 1

        if refresh_idx is not None:
            track_id = track_ids[refresh_idx]
            identity_id, name, status = self.identified[track_id]
            detected = self._detect_best_face(frame, boxes[refresh_idx])
            if detected is not None:
                face, crop, quality_ok = detected
                if quality_ok:
                    embedding = face.normed_embedding
                    mismatch_id = self._check_identity_mismatch(embedding, identity_id)
                    if mismatch_id is None:
                        self._identity_mismatch_streak[track_id] = 0
                        self._maybe_add_embedding(identity_id, embedding, name, status, _face_crop(face, crop))
                    else:
                        streak = self._identity_mismatch_streak.get(track_id, 0) + 1
                        self._identity_mismatch_streak[track_id] = streak
                        if streak >= IDENTITY_MISMATCH_STREAK:
                            print(f"[BİLGİ] Yüz tutarsızlığı yakalandı: ham track {track_id} "
                                  f"\"{name}\" -> yeniden çözülecek (muhtemel tracker ID-switch).")
                            del self.identified[track_id]
                            self._growth_eligible.pop(track_id, None)
                            self._identity_mismatch_streak[track_id] = 0

        display_ids = [(r[0] if r else track_id) for r, track_id in zip(resolved, track_ids)]
        names = [r[1] if r else None for r in resolved]
        statuses = [r[2] if r else None for r in resolved]
        return display_ids, names, statuses

    def _detect_best_face(self, frame, box):
        """
        box icin insightface ile en iyi (en yuksek det_score) yuzu bulur --
        _match VE burst-refresh (bkz. resolve) ARASINDA PAYLASILAN ortak
        adim, kirpma/kalite hesabi iki yerde TEKRARLANMASIN diye. Yuz yoksa/
        kirpim bossa None doner, aksi halde (face, crop, quality_ok) uclusu.
        """
        x1, y1, x2, y2 = map(int, box)
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        faces = self.app.get(crop)
        if not faces:
            return None
        face = max(faces, key=lambda f: f.det_score)
        return face, crop, _face_quality_ok(face, crop)

    def _try_spatial_relink(self, frame, box, track_id):
        """
        Bkz. SPATIAL_RELINK_*/dosya basi NOT: bu track kisa sure once AYNI
        yerde kaybolan cozulmus bir track'in devami olabilir mi diye bakar.
        Oyle bir aday varsa GALERI GENELINDE degil SADECE o adayin kendi
        embedding'lerine karsi (SOFT_SIMILARITY_THRESHOLD ile) kontrol eder
        -- global aramanin yanlislikla BASKA birine kilitlenmesini
        (gozlemlendi) onlemenin yolu, global aramaya hic basvurmamak. Aday
        yoksa/tutmazsa None -- cagiran normal _match()'e duser.
        """
        if not self._recently_lost:
            return None
        point = foot_point(box)
        best_tid, best_dist = None, SPATIAL_RELINK_MAX_DIST_PX
        for old_tid, entry in self._recently_lost.items():
            old_point = foot_point(entry[0])
            dist = ((point[0] - old_point[0]) ** 2 + (point[1] - old_point[1]) ** 2) ** 0.5
            if dist < best_dist:
                best_tid, best_dist = old_tid, dist
        if best_tid is None:
            return None

        _, identity_id, name, status, _ = self._recently_lost[best_tid]
        if identity_id in self._active_identity_ids_this_frame:
            return None   # aday zaten baska bir track'te aktif -- cakisma

        detected = self._detect_best_face(frame, box)
        if detected is None:
            return None
        face, crop, quality_ok = detected

        existing = self.collection.get(where={"identity_id": identity_id}, include=["embeddings", "metadatas"])
        existing_embeddings = existing.get("embeddings")
        if existing_embeddings is None or len(existing_embeddings) == 0:
            return None
        existing_ids = existing.get("ids") or []
        existing_metadatas = existing.get("metadatas") or []
        embedding = face.normed_embedding
        sims = [float(np.dot(embedding, np.asarray(e))) for e in existing_embeddings]
        best_idx = int(np.argmax(sims))
        similarity = sims[best_idx]
        if similarity <= SOFT_SIMILARITY_THRESHOLD:
            return None

        del self._recently_lost[best_tid]
        if self.identity_store is not None:
            self.identity_store.touch_last_seen(identity_id)
        self._record_hit(existing_ids[best_idx], existing_metadatas[best_idx])
        if quality_ok:
            self._maybe_add_embedding(identity_id, embedding, name, status, _face_crop(face, crop))
        self._growth_eligible[track_id] = True
        print(f"[BİLGİ] Mekansal yeniden bağlantı: ham track {track_id} -> \"{name}\" "
              f"(önceki track {best_tid}, {best_dist:.0f}px, benzerlik {similarity:.3f}).")
        return identity_id, name, status

    def _check_identity_mismatch(self, embedding, expected_identity_id):
        """
        embedding, galeride (chroma) expected_identity_id'DEN BASKA bir
        kimlige SIMILARITY_THRESHOLD'un uzerinde eslesirse o kimligin
        identity_id'sini dondurur (bkz. IDENTITY_MISMATCH_STREAK/dosya
        basi NOT); aksi halde None. TEK basina "yeniden coz" KARARI
        VERMEZ -- cagiran, ust uste kac kez tetiklendigini sayar.
        """
        result = self.collection.query(
            query_embeddings=[embedding.tolist()], n_results=1,
            include=["metadatas", "distances"],
        )
        if not result["ids"][0]:
            return None
        nearest_identity = result["metadatas"][0][0].get("identity_id")
        nearest_similarity = 1.0 - result["distances"][0][0]
        if nearest_identity is not None and nearest_identity != expected_identity_id \
                and nearest_similarity > SIMILARITY_THRESHOLD:
            return nearest_identity
        return None

    def _match(self, frame, box, track_id):
        """
        Galeride eslesme ararsa; bulamaz ve auto-enroll ACIKSA kalite
        kapisindan gecen bir aday biriktirir/kaydeder. (identity_id, etiket,
        status) ya da None dondurur.
        """
        detected = self._detect_best_face(frame, box)
        if detected is None:
            return None
        face, crop, quality_ok = detected
        embedding = face.normed_embedding

        if self.has_gallery:
            # n_results=2: en yakin komsu + (varsa) 2. en yakin -- "yumusak"
            # isimli eslesmede iki adayin arasindaki farka (margin) bakmak
            # icin, bkz. SOFT_SIMILARITY_THRESHOLD. Sorgu isimli/onay-
            # bekleyen ayrimi yapmadan TUM galeriye bakar -- onceden auto-
            # enroll edilmis biri de ayni identity_id ile eslesir.
            result = self.collection.query(
                query_embeddings=[embedding.tolist()],
                n_results=2,
                include=["metadatas", "distances"],
            )
            if result["ids"][0]:
                distance = result["distances"][0][0]
                similarity = 1.0 - distance   # cosine mesafesi -> benzerlik (bkz. yukaridaki NOT)
                metadata = result["metadatas"][0][0]
                winning_id = result["ids"][0][0]   # bkz. _record_hit/MAX_LEARNED_EMBEDDINGS_PER_IDENTITY NOT
                source = metadata.get("source", "enrolled")   # damgasiz eski kayit = enrolled

                second_similarity = None
                if len(result["ids"][0]) > 1:
                    second_metadata = result["metadatas"][0][1]
                    if second_metadata.get("identity_id") != metadata.get("identity_id"):
                        second_similarity = 1.0 - result["distances"][0][1]

                if source == "enrolled":
                    # Elle kaydedilen kisiler -- kalite kontrolsuz, SIMILARITY_
                    # THRESHOLD (0.30) yeterli.
                    if similarity > SIMILARITY_THRESHOLD:
                        if second_similarity is not None and (similarity - second_similarity) < MIN_SOFT_MARGIN:
                            return None   # iki isimli aday birbirine cok yakin (bkz. dosya basi NOT)
                        identity_id = metadata.get("identity_id")
                        if identity_id is None:
                            # Eski (identity_id damgalamadan once yazilmis) kayit --
                            # isimden SQLite'ta bul/olustur, bkz. identity_store.py.
                            identity_id = self.registry.get_or_create_named(metadata["name"])
                        if identity_id in self._active_identity_ids_this_frame:
                            return None   # ayni anda baska bir track zaten bu kimlikte (bkz. resolve() basi NOT)
                        if self.identity_store is not None:
                            self.identity_store.touch_last_seen(identity_id)
                        # Isimli eslesme de buyume icin uygun isaretlenir (bkz.
                        # dosya basi NOT) -- galeri sadece kayit fotograflariyla
                        # DONMUS kalmasin, bu kameranin gercek acisindan da ogrensin.
                        self._growth_eligible[track_id] = True
                        self._record_hit(winning_id, metadata)
                        return identity_id, metadata["name"], metadata.get("status", "named")
                    elif similarity > SOFT_SIMILARITY_THRESHOLD:
                        # Yumusak bolge (bkz. dosya basi NOT) -- kosulsuz return,
                        # asagidaki auto-enroll'a DUSMEZ (ayni track hem isimli
                        # bir adayi dogrularken hem paralelde yeni bir anonim
                        # kimlik acmaya baslamasin diye).
                        #
                        # 2026-08-20: quality_ok ARTIK burada SART DEGIL --
                        # gercek veride gozlemlendi: benzerlik bu bolgeye
                        # giren ("bu galiba filanca") bir kare sirf o anki
                        # acisi/netligi otomatik-kayit kalite kapisini
                        # gecemedigi icin bu daldan HIC gecmiyordu, asagidaki
                        # auto-enroll'a duserek AYNI kisi icin YENI bir
                        # yabanci kaydi aciyordu (gozlemlendi: enrolled bir
                        # kisi galeriyle 0.258 benzerlik verdigi halde,
                        # kalite kapisinda takilip kendi "Kişi_NNN" kopyasini
                        # aldi). Guvenlik hala var: MIN_SOFT_MATCH_HITS (3)
                        # + SOFT_MATCH_MIN_GAP_SEC cok-vurus dogrulamasi
                        # degismedi -- SADECE "aday olarak biriktirmeye
                        # baslama" sarti gevsetildi, "kilitlenme" sarti degil.
                        # quality_ok GALERIYE ekleme kararinda (asagida,
                        # bkz. _confirm_soft_named_match) hala kullaniliyor
                        # -- kotu bir kare ASLA kalici referans olarak
                        # SAKLANMAZ, sadece "bu kisi olabilir" kanitina
                        # SAYILIR.
                        if second_similarity is not None and (similarity - second_similarity) < MIN_SOFT_MARGIN:
                            return None   # iki isimli aday birbirine cok yakin -- bu denemede karar verme
                        identity_id = metadata.get("identity_id")
                        if identity_id is None:
                            identity_id = self.registry.get_or_create_named(metadata["name"])
                        if identity_id in self._active_identity_ids_this_frame:
                            return None   # ayni anda baska bir track zaten bu kimlikte
                        self._record_hit(winning_id, metadata)
                        return self._confirm_soft_named_match(
                            track_id, identity_id, metadata["name"], metadata.get("status", "named"),
                            embedding, face.det_score, quality_ok, _face_crop(face, crop),
                        )
                else:
                    # Otomatik kayit -- daha siki esik + kalite kapisi + TEK
                    # denemeyle degil, 2 tutarli denemeyle kilitlenme (bkz.
                    # AUTO_SIMILARITY_THRESHOLD/_confirm_auto_match yorumlari).
                    if quality_ok and similarity > AUTO_SIMILARITY_THRESHOLD:
                        # Iki aday birbirine cok yakinsa (bkz. MIN_SOFT_MARGIN,
                        # ayni aciklama isimli-yumusak dalda) KILITLENME -- bir
                        # track kaybolup GERI DONDUGUNDE (ör. yakin temas
                        # sonrasi) yanlis, ama YETERINCE benzer bir baska
                        # kimlige atlamasin (gozlemlendi: iki kisi cok kisa
                        # sure arayla YER DEGISTIRIR gibi yanlis kilitlenmisti).
                        if second_similarity is not None and (similarity - second_similarity) < MIN_SOFT_MARGIN:
                            return None
                        identity_id = metadata["identity_id"]
                        if identity_id in self._active_identity_ids_this_frame:
                            return None   # ayni anda baska bir track zaten bu kimlikte
                        # status 'pending_review' VEYA (kullanici review_identities.py ile
                        # zaten isimlendirmisse) 'named' olabilir -- source='auto' kalsa
                        # bile status'u OLDUGU GIBI tasiyoruz, sabit deger YAZMIYORUZ.
                        status = metadata.get("status", "pending_review")
                        # Kosulsuz return (None donse bile) -- _maybe_auto_enroll'a
                        # DUSMEZ, aksi halde ayni track hem mevcut kimlige eslesmeyi
                        # dogrularken hem paralelde yeni kimlik adayi biriktirirdi.
                        self._record_hit(winning_id, metadata)
                        return self._confirm_auto_match(
                            track_id, identity_id, metadata["name"], status, embedding, face.det_score,
                            _face_crop(face, crop),
                        )

        if self.auto_enroll_enabled:
            return self._maybe_auto_enroll(track_id, face, crop, quality_ok)
        return None

    def _confirm_auto_match(self, track_id, identity_id, name, status, embedding, det_score, face_image):
        """
        Otomatik ("source"='auto') bir kimlige eslesme TEK denemeyle
        self.identified'a KILITLENMEZ -- ayni track AYNI aday identity_id'yi
        MIN_MATCH_HITS_BEFORE_LOCK kez tutturmali. Farkli bir aday cikarsa
        sayac o adaya sifirlanir (mevcut adayi degil, sadece son adayi takip
        ediyoruz -- basit ve yeterli). Doner: dogrulanirsa (identity_id,
        etiket, status), aksi halde None (hala birikiyor).
        """
        state = self._match_candidates.get(track_id)
        if state is None or state["identity_id"] != identity_id:
            state = {"identity_id": identity_id, "embedding": None, "det_score": -1.0,
                      "face_image": None, "hits": 0}
            self._match_candidates[track_id] = state
        state["hits"] += 1
        if det_score > state["det_score"]:
            state["det_score"] = det_score
            state["embedding"] = embedding
            state["face_image"] = face_image
        if state["hits"] < MIN_MATCH_HITS_BEFORE_LOCK:
            return None

        del self._match_candidates[track_id]
        if self.identity_store is not None:
            self.identity_store.touch_last_seen(identity_id)
        self._maybe_add_embedding(identity_id, state["embedding"], name, status, state["face_image"])
        self._growth_eligible[track_id] = True
        return identity_id, name, status

    def _confirm_soft_named_match(self, track_id, identity_id, name, status, embedding, det_score, quality_ok, face_image):
        """
        Isimli galerideki en yakin komsu SIMILARITY_THRESHOLD'un altinda
        ama SOFT_SIMILARITY_THRESHOLD'un ustundeyse (bkz. dosya basi NOT) --
        _confirm_auto_match ile AYNI desen, ama daha dusuk baslangic
        benzerligi nedeniyle daha fazla tutarlilik istenir: ayni track AYNI
        adayi MIN_SOFT_MATCH_HITS kez, birbirinden en az SOFT_MATCH_MIN_
        GAP_SEC araliklarla (gercekten farkli an/poz) tutturmali.

        2026-08-20: cagiran (_match) artik quality_ok=False olan kareleri
        de buraya "aday" olarak gonderebiliyor (bkz. cagirandaki NOT) --
        KIMLIK onayi (return degeri) kalite'den BAGIMSIZ, ama GALERIYE
        yazilacak embedding icin ayrica en iyi KALITELI karenin izi
        tutulur (quality_embedding/quality_det_score). Hicbir vuruş
        kaliteli degilse kimlik yine de onaylanir (dogru kisiyi tanimak
        icin kalitesiz bir kare bile yeterli kanit olabilir) ama galeriye
        YENI VEKTOR EKLENMEZ -- kotu bir kare kalici referans OLMAZ.
        """
        now = time.time()
        state = self._soft_match_candidates.get(track_id)
        if state is None or state["identity_id"] != identity_id:
            state = {"identity_id": identity_id, "embedding": None, "det_score": -1.0,
                      "hits": 0, "last_hit_time": 0.0,
                      "quality_embedding": None, "quality_det_score": -1.0, "quality_face_image": None}
            self._soft_match_candidates[track_id] = state
        if now - state["last_hit_time"] < SOFT_MATCH_MIN_GAP_SEC:
            return None
        state["last_hit_time"] = now
        state["hits"] += 1
        if det_score > state["det_score"]:
            state["det_score"] = det_score
            state["embedding"] = embedding
        if quality_ok and det_score > state["quality_det_score"]:
            state["quality_det_score"] = det_score
            state["quality_embedding"] = embedding
            state["quality_face_image"] = face_image
        if state["hits"] < MIN_SOFT_MATCH_HITS:
            return None

        del self._soft_match_candidates[track_id]
        if self.identity_store is not None:
            self.identity_store.touch_last_seen(identity_id)
        if state["quality_embedding"] is not None:
            self._maybe_add_embedding(identity_id, state["quality_embedding"], name, status,
                                       state["quality_face_image"])
        self._growth_eligible[track_id] = True
        return identity_id, name, status

    def _record_hit(self, vector_id, metadata):
        """Bir vektorun GERCEK bir eslesmede en yakin komsu olarak
        "kazandigini" isaretler -- MAX_LEARNED_EMBEDDINGS_PER_IDENTITY
        tavani dolunca (bkz. _maybe_add_embedding) hangi 'auto' vektorun
        en az ise yaradigini bulup SADECE onu degistirebilmek icin.
        metadata: cagiranin zaten elinde olan (query/get sonucundan gelen)
        kopya -- gereksiz ekstra bir .get() cagrisi yapmadan 1 arttirilip
        geri yazilir."""
        updated = dict(metadata)
        updated["hits"] = updated.get("hits", 0) + 1
        self.collection.update(ids=[vector_id], metadatas=[updated])

    def _maybe_add_embedding(self, identity_id, embedding, name, status, face_image=None):
        """
        "Kendi kendine ogrenme": dogrulanan bir esleme, o kimligin ZATEN
        sahip oldugu embedding(ler)den yeterince FARKLIYSA (yakin kopya
        DEGILSE) YENI bir Chroma vektoru olarak eklenir -- gelecekteki
        eslesmeler icin daha genis kapsam. embedding buraya gelmeden once
        zaten kalite kapisindan gecmis (bkz. _match, quality_ok kontrolu) --
        burada AYRICA kontrol EDILMIYOR. Kisi basina MAX_LEARNED_EMBEDDINGS_
        PER_IDENTITY tavani var -- dolunca en dusuk "hits"e (bkz. _record_hit)
        sahip 'auto' vektor YENISIYLE DEGISTIRILIR, boylece galeri tavana
        ilk ulastigi haliyle SONSUZA KADAR donup kalmaz, zamanla kisinin
        GERCEKTEN ise yarayan gorunumlerine dogru kayar. 'enrolled'
        (kullanicinin elle sectigi referans fotograflar) HICBIR ZAMAN bu
        sekilde silinmez -- hepsi 'enrolled' ise (silinecek 'auto' aday
        yoksa) ekleme sessizce atlanir. status OLDUGU GIBI yaziliyor
        (kullanici review_identities.py ile zaten isimlendirmisse 'named'
        kalir, sabit 'pending_review' YAZILMAZ). face_image verilirse (yuz
        kirpimi, bkz. _face_crop) ayni vector_id ile bir kucuk resim de
        diske yazilir (bkz. src/core/face_thumbnails.py) -- kullanicinin
        GUI'den "bu kisi gercekten ayni mi" diye gozle kontrol edebilmesi
        icin. None ise (ör. bu cagiran icin henuz face_image takip
        edilmiyorsa) sadece embedding eklenir, resim atlanir.
        """
        existing = self.collection.get(where={"identity_id": identity_id}, include=["embeddings", "metadatas"])
        # DIKKAT: existing["embeddings"] bir numpy array/liste -- "or []" ile
        # bosluk kontrolu YAPILAMAZ (numpy array'in `bool()`u belirsiz hata verir).
        existing_embeddings = existing.get("embeddings")
        if existing_embeddings is None:
            existing_embeddings = []
        existing_ids = existing.get("ids") or []
        existing_metadatas = existing.get("metadatas") or []

        if len(existing_embeddings) > 0:
            max_sim = max(float(np.dot(embedding, np.asarray(e))) for e in existing_embeddings)
            if max_sim > AUTO_DIVERSITY_CEILING:
                return   # yakin kopya, kapsam kazandirmiyor

        if len(existing_embeddings) >= MAX_LEARNED_EMBEDDINGS_PER_IDENTITY:
            auto_candidates = [
                (vid, (md or {}).get("hits", 0))
                for vid, md in zip(existing_ids, existing_metadatas)
                if (md or {}).get("source") == "auto"
            ]
            if not auto_candidates:
                return   # hepsi 'enrolled' -- guvenli tarafta kal, ekleme yapma
            weakest_id, _ = min(auto_candidates, key=lambda item: item[1])
            self.collection.delete(ids=[weakest_id])
            face_thumbnails.delete_thumbnail(self.chroma_path, identity_id, weakest_id)

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        vector_id = f"auto::{identity_id}::{uuid4().hex[:8]}"
        self.collection.add(
            ids=[vector_id],
            embeddings=[embedding.tolist()],
            metadatas=[{
                "name": name, "identity_id": identity_id,
                "status": status, "source": "auto", "enrolled_at": now, "hits": 0,
            }],
        )
        face_thumbnails.save_thumbnail(self.chroma_path, identity_id, vector_id, face_image)

    def _maybe_auto_enroll(self, track_id, face, crop, quality_ok):
        """
        Galeride eslesmeyen bir yuz icin -- kalite kapisindan (bkz.
        _face_quality_ok, _match'te ZATEN hesaplanip buraya gecirilir) AYNI
        track'ten en az MIN_QUALITY_HITS_BEFORE_ENROLL kez, birbirinden en az
        MIN_ENROLL_OBSERVATION_GAP_SEC araliklarla gecince, biriken TUM
        gozlemler AYRI vektorler olarak yeni bir "Kişi_NNN" kimligine kaydedilir
        (status='pending_review') -- tek pozun/anin degil, birden fazla farkli
        pozun galeriye girmesi, kisi acidan degistirip donduğunde (bkz. dosya
        basi not) eslesme sansini artirir. Tek kotu karede kayit ACILMAZ.
        """
        if not quality_ok:
            return None

        now = time.time()
        state = self._enroll_candidates.get(track_id)
        if state is None:
            state = {"embeddings": [], "face_images": [], "last_hit_time": 0.0}
            self._enroll_candidates[track_id] = state
        if now - state["last_hit_time"] < MIN_ENROLL_OBSERVATION_GAP_SEC:
            return None   # onceki sayilan gozlemle cok yakin zamanli, ayni poz sayilir
        state["last_hit_time"] = now
        state["embeddings"].append(face.normed_embedding)
        state["face_images"].append(_face_crop(face, crop))
        if len(state["embeddings"]) < MIN_QUALITY_HITS_BEFORE_ENROLL:
            return None

        identity_id, label = self.identity_store.create_pending()
        now_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        vector_ids = [f"auto::{identity_id}::{uuid4().hex[:8]}" for _ in state["embeddings"]]
        self.collection.add(
            ids=vector_ids,
            embeddings=[e.tolist() for e in state["embeddings"]],
            metadatas=[{
                "name": label, "identity_id": identity_id,
                "status": "pending_review", "source": "auto", "enrolled_at": now_ts, "hits": 0,
            } for _ in state["embeddings"]],
        )
        for vector_id, face_image in zip(vector_ids, state["face_images"]):
            face_thumbnails.save_thumbnail(self.chroma_path, identity_id, vector_id, face_image)
        self.has_gallery = True
        del self._enroll_candidates[track_id]
        self._growth_eligible[track_id] = True
        print(f"[BİLGİ] Yeni kişi otomatik kaydedildi: {label} (identity_id={identity_id}) "
              f"-- review_identities.py ile inceleyip isim verebilirsin.")
        return identity_id, label, "pending_review"

    def _clean_lost(self):
        """self.identified/_enroll_candidates/_match_candidates'i temizler --
        FACE_GRACE_PERIOD_FRAMES kare boyunca gorulmeyenler silinir (tek
        karelik yokluk yetmez, bkz. track_liveness.py)."""
        evict_stale_tracks(self.last_seen_frame, self._frame_no,
                            FACE_GRACE_PERIOD_FRAMES,
                            self.identified, self._enroll_candidates, self._match_candidates,
                            self._soft_match_candidates, self._growth_eligible,
                            self._identity_mismatch_streak)