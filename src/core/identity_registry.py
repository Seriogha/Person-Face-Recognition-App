# =====================================================================
# identity_registry.py
# ---------------------------------------------------------------------
# TUM kisiler (isimli veya isimsiz) icin sabit kalan bir person_id ureten
# merkezi kayit defteri. Iki kalicilik sinifi var (bkz. identity_store.py):
#   - ISIMLI/onay-bekleyen: KALICI, kaynak SQLite (IdentityStore) --
#     burasi sadece RAM onbellegi (get_or_create_named cache miss'te
#     store'a gider).
#   - ISIMSIZ (govde-gorunumu): TAMAMEN RAM, kalici DEGIL -- kiyafet
#     gune gore degisir, gunler-arasi guvenilir bir sinyal degildir.
#
# ID uzayi isarete gore bolunmus: isimli/onay-bekleyen ID'ler SQLite
# AUTOINCREMENT'tan (HER ZAMAN pozitif), isimsiz ID'ler RAM'de -1'den
# asagi sayilir (HER ZAMAN negatif) -- cakisma calisma-zamani
# koordinasyonuna degil, isaret bitine dayanan yapisal bir garanti.
#
# Isimli kayitlar hic silinmez. Isimsiz kayitlar suresiz birikmesin diye:
# (1) UNKNOWN_EXPIRE_SECONDS'tan uzun gorulmeyenler silinir, (2) toplam
# sayi MAX_UNKNOWN_ENTRIES'i asarsa en eski (LRU) kayit silinir.
# =====================================================================

import time
from collections import OrderedDict

import numpy as np

UNKNOWN_SIMILARITY_THRESHOLD = 0.60   # appearance_memory.py'deki DENEYSEL esikle ayni
# Gercek veride (5dk kalabalik koridor) ~16.6 yeni gorunum-ID/dk olculdu --
# eski MAX_UNKNOWN_ENTRIES=50 bu yukte ~3dk hafiza suresine denk geliyordu,
# asil kisitlayan LRU idi (UNKNOWN_EXPIRE_SECONDS nominal degerine hic
# ulasmiyordu). Asagidaki degerler bu olcume gore buyutuldu -- DENEYSEL.
UNKNOWN_EXPIRE_SECONDS = 10 * 60
MAX_UNKNOWN_ENTRIES = 150

# --- Isimli govde-profili (yuz+govde katmanlari birbirinden haberdar olsun diye) ---
# Gercek veride (4 kamera, 48 ham track) olculdu: intra (ayni kisi) min
# 0.120 medyan 0.649, inter (farkli kisi, ayni video) min -0.075 medyan
# 0.190 max 0.764. Esik bazli hata orani: 0.70'te tek-denemelik yanlis-
# pozitif orani %0.4 -- UNKNOWN_SIMILARITY_THRESHOLD'un (0.60) uzerinde
# bilerek gorunur bir marj var.
# ONEMLI: "2 vurusla risk karesi alinir" (%0.4^2) varsayimi test edildi ve
# YANLIS cikti -- gercek olculen bilesik oran %0.35, neredeyse tek-deneme
# kadar (iki vurus bagimsiz degil: ayni kiyafetli kisi cifti ikinci
# denemede de ayni hatayi tekrarlar). Guvenlik MIN_NAMED_BODY_MATCH_HITS'ten
# degil bu esigin yuksekliginden geliyor -- ozellik bu yuzden varsayilan
# kapali (video.appearance_named_matching), %0.35 sifir degil.
NAMED_BODY_MATCH_THRESHOLD = 0.70

# --- Renk histogrami: BAGIMSIZ ikinci kanit (bkz. appearance_memory.py) ---
# NAMED_BODY_MATCH_THRESHOLD (0.70) TEK BASINA govde-eslesmesini neredeyse
# hic tetiklenemez hale getiriyordu -- gercek veride (85sn, 8 kisilik
# kalabalik) 1735 "gorunum" denemesinden SIFIRI eslesti (gozlemlendi,
# 2026-08-20). Sebep yukaridaki olcumde acik: ayni-kisi benzerliginin
# MEDYANI (0.649) bu esigin ALTINDA, ustelik farkli-kisi benzerliginin
# maksimumu (0.764) ayni-kisi medyanindan bile YUKARIDA -- dagilimlar ust
# ucta cakisiyor, esigi tek basina indirmek yanlis-pozitifi de buyutur.
# Kiyafet rengi (HSV histogrami) ReID embedding'inden BAGIMSIZ bir kanit --
# ikisi AYNI ANDA yanilma ihtimali, biri tek basina yanilmaktan dusuk.
# NAMED_BODY_SOFT_THRESHOLD ile NAMED_BODY_MATCH_THRESHOLD arasindaki
# "yumusak bolgede" renk de NAMED_BODY_COLOR_THRESHOLD'u gecerse kabul
# edilir; altindaysa (cok dusuk ReID benzerligi) renk ne olursa olsun
# reddedilir. Renk esigi DENEYSEL -- gercek veriyle olculmedi, ilk deger.
NAMED_BODY_SOFT_THRESHOLD = 0.55
NAMED_BODY_COLOR_THRESHOLD = 0.75

# --- Renk gecerliligi: siyah/beyaz/gri agirlikli kiyafette renk kontrolu KORUMA SAGLAMAZ ---
# Renk histogrami (bkz. appearance_memory.py _color_histogram, HSV H+S,
# 30x32 bin) DUSUK DOYGUNLUKLU (siyah/beyaz/gri) kiyafette ayirt edicilik
# KAYBEDER -- iki FARKLI siyah giyen kisi neredeyse OZDES histogram verir,
# renk kontrolu bu durumda YANLIŞLIKLA her zaman "tutar" gibi gorunup
# yumusak-bolge gevsetmesini GUVENSIZ hale getirir (kirmizi/mavi gibi
# renkli kiyafette calisan renk sinyali, siyah-giyen bir ofis/kurum
# ortaminda calismaz -- gozlemlendi). Bu yuzden kayitli renk profili
# dusuk-doygunluk agirlikliysa yumusak bolge gevsetmesi HIC uygulanmaz,
# o kimlik icin eski sert esige (0.70) donulur.
COLOR_HUE_BINS = 30      # appearance_memory.py _color_histogram ile AYNI olmali
COLOR_SAT_BINS = 32      # appearance_memory.py _color_histogram ile AYNI olmali
COLOR_LOW_SAT_BIN_COUNT = 4       # S ekseninin ilk bu kadar bini "dusuk doygunluk" sayilir
COLOR_LOW_SAT_ENERGY_LIMIT = 0.6  # bu enerjinin UZERINDEyse renk profili "ayirt edici degil"


def _color_is_distinctive(color_hist):
    """color_hist'in siyah/beyaz/gri agirlikli olup olmadigina bakar --
    bkz. yukaridaki NOT. Bos/gecersizse (None) DISTINCTIVE SAYILMAZ
    (guvenli taraf -- renkten emin degilsek renge GUVENME)."""
    if color_hist is None:
        return False
    grid = color_hist.reshape(COLOR_HUE_BINS, COLOR_SAT_BINS)
    low_sat_energy = float(np.sum(grid[:, :COLOR_LOW_SAT_BIN_COUNT] ** 2))
    return low_sat_energy < COLOR_LOW_SAT_ENERGY_LIMIT


class IdentityRegistry:
    def __init__(self, identity_store,
                 unknown_similarity_threshold=UNKNOWN_SIMILARITY_THRESHOLD,
                 unknown_expire_seconds=UNKNOWN_EXPIRE_SECONDS,
                 max_unknown_entries=MAX_UNKNOWN_ENTRIES,
                 named_body_match_threshold=NAMED_BODY_MATCH_THRESHOLD,
                 named_body_soft_threshold=NAMED_BODY_SOFT_THRESHOLD,
                 named_body_color_threshold=NAMED_BODY_COLOR_THRESHOLD):
        # identity_store: src/core/identity_store.py -- isimli/onay-bekleyen
        # kisilerin KALICI kaynagi. Zorunlu bagimlilik (FaceIdentifier'in
        # zaten aldigi chroma_path'e paralel bir desen).
        self._store = identity_store

        self._next_id = -1   # ISIMSIZ/gorunum icin RAM-only sayac -- ASAGI sayar (bkz. yukaridaki NOT)

        self._name_to_id = {}                # {isim: person_id} -- store'un RAM onbellegi
        self._id_to_name = {}                 # {person_id: isim} -- hizli ters bakis

        self._unknown_embeddings = OrderedDict()  # {person_id: embedding} -- LRU sirali
        self._unknown_last_seen = {}              # {person_id: son gorulme zamani (time.time())}

        self._threshold = unknown_similarity_threshold
        self._expire_seconds = unknown_expire_seconds
        self._max_unknown = max_unknown_entries

        # Isimli govde-profilleri -- KALICI DEGIL (kiyafet gune gore degisir),
        # kapasite/expiry sinirlanmiyor (gercek identity_id'lerle sinirli,
        # _id_to_name ile ayni emsal -- zaten kucuk/yavas buyuyen bir kume).
        self._named_embeddings = {}       # {identity_id: embedding}
        self._named_color_profiles = {}   # {identity_id: renk histogrami vektoru} -- bkz. dosya basi NOT
        self._named_threshold = named_body_match_threshold
        self._named_soft_threshold = named_body_soft_threshold
        self._named_color_threshold = named_body_color_threshold

    # ---------------- ISIMLI ----------------

    def get_or_create_named(self, name):
        """
        Ayni isim HER ZAMAN ayni id'yi alir -- SADECE bu oturumda degil,
        process yeniden baslasa BILE (kaynak SQLite, bkz. yukaridaki NOT).
        RAM onbellek miss ise store'a gidilir (store zaten ayni ismi
        bulursa AYNI id'yi dondurur, yoksa yenisini acar).
        """
        if name in self._name_to_id:
            return self._name_to_id[name]
        person_id = self._store.get_or_create_named(name)
        self._name_to_id[name] = person_id
        self._id_to_name[person_id] = name
        return person_id

    def get_name(self, person_id):
        """RAM onbellegi sadece get_or_create_named'dan gecen (gercekten
        'named') kisileri icerir -- otomatik kaydedilen 'Kişi_NNN' etiketleri
        (identity_store.create_pending, bkz. face_identifier.py) bu yoldan
        HIC gecmez. Onbellekte yoksa kalici depodan (SQLite) sorgulanip
        onbelleklenir -- boylece herhangi bir GECERLI identity_id icin
        (isimli ya da onay-bekleyen) calisan tam bir API olur."""
        if person_id in self._id_to_name:
            return self._id_to_name[person_id]
        row = self._store.get_identity(person_id)
        if row is None:
            return None
        label = row["label"]
        self._id_to_name[person_id] = label
        return label

    # ---------------- ISIMSIZ ----------------

    def resolve_unknown(self, embedding):
        """
        Govde-gorunumu embedding'i icin id doner -- bilinen isimsiz
        kisilerin embedding'leriyle karsilastirir, esik ustunde en iyi
        eslesme varsa AYNI id'yi, yoksa sayacdan YENI bir id doner.
        """
        self._prune_expired()

        best_id, best_score = None, self._threshold
        for person_id, known_embedding in self._unknown_embeddings.items():
            score = float(np.dot(embedding, known_embedding))
            if score > best_score:
                best_id, best_score = person_id, score

        now = time.time()
        if best_id is not None:
            self._unknown_embeddings[best_id] = embedding
            self._unknown_embeddings.move_to_end(best_id)
            self._unknown_last_seen[best_id] = now
            return best_id

        person_id = self._next_id
        self._next_id -= 1   # asagi sayar -- HER ZAMAN negatif, SQLite'tan gelen pozitif id'lerle cakismaz
        self._unknown_embeddings[person_id] = embedding
        self._unknown_last_seen[person_id] = now
        self._enforce_capacity()
        return person_id

    def update_unknown_embedding(self, person_id, embedding):
        """Aktif takip suresince embedding'i tazeler (poz/isik degisimine karsi)."""
        if person_id not in self._unknown_embeddings:
            return
        self._unknown_embeddings[person_id] = embedding
        self._unknown_embeddings.move_to_end(person_id)
        self._unknown_last_seen[person_id] = time.time()

    # ---------------- Isimli govde-profili (bkz. dosya basi NOT) ----------------

    def match_named_body(self, embedding, color_hist=None):
        """
        Salt-okunur en-yakin-komsu -- resolve_unknown'un aksine YENI kayit
        ACMAZ, sadece var olan isimli profillerle karsilastirir. Karar
        (kilitleme/deneme sayisi) cagiran (AppearanceMemory) tarafinda --
        burasi sadece "su an en iyi eslesme ne" sorusuna cevap verir.

        Iki asamali kabul (bkz. dosya basi NOT): (1) ReID benzerligi
        NAMED_BODY_MATCH_THRESHOLD (0.70) ustundeyse renk kontrolsuz kabul
        -- eskisiyle AYNI guvenlik seviyesi. (2) NAMED_BODY_SOFT_THRESHOLD
        (0.55) ile 0.70 arasindaki "yumusak bolgede" -- color_hist
        VERILMISSE VE o kimligin kayitli renk profiliyle
        NAMED_BODY_COLOR_THRESHOLD ustunde eslesirse yine kabul; renk
        yoksa/tutmazsa reddedilir. Doner: (identity_id, ReID benzerligi)
        ya da hicbiri tutmuyorsa None.
        """
        best_id, best_score = None, self._named_soft_threshold
        for identity_id, known_embedding in self._named_embeddings.items():
            score = float(np.dot(embedding, known_embedding))
            if score > best_score:
                best_id, best_score = identity_id, score
        if best_id is None:
            return None
        if best_score > self._named_threshold:
            return best_id, best_score

        # Yumusak bolge -- renk de BAGIMSIZ olarak tutmali (bkz. dosya basi NOT).
        if color_hist is None:
            return None
        known_color = self._named_color_profiles.get(best_id)
        if known_color is None:
            return None
        if not _color_is_distinctive(known_color):
            return None   # siyah/beyaz/gri agirlikli -- renk bu kimlik icin GUVENILIR DEGIL (bkz. NOT)
        color_score = float(np.dot(color_hist, known_color))
        if color_score < self._named_color_threshold:
            return None
        return best_id, best_score

    def update_named_body(self, identity_id, embedding, color_hist=None):
        """Ekle/guncelle -- appearance_memory yuzle taninan bir track'i ILK
        gordugunde de, periyodik tazelerken de bunu cagirir (create/refresh
        ayrimi yok, resolve_unknown'un aksine buraya YENI id ASLA basilmaz,
        sadece ZATEN var olan gercek bir identity_id'ye yazilir). color_hist
        verilmezse (ör. enable_named_match kapali cagiran eski kod) sadece
        ReID profili guncellenir, renk profiline dokunulmaz."""
        self._named_embeddings[identity_id] = embedding
        if color_hist is not None:
            self._named_color_profiles[identity_id] = color_hist

    # ---------------- Bakim ----------------

    def _prune_expired(self):
        now = time.time()
        expired = [pid for pid, t in self._unknown_last_seen.items()
                   if now - t > self._expire_seconds]
        for pid in expired:
            self._unknown_embeddings.pop(pid, None)
            self._unknown_last_seen.pop(pid, None)

    def _enforce_capacity(self):
        while len(self._unknown_embeddings) > self._max_unknown:
            oldest_id, _ = self._unknown_embeddings.popitem(last=False)
            self._unknown_last_seen.pop(oldest_id, None)