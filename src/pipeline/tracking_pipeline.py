import cv2
import csv
import time
from pathlib import Path
from datetime import datetime, timezone
from src.core import scene_snapshots
from src.core.config import ConfigLoader
from src.core.identity_registry import IdentityRegistry
from src.core.identity_store import IdentityStore
from src.core.track_liveness import evict_stale_tracks
from src.inference.person_detector import PersonDetector
from src.core.utils import draw_tracking_info, draw_info_panel
from src.pipeline.face_identifier import FaceIdentifier
from src.pipeline.appearance_memory import AppearanceMemory

# --- Track olgunluk filtresi ("phantom" ham track bastırma) ---
# Gercek veride (2000 kare) zaten aktif bir track'ten 3.9px otede, sadece
# 3 kare yasayan bir ham BoT-SORT track_id'si gozlemlendi -- taban
# tracker'in kendi mikro-kararsizligi, cozumleme katmanlarina (isim/
# gorunum denemesi, CSV, ekran kutusu) sizarsa goze batan bir "titreme"
# olur. Esik bu 3 kareyi rahatca asan bir marj birakiyor -- DENEYSEL.
MIN_TRACK_MATURITY_SIGHTINGS = 5
TRACK_MATURITY_GRACE_PERIOD_FRAMES = 120   # diger GRACE_PERIOD sabitleriyle (track_liveness.py) ayni deger

# --- Yakin temas tespiti -- ID-switch riskinin en yuksek oldugu an ---
# BoT-SORT'un kendi kutu-ID eslestirmesi iki kisi kutulari cakisacak kadar
# yaklastiginda yanilabiliyor (bkz. face_identifier.py/appearance_memory.py
# IDENTITY_MISMATCH_STREAK/CONSISTENCY_MISS_STREAK yorumlari) -- periyodik/
# rastgele-sirali dogrulama bu DAR pencereyi (genelde birkac saniye)
# kacirabiliyor. Bunun yerine kutu-cakismasi DOGRUDAN tespit edilip
# (ucuz, sadece geometri -- model cagrisi yok) cakisan track_id'ler
# icin face_identifier/appearance_memory'ye "bunlari ONCELIKLI dogrula"
# sinyali gonderilir -- ayrildiktan SONRA da bir sure (grace) oncelikli
# kalirlar, cunku cakisma sirasinda yuz genelde zaten gorunmez.
OVERLAP_IOU_THRESHOLD = 0.15
OVERLAP_PRIORITY_GRACE_FRAMES = 45   # ~2s @ 23fps

# --- Ilk/son gorulme tam-sahne goruntusu (bkz. src/core/scene_snapshots.py) ---
# "son gorulme" kisi aktifken bu araliktan daha sik GUNCELLENMEZ -- her
# karede diske yazmak (kisi basina) gereksiz I/O olurdu, birkaç saniyede
# bir yeterince "taze" kalir.
SCENE_SNAPSHOT_MIN_INTERVAL_SEC = 2.0


def _iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _row_type(status, is_appearance_match):
    """CSV "tip" sutunu -- id'nin yazi biciminden tahmin ETMEZ (display_id
    her zaman duz bir tam sayi), face_identifier'in status'u ve
    appearance_memory'nin track'i GERCEKTEN cozup cozmedigi dogrudan
    parametre olarak verilir."""
    if status == "named":
        return "isimli"
    if status == "pending_review":
        return "yuz_beklemede"
    if is_appearance_match:
        return "gorunum"
    return "ham"


def _fmt_mmss(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class TrackingPipeline:
    def __init__(self, config: ConfigLoader, on_frame=None, stop_event=None):
        self.config = config
        # on_frame: GUI (src/ui) gibi harici cagiranlarin her karede aldigi,
        # cv2.imshow'a ALTERNATIF bir kanca -- (frame, stats_dict) alir. CLI
        # (main.py) bunu HIC vermez, davranis birebir eskisiyle ayni kalir.
        self.on_frame = on_frame
        # stop_event: dislaridan (ör. GUI'nin "Durdur" butonu) dongunun
        # 'q' tusu beklemeden temiz kapanmasini saglayan threading.Event.
        self.stop_event = stop_event
        # show_stats_overlay: GUI kendi istatistik kartlarini gosterdigi
        # icin karenin sol-ust kosesine YAZI BASMASINA gerek yok (bkz.
        # src/ui/capture_worker.py) -- CLI (main.py) icin varsayilan True,
        # eski cv2 penceresi davranisi degismez.
        self.show_stats_overlay = True
        model_path = self.config.get("model.yolo_weights", "models/pretrained/yolov8m.pt")
        conf = self.config.get("model.confidence_threshold", 0.45)
        iou = self.config.get("model.iou_threshold", 0.5)
        tracker_config = self.config.get("model.tracker_config", "configs/bytetrack_custom.yaml")
        self.model_path = model_path            # sadece oturum ozeti raporunda kullaniliyor
        self.tracker_config_path = tracker_config

        self.detector = PersonDetector(model_path, conf, iou, tracker_config)

        self.source = self.config.get("video.source", 0)
        self.show_live = self.config.get("video.show_live", True)
        self.save_output = self.config.get("video.save_output", False)
        self.output_dir = self.config.get("video.output_dir", "outputs/videos")
        self.data_dir = self.config.get("video.data_dir", "outputs/counts")
        # Karesi karesine "[TAKİP] Yeni HAM ID atandı" gibi ayrıntılı loglar --
        # normal kullanımda terminali doldurmasın diye kapalı, ByteTrack'in kendi
        # takip davranışını incelerken app_config.yaml'dan açılabilir.
        self.debug = self.config.get("video.debug", False)

        # Isimli/onay-bekleyen kisiler icin kalici depo (bkz. identity_store.py)
        # -- process yeniden baslasa bile ayni kisi ayni identity_id'yi alir.
        identity_db_path = self.config.get("face.identity_db_path", "models/faces/identity_store.db")
        camera_id = self.config.get("face.camera_id", "default")
        self.identity_store = IdentityStore(identity_db_path, camera_id)

        # TEK kimlik defteri -- FaceIdentifier ve AppearanceMemory arasinda
        # paylasilir, isimli/isimsiz ayri sayi uzaylarindan person_id alir
        # (bkz. identity_registry.py basindaki NOT).
        self.identity_registry = IdentityRegistry(self.identity_store)

        # Chroma koleksiyonu bos/yoksa FaceIdentifier [UYARI] basip calisir,
        # kimse taninmaz ama sistem cokmez.
        self.face_recognition_enabled = self.config.get("video.face_recognition", True)
        chroma_path = self.config.get("face.chroma_path", "models/faces/chroma_db")
        self.chroma_path = chroma_path   # scene_snapshots.py -- ilk/son gorulme kareleri buraya yazilir
        auto_enroll = self.config.get("face.auto_enroll", True)
        self.face_identifier = (
            FaceIdentifier(self.identity_registry, chroma_path, self.identity_store,
                            auto_enroll_enabled=auto_enroll)
            if self.face_recognition_enabled else None
        )

        # DENEYSEL -- isimle taninmayan kisiler icin govde-gorunumune (ReID)
        # dayali, RAM-only ikinci hafiza katmani; track_buffer'i asan uzun
        # kayboluslarda bile ayni person_id'yi geri vermeye calisir.
        self.appearance_memory_enabled = self.config.get("video.appearance_memory", False)
        # Yuz+govde katmanlarinin birbirinden haberdar olmasi -- AYRI,
        # varsayilan kapali anahtar (yanlis sonucun bedeli daha yuksek:
        # anonim karisiklik degil, GERCEK birinin kaydina baskasinin
        # gorunumunu yazmak -- bkz. appearance_memory.py).
        self.appearance_named_matching_enabled = self.config.get("video.appearance_named_matching", False)
        self.appearance_memory = (
            AppearanceMemory(self.identity_registry, enable_named_match=self.appearance_named_matching_enabled)
            if self.appearance_memory_enabled else None
        )

        self._last_snapshot_time = {}   # {identity_id: son "son gorulme" yazma zamani} -- bkz. run()

    def run(self):
        source = int(self.source) if isinstance(self.source, str) and self.source.isdigit() else self.source
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[HATA] Video kaynağı açılamadı -> {self.source}")
            return

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        output_path = None
        csv_file = None
        csv_writer = None
        data_path = None
        if self.save_output:
            # Video ve veri dosyasi AYNI zaman damgasini paylassin diye tek
            # seferde uretiyoruz -- ayri ayri uretilseydi saniye siniri
            # arada gecerse dosya adlari birbirini tutmayabilirdi.
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            output_path = self._build_output_path(self.output_dir, self.source, timestamp, "mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, source_fps, (orig_w, orig_h))
            print(f"[BİLGİ] Çıktı videosu kaydedilecek: {output_path}")

            data_path = self._build_output_path(self.data_dir, self.source, timestamp, "csv")
            csv_file = open(data_path, "w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            # "kimlik": ham track_id ya da identity_registry'nin KALICI
            # identity_id'si -- pozitif=SQLite'ta kalici kayit, negatif=
            # sadece bu oturumda RAM'deki gorunum tahmini (asla cakismaz).
            # "tip" hangisi oldugunu soyler, "isim" sadece isimli/yuz_
            # beklemede satirlarinda dolu.
            csv_writer.writerow(["kare", "saniye", "kimlik", "tip", "isim", "x1", "y1", "x2", "y2"])
            print(f"[BİLGİ] Takip verisi kaydedilecek: {data_path}")

        window_name = "PERSON ID PROJECT - Tespit ve Takip"
        if self.show_live:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            if orig_w > 0 and orig_h > 0:
                scale = min(1280 / orig_w, 720 / orig_h)
                cv2.resizeWindow(window_name, int(orig_w * scale), int(orig_h * scale))
            cv2.moveWindow(window_name, 320, 150)

        mode_text = "canli izleme" if self.show_live else "arka planda (headless)"
        print(f"\n[BİLGİ] Sistem başlatıldı ({mode_text}). Çıkmak için 'q' (canlı modda) ya da Ctrl+C.")

        prev_time = time.time()
        start_time = prev_time   # oturum sonu ozetindeki gercek ort. FPS icin
        smoothed_fps = 0.0
        fps_alpha = 0.1
        frame_count = 0
        seen_ids = set()      # sadece debug logu icin (ham ID takibi)
        known_names = set()   # bu oturumda taninan farkli isim sayisi
        known_appearance_ids = set()  # bu oturumda gorunumle hatirlanan person_id sayisi
        known_pending_ids = set()     # bu oturumda otomatik kaydedilen (onay bekleyen) kisi sayisi
        # Ham/hic taninmayan kisi sayisi bilerek tutulmuyor -- ayni kisi
        # kaybolup donunce ham track_id degisebilir, "kisi sayisi" gibi
        # sunmak yaniltici olur. max_concurrent_visible kimlik cozumlemesinden
        # bagimsiz, sadece len(boxes) tepe noktasi -- guvenilir bir ust sinir.
        max_concurrent_visible = 0

        # Track olgunluk filtresi defteri (seen_ids/debug loguyla KARISTIRILMASIN
        # -- o ham/filtrelenmemis ID'leri izler, bu "kac karede goruldu" sayar).
        track_sighting_counts = {}     # {ham track_id: simdiye kadar kac karede goruldu}
        track_maturity_last_seen = {}  # {ham track_id: son goruldugu kare no}
        overlap_recent = {}            # {ham track_id: en son cakisma gordugu kare no} -- bkz. dosya basi NOT

        # Giris/cikis event'leri SADECE identity_store'da kaydi olan (status
        # is not None, yani isimli VEYA onay-bekleyen) kisiler icin uretilir.
        # Saf gorunum-hafizasi ID'lerinin (negatif, SQLite'ta karsiligi yok)
        # bu loglamaya dahil EDILMEMESI bilincli (bkz. identity_registry.py).
        prev_active_ids = set()

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    print("\n[BİLGİ] Akış tamamlandı.")
                    break
                frame_count += 1

                boxes, track_ids = self.detector.detect_and_track(frame)
                max_concurrent_visible = max(max_concurrent_visible, len(boxes))

                # Track olgunluk filtresi: yeni bir ham track_id, isim/gorunum
                # cozumlemesine/CSV'ye/ekrana en az MIN_TRACK_MATURITY_SIGHTINGS
                # kare boyunca ulasmadan gecmez -- phantom ID'ler cozumleme
                # katmanlarina sizmadan kendiliginden kaybolsun diye. seen_ids/
                # debug logu bunun disinda, ham tracker davranisini tam gormeli.
                for tid in track_ids:
                    track_sighting_counts[tid] = track_sighting_counts.get(tid, 0) + 1
                    track_maturity_last_seen[tid] = frame_count
                evict_stale_tracks(track_maturity_last_seen, frame_count,
                                    TRACK_MATURITY_GRACE_PERIOD_FRAMES, track_sighting_counts)

                mature_boxes, mature_track_ids = [], []
                for box, tid in zip(boxes, track_ids):
                    if track_sighting_counts[tid] >= MIN_TRACK_MATURITY_SIGHTINGS:
                        mature_boxes.append(box)
                        mature_track_ids.append(tid)

                # Yakin temas tespiti (bkz. dosya basi NOT) -- kutu-cakismasi
                # bulunan track'ler face_identifier/appearance_memory'ye
                # ONCELIKLI dogrulanmasi gereken adaylar olarak bildirilir.
                n = len(mature_boxes)
                for i in range(n):
                    for j in range(i + 1, n):
                        if _iou(mature_boxes[i], mature_boxes[j]) > OVERLAP_IOU_THRESHOLD:
                            overlap_recent[mature_track_ids[i]] = frame_count
                            overlap_recent[mature_track_ids[j]] = frame_count
                priority_tids = {tid for tid, last in overlap_recent.items()
                                  if frame_count - last <= OVERLAP_PRIORITY_GRACE_FRAMES}
                evict_stale_tracks(overlap_recent, frame_count, OVERLAP_PRIORITY_GRACE_FRAMES)

                # display_ids: taninan/onay-bekleyen kisi icin identity_store'un
                # verdigi kalici identity_id, taninmayan icin ham track_id.
                # CSV'de gorunen kimlik bu -- isim kazanan kisiler icin ekranda
                # da "#N Isim" seklinde gorunur (bkz. draw_tracking_info),
                # taninmayanlarda hala GORUNMEZ (ham track_id anlamsiz).
                display_ids, names, statuses = mature_track_ids, None, None
                if self.face_identifier is not None:
                    display_ids, names, statuses = self.face_identifier.resolve(
                        frame, mature_boxes, mature_track_ids, priority_tids=priority_tids)

                # Isimle taninmayan kisiler icin govde gorunumune bakip mumkunse
                # eski person_id'yi geri verir (bkz. appearance_memory.py).
                # overridden_tids: o karede GERCEKTEN cozulenler (CSV "tip"
                # sutunu icin, bkz. _row_type).
                overridden_tids = set()
                if self.appearance_memory is not None:
                    unnamed = names if names is not None else [None] * len(mature_track_ids)
                    # display_ids burada isimli track'ler icin zaten GERCEK
                    # identity_id'yi tasiyor -- yuz+govde katmanlari birbirinden
                    # haberdar olsun diye AYNEN gecirilir.
                    overrides = self.appearance_memory.resolve(
                        frame, mature_boxes, mature_track_ids, unnamed, display_ids, priority_tids=priority_tids)
                    if overrides:
                        overridden_tids = set(overrides.keys())
                        display_ids = [overrides.get(tid, did) for tid, did in zip(mature_track_ids, display_ids)]

                if self.debug:
                    # ID degisikliginin oklüzyon aniyla cakisip cakismadigini
                    # incelemek icin -- ham track_ids (olgunluk filtresinden
                    # ONCEKI liste, phantomlar dahil) kullanilir.
                    new_ids = set(track_ids) - seen_ids
                    for tid in new_ids:
                        print(f"[TAKİP] Yeni HAM ID atandı: {tid} (kare {frame_count}) "
                              f"-- ekrandaki ID'den farklı olabilir")
                seen_ids.update(track_ids)

                names_for_row = names if names is not None else [None] * len(mature_boxes)
                statuses_for_row = statuses if statuses is not None else [None] * len(mature_boxes)

                # Govde-gorunumuyle (appearance_memory) GERCEK bir kimlige
                # baglanan track'lerin ekran etiketi de guncellenir --
                # aksi halde bu eslesme sadece CSV/giris-cikiste gorunur,
                # ekranda hep ciplak "ID: N" kalirdi ve "yuz hic gormedi"
                # ile "govdeyle de eslesemedi" ekranda AYIRT EDILEMEZDI
                # (gozlemlendi). display_id<=0 (saf gorunum tahmini,
                # SQLite'ta karsiligi yok) icin isim YOK, dokunulmaz.
                if overridden_tids:
                    for i, (tid, display_id) in enumerate(zip(mature_track_ids, display_ids)):
                        if tid in overridden_tids and display_id > 0 and names_for_row[i] is None:
                            resolved_name = self.identity_registry.get_name(display_id)
                            if resolved_name:
                                names_for_row[i] = resolved_name
                                statuses_for_row[i] = "body_match"

                if names is not None:
                    known_names.update(n for n, s in zip(names, statuses_for_row) if n and s == "named")
                known_appearance_ids.update(
                    display_id for tid, display_id in zip(mature_track_ids, display_ids)
                    if tid in overridden_tids
                )
                known_pending_ids.update(
                    display_id for display_id, status in zip(display_ids, statuses_for_row)
                    if status == "pending_review"
                )

                # Giris/cikis turetme: bu karede aktif olan (status is not
                # None YA DA appearance_memory'nin isimli-govde-profiliyle
                # GERCEKTEN doguladigi bir eslesme -- "tid in overridden_tids
                # VE did > 0" birlikte, salt did>0 tek basina yetersiz cunku
                # ham track_id'ler de her zaman pozitif) kalici kimliklerin
                # bir onceki kareyle karsilastirilmasi.
                current_active_ids = {
                    did for did, status, tid in zip(display_ids, statuses_for_row, mature_track_ids)
                    if status is not None or (tid in overridden_tids and did > 0)
                }

                giris_ids = current_active_ids - prev_active_ids
                if current_active_ids or prev_active_ids:
                    event_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    for iid in giris_ids:
                        self.identity_store.log_event(iid, "giris", event_ts)
                        self.identity_store.touch_last_seen(iid, event_ts)
                    for iid in prev_active_ids - current_active_ids:
                        self.identity_store.log_event(iid, "cikis", event_ts)
                        self.identity_store.touch_last_seen(iid, event_ts)
                prev_active_ids = current_active_ids

                if csv_writer is not None:
                    timestamp_sec = frame_count / source_fps
                    for box, display_id, name, status, tid in zip(
                        mature_boxes, display_ids, names_for_row, statuses_for_row, mature_track_ids
                    ):
                        x1, y1, x2, y2 = box
                        row_type = _row_type(status, tid in overridden_tids)
                        csv_writer.writerow([frame_count, f"{timestamp_sec:.2f}", display_id,
                                              row_type, name or "",
                                              int(x1), int(y1), int(x2), int(y2)])

                frame = draw_tracking_info(frame, mature_boxes, mature_track_ids, names_for_row,
                                            statuses_for_row, display_ids)

                # Ilk/son gorulme -- kisinin TAM kare (yuz kirpimi DEGIL, tum
                # sahne -- nerede/ne baglamda goruldugunu gosterir) goruntusu.
                # ANNOTATED (kutu/etiket cizilmis) frame kullanilir, cizim
                # YUKARIDA zaten bitti. "ilk" bir kere yazilir (bkz.
                # save_first_seen -- dosya zaten varsa DOKUNMAZ), "son" ise
                # kisi aktifken belli araliklarla UZERINE yazilir -- her
                # karede degil (disk I/O), COK sik degil (bkz. SCENE_
                # SNAPSHOT_MIN_INTERVAL_SEC).
                now_snap = time.time()
                for iid in giris_ids:
                    scene_snapshots.save_first_seen(self.chroma_path, iid, frame)
                    scene_snapshots.save_last_seen(self.chroma_path, iid, frame)
                    self._last_snapshot_time[iid] = now_snap
                for iid in current_active_ids - giris_ids:
                    if now_snap - self._last_snapshot_time.get(iid, 0) >= SCENE_SNAPSHOT_MIN_INTERVAL_SEC:
                        scene_snapshots.save_last_seen(self.chroma_path, iid, frame)
                        self._last_snapshot_time[iid] = now_snap

                curr_time = time.time()
                instant_fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
                prev_time = curr_time
                smoothed_fps = (fps_alpha * instant_fps) + (1 - fps_alpha) * smoothed_fps

                panel_lines = [
                    f"FPS: {smoothed_fps:.0f}",
                    f"Kadrajda: {len(mature_boxes)} kisi",
                    f"En kalabalik an: {max_concurrent_visible} kisi",
                    f"Isimle taninan: {len(known_names)}",
                    f"Onay bekleyen (otomatik): {len(known_pending_ids)}",
                    f"Gorunumle hatirlanan: {len(known_appearance_ids)}",
                    f"Sure: {_fmt_mmss(frame_count / source_fps)}",
                ]
                if self.show_stats_overlay:
                    frame = draw_info_panel(frame, panel_lines)

                if self.on_frame is not None:
                    self.on_frame(frame, {
                        "fps": smoothed_fps,
                        "in_frame": len(mature_boxes),
                        "max_concurrent": max_concurrent_visible,
                        "named": len(known_names),
                        "pending": len(known_pending_ids),
                        "appearance": len(known_appearance_ids),
                        "elapsed_sec": frame_count / source_fps,
                    })
                if self.stop_event is not None and self.stop_event.is_set():
                    print("\n[BİLGİ] Kullanıcı tarafından durduruldu.")
                    break

                if writer is not None:
                    writer.write(frame)

                if self.show_live:
                    cv2.imshow(window_name, frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\n[BİLGİ] Kullanıcı tarafından durduruldu.")
                        break
                elif total_frames > 0 and frame_count % 30 == 0:
                    pct = (frame_count / total_frames) * 100
                    print(f"[BİLGİ] İşleniyor... {frame_count}/{total_frames} (%{pct:.1f}) "
                          f"| ort. FPS: {smoothed_fps:.1f}")
        finally:
            cap.release()
            if writer is not None:
                writer.release()
                print(f"[BİLGİ] Video kaydedildi: {output_path}")
            if csv_file is not None:
                csv_file.close()
                print(f"[BİLGİ] Takip verisi kaydedildi: {data_path}")
            if self.show_live:
                cv2.destroyAllWindows()
            if prev_active_ids:
                # Akis dogal bir "kayboldu" karesi olmadan bitti (video tukendi/
                # Ctrl+C) -- hala aktif sayilan kimlikler icin kapanis cikis
                # event'i yazilir, yoksa son "giris" hic kapanmamis gibi kalirdi.
                closing_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
                for iid in prev_active_ids:
                    self.identity_store.log_event(iid, "cikis", closing_ts)
                    self.identity_store.touch_last_seen(iid, closing_ts)
            self.identity_store.close()

        total_elapsed = time.time() - start_time
        avg_fps = frame_count / total_elapsed if total_elapsed > 0 else 0.0
        summary_lines = [
            "==================== OTURUM ÖZETİ ====================",
            f"Video süresi: {_fmt_mmss(frame_count / source_fps)} ({frame_count} kare) "
            f"| Ort. işlem FPS: {avg_fps:.1f}",
            f"Model: {self.model_path} | Tracker: {self.tracker_config_path}",
            f"Aynı anda en kalabalık an: {max_concurrent_visible} kişi "
            f"(kadrajdaki HAM tespit sayısının video boyunca gördüğü tepe nokta -- "
            f"kimlik çözümlemesinden BAĞIMSIZ, güvenilir bir üst sınır; ama 'toplam "
            f"FARKLI kaç kişi' sorusuna cevap VERMEZ, bkz. aşağıdaki satırlar)",
            f"İsimle tanınan: {len(known_names)} kişi"
            + (f" ({', '.join(sorted(known_names))})" if known_names else ""),
            f"Yüzle otomatik tanınan (inceleme bekliyor): {len(known_pending_ids)} kişi",
            f"Görünümle hatırlanan: {len(known_appearance_ids)} kişi",
            # Ham (isimsiz/hatirlanmayan) track ID sayisi BILEREK burada yok --
            # ayni kisi kaybolup donunce farkli ham ID alabilir, "kisi sayisi"
            # gibi sunmak yaniltici olurdu.
            "========================================================",
        ]
        summary_text = "\n".join(summary_lines)
        print("\n" + summary_text)

        if self.save_output and data_path is not None:
            summary_path = data_path.with_name(data_path.stem + "_ozet.txt")
            summary_path.write_text(summary_text, encoding="utf-8")
            print(f"[BİLGİ] Oturum özeti kaydedildi: {summary_path}")

    @staticmethod
    def _build_output_path(output_dir, source, timestamp, extension):
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        stem = Path(str(source)).stem if not str(source).isdigit() else f"webcam{source}"
        return directory / f"{stem}_{timestamp}.{extension}"