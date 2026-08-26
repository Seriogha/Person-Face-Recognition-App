# Kişi Takip ve Yüz Tanıma Sistemi

Kamera görüntüsünden (canlı/webcam ya da kayıtlı video) kişileri tespit edip
takip eden, yüzden tanıyabilen, yüz görünmediğinde kıyafet/gövde görünümünden
tanımaya çalışan ve tanıdığı/tanımadığı kişileri kalıcı bir veritabanında
saklayan bir masaüstü uygulaması.

## Öne çıkan özellikler

- **YOLO26 + BoT-SORT** ile kişi tespiti ve takibi.
- **InsightFace (buffalo_l)** ile yüz tanıma; embedding'ler **Chroma** vektör
  veritabanında saklanıp aranıyor.
- **Görünüm hafızası (fallback katmanı)**: yüz görünmediğinde, kıyafet/gövde
  görünümünden (ayrı bir ReID modeliyle) "bu az önce gördüğüm kişi olabilir"
  tahmini yapılıyor — tek başına yüz tanımadan daha az güvenilir olduğu için
  daha temkinli eşiklerle çalışıyor.
- **Yarı otomatik öğrenme**: galeride eşleşmeyen ama kaliteli görünen bir yüz,
  kendiliğinden "Kişi_NNN" olarak kaydediliyor; arayüzden ya da CLI'dan
  gerçek ismi verilebiliyor, yanlışlıkla ikiye bölünmüş kayıtlar
  birleştirilebiliyor.
- **Kalıcı kimlik + geçmiş**: SQLite üzerinde her kişinin giriş/çıkış
  zamanları tutuluyor, ilk ve son görüldüğü andaki sahne görüntüsü
  saklanıyor ("Geçmiş" penceresi).
- **Gerçek veriyle kalibre edilmiş eşikler**: eşik değerleri rastgele
  seçilmedi; gerçek kamera kayıtlarından ölçülen benzerlik dağılımlarına
  göre ayarlandı (bkz. `src/core/identity_registry.py` ve
  `src/pipeline/face_identifier.py` içindeki yorumlar).
- **PySide6 masaüstü arayüzü**: Canlı İzleme, dört sekmeli Veritabanı
  yönetimi (Onay Bekleyenler / Kayıtlı Kişiler / Yeni Kişi Ekle / Bakım)
  ve Ayarlar sayfaları.

## Proje yapısı

```
configs/        Ayar dosyaları (app_config.example.yaml, tracker ayarları)
data/
  known_faces/  Elle eklenen kişi fotoğrafları (repoda YOK, bkz. Gizlilik)
  raw_videos/   Test/kayıtlı video dosyaları (repoda YOK)
models/
  pretrained/   YOLO26 + ReID ağırlıkları (repoda YOK, büyük dosyalar)
  faces/        Chroma galerisi + SQLite kimlik veritabanı (repoda YOK)
outputs/        Video/CSV çıktıları (repoda YOK)
src/
  core/         Kalıcı katman: identity_store, identity_registry,
                track_liveness, çizim yardımcıları
  inference/    person_detector.py — tespit + takip
  pipeline/     face_identifier.py, appearance_memory.py,
                tracking_pipeline.py — orkestra şefi
  ui/           PySide6 arayüzü (main_window, capture_worker, pages/)
enroll_faces.py       Galeriye yüz ekleme (CLI + GUI'nin ortak çekirdeği)
gui_main.py            GUI giriş noktası
main.py                 CLI / headless giriş noktası
reset_database.py       Veritabanını sıfırlama/yedekleme
review_identities.py    Onay bekleyen kayıtları CLI'dan yönetme
```

## Kurulum

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

> `onnxruntime` (CPU sürümü) bilerek `requirements.txt`'te yok —
> `onnxruntime-gpu` ile aynı import alanını paylaşıp çakışıyor. Kurulumdan
> sonra `python -c "import onnxruntime as o; print(o.get_available_providers())"`
> ile `CUDAExecutionProvider`'ın listede olduğunu doğrula; yoksa
> `pip uninstall onnxruntime -y` ile CPU sürümünü kaldır.

Ayar dosyasını hazırla:

```bash
copy configs\app_config.example.yaml configs\app_config.yaml
```

Sonra `configs/app_config.yaml` içindeki `video.source` gibi alanları kendi
ortamına göre düzenle (webcam için `0`, bir video dosyası için yol).

## Kullanım

**Kişi ekleme** — iki yoldan biri:
```bash
# data/known_faces/<İsim>/ altına fotoğraf(lar) koyup:
python enroll_faces.py --person "İsim Soyisim"
```
ya da arayüzdeki **Veritabanı → Yeni Kişi Ekle** sekmesinden isim yazıp
fotoğraf seçerek.

**Arayüzü başlat:**
```bash
python gui_main.py
```

**CLI / headless çalıştır** (arayüzsüz, terminalde):
```bash
python main.py
```

**Onay bekleyen (otomatik kaydedilen) kayıtları yönet:**
```bash
python review_identities.py list-pending
python review_identities.py rename <id> "Gerçek İsim"
python review_identities.py merge <id> --into <hedef_id>
python review_identities.py delete <id>
```

**Veritabanını sıfırla:**
```bash
python reset_database.py --backup          # yedekle + tamamen sıfırla
python reset_database.py --keep-named      # sadece onay bekleyenleri sil
```

## Gizlilik

Bu proje, isimlerle eşleştirilmiş yüz fotoğrafları, yüz embedding'leri ve
giriş/çıkış zaman damgaları gibi **biyometrik ve kişisel veri** işliyor. Bu
yüzden `.gitignore` ile şu klasörler bilinçli olarak repoya dahil
**edilmedi**: `data/known_faces/`, `models/faces/` (Chroma galerisi +
SQLite kimlik veritabanı), `data/raw_videos/`, `outputs/`, ve kurumsal
kamera bilgisi içerebilecek gerçek `configs/app_config.yaml`. Repoda sadece
kaynak kod ve genel (kişiye özel bilgi içermeyen) örnek ayar dosyası
bulunuyor.

## Teknoloji yığını

Python · [Ultralytics](https://docs.ultralytics.com/) YOLO26 + BoT-SORT ·
[InsightFace](https://github.com/deepinsight/insightface) (buffalo_l) ·
[ChromaDB](https://www.trychroma.com/) · SQLite · PySide6

## Bilinen sınırlamalar

- `appearance_named_matching` (isimli kişinin gövdesinden de tanınması)
  deneysel bir özellik; yanlış eşleşmenin bedeli yüksek olduğu için
  varsayılan açık ama dikkatli kullanılmalı.
- Çoklu kamera desteği şema olarak hazır (`camera_id` alanı) ama mantığı
  henüz kurulmadı, şu an tüm kayıtlar `"default"` kamerayla işleniyor.
- Erken bir aşamada denenen cinsiyet sınıflandırma özelliğinden, sistemi
  gereksiz yorduğu ve projenin asıl amacına (kimlik tanıma) katkısı az
  olduğu için vazgeçildi.