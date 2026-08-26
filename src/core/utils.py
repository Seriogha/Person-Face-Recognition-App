import cv2
import numpy as np

TEXT_COLOR = (255, 255, 255)


def foot_point(box):
    """Bbox alt-orta noktası -- kişinin durduğu yer için ayak-noktası
    yaklaşımı. face_identifier.py'nin mekansal yeniden-bağlantı mantığında
    kullanılıyor (bkz. _try_spatial_relink)."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, y2)

# ID basina sabit/deterministik renk -- ayni kisi ekranda oldugu surece ayni
# renkte kalir, farkli kisiler farkli renk alir.
_PALETTE = [
    (66, 135, 245), (52, 199, 89), (255, 149, 0), (255, 45, 85),
    (175, 82, 222), (0, 199, 190), (255, 204, 0), (48, 176, 199),
]


def _color_for_id(display_id):
    # hash(): appearance_memory.py "U7" gibi STRING id'ler de dondurebiliyor --
    # int % ... sadece sayilarda calisirdi, hash() ikisini de kaldirir.
    return _PALETTE[hash(display_id) % len(_PALETTE)]


def _draw_filled_rounded_rect(frame, pt1, pt2, color, radius=8, alpha=0.85):
    """Yuvarlak koseli, yari saydam dolu dikdortgen -- etiket "hapi" icin.
    SADECE bu kucuk ROI uzerinde calisir (bkz. draw_tracking_info yorumu,
    performans nedeniyle tum kare KOPYALANMAZ)."""
    x1, y1 = pt1
    x2, y2 = pt2
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    r = max(0, min(radius, h // 2, w // 2))

    overlay = roi.copy()
    overlay[:] = color
    blended = cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0)

    if r == 0:
        roi[:] = blended
        return

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    roi[mask > 0] = blended[mask > 0]


def draw_tracking_info(frame, boxes, track_ids, names=None, statuses=None, display_ids=None):
    """Kare uzerine kutu + (varsa) etiket cizer. Kutu RENGI HAM, stabil
    track_id'ye gore -- aksi halde yuz taninca renk aninda "sicrar"
    (kullaniciya titreme gibi gorunur, halbuki alttaki takip kopmadi).

    Etiketteki numara ARTIK ham track_id DEGIL, display_ids ile verilen
    KALICI identity_id ("#3" gibi) -- identity_store.db'deki (SQLite)
    GERCEK, anlamli kimlik numarasi. Ham track_id'nin ekranda gosterilmesi
    kafa karistirici bulunmustu ("bu numara neyin nesi"); identity_id ise
    tam tersine anlamli -- review_identities.py/GUI'deki "Onay Bekleyenler"
    tablosundaki SATIR ile birebir eslesir. name None (henuz kimse
    taninmadi) oldugu surece display_id de yok sayilir -- SADECE kutu
    cizilir, henuz hicbir anlami olmayan bir numara gosterilmez.
    statuses'ta 'pending_review' olanlara "Onay Bekliyor" eklenir --
    sistemin kendi kaydettigi (henuz onaylanmamis) kisileri ayirt etmek
    icin. 'body_match' olanlara "Görünümle" eklenir -- yuzle DEGIL,
    appearance_memory'nin govde-gorunumuyle bagladigi kisiler (bkz.
    tracking_pipeline.py) -- yuz-onayli bir eslesmeden daha dusuk
    guvenle, ayirt edilsin diye.
    """
    if names is None:
        names = [None] * len(boxes)
    if statuses is None:
        statuses = [None] * len(boxes)
    if display_ids is None:
        display_ids = [None] * len(boxes)

    frame_h, frame_w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.55
    thickness = 1

    for box, track_id, name, status, display_id in zip(boxes, track_ids, names, statuses, display_ids):
        x1, y1, x2, y2 = map(int, box)
        color = _color_for_id(track_id)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

        if not name:
            continue   # henuz taninmadi -- anlamsiz bir ham numara yerine SADECE kutu

        label = f"#{display_id}  {name}" if display_id else name
        if status == "pending_review":
            label += "  ·  Onay Bekliyor"
        elif status == "body_match":
            label += "  ·  Görünümle"

        (w, h), _ = cv2.getTextSize(label, font, font_scale, thickness)
        pad_x, pad_y = 10, 7

        bg_x1 = max(0, x1)
        bg_y1 = max(0, y1 - h - pad_y * 2)
        bg_x2 = min(frame_w, x1 + w + pad_x * 2)
        bg_y2 = min(frame_h, y1)
        _draw_filled_rounded_rect(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), color, radius=8, alpha=0.85)

        cv2.putText(frame, label, (bg_x1 + pad_x, bg_y2 - pad_y), font, font_scale,
                    TEXT_COLOR, thickness, cv2.LINE_AA)

    return frame


def draw_info_panel(frame, lines, origin=(20, 20)):
    """
    Sol ust kosede yari saydam, cok satirli bir bilgi paneli cizer (FPS,
    kisi sayilari, sure vb.). draw_tracking_info'daki gibi SADECE panelin
    kendi kucuk bolgesini kopyalar/karistirir -- kare boyutundan (ve kadrajdaki
    kisi sayisindan) bagimsiz, bu tek bir cagri, kisi basina tekrarlanmiyor.
    """
    if not lines:
        return frame

    frame_h, frame_w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    padding = 12
    line_height = 24

    text_widths = [cv2.getTextSize(line, font, font_scale, thickness)[0][0] for line in lines]
    panel_w = max(text_widths) + padding * 2
    panel_h = line_height * len(lines) + padding

    x1, y1 = origin
    x2 = min(frame_w, x1 + panel_w)
    y2 = min(frame_h, y1 + panel_h)
    if x2 > x1 and y2 > y1:
        roi = frame[y1:y2, x1:x2]
        overlay = roi.copy()
        overlay[:] = (20, 20, 20)
        cv2.addWeighted(overlay, 0.55, roi, 0.45, 0, roi)

    for i, line in enumerate(lines):
        ty = y1 + padding + line_height * i + 16
        cv2.putText(frame, line, (x1 + padding, ty), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return frame