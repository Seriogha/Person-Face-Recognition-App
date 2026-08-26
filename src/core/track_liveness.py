# =====================================================================
# track_liveness.py
# ---------------------------------------------------------------------
# appearance_memory.py ve face_identifier.py'nin paylastigi "bu karede
# aktif degil = kayip, onbellekten sil" mantigi -- ayri ayri yazilinca
# AYNI hataya yol acmisti: BoT-SORT bir kisiyi 90+ karelik bir bosluktan
# sonra bile AYNI ham track_id ile geri getirebiliyor (track_buffer,
# configs/botsort_custom.yaml -- KARE sayisi, sure degil), ama eski kod
# tek karelik yoklukta hemen siliyordu; track donunce "hic gormedim"
# sanilip yanlislikla yeni ID basiliyordu (gozlemlendi: 18 gercek track'ten
# 40 "gorunum" ID'si dogmustu).
#
# Wall-clock degil KARE SAYAÇLI calisir -- pipeline degisken FPS'te
# isliyor, track_buffer kare cinsinden bir sinir; sure tabanli bir grace
# period isleme hizina gore tutarsiz davranirdi.
# =====================================================================


def evict_stale_tracks(last_seen_frame, current_frame, grace_period_frames, *aux_dicts):
    """last_seen_frame: {track_id: son goruldugu kare no} -- cagiran sinif
    her basarili gorulmede gunceller. current_frame - last_seen > grace_
    period_frames olan tid'ler "kayip" sayilir; last_seen_frame'den ve
    verilen ek sozluklerden (aux_dicts, ayni tid anahtarini paylasan
    onbellekler) silinir. grace_period_frames genelde track_buffer ile
    ayni (bkz. cagiran dosyadaki sabit)."""
    stale = [tid for tid, last in last_seen_frame.items()
             if current_frame - last > grace_period_frames]
    for tid in stale:
        last_seen_frame.pop(tid, None)
        for d in aux_dicts:
            d.pop(tid, None)
    return stale
