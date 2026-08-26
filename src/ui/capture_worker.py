# =====================================================================
# capture_worker.py
# ---------------------------------------------------------------------
# TrackingPipeline'i ayri bir QThread'de calistirir -- agir modeller
# (YOLO/InsightFace/ReID) burada yuklenir, ana (UI) thread'i bloklamaz.
# Her karede frame_ready(QImage, dict) sinyali yayilir; stop() cagrilinca
# pipeline bir sonraki karede kendini temiz kapatir (bkz. tracking_
# pipeline.py'deki stop_event kancasi).
#
# ONEMLI: kendi "stopped" sinyalimizi ELLE yaymiyoruz -- QThread'in
# HAZIR "finished" sinyali kullaniliyor. Elle sinyal, run() donmeden
# HEMEN ONCE (worker thread icinde) tetiklenip UI tarafinda hemen
# self.worker=None yapiliyordu; bu, C++ tarafindaki thread nesnesi
# henuz TAM kapanmadan son Python referansinin dusmesine (ve CUDA/
# onnxruntime oturumlari thread icinde cop toplanirken uygulamanin
# rastgele cokmesine, gozlemlendi) yol aciyordu. finished sinyali Qt
# tarafindan thread GERCEKTEN bittikten SONRA yayilir -- guvenli.
# =====================================================================

import threading

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from src.pipeline.tracking_pipeline import TrackingPipeline


class CaptureWorker(QThread):
    frame_ready = Signal(QImage, dict)
    failed = Signal(str)

    def __init__(self, config, source_override, save_output_override, parent=None):
        super().__init__(parent)
        self._config = config
        self._source_override = source_override
        self._save_output_override = save_output_override
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        try:
            pipeline = TrackingPipeline(self._config, on_frame=self._emit_frame,
                                         stop_event=self._stop_event)
            pipeline.source = self._source_override
            pipeline.save_output = self._save_output_override
            pipeline.show_live = False   # GUI kendi gosteriyor, ayrica bir cv2 penceresi ACILMAZ
            pipeline.show_stats_overlay = False   # istatistikler GUI'de kart olarak gosteriliyor
            pipeline.run()
        except Exception as exc:   # noqa: BLE001 -- GUI'ye hatayi goster, sessizce olme
            self.failed.emit(str(exc))

    def _emit_frame(self, frame_bgr, stats):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        # .copy() SART: rgb, bir sonraki karede pipeline tarafindan
        # ustune yazilan bir tampon -- QImage bunu kopyalamadan
        # thread siniri gecerse UI tarafinda goruntu bozulur/yarisir.
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        self.frame_ready.emit(qimg, stats)
