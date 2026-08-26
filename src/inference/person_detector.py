from ultralytics import YOLO
import torch


class PersonDetector:
    def __init__(self, model_path="models/pretrained/yolo26m.pt", conf_thresh=0.45,
                 iou_thresh=0.5, tracker_config="configs/botsort_custom.yaml"):
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.tracker_config = tracker_config
        self.target_classes = [0]

        # Donanım ve FP16 (Half Precision) Optimizasyonu
        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        self.half = self.device != 'cpu'  # CUDA varsa 16-bit mimariyi açarak FPS'i uçururuz

        print(f"\n[SİSTEM] Hızlandırıcı: {self.device.upper()} | FP16 Optimizasyonu: {'AKTİF' if self.half else 'PASİF'}\n")

    def detect_and_track(self, frame):
        """Kareyi YOLO modeline verir, FP16'da isler, tracker_config'teki
        takipciyle track ID'lerini cikarir.

        NOT: self.iou_thresh, end-to-end/NMS-free modellerde (ör. YOLO26)
        etkisizdir -- bu mimarilerde ayri NMS asamasi yok, Ultralytics iou=
        parametresini sessizce yok sayar. Klasik (NMS'li) bir modelde tekrar
        devreye girer.
        """
        results = self.model.track(
            frame,
            persist=True,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            classes=self.target_classes,
            device=self.device,
            # Ultralytics half=True/int8=True yerine quantize= kullaniyor --
            # half=True -> quantize=16 otomatik yonlendiriliyor. Eski half=
            # hala calisir ama uyari basiyor.
            quantize=16 if self.half else None,
            tracker=self.tracker_config,
            verbose=False
        )

        result = results[0]
        # result.boxes.id, tracker henuz hicbir track'i onaylamadigi karelerde
        # None olabilir (boxes.xyxy yine de o karedeki tespitleri icerebilir).
        # Ikisini AYNI kosulla birlikte don -- aksi halde zip(boxes, track_ids)
        # pipeline'da o karedeki tespitleri sessizce atlar.
        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id.int().cpu().tolist()
        else:
            boxes = []
            track_ids = []

        return boxes, track_ids