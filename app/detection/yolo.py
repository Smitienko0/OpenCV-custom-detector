from app.config import CUDA_AVAILABLE, CUSTOM_OFFSET


class YOLODetector:
    def __init__(self, model_path, device=None, source="coco"):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.device = device if device is not None else (
            0 if CUDA_AVAILABLE else "cpu"
        )
        self.source = source
        raw = self.model.names
        self.class_names = {}
        if isinstance(raw, dict):
            for k, v in raw.items():
                self.class_names[int(k)] = str(v)
        else:
            for i, v in enumerate(raw):
                self.class_names[i] = str(v)
        self.num_classes = len(self.class_names)
        print(f"[YOLO:{source}] {model_path} | device={self.device} | "
              f"{self.num_classes} классов")
        if source == "custom":
            for cid in sorted(self.class_names.keys()):
                print(f"  custom cid={cid}: {self.class_names[cid]!r}")

    def detect(self, frame, conf_thresh=0.25, iou_thresh=0.45):
        try:
            results = self.model.predict(
                frame, conf=conf_thresh, iou=iou_thresh,
                device=self.device, verbose=False
            )
        except Exception as e:
            print(f"Ошибка предсказания ({self.source}): {e}")
            return []
        detections = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy()
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i]
                cid = int(clss[i])
                if self.source == "custom":
                    cid = CUSTOM_OFFSET + cid
                detections.append({
                    "bbox": (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                    "conf": float(confs[i]),
                    "class_id": cid,
                    "source": self.source,
                })
        return detections