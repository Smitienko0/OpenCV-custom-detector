import os

from app.config import (BASE_MODEL_PATH, COCO_NAMES, COCO_RU,
                        CONFUSER_CLASSES, CUSTOM_MODEL_PATH, CUSTOM_OFFSET,
                        CUDA_AVAILABLE)
from app.detection.yolo import YOLODetector
from app.utils.geometry import iou_xywh
from app.utils.model_io import ensure_base_model


class MultiDetector:
    def __init__(self, device=None):
        self.device = device if device is not None else (
            0 if CUDA_AVAILABLE else "cpu"
        )
        self.coco = None
        self.custom = None
        self.custom_conf_thresh = 0.50
        self.min_custom_area = 30 * 30
        self.max_custom_area_ratio = 0.60

        if ensure_base_model():
            try:
                self.coco = YOLODetector(BASE_MODEL_PATH, self.device, "coco")
            except Exception as e:
                print(f"[MultiDetector] ошибка COCO: {e}")

        if os.path.exists(CUSTOM_MODEL_PATH):
            try:
                self.custom = YOLODetector(CUSTOM_MODEL_PATH, self.device, "custom")
            except Exception as e:
                print(f"[MultiDetector] ошибка custom: {e}")

    def get_class_name(self, cid):
        if cid >= CUSTOM_OFFSET and self.custom is not None:
            local = cid - CUSTOM_OFFSET
            return self.custom.class_names.get(local, f"custom_{local}")
        if 0 <= cid < len(COCO_NAMES):
            return COCO_RU.get(cid, COCO_NAMES[cid])
        if self.coco is not None and cid in self.coco.class_names:
            return self.coco.class_names[cid]
        return f"cls_{cid}"

    def detect(self, frame, conf_thresh=0.25, iou_thresh=0.45,
               suppress_confusers=True):
        coco_dets = []
        custom_dets = []
        if self.coco is not None:
            coco_dets = self.coco.detect(frame, conf_thresh, iou_thresh)

        if self.custom is not None:
            eff_conf = max(conf_thresh, self.custom_conf_thresh)
            raw_custom = self.custom.detect(frame, eff_conf, iou_thresh)
            img_h, img_w = frame.shape[:2]
            img_area = img_h * img_w

            custom_dets = []
            for d in raw_custom:
                x, y, w, h = d["bbox"]
                area = w * h
                if area < self.min_custom_area:
                    continue
                if area > img_area * self.max_custom_area_ratio:
                    continue
                custom_dets.append(d)

            if len(custom_dets) > 1:
                custom_dets.sort(key=lambda d: -d["conf"])
                kept = [custom_dets[0]]
                for d in custom_dets[1:]:
                    if all(iou_xywh(d["bbox"], k["bbox"]) < 0.3 for k in kept):
                        kept.append(d)
                custom_dets = kept

        if not custom_dets:
            return coco_dets

        final = list(custom_dets)
        for cd in coco_dets:
            if suppress_confusers and cd["class_id"] in CONFUSER_CLASSES:
                overlaps = any(
                    iou_xywh(cd["bbox"], kd["bbox"]) > 0.15
                    for kd in custom_dets
                )
                if overlaps:
                    continue
            final.append(cd)
        return final