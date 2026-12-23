import datetime
import json
import os

import cv2

from app.config import INPUT_SIZE, RECORD_ROOT
from app.utils.geometry import letterbox_to_square


class TargetRecorder:
    """Запись полного кадра + YOLO-меток отслеживаемого объекта."""

    def __init__(self, record_root=RECORD_ROOT):
        self.record_root = record_root
        self._recording = False
        self._record_dir = None
        self._class_name = ""
        self._count = 0

    @property
    def is_recording(self):
        return self._recording

    @property
    def count(self):
        return self._count

    @property
    def record_dir(self):
        return self._record_dir

    @property
    def class_name(self):
        return self._class_name

    def start(self, class_name):
        os.makedirs(self.record_root, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._record_dir = os.path.join(self.record_root, f"rec_{stamp}")
        os.makedirs(os.path.join(self._record_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(self._record_dir, "labels"), exist_ok=True)
        with open(os.path.join(self._record_dir, "dataset_info.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"class_name": class_name}, f, ensure_ascii=False, indent=2)
        print(f"[record] {self._record_dir} | class={class_name!r}")
        self._class_name = class_name
        self._count = 0
        self._recording = True

    def stop(self):
        self._recording = False

    def save(self, frame, det, now):
        if not self._recording or self._record_dir is None or det is None:
            return
        padded = letterbox_to_square(frame, INPUT_SIZE)
        h, w = frame.shape[:2]
        r = min(INPUT_SIZE / h, INPUT_SIZE / w)
        new_w, new_h = int(round(w * r)), int(round(h * r))
        pad_left = int(round((INPUT_SIZE - new_w) / 2 - 0.1))
        pad_top = int(round((INPUT_SIZE - new_h) / 2 - 0.1))
        ts = datetime.datetime.fromtimestamp(now).strftime("%H%M%S_%f")[:-3]
        img_path = os.path.join(self._record_dir, "images", f"{ts}.jpg")
        lbl_path = os.path.join(self._record_dir, "labels", f"{ts}.txt")
        try:
            cv2.imwrite(img_path, padded)
        except Exception as e:
            print(f"Ошибка записи: {e}")
            return
        x, y, ww, hh = det["bbox"]
        cx = (x * r + pad_left + ww * r / 2) / INPUT_SIZE
        cy = (y * r + pad_top + hh * r / 2) / INPUT_SIZE
        wn = (ww * r) / INPUT_SIZE
        hn = (hh * r) / INPUT_SIZE
        try:
            with open(lbl_path, "w") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}\n")
        except Exception as e:
            print(f"Ошибка label: {e}")
            return
        self._count += 1


class BackgroundRecorder:
    """Запись кадра без меток (негативы для обучения)."""

    def __init__(self, record_root=RECORD_ROOT):
        self.record_root = record_root
        self._recording = False
        self._record_dir = None
        self._count = 0

    @property
    def is_recording(self):
        return self._recording

    @property
    def count(self):
        return self._count

    @property
    def record_dir(self):
        return self._record_dir

    def start(self):
        os.makedirs(self.record_root, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._record_dir = os.path.join(self.record_root, f"bg_{stamp}")
        os.makedirs(os.path.join(self._record_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(self._record_dir, "labels"), exist_ok=True)
        with open(os.path.join(self._record_dir, "dataset_info.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"type": "background"}, f, ensure_ascii=False, indent=2)
        self._count = 0
        self._recording = True

    def stop(self):
        self._recording = False

    def save(self, frame, now):
        if not self._recording or self._record_dir is None:
            return
        padded = letterbox_to_square(frame, INPUT_SIZE)
        ts = datetime.datetime.fromtimestamp(now).strftime("%H%M%S_%f")[:-3]
        img_path = os.path.join(self._record_dir, "images", f"{ts}.jpg")
        lbl_path = os.path.join(self._record_dir, "labels", f"{ts}.txt")
        try:
            cv2.imwrite(img_path, padded)
            open(lbl_path, "w").close()
            self._count += 1
        except Exception as e:
            print(f"Ошибка записи фона: {e}")