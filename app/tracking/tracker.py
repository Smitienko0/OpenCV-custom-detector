from app.config import LOST_TIMEOUT
from app.utils.geometry import iou_xywh


class SingleTargetTracker:
    def __init__(self, lost_timeout=LOST_TIMEOUT):
        self.lost_timeout = lost_timeout
        self.active = False
        self.class_id = None
        self.last_box = None
        self.last_seen = 0.0
        self.last_matched = None
        self.velocity = (0.0, 0.0)

    @staticmethod
    def _iou(a, b):
        return iou_xywh(a, b)

    def try_acquire(self, detections, now):
        if self.active or not detections:
            return None
        best = max(detections, key=lambda d: d["conf"])
        self._set_target(best, now)
        return best

    def _set_target(self, det, now):
        self.class_id = det["class_id"]
        self.last_box = det["bbox"]
        self.last_seen = now
        self.last_matched = det
        self.velocity = (0.0, 0.0)
        self.active = True

    def reset(self):
        self.active = False
        self.class_id = None
        self.last_box = None
        self.last_seen = 0.0
        self.last_matched = None
        self.velocity = (0.0, 0.0)

    def switch_target(self, detections, now):
        if not detections:
            return False
        if not self.active or self.last_box is None:
            best = max(detections, key=lambda d: d["conf"])
            self._set_target(best, now)
            return True
        candidates = [d for d in detections
                      if self._iou(d["bbox"], self.last_box) <= 0.3]
        if not candidates:
            return False
        best = max(candidates, key=lambda d: d["conf"])
        self._set_target(best, now)
        return True

    def update(self, detections, now):
        if not self.active:
            return ("inactive", None)
        dt = now - self.last_seen
        pred_cx = self.last_box[0] + self.last_box[2] / 2 + self.velocity[0] * dt
        pred_cy = self.last_box[1] + self.last_box[3] / 2 + self.velocity[1] * dt
        candidates = [d for d in detections if d["class_id"] == self.class_id]
        best, best_dist = None, float("inf")
        for d in candidates:
            x, y, w, h = d["bbox"]
            cx, cy = x + w / 2, y + h / 2
            dist = ((cx - pred_cx) ** 2 + (cy - pred_cy) ** 2) ** 0.5
            gate = max(w, h, self.last_box[2], self.last_box[3]) * 1.5 + 50 * dt
            if dist < best_dist and dist < gate:
                best_dist = dist
                best = d
        if best is None:
            if dt > self.lost_timeout:
                self.reset()
                return ("dropped", None)
            return ("lost", None)
        old_cx = self.last_box[0] + self.last_box[2] / 2
        old_cy = self.last_box[1] + self.last_box[3] / 2
        x, y, w, h = best["bbox"]
        new_cx, new_cy = x + w / 2, y + h / 2
        if dt > 0.001:
            self.velocity = ((new_cx - old_cx) / dt, (new_cy - old_cy) / dt)
        self.last_box = best["bbox"]
        self.last_seen = now
        self.last_matched = best
        return ("tracking", best)

    def predicted_box(self, now):
        if not self.active or self.last_box is None:
            return None
        dt = now - self.last_seen
        x, y, w, h = self.last_box
        cx = x + w / 2 + self.velocity[0] * dt
        cy = y + h / 2 + self.velocity[1] * dt
        return (int(cx - w / 2), int(cy - h / 2), w, h)