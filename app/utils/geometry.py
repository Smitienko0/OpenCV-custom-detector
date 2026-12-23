import cv2

from app.config import INPUT_SIZE


def letterbox_to_square(frame, target_size=INPUT_SIZE):
    h, w = frame.shape[:2]
    r = min(target_size / h, target_size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw = (target_size - new_w) / 2
    dh = (target_size - new_h) / 2
    left = int(round(dw - 0.1))
    top = int(round(dh - 0.1))
    right = target_size - new_w - left
    bottom = target_size - new_h - top
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded


def iou_xywh(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0