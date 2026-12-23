import json
import os

from app.config import RECORD_ROOT


def scan_custom_datasets(root=RECORD_ROOT):
    if not os.path.isdir(root):
        return []
    result = []
    for d in sorted(os.listdir(root)):
        full = os.path.join(root, d)
        if not os.path.isdir(full) or not d.startswith("rec_"):
            continue
        img_dir = os.path.join(full, "images")
        lbl_dir = os.path.join(full, "labels")
        if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
            continue
        images = [f for f in os.listdir(img_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if len(images) < 2:
            continue
        info_path = os.path.join(full, "dataset_info.json")
        cls_name = ""
        if os.path.exists(info_path):
            try:
                with open(info_path, encoding="utf-8") as f:
                    cls_name = json.load(f).get("class_name", "")
            except Exception:
                pass
        result.append({"folder": full, "name": d,
                       "class_name": cls_name, "n_images": len(images)})
    return result


def scan_bg_datasets(root=RECORD_ROOT):
    if not os.path.isdir(root):
        return []
    result = []
    for d in sorted(os.listdir(root)):
        full = os.path.join(root, d)
        if not os.path.isdir(full) or not d.startswith("bg_"):
            continue
        img_dir = os.path.join(full, "images")
        if not os.path.isdir(img_dir):
            continue
        images = [f for f in os.listdir(img_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if images:
            result.append({"folder": full, "name": d, "n_images": len(images)})
    return result


def read_class_name(folder):
    info_path = os.path.join(folder, "dataset_info.json")
    if os.path.exists(info_path):
        try:
            with open(info_path, encoding="utf-8") as f:
                return json.load(f).get("class_name", "")
        except Exception:
            pass
    return ""


def write_class_name(folder, name):
    info_path = os.path.join(folder, "dataset_info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump({"class_name": name}, f, ensure_ascii=False, indent=2)