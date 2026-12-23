import json
import os
import shutil
import urllib.request
import zipfile

from app.config import (BASE_MODEL_PATH, COCO_REPLAY_DIR,
                        CUSTOM_MODEL_INFO_FILE, MODEL_SIZE)


def ensure_base_model():
    if os.path.exists(BASE_MODEL_PATH):
        return True
    url = f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{MODEL_SIZE}.pt"
    try:
        print(f"[models] скачиваю базовую: {url}")
        urllib.request.urlretrieve(url, BASE_MODEL_PATH)
    except Exception as e:
        print(f"[models] ошибка: {e}")
        return False
    return os.path.exists(BASE_MODEL_PATH)


def ensure_coco_replay(path=COCO_REPLAY_DIR, min_images=50):
    imgs_dir = os.path.join(path, "images")
    if os.path.isdir(imgs_dir):
        n = len([f for f in os.listdir(imgs_dir)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        if n >= min_images:
            print(f"[coco_replay] есть: {n} фото")
            return path
    url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
    zip_path = path + ".zip"
    try:
        print(f"[coco_replay] скачиваю: {url}")
        urllib.request.urlretrieve(url, zip_path)
    except Exception as e:
        print(f"[coco_replay] ошибка скачивания: {e}")
        return None
    tmp_dir = path + "_tmp"
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(tmp_dir)
    except Exception as e:
        print(f"[coco_replay] ошибка распаковки: {e}")
        return None
    os.makedirs(imgs_dir, exist_ok=True)
    img_src = None
    for root, dirs, files in os.walk(tmp_dir):
        imgs = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if imgs and img_src is None:
            img_src = root
            break
    if img_src:
        for f in os.listdir(img_src):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                shutil.move(os.path.join(img_src, f), os.path.join(imgs_dir, f))
    try:
        shutil.rmtree(tmp_dir)
        os.remove(zip_path)
    except Exception:
        pass
    n = len([f for f in os.listdir(imgs_dir)
             if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    print(f"[coco_replay] готово: {n} фото")
    return path if n > 0 else None


def load_model_info():
    if not os.path.exists(CUSTOM_MODEL_INFO_FILE):
        return None
    try:
        with open(CUSTOM_MODEL_INFO_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[model_info] ошибка чтения: {e}")
        return None


def save_model_info(info):
    try:
        with open(CUSTOM_MODEL_INFO_FILE, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        print(f"[model_info] сохранено: {info}")
    except Exception as e:
        print(f"[model_info] ошибка записи: {e}")