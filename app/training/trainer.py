import datetime
import os
import queue
import random
import shutil
import tempfile
import threading
import traceback

from app.config import (BASE_MODEL_PATH, CUDA_AVAILABLE, CUSTOM_MODEL_PATH,
                        INPUT_SIZE, TRAIN_PROJECT)
from app.utils.model_io import save_model_info


class Trainer:
    """Фоновое обучение кастомного детектора. Один Trainer — одно обучение."""

    def __init__(self):
        self._queue = queue.Queue()
        self.is_training = False

    def start(self, selected_datasets, bg_datasets, coco_path):
        if self.is_training:
            return
        self.is_training = True
        t = threading.Thread(target=self._worker,
                             args=(selected_datasets, bg_datasets, coco_path),
                             daemon=True)
        t.start()

    def poll(self):
        """('ok', msg) | ('error', traceback) | None — ещё идёт."""
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def _worker(self, selected, bg_datasets, coco_path):
        try:
            msg = self._do_train(selected, bg_datasets, coco_path)
            self._queue.put(("ok", msg))
        except Exception:
            self._queue.put(("error", traceback.format_exc()))
        finally:
            self.is_training = False

    def _do_train(self, selected_datasets, bg_datasets, coco_path):
        from ultralytics import YOLO

        unique_classes = []
        for ds in selected_datasets:
            if ds["class_name"] not in unique_classes:
                unique_classes.append(ds["class_name"])
        class_to_id = {name: i for i, name in enumerate(unique_classes)}
        print(f"[train] custom классы (0..{len(unique_classes)-1}): {class_to_id}")

        tmp_dir = tempfile.mkdtemp(prefix="yolo_custom_")
        pos_items = []

        # 1) позитивы (с уникальным именем файла = ds_name + fname)
        for ds in selected_datasets:
            cid = class_to_id[ds["class_name"]]
            ds_name = ds["name"]
            img_dir = os.path.join(ds["folder"], "images")
            lbl_dir = os.path.join(ds["folder"], "labels")
            for fname in os.listdir(img_dir):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                base = os.path.splitext(fname)[0]
                pos_items.append((os.path.join(img_dir, fname),
                                  os.path.join(lbl_dir, base + ".txt"),
                                  fname, cid, "custom", ds_name))

        # 2) негативы — пользовательский фон
        neg_bg = []
        for ds in bg_datasets:
            ds_name = ds["name"]
            img_dir = os.path.join(ds["folder"], "images")
            for fname in os.listdir(img_dir):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                neg_bg.append((os.path.join(img_dir, fname), None,
                               fname, None, "bg", ds_name))

        # 3) негативы — COCO replay
        neg_coco = []
        if coco_path and os.path.isdir(os.path.join(coco_path, "images")):
            cimg = os.path.join(coco_path, "images")
            coco_files = [f for f in os.listdir(cimg)
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            random.seed(42)
            random.shuffle(coco_files)
            target_coco = min(len(pos_items), len(coco_files))
            for fname in coco_files[:target_coco]:
                neg_coco.append((os.path.join(cimg, fname), None,
                                 fname, None, "coco", "coco"))

        n_pos = len(pos_items)
        random.seed(42)
        random.shuffle(neg_bg)
        random.shuffle(neg_coco)
        neg_bg_take = neg_bg[:min(len(neg_bg), n_pos)]
        remaining = n_pos - len(neg_bg_take)
        neg_coco_take = neg_coco[:max(0, remaining)]

        items = pos_items + neg_bg_take + neg_coco_take
        print(f"[train] позитивы={n_pos}, негативы: bg={len(neg_bg_take)}, "
              f"coco={len(neg_coco_take)}, всего={len(items)}")

        if len(items) < 4:
            raise RuntimeError("Слишком мало данных")

        random.seed(42)
        random.shuffle(items)
        n_val = max(1, len(items) // 5)
        val_items, train_items = items[:n_val], items[n_val:]

        for split, split_items in [("train", train_items), ("val", val_items)]:
            img_out = os.path.join(tmp_dir, "images", split)
            lbl_out = os.path.join(tmp_dir, "labels", split)
            os.makedirs(img_out, exist_ok=True)
            os.makedirs(lbl_out, exist_ok=True)
            for src_img, src_lbl, fname, cid, kind, ds_name in split_items:
                unique = f"{kind}__{ds_name}__{fname}"
                shutil.copy2(src_img, os.path.join(img_out, unique))
                dst_lbl = os.path.join(lbl_out,
                                        os.path.splitext(unique)[0] + ".txt")
                if kind == "custom":
                    if src_lbl and os.path.exists(src_lbl):
                        with open(src_lbl, encoding="utf-8") as fin, \
                             open(dst_lbl, "w", encoding="utf-8") as fout:
                            for line in fin:
                                parts = line.split()
                                if len(parts) >= 5:
                                    parts[0] = str(cid)
                                    fout.write(" ".join(parts) + "\n")
                else:
                    open(dst_lbl, "w").close()

        yaml_path = os.path.join(tmp_dir, "data.yaml")
        nc = len(unique_classes)
        with open(yaml_path, "w", encoding="utf-8") as f:
            f.write(f"path: {tmp_dir}\n")
            f.write("train: images/train\n")
            f.write("val: images/val\n")
            f.write(f"nc: {nc}\n")
            f.write("names:\n")
            for i, name in enumerate(unique_classes):
                f.write(f"  {i}: {name}\n")

        run_name = f"custom_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        device = 0 if CUDA_AVAILABLE else "cpu"
        print(f"[train] base={BASE_MODEL_PATH}, nc={nc}, device={device}")

        model = YOLO(BASE_MODEL_PATH)

        try:
            model.train(
                data=yaml_path, epochs=60, imgsz=INPUT_SIZE,
                freeze=10, lr0=0.001, batch=16, device=device,
                project=TRAIN_PROJECT, name=run_name,
                exist_ok=True, verbose=True,
            )
        except Exception as e:
            if "out of memory" in str(e).lower():
                print("[train] OOM → batch=4")
                model = YOLO(BASE_MODEL_PATH)
                model.train(
                    data=yaml_path, epochs=60, imgsz=INPUT_SIZE,
                    freeze=10, lr0=0.001, batch=4, device=device,
                    project=TRAIN_PROJECT, name=run_name,
                    exist_ok=True, verbose=True,
                )
            else:
                raise

        save_dir = None
        if hasattr(model, "trainer") and model.trainer is not None:
            save_dir = str(model.trainer.save_dir)
        if save_dir is None:
            save_dir = os.path.abspath(os.path.join(TRAIN_PROJECT, run_name))
        weights_dir = os.path.join(save_dir, "weights")
        print(f"[train] save_dir={save_dir}")

        chosen = None
        for cand in ("best.pt", "last.pt"):
            p = os.path.join(weights_dir, cand)
            if os.path.exists(p):
                chosen = p
                break
        if chosen is None:
            raise RuntimeError(f"Веса не найдены.\n{save_dir}")

        if os.path.exists(CUSTOM_MODEL_PATH):
            bak = f"{CUSTOM_MODEL_PATH}.bak_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
            shutil.copy2(CUSTOM_MODEL_PATH, bak)
            print(f"[train] backup: {bak}")
        shutil.copy2(chosen, CUSTOM_MODEL_PATH)

        try:
            shutil.rmtree(tmp_dir)
        except Exception:
            pass

        # формируем информацию о модели для будущих проверок
        info = {
            "classes": unique_classes,
            "dataset_details": [
                {"folder": ds["folder"], "class_name": ds["class_name"]}
                for ds in selected_datasets
            ],
            "trained_at": datetime.datetime.now().isoformat(),
        }
        save_model_info(info)

        msg = (f"Готово!\n"
               f"Веса: {chosen}\n"
               f"Custom модель: {CUSTOM_MODEL_PATH}\n"
               f"Классов: {nc}\n"
               f"Классы: {', '.join(unique_classes)}\n"
               f"Позитивов: {n_pos} | Негативов: "
               f"{len(neg_bg_take) + len(neg_coco_take)}\n"
               f"Датасетов в модели: {len(selected_datasets)}")
        return msg