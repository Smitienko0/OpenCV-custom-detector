import os
import time
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

import cv2
from PIL import Image, ImageTk

from app.config import (COCO_NAMES, COCO_RU, CUDA_AVAILABLE, GPU_NAME,
                        LOST_TIMEOUT, MODEL_SIZE, SAVE_INTERVAL)
from app.detection.multi import MultiDetector
from app.recording.recorder import BackgroundRecorder, TargetRecorder
from app.tracking.tracker import SingleTargetTracker
from app.training.trainer import Trainer
from app.ui.dialogs import (edit_class_names_dialog, select_datasets_dialog,
                            show_classes_dialog)
from app.utils.datasets import (scan_bg_datasets, scan_custom_datasets,
                                write_class_name)
from app.utils.model_io import (ensure_base_model, ensure_coco_replay,
                                load_model_info)


class ObjectDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO Dual — COCO + Custom (multiclass + защита от потерь)")
        self.root.configure(bg="#1e1e1e")

        self.conf_thresh = 0.25
        self.iou_thresh = 0.45
        self.custom_conf_thresh = 0.50
        self.suppress_confusers = True

        self.cap = None
        self.detector = None
        self.running = True

        self.last_save_time = 0.0

        self.tracker = SingleTargetTracker(lost_timeout=LOST_TIMEOUT)
        self.pending_switch = False

        self.recorder = TargetRecorder()
        self.bg_recorder = BackgroundRecorder()

        self.trainer = Trainer()
        self.training_status = ""
        self.training_start = 0.0

        self.fps = 0.0
        self._last_time = time.time()
        self._frames = 0

        self._build_ui()
        self._load_model()
        self._start_camera()
        self._update()

    def _name_ru(self, cid):
        if self.detector is not None:
            return self.detector.get_class_name(cid)
        if 0 <= cid < len(COCO_NAMES):
            return COCO_RU.get(cid, COCO_NAMES[cid])
        return f"cls_{cid}"

    def _build_ui(self):
        main = ttk.Frame(self.root)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.orig_label = ttk.Label(main, relief="solid")
        self.orig_label.pack()

        ctrl = ttk.Frame(self.root)
        ctrl.pack(fill=tk.X, padx=8, pady=(4, 4))

        ttk.Label(ctrl, text="COCO Conf:").pack(side=tk.LEFT)
        self.conf_slider = ttk.Scale(ctrl, from_=0.05, to=0.95,
                                      orient=tk.HORIZONTAL, length=55,
                                      command=self._on_conf)
        self.conf_slider.set(self.conf_thresh)
        self.conf_slider.pack(side=tk.LEFT, padx=2)
        self.conf_val = ttk.Label(ctrl, text=f"{self.conf_thresh:.2f}", width=4)
        self.conf_val.pack(side=tk.LEFT)

        ttk.Label(ctrl, text=" Custom:").pack(side=tk.LEFT)
        self.custom_conf_slider = ttk.Scale(ctrl, from_=0.10, to=0.95,
                                             orient=tk.HORIZONTAL, length=55,
                                             command=self._on_custom_conf)
        self.custom_conf_slider.set(self.custom_conf_thresh)
        self.custom_conf_slider.pack(side=tk.LEFT, padx=2)
        self.custom_conf_val = ttk.Label(
            ctrl, text=f"{self.custom_conf_thresh:.2f}", width=4)
        self.custom_conf_val.pack(side=tk.LEFT)

        ttk.Label(ctrl, text=" IoU:").pack(side=tk.LEFT)
        self.iou_slider = ttk.Scale(ctrl, from_=0.1, to=0.9,
                                     orient=tk.HORIZONTAL, length=45,
                                     command=self._on_iou)
        self.iou_slider.set(self.iou_thresh)
        self.iou_slider.pack(side=tk.LEFT, padx=2)
        self.iou_val = ttk.Label(ctrl, text=f"{self.iou_thresh:.2f}", width=4)
        self.iou_val.pack(side=tk.LEFT)

        self.record_btn = ttk.Button(ctrl, text="● Запись",
                                      command=self._toggle_record)
        self.record_btn.pack(side=tk.LEFT, padx=(6, 0))

        self.bg_btn = ttk.Button(ctrl, text="▣ Фон",
                                  command=self._toggle_bg_record)
        self.bg_btn.pack(side=tk.LEFT, padx=2)

        self.switch_btn = ttk.Button(ctrl, text="Сменить",
                                      command=self._switch_target)
        self.switch_btn.pack(side=tk.LEFT, padx=2)

        self.reset_btn = ttk.Button(ctrl, text="Сброс",
                                     command=self._reset_target)
        self.reset_btn.pack(side=tk.LEFT, padx=2)

        self.classes_btn = ttk.Button(ctrl, text="Классы",
                                       command=self._show_classes)
        self.classes_btn.pack(side=tk.LEFT, padx=2)

        self.train_btn = ttk.Button(ctrl, text="⚙ Обучить",
                                     command=self._start_training)
        self.train_btn.pack(side=tk.LEFT, padx=2)

        ttk.Button(ctrl, text="Выход", command=self._quit).pack(side=tk.RIGHT)

        ctrl2 = ttk.Frame(self.root)
        ctrl2.pack(fill=tk.X, padx=8, pady=(0, 4))
        self.suppress_var = tk.BooleanVar(value=self.suppress_confusers)
        ttk.Checkbutton(ctrl2,
                        text="Подавлять путаницу (телефон/пульт/мышь → свой объект)",
                        variable=self.suppress_var,
                        command=self._on_suppress).pack(side=tk.LEFT)
        self.device_label = ttk.Label(
            ctrl2,
            text=(f"GPU: {GPU_NAME}" if CUDA_AVAILABLE else "CPU"),
            foreground="green" if CUDA_AVAILABLE else "orange")
        self.device_label.pack(side=tk.RIGHT)

        self.status = ttk.Label(self.root, text="FPS: --")
        self.status.pack(pady=(0, 2))

        self.custom_info_label = ttk.Label(
            self.root, text="Custom модель: не обучена",
            foreground="cyan")
        self.custom_info_label.pack(pady=(0, 2))

        self.target_info = ttk.Label(self.root, text="Цель: —")
        self.target_info.pack(pady=(0, 2))

        self.record_info = ttk.Label(self.root, text="Запись не активна")
        self.record_info.pack(pady=(0, 4))

    def _update_custom_info_label(self):
        if self.detector is None or self.detector.custom is None:
            self.custom_info_label.configure(
                text="Custom модель: не обучена", foreground="gray")
            return
        names = [self.detector.custom.class_names[k]
                 for k in sorted(self.detector.custom.class_names.keys())]
        self.custom_info_label.configure(
            text=f"Custom модель: {len(names)} кл. — {', '.join(names)}",
            foreground="cyan")

    def _on_conf(self, v):
        self.conf_thresh = float(v)
        self.conf_val.configure(text=f"{self.conf_thresh:.2f}")

    def _on_custom_conf(self, v):
        self.custom_conf_thresh = float(v)
        self.custom_conf_val.configure(text=f"{self.custom_conf_thresh:.2f}")
        if self.detector is not None:
            self.detector.custom_conf_thresh = self.custom_conf_thresh

    def _on_iou(self, v):
        self.iou_thresh = float(v)
        self.iou_val.configure(text=f"{self.iou_thresh:.2f}")

    def _on_suppress(self):
        self.suppress_confusers = self.suppress_var.get()

    def _switch_target(self):
        self.pending_switch = True
        self.target_info.configure(text="Цель: переключение...")

    def _reset_target(self):
        self.tracker.reset()
        self.pending_switch = False
        self.target_info.configure(text="Цель: сброшена")

    def _show_classes(self):
        info = load_model_info()
        show_classes_dialog(self.root, self.detector, info)

    def _toggle_record(self):
        if self.recorder.is_recording:
            self.recorder.stop()
            self.record_btn.configure(text="● Запись")
            self.record_info.configure(
                text=f"Запись остановлена. Сохранено: {self.recorder.count}")
            return
        if self.bg_recorder.is_recording:
            messagebox.showinfo("Идёт запись фона", "Остановите запись фона")
            return
        name = simpledialog.askstring(
            "Имя объекта",
            "Введите название объекта (латиница/цифры/_):",
            initialvalue="")
        if not name or not name.strip():
            return
        name = name.strip().replace(" ", "_")
        if name.lower() == "custom_object":
            if not messagebox.askyesno("Дефолт", "Продолжить с 'custom_object'?"):
                return
        self.recorder.start(name)
        self.last_save_time = 0.0
        self.record_btn.configure(text="■ Стоп объекта")
        self.record_info.configure(
            text=f"● REC [{name}] → {os.path.basename(self.recorder.record_dir)} | 0")

    def _toggle_bg_record(self):
        if self.bg_recorder.is_recording:
            self.bg_recorder.stop()
            self.bg_btn.configure(text="▣ Фон")
            self.record_info.configure(
                text=f"Запись фона остановлена. Сохранено: {self.bg_recorder.count}")
            return
        if self.recorder.is_recording:
            messagebox.showinfo("Идёт запись объекта", "Остановите запись объекта")
            return
        self.bg_recorder.start()
        self.last_save_time = 0.0
        self.bg_btn.configure(text="■ Стоп фон")
        self.record_info.configure(
            text=f"▣ BG REC → {os.path.basename(self.bg_recorder.record_dir)} | 0")

    def _load_model(self):
        if not ensure_base_model():
            messagebox.showerror("Ошибка", "Не удалось получить базовую модель")
            return
        try:
            self.detector = MultiDetector()
            self.detector.custom_conf_thresh = self.custom_conf_thresh
            self._update_custom_info_label()
        except Exception as e:
            messagebox.showerror("Ошибка загрузки детектора", str(e))

    def _start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Не удалось открыть камеру")
            self.running = False

    def _start_training(self):
        if self.trainer.is_training:
            messagebox.showinfo("Подождите", "Обучение уже идёт")
            return
        if self.recorder.is_recording or self.bg_recorder.is_recording:
            messagebox.showinfo("Стоп запись", "Остановите запись перед обучением")
            return
        datasets = scan_custom_datasets()
        if not datasets:
            messagebox.showinfo("Нет данных", "Нет датасетов с объектами")
            return

        # --- предвыборка датасетов, которые уже были в модели ---
        current_info = load_model_info()
        preselected = set()
        if current_info:
            for ds_info in current_info.get("dataset_details", []):
                folder = ds_info.get("folder")
                if folder and os.path.isdir(folder):
                    preselected.add(folder)

        selected = select_datasets_dialog(self.root, datasets,
                                          preselected_folders=preselected)
        if not selected:
            return
        edited = edit_class_names_dialog(self.root, selected)
        if not edited:
            return

        # --- проверка потери старых классов ---
        if current_info and current_info.get("classes"):
            old_classes = current_info["classes"]
            new_classes = list({ds["class_name"] for ds in edited})
            missing = [c for c in old_classes if c not in new_classes]
            if missing:
                missing_folders = [
                    ds for ds in current_info.get("dataset_details", [])
                    if ds.get("class_name") in missing and os.path.isdir(ds["folder"])
                ]
                if missing_folders:
                    names_str = ", ".join(missing)
                    answer = messagebox.askyesno(
                        "Потеря старых классов",
                        f"В текущей модели есть классы: {', '.join(old_classes)}.\n"
                        f"Не выбраны: {names_str} — они будут ПОТЕРЯНЫ.\n\n"
                        f"Включить датасеты этих классов в обучение?\n"
                        f"   Да — все классы (старые + новые) сохранятся\n"
                        f"   Нет — обучение только на выбранных (старые потеряются)"
                    )
                    if answer:
                        existing_folders = {ds["folder"] for ds in edited}
                        for ds_info in missing_folders:
                            if ds_info["folder"] in existing_folders:
                                continue
                            img_dir = os.path.join(ds_info["folder"], "images")
                            lbl_dir = os.path.join(ds_info["folder"], "labels")
                            if not (os.path.isdir(img_dir) and os.path.isdir(lbl_dir)):
                                continue
                            images = [f for f in os.listdir(img_dir)
                                      if f.lower().endswith((".jpg", ".jpeg", ".png"))]
                            if len(images) < 2:
                                continue
                            edited.append({
                                "folder": ds_info["folder"],
                                "name": os.path.basename(ds_info["folder"]),
                                "class_name": ds_info["class_name"],
                                "n_images": len(images),
                            })
                            print(f"[train] добавлен старый датасет "
                                  f"{ds_info['class_name']}: {ds_info['folder']}")
                else:
                    messagebox.showwarning(
                        "Потеря классов",
                        f"В модели есть классы {missing}, но их датасеты "
                        f"не найдены на диске — они будут потеряны.")

        # --- сохраняем обновлённые имена датасетов ---
        for ds in edited:
            write_class_name(ds["folder"], ds["class_name"])

        coco_path = ensure_coco_replay()
        coco_avail = 0
        if coco_path:
            cimg = os.path.join(coco_path, "images")
            if os.path.isdir(cimg):
                coco_avail = len([f for f in os.listdir(cimg)
                                  if f.lower().endswith((".jpg", ".jpeg", ".png"))])

        bg_datasets = scan_bg_datasets()
        bg_n = sum(ds["n_images"] for ds in bg_datasets)
        names = [ds["class_name"] for ds in edited]
        unique_names = list(dict.fromkeys(names))
        total = sum(ds["n_images"] for ds in edited)

        msg = (f"Обучить КАСТОМНЫЙ детектор?\n\n"
               f"Классы ({len(unique_names)}): {', '.join(unique_names)}\n"
               f"Фото объектов (позитивы): {total}\n"
               f"Негативы: bg={bg_n}, coco~{min(total, coco_avail)}\n"
               f"База: {MODEL_SIZE}_base.pt (COCO не тронут)\n"
               f"Эпох: 60 | freeze=10 | lr0=0.001\n"
               f"Устройство: {'GPU ' + str(GPU_NAME) if CUDA_AVAILABLE else 'CPU'}\n\n"
               f"ВАЖНО: все классы, которые должны быть в модели, "
               f"должны быть в списке выше.")
        if not messagebox.askyesno("Подтверждение", msg):
            return

        self.training_status = f"Обучение custom ({len(unique_names)} кл.)"
        self.training_start = time.time()
        for b in (self.record_btn, self.bg_btn, self.switch_btn,
                  self.reset_btn, self.classes_btn, self.train_btn):
            b.configure(state="disabled")

        self.trainer.start(edited, bg_datasets, coco_path)
        self.root.after(500, self._check_training)

    def _check_training(self):
        result = self.trainer.poll()
        if result is None:
            self.root.after(500, self._check_training)
            return
        status, payload = result
        for b in (self.record_btn, self.bg_btn, self.switch_btn,
                  self.reset_btn, self.classes_btn, self.train_btn):
            b.configure(state="normal")
        if status == "ok":
            self.training_status = "Готово"
            self._reload_detector()
            messagebox.showinfo("Обучение завершено", payload)
        else:
            self.training_status = "Ошибка"
            messagebox.showerror("Ошибка обучения", payload)

    def _reload_detector(self):
        try:
            self.detector = MultiDetector()
            self.detector.custom_conf_thresh = self.custom_conf_thresh
            self._update_custom_info_label()
        except Exception as e:
            messagebox.showerror("Ошибка перезагрузки", str(e))

    def _update(self):
        if not self.running:
            return
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)

            if self.trainer.is_training:
                display = frame.copy()
                elapsed = time.time() - self.training_start
                cv2.putText(display, "TRAINING CUSTOM...", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(display,
                            f"{self.training_status} ({elapsed:.0f}s)",
                            (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 255), 1, cv2.LINE_AA)
                self._show(display, self.orig_label, target_w=560)
                self.root.after(200, self._update)
                return

            display = frame.copy()
            now = time.time()

            if self.bg_recorder.is_recording:
                if now - self.last_save_time >= SAVE_INTERVAL:
                    self.bg_recorder.save(frame, now)
                    self.last_save_time = now
                cv2.circle(display, (30, 30), 10, (255, 0, 255), -1)
                cv2.putText(display, f"BG  {self.bg_recorder.count}",
                            (50, 36), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 0, 255), 2, cv2.LINE_AA)
                self._show(display, self.orig_label, target_w=560)
                self.root.after(20, self._update)
                return

            detections = []
            if self.detector is not None:
                try:
                    detections = self.detector.detect(
                        frame, self.conf_thresh, self.iou_thresh,
                        suppress_confusers=self.suppress_confusers)
                except Exception as e:
                    print(f"Ошибка детекции: {e}")

            if self.pending_switch:
                self.pending_switch = False
                if self.tracker.switch_target(detections, now):
                    cls = self._name_ru(self.tracker.class_id)
                    self.target_info.configure(
                        text=f"Цель: {cls} (переключено)")
                else:
                    self.target_info.configure(text="Цель: другой не найден")

            if not self.tracker.active:
                self.tracker.try_acquire(detections, now)
                state, target = ("inactive", None)
                if self.tracker.active:
                    state = "tracking"
                    target = self.tracker.last_matched
            else:
                state, target = self.tracker.update(detections, now)
                if state == "dropped":
                    if detections:
                        self.tracker.try_acquire(detections, now)
                        if self.tracker.active:
                            state = "tracking"
                            target = self.tracker.last_matched

            target_id = id(target) if target is not None else None
            for d in detections:
                if target_id is not None and id(d) == target_id:
                    continue
                x, y, w, h = d["bbox"]
                color = (0, 200, 255) if d["source"] == "custom" else (150, 150, 150)
                cv2.rectangle(display, (x, y), (x + w, y + h), color, 1)
                cv2.putText(display,
                            f"{self._name_ru(d['class_id'])} {d['conf']:.2f}",
                            (x, max(y - 4, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            color, 1, cv2.LINE_AA)

            if state == "tracking" and target is not None:
                x, y, w, h = target["bbox"]
                color = (0, 255, 0) if target["source"] == "custom" else (255, 200, 0)
                cv2.rectangle(display, (x, y), (x + w, y + h), color, 3)
                cv2.putText(display,
                            f"ЦЕЛЬ: {self._name_ru(target['class_id'])} "
                            f"{target['conf']:.2f}",
                            (x, max(y - 8, 18)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            color, 2, cv2.LINE_AA)
                if self.recorder.is_recording and (now - self.last_save_time >= SAVE_INTERVAL):
                    self.recorder.save(frame, target, now)
                    self.last_save_time = now
            elif state == "lost":
                pb = self.tracker.predicted_box(now)
                if pb is not None:
                    x, y, w, h = pb
                    cv2.rectangle(display, (x, y), (x + w, y + h),
                                  (0, 255, 255), 2)
                    cv2.putText(display, "ЦЕЛЬ: поиск...",
                                (x, max(y - 8, 18)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 255, 255), 2, cv2.LINE_AA)

            if self.recorder.is_recording:
                cv2.circle(display, (30, 30), 10, (0, 0, 255), -1)
                cv2.putText(display, f"REC  {self.recorder.count}",
                            (50, 36), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2, cv2.LINE_AA)

            self._show(display, self.orig_label, target_w=560)

            self._frames += 1
            if now - self._last_time >= 0.5:
                self.fps = self._frames / (now - self._last_time)
                self._frames = 0
                self._last_time = now
                rec_state = (f"REC ({self.recorder.count})"
                             if self.recorder.is_recording else "—")
                dev = "GPU" if CUDA_AVAILABLE else "CPU"
                self.status.configure(
                    text=f"FPS: {self.fps:.1f} [{dev}] | "
                         f"Объектов: {len(detections)} | Запись: {rec_state}")
                if self.tracker.active:
                    cls = self._name_ru(self.tracker.class_id)
                    if state == "tracking":
                        self.target_info.configure(
                            text=f"Цель: {cls} (отслеживается)")
                    elif state == "lost":
                        self.target_info.configure(
                            text=f"Цель: {cls} (поиск... "
                                 f"{now - self.tracker.last_seen:.1f}s)")
                else:
                    self.target_info.configure(text="Цель: — (ждём объект)")

        self.root.after(20, self._update)

    def _show(self, frame, label, target_w=560):
        h, w = frame.shape[:2]
        target_h = int(h * target_w / w)
        disp = cv2.resize(frame, (target_w, target_h),
                          interpolation=cv2.INTER_AREA)
        disp = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(disp))
        label.configure(image=photo)
        label.image = photo

    def _quit(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()