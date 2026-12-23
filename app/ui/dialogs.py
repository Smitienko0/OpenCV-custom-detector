import os
import tkinter as tk
from tkinter import ttk, messagebox

from app.config import (BASE_MODEL_PATH, COCO_NAMES, COCO_RU,
                        CUSTOM_MODEL_INFO_FILE, CUSTOM_MODEL_PATH,
                        CUSTOM_OFFSET)
from app.utils.model_io import load_model_info


def select_datasets_dialog(parent, datasets, preselected_folders=None):
    """preselected_folders: set of full paths to select by default."""
    result = [None]
    dialog = tk.Toplevel(parent)
    dialog.title("Выбор датасетов")
    dialog.transient(parent)
    dialog.grab_set()
    dialog.geometry("860x520")

    info = load_model_info()
    if info and info.get("classes"):
        ttk.Label(
            dialog,
            text=f"Сейчас в модели: {', '.join(info['classes'])}. "
                 f"Чтобы сохранить их, выберите их датасеты.",
            foreground="red"
        ).pack(padx=10, pady=(6, 0))

    ttk.Label(dialog,
              text="Выберите датасеты (Ctrl+Click — несколько):"
              ).pack(padx=10, pady=5)
    lb = tk.Listbox(dialog, selectmode=tk.EXTENDED, height=16, width=100)
    lb.pack(padx=10, pady=5, fill=tk.BOTH, expand=True)

    preselected_folders = preselected_folders or set()
    for i, ds in enumerate(datasets):
        cname = ds["class_name"] or "<не задано>"
        marker = " ★" if ds["folder"] in preselected_folders else ""
        lb.insert(tk.END,
                  f"{ds['name']}    [{cname}]    {ds['n_images']} фото{marker}")

    # по умолчанию: если есть preselected — выделяем их; иначе все
    if preselected_folders:
        for i, ds in enumerate(datasets):
            if ds["folder"] in preselected_folders:
                lb.selection_set(i)
    else:
        lb.selection_set(0, tk.END)

    btn_frame = ttk.Frame(dialog)
    btn_frame.pack(padx=10, pady=10)

    def ok():
        sel = lb.curselection()
        result[0] = [datasets[i] for i in sel] if sel else None
        dialog.destroy()
    ttk.Button(btn_frame, text="Далее →", command=ok).pack(side=tk.LEFT, padx=5)
    ttk.Button(btn_frame, text="Отмена", command=dialog.destroy
               ).pack(side=tk.LEFT, padx=5)
    dialog.wait_window()
    return result[0]


def edit_class_names_dialog(parent, selected):
    result = [None]
    dlg = tk.Toplevel(parent)
    dlg.title("Имена классов")
    dlg.transient(parent)
    dlg.grab_set()
    dlg.geometry("720x420")
    ttk.Label(dlg, text="Проверьте/исправьте имена классов:",
              font=("Arial", 10, "bold")).pack(padx=10, pady=8)
    frame = ttk.Frame(dlg)
    frame.pack(padx=10, pady=5, fill=tk.BOTH, expand=True)
    entries = []
    for ds in selected:
        row = ttk.Frame(frame)
        row.pack(fill=tk.X, pady=3)
        ttk.Label(row, text=f"{ds['name']} ({ds['n_images']} фото):",
                  width=34, anchor="w").pack(side=tk.LEFT)
        var = tk.StringVar(value=ds["class_name"])
        ttk.Entry(row, textvariable=var, width=30).pack(side=tk.LEFT, padx=5)
        entries.append((ds, var))

    def ok():
        new_selected = []
        seen = {}
        for ds, var in entries:
            name = var.get().strip().replace(" ", "_")
            if not name:
                messagebox.showwarning("Пустое имя", f"Введите имя для {ds['name']}")
                return
            if name in seen:
                messagebox.showwarning("Дубликат",
                                        f"Имя '{name}' указано дважды.")
                return
            seen[name] = True
            new_ds = dict(ds)
            new_ds["class_name"] = name
            new_selected.append(new_ds)
        result[0] = new_selected
        dlg.destroy()
    btn_frame = ttk.Frame(dlg)
    btn_frame.pack(padx=10, pady=10)
    ttk.Button(btn_frame, text="Далее →", command=ok).pack(side=tk.LEFT, padx=5)
    ttk.Button(btn_frame, text="Отмена", command=dlg.destroy
               ).pack(side=tk.LEFT, padx=5)
    dlg.wait_window()
    return result[0]


def show_classes_dialog(parent, detector, model_info):
    dlg = tk.Toplevel(parent)
    dlg.title("Классы моделей")
    dlg.geometry("560x520")
    dlg.transient(parent)
    txt = tk.Text(dlg, wrap="none", font=("Consolas", 10))
    txt.pack(padx=10, pady=8, fill=tk.BOTH, expand=True)
    lines = []
    lines.append(f"COCO: {BASE_MODEL_PATH}")
    if detector and detector.coco:
        lines.append(f"  классов: {detector.coco.num_classes}")
    else:
        lines.append("  не загружена")
    lines.append("")
    lines.append(f"Custom: {CUSTOM_MODEL_PATH}")
    if detector and detector.custom:
        lines.append(f"  классов: {detector.custom.num_classes}")
        for cid in sorted(detector.custom.class_names.keys()):
            lines.append(f"  cid={CUSTOM_OFFSET + cid}: "
                         f"'{detector.custom.class_names[cid]}'")
    else:
        lines.append("  ещё не обучена")
    info = model_info
    lines.append("")
    lines.append(f"Info: {CUSTOM_MODEL_INFO_FILE}")
    if info:
        lines.append(f"  classes: {info.get('classes')}")
        for ds in info.get("dataset_details", []):
            lines.append(f"  - {os.path.basename(ds['folder'])} -> "
                         f"{ds['class_name']}")
    else:
        lines.append("  (нет)")
    txt.insert("1.0", "\n".join(lines))
    txt.configure(state="disabled")