# YOLO Dual — COCO + Custom

Tkinter-приложение для распознавания объектов через YOLO (COCO + кастомная модель),
отслеживания одной цели, записи датасетов и дообучения кастомного детектора.
Пример работы до обучения

<img width="562" height="418" alt="Screenshot_12" src="https://github.com/user-attachments/assets/2cbb2393-bb1a-4dca-8ad0-20d10141f0ae" style="width:60%; height:auto;"/>

далее в режиме записи создается датасет

<img width="696" height="554" alt="Screenshot_16" src="https://github.com/user-attachments/assets/b2891618-e691-4be5-aaea-735569295975" style="width:20%; height:auto;" />
<img width="694" height="476" alt="Screenshot_14" src="https://github.com/user-attachments/assets/78faf02f-a28d-43d5-85dc-e9b91c2b3e09" style="width:20%; height:auto;" />
<img width="701" height="506" alt="Screenshot_15" src="https://github.com/user-attachments/assets/d13a4e9f-c4d1-4707-9f14-1dc7f65234be" style="width:20%; height:auto;" />

До обучаем на трех объектах, результат

<img width="962" height="611" alt="Screenshot_18" src="https://github.com/user-attachments/assets/9fdf8148-a9a7-4edd-969b-6991c6fb3625" style="width:60%; height:auto;"/>

Три объекта успешно распознаны, четвертый объект не участвовал в обучении и сохранил стандартное обозначение.




## Установка

```
pip install -r requirements.txt
```

Требуется Python 3.10+. Для GPU — соответствующая сборка torch с CUDA.

## Запуск

Из корня проекта:

```
python main.py
```

При первом запуске базовая модель `yolov8s_base.pt` скачивается автоматически
(если её нет). COCO-негативы для обучения подтягиваются в `coco_replay/`
при первом запуске обучения.

## Что где лежит

- `yolov8s_base.pt` — базовая COCO-модель (не меняется обучением)
- `yolov8s_custom.pt` — кастомная модель (создаётся обучением)
- `custom_model_info.json` — информация о классах кастомной модели
- `recordings/rec_*` — датасеты записанного объекта (`images/`, `labels/`, `dataset_info.json`)
- `recordings/bg_*` — фоновые кадры (негативы)
- `coco_replay/` — COCO-фото для негативов
- `training_runs/` — артефакты обучения YOLO

## Как добавить свой объект

1. Запустите `python main.py`. Наведите камеру на объект и нажмите
   «● Запись», введите имя класса (латиница/цифры/_). Кадры сохраняются
   в `recordings/rec_*/` (не чаще 2 в секунду, пока трекер держит цель).
2. (Опционально) нажмите «▣ Фон», чтобы записать негативные кадры.
3. Нажмите «⚙ Обучить»: выберите датасеты (Ctrl+Click — несколько),
   проверьте имена классов, подтвердите. Обучение: 60 эпох, freeze=10.
   По завершении веса копируются в `yolov8s_custom.pt`, детектор
   перезагружается автоматически.
4. Кнопка «Классы» показывает классы обеих моделей и infо-файл.

Слайдеры: COCO Conf (порог COCO), Custom (порог кастомной модели),
IoU (NMS). Чекбокс «Подавлять путаницу» скрывает COCO-детекции
(телефон/пульт/мышь и т.п.), перекрывающиеся с кастомным объектом.
