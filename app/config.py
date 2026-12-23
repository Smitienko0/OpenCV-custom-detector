try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
    GPU_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else None
except Exception:
    CUDA_AVAILABLE = False
    GPU_NAME = None

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_SIZE = "yolov8s"
BASE_MODEL_PATH = str(BASE_DIR / f"{MODEL_SIZE}_base.pt")
CUSTOM_MODEL_PATH = str(BASE_DIR / f"{MODEL_SIZE}_custom.pt")
CUSTOM_MODEL_INFO_FILE = str(BASE_DIR / "custom_model_info.json")

INPUT_SIZE = 640
RECORD_ROOT = str(BASE_DIR / "recordings")
COCO_REPLAY_DIR = str(BASE_DIR / "coco_replay")
SAVE_INTERVAL = 0.5
LOST_TIMEOUT = 5.0
TRAIN_PROJECT = "training_runs"

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
]

COCO_RU = {
    0: "человек", 1: "велосипед", 2: "машина", 3: "мотоцикл",
    5: "автобус", 7: "грузовик", 15: "кот", 16: "собака",
    39: "бутылка", 41: "чашка", 46: "банан", 47: "яблоко",
    49: "апельсин", 50: "брокколи", 51: "морковь",
    56: "стул", 60: "стол", 63: "ноутбук", 64: "мышь",
    66: "клавиатура", 67: "телефон", 73: "книга",
}

CONFUSER_CLASSES = {67, 65, 64, 73, 39, 41}
CUSTOM_OFFSET = 1000