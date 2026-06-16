from pathlib import Path


DEFAULT_DATA_DIRS = [
    Path("/kaggle/input/fresh-and-stale-images-of-fruits-and-vegetables"),
    Path("data/fresh-and-stale-images-of-fruits-and-vegetables"),
    Path("data"),
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
