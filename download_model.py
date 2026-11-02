"""Download the pre-trained YOLOv4-tiny weights/config/class-names used by
track.py, if they aren't already present in ./models.

These are the standard, widely-used YOLOv4-tiny files from the official
AlexeyAB/darknet repository (trained on the 80-class COCO dataset).
"""
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).parent / "models"

FILES = {
    "yolov4-tiny.weights": (
        "https://github.com/AlexeyAB/darknet/releases/download/"
        "darknet_yolo_v4_pre/yolov4-tiny.weights"
    ),
    "yolov4-tiny.cfg": (
        "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg"
    ),
    "coco.names": (
        "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names"
    ),
}


def download_all():
    MODELS_DIR.mkdir(exist_ok=True)
    for filename, url in FILES.items():
        dest = MODELS_DIR / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"Already present: {dest}")
            continue
        print(f"Downloading {filename} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"  -> saved to {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    download_all()
