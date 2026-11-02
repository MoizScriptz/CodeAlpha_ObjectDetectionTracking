# CodeAlpha_ObjectDetectionTracking

Real-time object detection and multi-object tracking: YOLOv4-tiny (via
OpenCV's DNN module) detects objects in each video frame, and a self-contained
SORT tracker (Kalman filter + Hungarian algorithm) assigns each detected
object a persistent tracking ID across frames.

This stack deliberately avoids PyTorch/TensorFlow — detection runs through
OpenCV's built-in DNN module, so it installs cleanly on any platform OpenCV
supports (including Intel Macs, where recent PyTorch no longer ships wheels).

## Features

- Real-time video input from a webcam or a video file (OpenCV).
- Object detection with a pre-trained YOLOv4-tiny model (COCO, 80 classes),
  downloaded automatically on first run.
- Per-frame bounding boxes with class labels.
- Multi-object tracking with SORT (`sort.py`: constant-velocity Kalman filter
  per track + IoU/Hungarian-algorithm association), so each object keeps a
  stable ID as it moves across frames.
- Optional annotated output video (`--save`).

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads `yolov4-tiny.weights` / `.cfg` / `coco.names` into
`./models` (~23 MB total) from the official AlexeyAB/darknet repository.

## Run

**Webcam:**

```bash
python track.py --source 0
```

**Video file:**

```bash
python track.py --source path/to/video.mp4
```

**Save annotated output (writes `output.mp4`):**

```bash
python track.py --source path/to/video.mp4 --save
```

Press `q` in the preview window to quit. Use `--no-display` to run headless
(useful on a machine without a GUI/webcam, e.g. when only saving output).

## Options

| Flag           | Default | Description                           |
| -------------- | ------- | -------------------------------------- |
| `--source`     | `0`     | Webcam index or path to a video file   |
| `--conf`       | `0.4`   | Minimum detection confidence           |
| `--nms`        | `0.4`   | Non-max suppression IoU threshold      |
| `--save`       | off     | Write annotated frames to `output.mp4` |
| `--no-display` | off     | Skip the live preview window           |

## Tech stack

- **Detection:** YOLOv4-tiny via OpenCV's DNN module, pre-trained on COCO (80 classes)
- **Tracking:** Self-contained SORT (`sort.py`) — Kalman filter (`filterpy`) +
  Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) for IoU-based
  track association
- **Video I/O:** OpenCV

## Project structure

```
CodeAlpha_ObjectDetectionTracking/
├── track.py           # Detection + tracking loop (entry point)
├── sort.py             # SORT tracker (Kalman filter + Hungarian matching)
├── download_model.py   # Fetches YOLOv4-tiny weights/cfg/names into ./models
├── models/              # Downloaded weights (gitignored)
├── requirements.txt
└── README.md
```
