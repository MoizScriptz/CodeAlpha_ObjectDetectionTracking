# CodeAlpha_ObjectDetectionTracking

Real-time object detection and multi-object tracking: YOLOv8 (Ultralytics)
detects objects in each video frame, and Deep SORT assigns each detected
object a persistent tracking ID across frames.

## Features

- Real-time video input from a webcam or a video file (OpenCV).
- Object detection with a pre-trained YOLOv8 model (downloads automatically
  on first run).
- Per-frame bounding boxes with class labels.
- Multi-object tracking with Deep SORT (`deep-sort-realtime`), so each
  object keeps a stable ID as it moves across frames.
- Optional annotated output video (`--save`).

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the `yolov8n.pt` weights automatically (~6 MB).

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

| Flag           | Default      | Description                                   |
|----------------|--------------|------------------------------------------------|
| `--source`     | `0`          | Webcam index or path to a video file           |
| `--model`      | `yolov8n.pt` | Ultralytics YOLO weights to use                |
| `--conf`       | `0.4`        | Minimum detection confidence                   |
| `--save`       | off          | Write annotated frames to `output.mp4`         |
| `--no-display` | off          | Skip the live preview window                   |

## Tech stack

- **Detection:** YOLOv8 nano (`ultralytics`), pre-trained on COCO
- **Tracking:** Deep SORT (`deep-sort-realtime`)
- **Video I/O:** OpenCV

## Project structure

```
CodeAlpha_ObjectDetectionTracking/
├── track.py          # Detection + tracking script
├── requirements.txt
└── README.md
```
