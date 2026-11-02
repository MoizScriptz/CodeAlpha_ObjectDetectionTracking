"""Real-time object detection and tracking: YOLOv4-tiny (OpenCV DNN) + SORT.

No PyTorch/TensorFlow dependency — detection runs through OpenCV's DNN module
(Darknet backend) and tracking uses a small self-contained SORT implementation
(Kalman filter + Hungarian algorithm), so this runs on any platform OpenCV
supports.

Usage:
    python track.py --source 0                 # webcam
    python track.py --source path/to/video.mp4  # video file
    python track.py --source video.mp4 --save    # also write annotated output to disk
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from download_model import MODELS_DIR, download_all
from sort import Sort

CONFIG_PATH = MODELS_DIR / "yolov4-tiny.cfg"
WEIGHTS_PATH = MODELS_DIR / "yolov4-tiny.weights"
NAMES_PATH = MODELS_DIR / "coco.names"


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv4-tiny + SORT object detection & tracking")
    parser.add_argument("--source", default="0", help="Webcam index (e.g. 0) or path to a video file")
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold")
    parser.add_argument("--nms", type=float, default=0.4, help="Non-max suppression IoU threshold")
    parser.add_argument("--save", action="store_true", help="Save annotated output to output.mp4")
    parser.add_argument("--no-display", action="store_true", help="Don't open a live preview window")
    return parser.parse_args()


def resolve_source(source: str):
    try:
        return int(source)
    except ValueError:
        return source


def load_net():
    if not (CONFIG_PATH.exists() and WEIGHTS_PATH.exists() and NAMES_PATH.exists()):
        download_all()
    net = cv2.dnn.readNetFromDarknet(str(CONFIG_PATH), str(WEIGHTS_PATH))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    classes = NAMES_PATH.read_text().strip().split("\n")
    out_layer_names = net.getUnconnectedOutLayersNames()
    return net, classes, out_layer_names


def detect(net, out_layer_names, classes, frame, conf_threshold, nms_threshold):
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(out_layer_names)

    boxes, confidences, class_ids = [], [], []
    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence < conf_threshold:
                continue
            cx, cy, w, h = detection[0:4] * np.array([width, height, width, height])
            x1 = int(cx - w / 2)
            y1 = int(cy - h / 2)
            boxes.append([x1, y1, int(w), int(h)])
            confidences.append(confidence)
            class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)
    detections = []
    for i in np.array(indices).flatten() if len(indices) > 0 else []:
        x1, y1, w, h = boxes[i]
        x2, y2 = x1 + w, y1 + h
        detections.append((x1, y1, x2, y2, classes[class_ids[i]]))
    return detections


def main():
    args = parse_args()
    source = resolve_source(args.source)

    net, classes, out_layer_names = load_net()
    tracker = Sort(max_age=15, min_hits=3, iou_threshold=0.3)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    writer = None
    if args.save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # MJPG/AVI uses OpenCV's built-in codec, so saving works even on
        # builds without FFmpeg (unlike mp4v, which silently fails to open).
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter("output.avi", fourcc, fps, (width, height))

    print("Press 'q' to quit." if not args.no_display else "Running headless; Ctrl+C to stop.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            detections = detect(net, out_layer_names, classes, frame, args.conf, args.nms)
            tracks = tracker.update(detections)

            for x1, y1, x2, y2, track_id, label in tracks:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{label} #{track_id}",
                    (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("Object Detection & Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
