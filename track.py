"""Real-time object detection and tracking with YOLOv8 + Deep SORT.

Usage:
    python track.py --source 0                 # webcam
    python track.py --source path/to/video.mp4 # video file
    python track.py --source video.mp4 --save   # also write annotated output to disk
"""
import argparse

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 + Deep SORT object detection & tracking")
    parser.add_argument("--source", default="0", help="Webcam index (e.g. 0) or path to a video file")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics YOLO model weights")
    parser.add_argument("--conf", type=float, default=0.4, help="Detection confidence threshold")
    parser.add_argument("--save", action="store_true", help="Save annotated output to output.mp4")
    parser.add_argument("--no-display", action="store_true", help="Don't open a live preview window")
    return parser.parse_args()


def resolve_source(source: str):
    # Allow numeric strings to mean a webcam index.
    try:
        return int(source)
    except ValueError:
        return source


def main():
    args = parse_args()
    source = resolve_source(args.source)

    model = YOLO(args.model)
    tracker = DeepSort(max_age=30)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    writer = None
    if args.save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter("output.mp4", fourcc, fps, (width, height))

    print("Press 'q' to quit." if not args.no_display else "Running headless; Ctrl+C to stop.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model(frame, conf=args.conf, verbose=False)[0]

            detections = []
            for box in results.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                w, h = x2 - x1, y2 - y1
                detections.append(([x1, y1, w, h], conf, label))

            tracks = tracker.update_tracks(detections, frame=frame)

            for track in tracks:
                if not track.is_confirmed():
                    continue
                track_id = track.track_id
                x1, y1, x2, y2 = map(int, track.to_ltrb())
                label = track.get_det_class() or "object"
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
