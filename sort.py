"""A minimal, dependency-light SORT (Simple Online and Realtime Tracking) implementation.

Reference: Bewley et al., "Simple Online and Realtime Tracking" (2016).
Each track is a constant-velocity Kalman filter over [cx, cy, s, r] (center x/y,
area, aspect ratio); association between predicted tracks and new detections is
done via IoU + the Hungarian algorithm (scipy.optimize.linear_sum_assignment).
"""
import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def bbox_to_z(bbox):
    """[x1, y1, x2, y2] -> [cx, cy, s, r] (s=area, r=aspect ratio)."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    s = w * h
    r = w / float(h) if h != 0 else 0.0
    return np.array([cx, cy, s, r]).reshape((4, 1))


def x_to_bbox(x):
    """[cx, cy, s, r] -> [x1, y1, x2, y2]."""
    w = np.sqrt(max(x[2] * x[3], 0.0))
    h = x[2] / w if w != 0 else 0.0
    return np.array(
        [x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0]
    ).reshape((1, 4))


def iou(bb_a, bb_b):
    xx1 = max(bb_a[0], bb_b[0])
    yy1 = max(bb_a[1], bb_b[1])
    xx2 = min(bb_a[2], bb_b[2])
    yy2 = min(bb_a[3], bb_b[3])
    w = max(0.0, xx2 - xx1)
    h = max(0.0, yy2 - yy1)
    intersection = w * h
    area_a = (bb_a[2] - bb_a[0]) * (bb_a[3] - bb_a[1])
    area_b = (bb_b[2] - bb_b[0]) * (bb_b[3] - bb_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


class Track:
    _next_id = 1

    def __init__(self, bbox, label):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 1],
            ]
        )
        self.kf.H = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
            ]
        )
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = bbox_to_z(bbox)
        self.label = label
        self.id = Track._next_id
        Track._next_id += 1
        self.hits = 1
        self.age = 0
        self.time_since_update = 0

    def predict(self):
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return x_to_bbox(self.kf.x)

    def update(self, bbox, label):
        self.time_since_update = 0
        self.hits += 1
        self.label = label
        self.kf.update(bbox_to_z(bbox))

    def get_state(self):
        return x_to_bbox(self.kf.x)[0]


class Sort:
    def __init__(self, max_age=15, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: list[Track] = []

    def update(self, detections):
        """detections: list of (x1, y1, x2, y2, label). Returns list of
        (x1, y1, x2, y2, track_id, label) for confirmed tracks."""
        predicted = [t.predict()[0] for t in self.tracks]

        matched, unmatched_dets, unmatched_tracks = self._associate(detections, predicted)

        for det_idx, trk_idx in matched:
            self.tracks[trk_idx].update(detections[det_idx][:4], detections[det_idx][4])

        for det_idx in unmatched_dets:
            self.tracks.append(Track(detections[det_idx][:4], detections[det_idx][4]))

        results = []
        alive = []
        for t in self.tracks:
            if t.time_since_update <= self.max_age:
                alive.append(t)
            if t.time_since_update == 0 and (t.hits >= self.min_hits or self.min_hits <= 1):
                x1, y1, x2, y2 = t.get_state()
                results.append((x1, y1, x2, y2, t.id, t.label))
        self.tracks = alive
        return results

    def _associate(self, detections, predicted):
        if not predicted or not detections:
            return [], list(range(len(detections))), list(range(len(predicted)))

        iou_matrix = np.zeros((len(detections), len(predicted)), dtype=np.float32)
        for d, det in enumerate(detections):
            for t, trk in enumerate(predicted):
                iou_matrix[d, t] = iou(det[:4], trk)

        row_ind, col_ind = linear_sum_assignment(-iou_matrix)

        matched, unmatched_dets, unmatched_tracks = [], [], []
        for d in range(len(detections)):
            if d not in row_ind:
                unmatched_dets.append(d)
        for t in range(len(predicted)):
            if t not in col_ind:
                unmatched_tracks.append(t)

        for d, t in zip(row_ind, col_ind):
            if iou_matrix[d, t] < self.iou_threshold:
                unmatched_dets.append(d)
                unmatched_tracks.append(t)
            else:
                matched.append((d, t))

        return matched, unmatched_dets, unmatched_tracks
