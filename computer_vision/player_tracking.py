"""Track management: ByteTrack ids from ultralytics when available, otherwise a greedy IoU tracker fallback."""
from __future__ import annotations

import numpy as np
import pandas as pd


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a (n,4) and b (m,4), xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


class IoUTracker:
    """Greedy IoU association with a short memory (max_age frames processed)."""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 5):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.tracks: dict[int, dict] = {}
        self.next_id = 1

    def update(self, boxes: np.ndarray) -> np.ndarray:
        ids = np.full(len(boxes), -1, dtype=int)
        tids = list(self.tracks)
        if tids and len(boxes):
            prev = np.array([self.tracks[t]["box"] for t in tids])
            m = iou_matrix(prev, boxes)
            while m.size and m.max() >= self.iou_threshold:
                i, j = np.unravel_index(np.argmax(m), m.shape)
                ids[j] = tids[i]
                self.tracks[tids[i]] = {"box": boxes[j], "age": 0}
                m[i, :] = -1
                m[:, j] = -1
        for j in np.flatnonzero(ids < 0):
            ids[j] = self.next_id
            self.tracks[self.next_id] = {"box": boxes[j], "age": 0}
            self.next_id += 1
        for t in list(self.tracks):
            if t not in ids:
                self.tracks[t]["age"] += 1
                if self.tracks[t]["age"] > self.max_age:
                    del self.tracks[t]
        return ids


def assign_ids(det: pd.DataFrame, tracker: IoUTracker, person_class: int = 0) -> pd.DataFrame:
    """Fill track_id for person rows of one frame that have no ByteTrack id."""
    det = det.copy()
    m = (det["cls"] == person_class) & (det["track_id"] < 0)
    if m.any():
        det.loc[m, "track_id"] = tracker.update(det.loc[m, ["x1", "y1", "x2", "y2"]].to_numpy(float))
    return det


def track_summary(tracks: pd.DataFrame) -> pd.DataFrame:
    p = tracks[tracks["track_id"] >= 0]
    return p.groupby("track_id").agg(first_frame=("frame", "min"), last_frame=("frame", "max"),
                                     n_detections=("frame", "size"), mean_conf=("conf", "mean")).reset_index()
