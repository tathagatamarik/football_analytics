"""Person detection with a YOLO model (COCO class 0) and parsing of ultralytics results."""
from __future__ import annotations

import numpy as np
import pandas as pd

DET_COLUMNS = ["frame", "t", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"]


def _arr(v) -> np.ndarray:
    if v is None:
        return np.empty((0,))
    if hasattr(v, "cpu"):
        v = v.cpu()
    if hasattr(v, "numpy"):
        v = v.numpy()
    return np.asarray(v)


def parse_result(result, frame: int, t: float) -> pd.DataFrame:
    """Convert one ultralytics Results object to rows (track_id = -1 when the result carries no ids)."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return pd.DataFrame(columns=DET_COLUMNS)
    xyxy = _arr(boxes.xyxy).reshape(-1, 4)
    if xyxy.size == 0:
        return pd.DataFrame(columns=DET_COLUMNS)
    cls = _arr(boxes.cls).astype(int).ravel()
    conf = _arr(boxes.conf).astype(float).ravel()
    ids = getattr(boxes, "id", None)
    tid = _arr(ids).astype(int).ravel() if ids is not None else np.full(len(cls), -1)
    return pd.DataFrame({"frame": frame, "t": t, "track_id": tid, "cls": cls, "conf": conf,
                         "x1": xyxy[:, 0], "y1": xyxy[:, 1], "x2": xyxy[:, 2], "y2": xyxy[:, 3]})


def detect(model, frame: np.ndarray, frame_idx: int, t: float, conf: float, classes: list[int]) -> pd.DataFrame:
    res = model.predict(frame, conf=conf, classes=classes, verbose=False)
    return parse_result(res[0], frame_idx, t) if res else pd.DataFrame(columns=DET_COLUMNS)


def track(model, frame: np.ndarray, frame_idx: int, t: float, conf: float, classes: list[int]) -> pd.DataFrame:
    """ByteTrack via ultralytics (persist=True keeps tracker state across calls)."""
    res = model.track(frame, conf=conf, classes=classes, persist=True, tracker="bytetrack.yaml", verbose=False)
    return parse_result(res[0], frame_idx, t) if res else pd.DataFrame(columns=DET_COLUMNS)
