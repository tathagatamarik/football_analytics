"""2D pose extraction from an uploaded video.

Backends
- YOLO pose (ultralytics, COCO 17 keypoints). Weights (yolo11n-pose.pt, about 6 MB) are downloaded by ultralytics
  on first use, or read from models/. Weights are never committed.
- Demo: a synthetic stick-figure sequence (see demo_motion.py), so the page works without a video or a model.

Output is a "pose table": one row per processed frame with columns t, frame, and <kp>_x, <kp>_y, <kp>_c for every
keypoint (pixels, y pointing down; c is the keypoint confidence 0-1). The tracked athlete is the person whose box is
largest on the first frame where anyone is found, then the person nearest to the previous position.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

KEYPOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
             "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
SKELETON = [("l_shoulder", "r_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
            ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
            ("l_hip", "r_hip"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"),
            ("r_knee", "r_ankle"), ("nose", "l_shoulder"), ("nose", "r_shoulder")]
POSE_WEIGHTS = "yolo11n-pose.pt"
POSE_WEIGHTS_FALLBACK = "yolov8n-pose.pt"


class PoseUnavailable(RuntimeError):
    """Raised when the pose backend cannot be used."""


@dataclass
class PoseResult:
    table: pd.DataFrame
    fps: float
    width: int
    height: int
    frames_processed: int
    frames_with_person: int
    source: str  # "video" or "demo"

    @property
    def detection_rate(self) -> float:
        return self.frames_with_person / self.frames_processed if self.frames_processed else 0.0


def columns() -> list[str]:
    cols = ["t", "frame"]
    for k in KEYPOINTS:
        cols += [f"{k}_x", f"{k}_y", f"{k}_c"]
    return cols


def empty_row(t: float, frame: int) -> dict:
    row = {"t": t, "frame": frame}
    for k in KEYPOINTS:
        row.update({f"{k}_x": np.nan, f"{k}_y": np.nan, f"{k}_c": 0.0})
    return row


def load_pose_model(weights: str | None = None):
    try:
        from ultralytics import YOLO
    except Exception as exc:  # ImportError or broken install
        raise PoseUnavailable(f"ultralytics is not available: {exc}") from exc
    from config.settings import ROOT
    name = weights
    if name is None:
        for cand in (POSE_WEIGHTS, POSE_WEIGHTS_FALLBACK):
            for d in (ROOT / "models", ROOT, Path.cwd()):
                if (d / cand).is_file():
                    name = str(d / cand)
                    break
            if name:
                break
    try:
        return YOLO(name or POSE_WEIGHTS)
    except Exception as exc:
        raise PoseUnavailable(f"Could not load pose weights '{name or POSE_WEIGHTS}': {exc}") from exc


def _pick_person(xy: np.ndarray, conf: np.ndarray, boxes: np.ndarray, prev_center: np.ndarray | None) -> int:
    """Index of the tracked athlete among detected people."""
    if prev_center is None:
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return int(np.argmax(areas))
    centers = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2])
    return int(np.argmin(np.linalg.norm(centers - prev_center, axis=1)))


def extract_from_video(path: str | Path, model, start_s: float = 0.0, end_s: float | None = None, stride: int = 1,
                       long_side: int = 960, max_frames: int = 450, conf: float = 0.3) -> PoseResult:
    """Run the pose model frame by frame and return the pose table of the tracked athlete."""
    from computer_vision.video_io import iter_frames, video_info

    info = video_info(path)
    rows, prev, n, found, scale_used = [], None, 0, 0, 1.0
    for idx, t, frame in iter_frames(path, start_s, end_s, stride, long_side, max_frames):
        n += 1
        scale_used = max(frame.shape[:2]) / max(info.width, info.height) if max(info.width, info.height) else 1.0
        res = model(frame, conf=conf, verbose=False)[0]
        row = empty_row(t, idx)
        kp = getattr(res, "keypoints", None)
        if kp is not None and kp.xy is not None and len(kp.xy):
            xy = np.asarray(kp.xy.cpu() if hasattr(kp.xy, "cpu") else kp.xy, dtype=float)
            kc = kp.conf
            kc = np.ones(xy.shape[:2]) if kc is None else np.asarray(kc.cpu() if hasattr(kc, "cpu") else kc, dtype=float)
            bx = np.asarray(res.boxes.xyxy.cpu() if hasattr(res.boxes.xyxy, "cpu") else res.boxes.xyxy, dtype=float)
            if len(bx):
                i = _pick_person(xy, kc, bx, prev)
                prev = np.array([(bx[i, 0] + bx[i, 2]) / 2, (bx[i, 1] + bx[i, 3]) / 2])
                found += 1
                for j, k in enumerate(KEYPOINTS):
                    # back to original-resolution pixels so geometry is independent of the processing size
                    row[f"{k}_x"], row[f"{k}_y"] = xy[i, j, 0] / scale_used, xy[i, j, 1] / scale_used
                    row[f"{k}_c"] = float(kc[i, j])
        rows.append(row)
    table = pd.DataFrame(rows, columns=columns())
    return PoseResult(table, info.fps / max(stride, 1), info.width, info.height, n, found, "video")


def grab_frame(path: str | Path, frame_index: int) -> np.ndarray | None:
    """Return one BGR frame at original resolution (for key-frame snapshots)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None
