"""Video reading (frame range, stride, resize, frame cap) and writing of annotated clips."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class VideoInfo:
    fps: float
    n_frames: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0


def video_info(path: str | Path) -> VideoInfo:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    info = VideoInfo(float(cap.get(cv2.CAP_PROP_FPS) or 25.0), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                     int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def resize_long_side(frame: np.ndarray, long_side: int) -> tuple[np.ndarray, float]:
    import cv2
    h, w = frame.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return frame, 1.0
    return cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA), s


def iter_frames(path: str | Path, start_s: float = 0.0, end_s: float | None = None, stride: int = 1,
                long_side: int | None = 640, max_frames: int = 600) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_index, t_seconds, BGR frame) between start_s and end_s every `stride` frames."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    first = int(start_s * fps)
    last = int(end_s * fps) if end_s is not None else None
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    idx, n = first, 0
    try:
        while n < max_frames:
            ok, frame = cap.read()
            if not ok or (last is not None and idx > last):
                break
            if (idx - first) % max(stride, 1) == 0:
                if long_side:
                    frame, _ = resize_long_side(frame, long_side)
                yield idx, idx / fps, frame
                n += 1
            idx += 1
    finally:
        cap.release()


def write_clip(frames: list[np.ndarray], fps: float, path: str | Path) -> str | None:
    """Write BGR frames to an mp4. Tries H.264 ('avc1') for browser playback, then 'mp4v'. Returns path or None."""
    import cv2
    if not frames:
        return None
    h, w = frames[0].shape[:2]
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), max(fps, 1.0), (w, h))
        if vw.isOpened():
            for f in frames:
                vw.write(f)
            vw.release()
            if Path(path).exists() and Path(path).stat().st_size > 0:
                return str(path)
    return None
