"""Ball detection (COCO 'sports ball', class 32, or a configurable football-specific class).

Generic COCO weights detect a football unreliably (small, fast, motion-blurred object). A football-specific
model can be configured by path and class index in the CV Lab.
"""
from __future__ import annotations

import pandas as pd

BALL_NOTE = ("Generic COCO weights detect the ball unreliably (small, fast and often blurred). Use a football-specific "
             "model for ball tracking; its class index is configurable.")


def best_ball_per_frame(det: pd.DataFrame, ball_class: int = 32) -> pd.DataFrame:
    """Keep the highest-confidence ball candidate per frame."""
    b = det[det["cls"] == ball_class]
    if b.empty:
        return b.assign(bx=pd.Series(dtype=float), by=pd.Series(dtype=float))
    b = b.sort_values("conf", ascending=False).drop_duplicates("frame")
    return b.assign(bx=(b["x1"] + b["x2"]) / 2, by=(b["y1"] + b["y2"]) / 2).sort_values("frame")


def detection_rate(det: pd.DataFrame, n_frames: int, ball_class: int = 32) -> float:
    return float(det.loc[det["cls"] == ball_class, "frame"].nunique() / n_frames) if n_frames else 0.0
