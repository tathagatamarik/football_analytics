"""Skeleton overlay for key-frame snapshots (BGR in, RGB out for st.image)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from video_biomech.pose import KEYPOINTS as KP_ALL, SKELETON

LEFT, RIGHT, MID = (233, 180, 86), (0, 159, 230), (200, 200, 200)  # BGR: blue-ish left, orange right


def draw_skeleton(frame: np.ndarray | None, row: pd.Series, width: int, height: int, label: str = "",
                  min_conf: float = 0.3, crop: bool = True) -> np.ndarray:
    import cv2
    img = np.full((height, width, 3), 22, np.uint8) if frame is None else frame.copy()
    thick = max(2, int(round(max(img.shape[:2]) / 300)))

    def p(k):
        x, y, c = row.get(f"{k}_x"), row.get(f"{k}_y"), row.get(f"{k}_c", 0)
        return None if not (np.isfinite(x) and np.isfinite(y)) or c < min_conf else (int(x), int(y))

    for a, b in SKELETON:
        pa, pb = p(a), p(b)
        if pa and pb:
            col = LEFT if a.startswith("l_") and b.startswith("l_") else RIGHT if a.startswith("r_") and b.startswith("r_") else MID
            cv2.line(img, pa, pb, col, thick, cv2.LINE_AA)
    for k in ("l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee",
              "r_knee", "l_ankle", "r_ankle", "nose"):
        q = p(k)
        if q:
            cv2.circle(img, q, thick + 2, (255, 255, 255), -1, cv2.LINE_AA)
    if crop:
        pts = np.array([q for q in (p(k) for k in KP_ALL) if q], dtype=float)
        if len(pts) >= 4:
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            m = 0.25 * max(y1 - y0, x1 - x0, 40)
            x0, y0 = int(max(0, x0 - m)), int(max(0, y0 - m))
            x1, y1 = int(min(img.shape[1], x1 + m)), int(min(img.shape[0], y1 + m))
            img = img[y0:y1, x0:x1]
    if label:
        cv2.putText(img, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2RGB)
