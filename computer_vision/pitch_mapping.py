"""Pitch mapping: homography from >= 4 pixel <-> pitch correspondences (cv2.findHomography).

Without calibration the CV outputs stay in pixel space and are labelled as such.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schema import PITCH_LENGTH as L
from core.schema import PITCH_WIDTH as W

# Preset templates: named pitch landmarks (metres, origin at the bottom-left corner, x along the length).
# The user enters the pixel position of each landmark visible in the video.
TEMPLATES: dict[str, list[tuple[str, float, float]]] = {
    "Left penalty area (4 corners)": [("PA left goal-line bottom", 0, W / 2 - 20.16), ("PA left goal-line top", 0, W / 2 + 20.16),
                                      ("PA left edge top", 16.5, W / 2 + 20.16), ("PA left edge bottom", 16.5, W / 2 - 20.16)],
    "Halfway line + centre circle": [("Halfway bottom touchline", L / 2, 0), ("Halfway top touchline", L / 2, W),
                                     ("Centre circle left", L / 2 - 9.15, W / 2), ("Centre circle right", L / 2 + 9.15, W / 2)],
    "Full pitch corners": [("Corner bottom-left", 0, 0), ("Corner top-left", 0, W), ("Corner top-right", L, W),
                           ("Corner bottom-right", L, 0)],
}


def compute_homography(pixel_pts: np.ndarray, pitch_pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (H, mean reprojection error in metres). Needs >= 4 non-collinear points."""
    import cv2
    px = np.asarray(pixel_pts, dtype=np.float64).reshape(-1, 2)
    pt = np.asarray(pitch_pts, dtype=np.float64).reshape(-1, 2)
    if len(px) < 4 or len(px) != len(pt):
        raise ValueError("At least 4 matching pixel/pitch points are required.")
    H, _ = cv2.findHomography(px, pt, 0 if len(px) == 4 else cv2.RANSAC, 3.0)
    if H is None:
        raise ValueError("Homography could not be computed (points may be collinear).")
    err = float(np.mean(np.linalg.norm(apply_homography(H, px) - pt, axis=1)))
    return H, err


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return hom[:, :2] / hom[:, 2:3]


def add_pitch_coords(tracks: pd.DataFrame, H: np.ndarray, scale_to_original: float = 1.0) -> pd.DataFrame:
    """Map the bottom-centre of each box (feet) to pitch metres. scale_to_original converts processed-frame
    pixels back to the pixel frame in which calibration points were entered."""
    t = tracks.copy()
    fx = (t["x1"] + t["x2"]) / 2 * scale_to_original
    fy = t["y2"] * scale_to_original
    xy = apply_homography(H, np.column_stack([fx, fy]))
    t["pitch_x"], t["pitch_y"] = xy[:, 0], xy[:, 1]
    return t


def track_kinematics(tracks: pd.DataFrame, max_speed_ms: float = 11.0, smooth: int = 3) -> pd.DataFrame:
    """Per-track distance (m) and mean / max speed (m/s) from calibrated, smoothed foot positions.
    Steps implying speed above max_speed_ms are discarded as tracking artefacts."""
    rows = []
    for tid, g in tracks[tracks["track_id"] >= 0].sort_values("t").groupby("track_id"):
        if len(g) < 3:
            continue
        x = g["pitch_x"].rolling(smooth, center=True, min_periods=smooth).mean().to_numpy()
        y = g["pitch_y"].rolling(smooth, center=True, min_periods=smooth).mean().to_numpy()
        x[~np.isfinite(x)] = g["pitch_x"].to_numpy()[~np.isfinite(x)]  # keep raw endpoints (no shrinkage)
        y[~np.isfinite(y)] = g["pitch_y"].to_numpy()[~np.isfinite(y)]
        dt = np.diff(g["t"].to_numpy())
        step = np.hypot(np.diff(x), np.diff(y))
        v = np.divide(step, dt, out=np.zeros_like(step), where=dt > 0)
        ok = v <= max_speed_ms
        dur = float(dt[ok].sum())
        rows.append({"track_id": int(tid), "distance_m": float(step[ok].sum()), "duration_s": dur,
                     "mean_speed_ms": float(step[ok].sum() / dur) if dur > 0 else np.nan,
                     "max_speed_ms": float(v[ok].max()) if ok.any() else np.nan,
                     "discarded_steps": int((~ok).sum()), "provenance": "video_derived"})
    return pd.DataFrame(rows)
