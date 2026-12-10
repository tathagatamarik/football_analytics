"""GNSS device model: noise on true positions, smoothing, derived speed/accel/heading/distance."""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter, savgol_filter

from core.schema import PITCH_LENGTH, PITCH_WIDTH

MAX_SPEED = 10.8
MAX_ACC = 7.9


def _noise(n: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0, sigma * 0.8, n)
    tau = 30.0
    s = sigma * 0.6 * np.sqrt(2 / tau)
    e = rng.normal(0, s, n)
    drift = lfilter([1.0], [1.0, -(1 - 1 / tau)], e)  # OU / AR(1) drift component
    return white + drift


def derive_gps(x_true: np.ndarray, y_true: np.ndarray, period: np.ndarray, rng: np.random.Generator,
               sigma: float = 0.4) -> dict[str, np.ndarray]:
    """Device pipeline per period: add GNSS noise, Savitzky-Golay smoothing (5 s, order 2),
    speed = SG derivative (clamped), accel = gradient of speed (clamped), dist = step length of
    smoothed positions, heading from the smoothed velocity vector."""
    n = x_true.size
    out = {k: np.zeros(n) for k in ("x", "y", "speed_ms", "accel_ms2", "heading_deg", "dist_m")}
    for p in np.unique(period):
        idx = np.flatnonzero(period == p)
        xn = x_true[idx] + _noise(idx.size, sigma, rng)
        yn = y_true[idx] + _noise(idx.size, sigma, rng)
        if idx.size >= 5:
            xs = savgol_filter(xn, 5, 3)
            ys = savgol_filter(yn, 5, 3)
        else:
            xs, ys = xn, yn
        xs = np.clip(xs, 0.0, PITCH_LENGTH)
        ys = np.clip(ys, 0.0, PITCH_WIDTH)
        vx = np.gradient(xs) if idx.size > 1 else np.zeros(idx.size)
        vy = np.gradient(ys) if idx.size > 1 else np.zeros(idx.size)
        sp = np.clip(np.hypot(vx, vy), 0.0, MAX_SPEED)
        acc = np.clip(np.diff(sp, prepend=sp[0]), -MAX_ACC, MAX_ACC)
        dist = np.concatenate([[0.0], np.hypot(np.diff(xs), np.diff(ys))])
        out["x"][idx] = xs
        out["y"][idx] = ys
        out["speed_ms"][idx] = sp
        out["accel_ms2"][idx] = acc
        out["heading_deg"][idx] = np.degrees(np.arctan2(vy, vx)) % 360.0
        out["dist_m"][idx] = dist
    return out
