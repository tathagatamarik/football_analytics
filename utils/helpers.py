"""Small shared helpers (no Streamlit, no simulation imports)."""
from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np
import pandas as pd

from core.schema import PITCH_LENGTH, PITCH_WIDTH


def attack_direction(team_id: str, period: int | np.ndarray) -> np.ndarray | int:
    """+1 if the team attacks +x in this period. HOM attacks +x in period 1; ends swap in period 2."""
    base = 1 if team_id == "HOM" else -1
    return np.where(np.asarray(period) == 1, base, -base) if np.ndim(period) else (base if period == 1 else -base)


def normalise_xy(x, y, team_id, period):
    """Rotate raw coordinates so that the given team always attacks +x."""
    d = attack_direction(team_id, period)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx = np.where(d > 0, x, PITCH_LENGTH - x)
    ny = np.where(d > 0, y, PITCH_WIDTH - y)
    return nx, ny


def normalise_frame(df: pd.DataFrame, x: str = "x", y: str = "y", team_col: str = "team_id",
                    period_col: str = "period") -> pd.DataFrame:
    """Return a copy of df with columns nx, ny (team attacking +x)."""
    out = df.copy()
    d = np.where(out[team_col].astype(str).values == "HOM", 1, -1)
    d = np.where(out[period_col].values == 1, d, -d)
    out["nx"] = np.where(d > 0, out[x].values, PITCH_LENGTH - out[x].values)
    out["ny"] = np.where(d > 0, out[y].values, PITCH_WIDTH - out[y].values)
    return out


def is_progressive(nx: np.ndarray, ny: np.ndarray, end_nx: np.ndarray, end_ny: np.ndarray,
                   min_gain_m: float = 10.0, rel_gain: float = 0.25) -> np.ndarray:
    """Progressive pass in a normalised frame (attacking +x).

    Ball must move >= min_gain_m closer to the opponent goal centre (105, 34) and the end
    distance must be <= (1 - rel_gain) * start distance.
    """
    d0 = np.hypot(PITCH_LENGTH - np.asarray(nx), PITCH_WIDTH / 2 - np.asarray(ny))
    d1 = np.hypot(PITCH_LENGTH - np.asarray(end_nx), PITCH_WIDTH / 2 - np.asarray(end_ny))
    return ((d0 - d1) >= min_gain_m) & (d1 <= (1 - rel_gain) * d0)


def frame_hash(frames: Iterable[pd.DataFrame]) -> str:
    """SHA-256 over the CSV serialisation of the given frames."""
    h = hashlib.sha256()
    for f in frames:
        h.update(f.to_csv(index=False).encode("utf-8"))
    return h.hexdigest()


def piecewise_score(value: float, good: float, poor: float) -> float:
    """Linear map: good -> 100, poor -> 0, clipped to [0, 100]. Works for good < poor and good > poor."""
    if value is None or not np.isfinite(value):
        return float("nan")
    frac = (value - poor) / (good - poor)
    return float(np.clip(frac * 100.0, 0.0, 100.0))


def fmt_num(v: float, nd: int = 0) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:,.{nd}f}"
