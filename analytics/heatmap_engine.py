"""Module 6 - 2-D binned heatmaps (default 21 x 14 bins) with optional Gaussian smoothing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from core.schema import PITCH_LENGTH, PITCH_WIDTH


def binned_heatmap(x: np.ndarray, y: np.ndarray, bins_x: int = 21, bins_y: int = 14, smooth_sigma: float = 0.0,
                   normalise: str = "share") -> dict:
    """Histogram of positions over the pitch.

    normalise='share' -> fraction of samples per bin (sums to 1); 'seconds' -> raw counts (1 Hz = seconds).
    Returns {"z": (bins_y, bins_x) array, "x_edges", "y_edges"}.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    H, xe, ye = np.histogram2d(x[ok], y[ok], bins=[bins_x, bins_y], range=[[0, PITCH_LENGTH], [0, PITCH_WIDTH]])
    if smooth_sigma > 0:
        H = gaussian_filter(H, smooth_sigma)
    if normalise == "share" and H.sum() > 0:
        H = H / H.sum()
    return {"z": H.T, "x_edges": xe, "y_edges": ye}


def heatmap_for(gn: pd.DataFrame, player_ids: list[str] | None, bins: tuple[int, int], smooth: float = 0.6) -> dict:
    """Heatmap over normalised coordinates for a set of players (None = all rows given)."""
    g = gn if player_ids is None else gn[gn["player_id"].astype(str).isin(player_ids)]
    return binned_heatmap(g["nx"].to_numpy(), g["ny"].to_numpy(), bins[0], bins[1], smooth)
