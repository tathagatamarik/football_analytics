"""Team identification: k-means on HSV colour histograms of the upper-torso crop.

k = 3: the two largest clusters are the teams; the smallest is the outlier cluster (referees / goalkeepers).
The user can relabel clusters or individual tracks manually in the CV Lab.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

H_BINS, S_BINS, V_BINS = 12, 4, 4


def torso_crop(frame: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    """Upper-torso region: 15-50 % of the box height, central 60 % of its width."""
    h, w = y2 - y1, x2 - x1
    ya, yb = int(y1 + 0.15 * h), int(y1 + 0.50 * h)
    xa, xb = int(x1 + 0.20 * w), int(x2 - 0.20 * w)
    H, W = frame.shape[:2]
    ya, yb, xa, xb = max(ya, 0), min(yb, H), max(xa, 0), min(xb, W)
    return frame[ya:yb, xa:xb] if yb > ya and xb > xa else frame[0:0, 0:0]


def hsv_histogram(crop_bgr: np.ndarray) -> np.ndarray:
    import cv2
    if crop_bgr.size == 0:
        return np.full(H_BINS * S_BINS * V_BINS, np.nan)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [H_BINS, S_BINS, V_BINS], [0, 180, 0, 256, 0, 256]).ravel()
    s = hist.sum()
    return hist / s if s > 0 else hist


def mean_bgr(crop_bgr: np.ndarray) -> np.ndarray:
    return crop_bgr.reshape(-1, 3).mean(axis=0) if crop_bgr.size else np.full(3, np.nan)


def cluster_tracks(features: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """features: one row per track with columns track_id, hist (array), bgr (array).

    Returns track_id, cluster, label ('Team A' / 'Team B' / 'Other'), colour hex.
    """
    f = features.dropna(subset=["hist"]).copy()
    f = f[f["hist"].apply(lambda h: np.isfinite(h).all())]
    if len(f) < 3:
        return f.assign(cluster=0, label="Team A", colour="#888888")[["track_id", "cluster", "label", "colour"]]
    X = np.stack(f["hist"].to_numpy())
    k = 3 if len(f) >= 6 else 2
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    f["cluster"] = km.labels_
    sizes = f["cluster"].value_counts()
    order = list(sizes.index)
    names = {order[0]: "Team A", order[1]: "Team B"}
    if k == 3:
        names[order[2]] = "Other"
    f["label"] = f["cluster"].map(names)
    col = {}
    for c, g in f.groupby("cluster"):
        b, gr, r = np.nanmean(np.stack(g["bgr"].to_numpy()), axis=0)
        col[c] = "#{:02x}{:02x}{:02x}".format(int(r), int(gr), int(b))
    f["colour"] = f["cluster"].map(col)
    return f[["track_id", "cluster", "label", "colour"]].reset_index(drop=True)
