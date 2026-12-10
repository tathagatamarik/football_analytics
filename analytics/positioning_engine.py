"""Module 6 - positioning: normalised coordinates, average positions, zones, trails, team shape."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schema import PITCH_LENGTH, PITCH_WIDTH
from utils.helpers import normalise_frame


def normalised_gps(gps: pd.DataFrame) -> pd.DataFrame:
    """Add nx, ny so that each team attacks +x in both periods (raw coordinates are kept)."""
    return normalise_frame(gps)


def filter_period(df: pd.DataFrame, period: str) -> pd.DataFrame:
    """period: '1H', '2H' or 'Full'."""
    if period == "1H":
        return df[df["period"] == 1]
    if period == "2H":
        return df[df["period"] == 2]
    return df


def average_positions(gn: pd.DataFrame) -> pd.DataFrame:
    """Mean normalised position per player (m)."""
    out = gn.groupby(["player_id", "team_id"], observed=True)[["nx", "ny"]].mean().reset_index()
    out["player_id"] = out["player_id"].astype(str)
    out["team_id"] = out["team_id"].astype(str)
    return out


def zone_occupancy(gn: pd.DataFrame) -> pd.DataFrame:
    """Share of time per (third x channel) per player. Thirds along nx (defensive/middle/attacking),
    channels along ny (right/centre/left when attacking +x)."""
    third = pd.cut(gn["nx"], [-0.1, PITCH_LENGTH / 3, 2 * PITCH_LENGTH / 3, PITCH_LENGTH + 0.1],
                   labels=["defensive", "middle", "attacking"])
    channel = pd.cut(gn["ny"], [-0.1, PITCH_WIDTH / 3, 2 * PITCH_WIDTH / 3, PITCH_WIDTH + 0.1],
                     labels=["right", "centre", "left"])
    df = pd.DataFrame({"player_id": gn["player_id"].astype(str), "third": third, "channel": channel})
    cnt = df.groupby(["player_id", "third", "channel"], observed=False).size().rename("n").reset_index()
    cnt["share"] = cnt["n"] / cnt.groupby("player_id")["n"].transform("sum").replace(0, np.nan)
    return cnt


def trail(gps: pd.DataFrame, player_id: str, t0: float, t1: float) -> pd.DataFrame:
    """Raw-coordinate trail of one player between t0 and t1 (s)."""
    g = gps[(gps["player_id"].astype(str) == player_id) & (gps["t"] >= t0) & (gps["t"] <= t1)]
    return g[["t", "x", "y", "speed_ms"]].reset_index(drop=True)


def team_shape(gn: pd.DataFrame, players: pd.DataFrame, team_id: str, resolution_s: int = 60) -> pd.DataFrame:
    """Per time bin (default 60 s) for outfield players of one team:
    centroid (mean nx, ny), width = range of ny, depth = range of nx,
    compactness = mean distance of players to the centroid (m)."""
    gk = set(players.loc[players["position"] == "GK", "player_id"].astype(str))
    g = gn[(gn["team_id"].astype(str) == team_id) & (~gn["player_id"].astype(str).isin(gk))]
    g = g[(g["t"] % resolution_s) == 0]
    rows = []
    for t, f in g.groupby("t"):
        cx, cy = f["nx"].mean(), f["ny"].mean()
        rows.append({"t": float(t), "minute": float(t) / 60.0, "centroid_x": cx, "centroid_y": cy,
                     "width": f["ny"].max() - f["ny"].min(), "depth": f["nx"].max() - f["nx"].min(),
                     "compactness": float(np.hypot(f["nx"] - cx, f["ny"] - cy).mean())})
    return pd.DataFrame(rows)
