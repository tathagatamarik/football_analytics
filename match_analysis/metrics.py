"""Team and player metrics from pitch tracks.

All values come from one camera and a four-point calibration, so they are estimates. Positions are typically good to
about 0.5-2 m, and worse far from the camera and near the frame edges. Distance is integrated from smoothed positions
and is likely to differ from GPS by roughly 5-15 %. Top speed from video is the least reliable number and is shown
as a guide only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from analytics.heatmap_engine import binned_heatmap
from match_analysis.calibration import PitchSpec

# speed bands in km/h (same absolute bands as the GPS pages; providers differ)
BANDS = {"walk": (0, 7.2), "jog": (7.2, 14.4), "run": (14.4, 19.8), "hsr": (19.8, 25.2), "sprint": (25.2, 99)}
MAX_SPEED_MS = 10.5
MAX_GAP_S = 1.5


def smooth_tracks(tracks: pd.DataFrame, window_s: float = 1.0) -> pd.DataFrame:
    """Per track: split at gaps longer than MAX_GAP_S, smooth x and y (Savitzky-Golay), and compute speed.

    Returns columns t, track_id, team, x, y, speed_ms, segment (and name if present)."""
    out = []
    for tid, g in tracks.sort_values("t").groupby("track_id"):
        g = g.drop_duplicates("t")
        seg = (g["t"].diff().fillna(0) > MAX_GAP_S).cumsum()
        for s, h in g.groupby(seg):
            h = h.copy()
            n = len(h)
            if n >= 5:
                dt = float(np.median(np.diff(h["t"]))) if n > 1 else 0.2
                w = max(5, int(round(window_s / max(dt, 1e-3))) | 1)
                w = min(w, n if n % 2 else n - 1)
                if w >= 5:
                    h["x"] = savgol_filter(h["x"].to_numpy(float), w, 2)
                    h["y"] = savgol_filter(h["y"].to_numpy(float), w, 2)
            if n >= 2:
                t = h["t"].to_numpy(float)
                h["speed_ms"] = np.hypot(np.gradient(h["x"].to_numpy(float), t), np.gradient(h["y"].to_numpy(float), t))
            else:
                h["speed_ms"] = np.nan
            h["segment"] = int(s)
            out.append(h)
    if not out:
        return tracks.assign(speed_ms=pd.Series(dtype=float), segment=pd.Series(dtype=int))
    return pd.concat(out, ignore_index=True)


def player_table(sm: pd.DataFrame) -> pd.DataFrame:
    """Per track: time tracked, distance, distance per band, metres per minute, top speed (guide)."""
    rows = []
    for tid, g in sm.groupby("track_id"):
        dist, band = 0.0, dict.fromkeys(BANDS, 0.0)
        tracked = 0.0
        speeds = []
        for _, h in g.groupby("segment"):
            if len(h) < 2:
                continue
            dt = np.diff(h["t"].to_numpy(float))
            step = np.hypot(np.diff(h["x"].to_numpy(float)), np.diff(h["y"].to_numpy(float)))
            v = np.divide(step, dt, out=np.zeros_like(step), where=dt > 0)
            ok = v <= MAX_SPEED_MS
            dist += float(step[ok].sum())
            tracked += float(dt.sum())
            kmh = v * 3.6
            for b, (lo, hi) in BANDS.items():
                band[b] += float(step[ok & (kmh >= lo) & (kmh < hi)].sum())
            speeds.append(h["speed_ms"].to_numpy(float))
        sp = np.concatenate(speeds) if speeds else np.array([])
        sp = sp[np.isfinite(sp) & (sp <= MAX_SPEED_MS)]
        row = {"track_id": int(tid), "name": g["name"].iloc[0] if "name" in g else f"#{tid}",
               "team": g["team"].iloc[0] if "team" in g else "", "tracked_min": tracked / 60.0, "distance_m": dist,
               "m_per_min": dist / (tracked / 60.0) if tracked > 0 else np.nan,
               # p98 instead of the max: one bad step should not become a player's top speed
               "top_speed_kmh_guide": float(np.percentile(sp, 98) * 3.6) if len(sp) >= 10 else np.nan}
        row.update({f"{b}_m": band[b] for b in BANDS})
        row["hsr_plus_m"] = band["hsr"] + band["sprint"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["team", "distance_m"], ascending=[True, False]).reset_index(drop=True)


def resample(sm: pd.DataFrame, step_s: float = 1.0) -> pd.DataFrame:
    """Positions on a common time grid (nearest sample within half a step) so team shape compares like with like."""
    if sm.empty:
        return sm
    grid = np.arange(np.floor(sm["t"].min()), sm["t"].max() + 1e-9, step_s)
    out = []
    for tid, g in sm.groupby("track_id"):
        g = g.sort_values("t")
        idx = np.searchsorted(g["t"].to_numpy(), grid)
        idx = np.clip(idx, 1, len(g) - 1) if len(g) > 1 else np.zeros_like(idx)
        t = g["t"].to_numpy()
        left = idx - 1 if len(g) > 1 else idx
        pick = np.where(np.abs(t[left] - grid) <= np.abs(t[idx] - grid), left, idx)
        near = np.abs(t[pick] - grid) <= step_s / 2
        h = g.iloc[pick[near]].copy()
        h["t"] = grid[near]
        out.append(h)
    return pd.concat(out, ignore_index=True) if out else sm.iloc[0:0]


def attacking_direction(sm: pd.DataFrame, team: str, length: float = 105.0) -> int:
    """+1 if the team defends the left goal (x = 0), -1 if it defends the right goal.
    Uses the (full, unfiltered) team's goalkeeper when one is labelled, otherwise which team is deeper on average."""
    g = sm[sm["team"] == team]
    if g.empty:
        return 1
    if "role" in g and (g["role"] == "GK").any():
        return 1 if g.loc[g["role"] == "GK", "x"].mean() < length / 2 else -1
    other = sm[sm["team"].isin(["Team A", "Team B"]) & (sm["team"] != team)]
    if other.empty:
        return 1 if g["x"].mean() < length / 2 else -1
    return 1 if g["x"].mean() <= other["x"].mean() else -1


def team_shape(rs: pd.DataFrame, team: str, spec: PitchSpec, direction: int | None = None,
               min_players: int = 6, exclude_gk: bool = True) -> pd.DataFrame:
    """Per second, for one team's outfield players. Tracks labelled GK are excluded; if none is labelled, a player
    within 20 m of the own goal line who is deepest at that moment is treated as the goalkeeper:

    width (spread across, p10-p90), depth (spread along, p10-p90), compactness (mean distance to the centroid),
    block height (centroid distance from own goal), defensive line height (mean of the deepest 4 outfield players
    measured from own goal), and the gap between the defensive and forward lines.
    Moments with fewer than min_players tracked players are left out, because shape from a few players misleads."""
    g = rs[rs["team"] == team]
    labelled_gk = "role" in g and (g["role"] == "GK").any()
    if exclude_gk and labelled_gk:
        g = g[g["role"] != "GK"]
    d = direction if direction is not None else attacking_direction(rs, team, spec.length)  # uses GK rows too
    rows = []
    for t, f in g.groupby("t"):
        x = f["x"].to_numpy(float)
        y = f["y"].to_numpy(float)
        own = x if d > 0 else spec.length - x              # metres from own goal line
        order = np.argsort(own)
        if exclude_gk and not labelled_gk and len(own) >= min_players + 1 and own[order[0]] < 20:
            order = order[1:]
        if len(order) < min_players:
            continue
        o, yy = own[order], y[order]
        cx, cy = o.mean(), yy.mean()
        back = o[:4].mean()
        front = o[-3:].mean()
        rows.append({"t": float(t), "minute": float(t) / 60, "n_players": len(o),
                     "width": float(np.percentile(yy, 90) - np.percentile(yy, 10)),
                     "depth": float(np.percentile(o, 90) - np.percentile(o, 10)),
                     "compactness": float(np.hypot(o - cx, yy - cy).mean()),
                     "block_height": float(cx), "def_line_height": float(back), "line_gap": float(front - back),
                     "centroid_x": float(x[order].mean()), "centroid_y": float(cy)})
    return pd.DataFrame(rows)


def shape_summary(shape: pd.DataFrame) -> dict:
    if shape.empty:
        return {}
    cols = ["width", "depth", "compactness", "block_height", "def_line_height", "line_gap"]
    return {c: float(shape[c].median()) for c in cols} | {"seconds": int(len(shape))}


def heatmap(sm: pd.DataFrame, spec: PitchSpec, track_ids=None, team: str | None = None, bins=(21, 14), sigma=0.8):
    """Heatmap on the standard 105 x 68 m drawing (positions are scaled if the pitch is a different size)."""
    g = sm
    if team is not None:
        g = g[g["team"] == team]
    if track_ids is not None:
        g = g[g["track_id"].isin(list(track_ids))]
    x, y = spec.to_standard(g["x"], g["y"])
    return binned_heatmap(np.asarray(x), np.asarray(y), bins[0], bins[1], sigma)


def average_positions(rs: pd.DataFrame, spec: PitchSpec, min_seconds: int = 20) -> pd.DataFrame:
    g = rs.groupby(["track_id", "team"]).agg(x=("x", "mean"), y=("y", "mean"), n=("t", "size"),
                                             name=("name", "first") if "name" in rs else ("track_id", "first"))
    g = g[g["n"] >= min_seconds].reset_index()
    g["nx"], g["ny"] = spec.to_standard(g["x"], g["y"])
    return g


def coverage(rs: pd.DataFrame, n_seconds: int, team_size: int = 11) -> pd.DataFrame:
    """How much of each team the tracker sees: median players tracked per second against the expected team size."""
    if rs.empty or n_seconds == 0:
        return pd.DataFrame(columns=["team", "median_tracked", "share_of_expected"])
    per = rs.groupby(["t", "team"]).size().unstack(fill_value=0)
    rows = [{"team": t, "median_tracked": float(per[t].median()), "share_of_expected": float(per[t].median() / team_size)}
            for t in per.columns]
    return pd.DataFrame(rows)
