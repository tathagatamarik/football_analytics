"""Ball path from per-frame ball detections.

A generic detector finds the ball in only part of the frames (it is small, fast and often hidden by legs) and
sometimes mistakes a sock, a cone or a line marking for it. This module keeps the detections that form a physically
possible path and fills short gaps:

1. Candidates are mapped to the pitch as if the ball were on the ground. A ball in the air is placed too far from
   the camera, so lofted passes and high shots have wrong positions while airborne.
2. A forward pass links candidates into a path: the next point must be reachable at no more than max_speed (40 m/s),
   plus a small allowance for position error. Among reachable candidates, the one closest to the predicted position
   is used; when the path has been lost for more than reacquire_s, it restarts only on a candidate confirmed by a
   nearby candidate in the next analysed frame.
3. Points without a neighbour on the path within 1 s are dropped as isolated false detections.
4. Gaps of up to max_fill_s are filled by straight-line interpolation and marked source="filled".

The result has one row per analysed time stamp: t, x, y, source ("seen", "filled" or "none").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BallConfig:
    max_speed: float = 40.0        # m/s, a hard shot
    slack_m: float = 2.5           # allowance for position error per step
    reacquire_s: float = 1.0
    isolated_s: float = 1.0
    max_fill_s: float = 1.2


def track_ball(cands: pd.DataFrame, times, cfg: BallConfig | None = None) -> pd.DataFrame:
    cfg = cfg or BallConfig()
    times = np.sort(np.unique(np.asarray(times, float)))
    by_t = {t: g for t, g in cands.groupby("t")} if len(cands) else {}
    path = []                                        # (t, x, y)
    last, vel, last_t = None, np.zeros(2), -1e9
    for t in times:
        g = by_t.get(t)
        if g is None or g.empty:
            continue
        xy = g[["x", "y"]].to_numpy(float)
        conf = g["conf"].to_numpy(float)
        if last is None or t - last_t > cfg.reacquire_s:
            # restart only on a candidate that agrees with a candidate in the next analysed frame
            nxt = times[np.searchsorted(times, t) + 1] if np.searchsorted(times, t) + 1 < len(times) else None
            gn = by_t.get(nxt) if nxt is not None else None
            if gn is None or gn.empty:
                continue
            dtn = nxt - t
            dd = np.hypot(xy[:, None, 0] - gn["x"].to_numpy()[None], xy[:, None, 1] - gn["y"].to_numpy()[None])
            good = (dd <= cfg.max_speed * dtn * 0.5 + cfg.slack_m).any(axis=1)
            if not good.any():
                continue
            k = int(np.argmax(np.where(good, conf, -1)))
        else:
            dt = t - last_t
            pred = last + vel * dt
            reach = cfg.max_speed * dt + cfg.slack_m
            d_last = np.hypot(*(xy - last).T)
            ok = d_last <= reach
            if not ok.any():
                continue
            d_pred = np.hypot(*(xy - pred).T)
            k = int(np.argmin(np.where(ok, d_pred, np.inf)))
        p = xy[k]
        if last is not None and t - last_t <= cfg.reacquire_s:
            vel = 0.5 * vel + 0.5 * (p - last) / (t - last_t)
        else:
            vel = np.zeros(2)
        last, last_t = p, t
        path.append((t, p[0], p[1]))
    seen = pd.DataFrame(path, columns=["t", "x", "y"])
    if len(seen) >= 2:                               # drop isolated points
        tt = seen["t"].to_numpy()
        prev_gap = np.r_[np.inf, np.diff(tt)]
        next_gap = np.r_[np.diff(tt), np.inf]
        seen = seen[(prev_gap <= cfg.isolated_s) | (next_gap <= cfg.isolated_s)]
    elif len(seen) == 1:
        seen = seen.iloc[0:0]
    out = pd.DataFrame({"t": times})
    out = out.merge(seen, on="t", how="left")
    out["source"] = np.where(out["x"].notna(), "seen", "none")
    # fill short gaps
    known = out["x"].notna().to_numpy()
    tt = out["t"].to_numpy()
    idx = np.flatnonzero(known)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1 and tt[b] - tt[a] <= cfg.max_fill_s:
            w = (tt[a + 1:b] - tt[a]) / (tt[b] - tt[a])
            for c in ("x", "y"):
                va, vb = out.at[a, c], out.at[b, c]
                out.loc[a + 1:b - 1, c] = va + w * (vb - va)
            out.loc[a + 1:b - 1, "source"] = "filled"
    return out


def ball_quality(ball: pd.DataFrame) -> dict:
    """Share of analysed time with the ball seen, filled or unknown."""
    n = max(len(ball), 1)
    return {"seen": float((ball["source"] == "seen").sum() / n), "filled": float((ball["source"] == "filled").sum() / n),
            "unknown": float((ball["source"] == "none").sum() / n)}
