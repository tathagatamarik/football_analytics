"""Team assignment by shirt colour.

Each track's shirt histograms are averaged over all its detections, which is far steadier than a single frame.
The tracks are then grouped with k-means (k = 3, weighted by track length). The two largest groups are the teams
and the third holds referees and goalkeepers. The coach can rename teams, move a track to another team and merge
track fragments on the Team Match Lab page. Those edits are applied with `apply_edits`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from computer_vision.team_identification import H_BINS, S_BINS, V_BINS

TEAMS = ("Team A", "Team B", "Other")


def _track_features(tracks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tid, g in tracks.groupby("track_id"):
        hs = [h for h in g["hist"] if isinstance(h, np.ndarray) and np.isfinite(h).all()] if "hist" in g else []
        rows.append({"track_id": int(tid), "n": len(g), "n_hist": len(hs),
                     "feat": np.sqrt(np.mean(hs, axis=0)) if hs else None})   # Hellinger: sqrt of a histogram
    return pd.DataFrame(rows)


def hist_to_hex(feat: np.ndarray) -> str:
    """Display colour of a (sqrt) histogram: the dominant HSV bin."""
    import cv2
    h = np.asarray(feat) ** 2
    k = int(np.argmax(h))
    hi, si, vi = np.unravel_index(k, (H_BINS, S_BINS, V_BINS))
    hsv = np.uint8([[[int((hi + 0.5) * 180 / H_BINS), int((si + 0.5) * 256 / S_BINS), int((vi + 0.5) * 256 / V_BINS)]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"


def assign_teams(tracks: pd.DataFrame, seed: int = 0, min_hist: int = 3) -> pd.DataFrame:
    """Returns track_id, team, colour, n (detections)."""
    f = _track_features(tracks)
    if f.empty:
        return pd.DataFrame(columns=["track_id", "team", "colour", "n"])
    good = f[f["n_hist"] >= min_hist]
    if len(good) < 3:
        return f.assign(team="Team A", colour="#888888")[["track_id", "team", "colour", "n"]]
    X = np.stack(good["feat"].to_numpy())
    k = 3 if len(good) >= 6 else 2
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X, sample_weight=good["n"].to_numpy(float))
    weight = pd.Series(good["n"].to_numpy(), index=km.labels_).groupby(level=0).sum().sort_values(ascending=False)
    names = {c: TEAMS[i] for i, c in enumerate(weight.index)}
    colours = {c: hist_to_hex(km.cluster_centers_[c]) for c in names}
    # tracks with too few usable shirt crops: nearest cluster if they have any colour, else Other
    def label(row):
        if row["feat"] is None:
            return None
        c = int(np.argmin(np.linalg.norm(km.cluster_centers_ - row["feat"], axis=1)))
        return c
    f["cluster"] = f.apply(label, axis=1)
    f["team"] = f["cluster"].map(lambda c: names.get(c, "Other") if c is not None and np.isfinite(c) else "Other")
    f["colour"] = f["cluster"].map(lambda c: colours.get(c, "#888888") if c is not None and np.isfinite(c) else "#888888")
    return f[["track_id", "team", "colour", "n"]].reset_index(drop=True)


def apply_edits(tracks: pd.DataFrame, edits: pd.DataFrame | None) -> pd.DataFrame:
    """Apply coach edits: columns track_id, name, team, merge_into (optional).

    merge_into joins a fragment to another track (the same player after the tracker lost them). If both fragments
    have a position at the same moment, the longer track wins and the duplicate rows are dropped."""
    t = tracks.copy()
    t["name"] = ""
    if edits is None or edits.empty:
        t["name"] = "#" + t["track_id"].astype(str)
        return t
    e = edits.set_index("track_id")
    if "merge_into" in e:
        m = e["merge_into"].dropna()
        m = m[(m > 0) & (m.index != m)].astype(int)
        # follow chains (5 -> 9 -> 12) to the final id
        target = {}
        for tid in m.index:
            seen, cur = set(), tid
            while cur in m.index and cur not in seen:
                seen.add(cur)
                cur = int(m[cur])
            target[tid] = cur
        t["track_id"] = t["track_id"].map(lambda x: target.get(x, x))
        t = t.sort_values(["t", "conf"], ascending=[True, False]).drop_duplicates(["t", "track_id"])
    if "team" in e:
        teams = e["team"].dropna()
        t["team"] = [teams.get(tid, tm) if isinstance(teams.get(tid, None), str) and teams.get(tid) else tm
                     for tid, tm in zip(t["track_id"], t["team"])]
    names = e["name"].dropna() if "name" in e else pd.Series(dtype=str)
    t["name"] = [str(names[tid]) if tid in names.index and str(names[tid]).strip() else f"#{tid}"
                 for tid in t["track_id"]]
    return t.sort_values(["t", "track_id"]).reset_index(drop=True)


def assign_goalkeepers(tracks: pd.DataFrame, teams: pd.DataFrame, length: float, width: float,
                       min_share: float = 0.8) -> pd.DataFrame:
    """Goalkeepers wear a different colour, so the clustering puts them with the referee in 'Other'.
    An 'Other' track that spends at least min_share of its time inside one penalty area is given to the team that
    defends that goal (the team whose players are, on average, nearer to it). One goalkeeper per goal."""
    t = teams.copy()
    t["role"] = np.where(t["team"] == "Other", "other", "outfield")
    pos = tracks.merge(t[["track_id", "team"]], on="track_id", how="left", suffixes=("_old", ""))
    mean_x = pos[pos["team"].isin(["Team A", "Team B"])].groupby("team")["x"].mean()
    if len(mean_x) < 2:
        return t
    left_team = mean_x.idxmin()
    right_team = "Team B" if left_team == "Team A" else "Team A"
    in_y = (pos["y"] - width / 2).abs() <= 20.16
    pos["in_left"] = (pos["x"] <= 16.5) & in_y
    pos["in_right"] = (pos["x"] >= length - 16.5) & in_y
    share = pos[pos["team"] == "Other"].groupby("track_id")[["in_left", "in_right"]].mean()
    for side, team in (("in_left", left_team), ("in_right", right_team)):
        cand = share[share[side] >= min_share]
        if len(cand):
            tid = cand[side].idxmax()
            t.loc[t["track_id"] == tid, ["team", "role"]] = [team, "GK"]
    return t
