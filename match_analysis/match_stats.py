"""On-ball statistics from detected (and coach-corrected) events: xG, xT, xA, passing, pressing and pass networks.

Definitions (coordinates are turned so that each team attacks towards x = 105 on a 105 x 68 pitch):

- xG: chance a shot is scored (see xmodels). Total xG is the sum over shots.
- xT added: for a completed pass or carry, threat at the end minus threat at the start.
- xA: the xG of the shot that a completed pass set up (the receiver shoots within 6 s, with no opponent spell in
  between). A pass that sets up a shot is a key pass.
- Progressive: a completed pass or carry that moves the ball at least 10 m forward and ends at least 25 % closer to
  the goal centre.
- Final-third entry: from x < 70 to x >= 70. Box entry: ends inside the penalty area, starts outside it.
- Ball losses: own passes intercepted or tackles against; recoveries: interceptions and tackles won.
- PPDA (passes per defensive action): opponent passes in their first 60 % of the pitch, divided by our
  interceptions and tackles in that area. Lower means more intense pressing.
- Counter-press regains: the ball won back within 5 s of losing it.
- Field tilt: the team's share of all passes made in the final third.
- Possession: the share of time each team controls the ball (time with the ball unseen or in flight is left out).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from match_analysis import xmodels as xm
from match_analysis.calibration import PitchSpec
from match_analysis.possession import TEAMS, attack_coords, direction_at, play_directions

BOX_X, BOX_Y0, BOX_Y1 = 88.5, 13.84, 54.16


def in_box(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return (x >= BOX_X) & (y >= BOX_Y0) & (y <= BOX_Y1)


def enrich(events: pd.DataFrame, sm: pd.DataFrame, spec: PitchSpec, periods: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add attack coordinates, xG for shots, xT added, xA and pass flags."""
    periods = periods if periods is not None else play_directions(sm, spec)
    e = attack_coords(events, periods, spec).reset_index(drop=True)
    for c in ("xg", "xt_added", "xa"):
        e[c] = 0.0
    for c in ("progressive", "final_third_entry", "box_entry", "key_pass"):
        e[c] = False
    e["n_cone"], e["near_opp_m"] = np.nan, np.nan
    if e.empty:
        return e
    sx, sy = 105.0 / spec.length, 68.0 / spec.width
    pl = sm[sm["team"].isin(TEAMS)]
    by_t = {t: g for t, g in pl.groupby("t")}
    times = np.array(sorted(by_t))
    for i in np.flatnonzero(e["type"] == "shot"):
        r = e.loc[i]
        t = times[np.argmin(np.abs(times - r["t"]))] if len(times) else None
        g = by_t.get(t)
        opp = g[(g["team"] != r["team"]) & (g.get("role", pd.Series("outfield", index=g.index)) != "GK")] if g is not None else None
        _, d = direction_at(periods, r["t"], r["team"])
        if opp is not None and len(opp):
            ox = np.where(d > 0, opp["x"], spec.length - opp["x"]) * sx
            oy = np.where(d > 0, opp["y"], spec.width - opp["y"]) * sy
            n, near = xm.defenders(r["ax"], r["ay"], np.column_stack([ox, oy]))
        else:
            n, near = 0, 10.0
        e.loc[i, ["n_cone", "near_opp_m"]] = n, near
        e.loc[i, "xg"] = float(xm.predict_xg(r["ax"], r["ay"], n, near, penalty=r["outcome"] == "penalty"))
    moves = e["type"].isin(["pass", "carry"]) & e["outcome"].isin(["complete", "kept"])
    e.loc[moves, "xt_added"] = xm.xt_value(e.loc[moves, "aex"], e.loc[moves, "aey"]) - xm.xt_value(e.loc[moves, "ax"], e.loc[moves, "ay"])
    gd0 = np.hypot(105 - e["ax"], 34 - e["ay"])
    gd1 = np.hypot(105 - e["aex"], 34 - e["aey"])
    e.loc[moves, "progressive"] = ((e["aex"] - e["ax"] >= 10) & (gd1 <= 0.75 * gd0))[moves]
    e.loc[moves, "final_third_entry"] = ((e["ax"] < 70) & (e["aex"] >= 70))[moves]
    e.loc[moves, "box_entry"] = (in_box(e["aex"], e["aey"]) & ~in_box(e["ax"], e["ay"]))[moves]
    # xA: the shot follows a completed pass to the shooter within 6 s, with no opponent event in between
    order = e.sort_values("t").index.to_list()
    for k, i in enumerate(order):
        if e.at[i, "type"] != "shot":
            continue
        for j in reversed(order[:k]):
            if e.at[i, "t"] - e.at[j, "t_end"] > 6 or e.at[j, "team"] != e.at[i, "team"]:
                break
            if e.at[j, "type"] == "pass":
                if e.at[j, "outcome"] == "complete" and e.at[j, "to_track"] == e.at[i, "track_id"]:
                    e.at[j, "xa"] = e.at[i, "xg"]
                    e.at[j, "key_pass"] = True
                break
    return e


def _losses(e: pd.DataFrame, team: str) -> pd.DataFrame:
    """Moments the team lost the ball: its pass intercepted, or a tackle won against it."""
    a = e[(e["team"] == team) & (e["type"] == "pass") & (e["outcome"] == "intercepted")][["t_end", "ax"]].rename(columns={"t_end": "t"})
    b = e[(e["to_team"] == team) & (e["type"] == "tackle")][["t"]].assign(ax=105 - e.loc[(e["to_team"] == team) & (e["type"] == "tackle"), "ax"])
    return pd.concat([a, b], ignore_index=True).sort_values("t")


def _recoveries(e: pd.DataFrame, team: str) -> pd.DataFrame:
    """Moments the team won the ball (positions in the team's own attacking coordinates)."""
    a = e[(e["to_team"] == team) & (e["type"] == "pass") & (e["outcome"] == "intercepted")]
    a = pd.DataFrame({"t": a["t_end"], "ax": 105 - a["aex"]})
    b = e[(e["team"] == team) & (e["type"] == "tackle")][["t", "ax"]]
    return pd.concat([a, b], ignore_index=True).sort_values("t")


def team_stats(e: pd.DataFrame, own: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    controlled = own[own["owner"] >= 0] if own is not None and len(own) else None
    for team in TEAMS:
        other = [t for t in TEAMS if t != team][0]
        p = e[(e["team"] == team) & (e["type"] == "pass")]
        c = e[(e["team"] == team) & (e["type"] == "carry")]
        s = e[(e["team"] == team) & (e["type"] == "shot")]
        comp = p[p["outcome"] == "complete"]
        loss, rec = _losses(e, team), _recoveries(e, team)
        opp_p = e[(e["team"] == other) & (e["type"] == "pass") & (e["ax"] < 63)]
        def_act = rec[rec["ax"] >= 42]
        cp = 0
        for t in loss["t"]:
            cp += int(((rec["t"] > t) & (rec["t"] <= t + 5)).any())
        ft_all = e[(e["type"] == "pass") & (e["ax"] >= 70)]
        rows.append({
            "team": team,
            "possession_pct": round(100 * float((controlled["owner_team"] == team).mean()), 1) if controlled is not None and len(controlled) else np.nan,
            "passes": len(p), "passes_completed": len(comp),
            "pass_completion_pct": round(100 * len(comp) / len(p), 1) if len(p) else np.nan,
            "progressive_passes": int(comp["progressive"].sum()),
            "progressive_carries": int(c["progressive"].sum()),
            "final_third_entries": int(e[(e["team"] == team) & (e["final_third_entry"])].shape[0]),
            "box_entries": int(e[(e["team"] == team) & (e["box_entry"])].shape[0]),
            "shots": len(s), "shots_on_target": int(s["outcome"].isin(["saved", "goal?", "goal"]).sum()),
            "goals": int(s["outcome"].isin(["goal"]).sum()), "possible_goals": int((s["outcome"] == "goal?").sum()),
            "xg": round(float(s["xg"].sum()), 2), "xg_per_shot": round(float(s["xg"].mean()), 3) if len(s) else np.nan,
            "xt_added": round(float(e.loc[e["team"] == team, "xt_added"].sum()), 3),
            "key_passes": int(p["key_pass"].sum()), "xa": round(float(p["xa"].sum()), 2),
            "ball_losses": len(loss), "losses_own_third": int((loss["ax"] < 35).sum()),
            "recoveries": len(rec), "recoveries_opp_half": int((rec["ax"] >= 52.5).sum()),
            "ppda": round(len(opp_p) / len(def_act), 1) if len(def_act) else np.nan,
            "counterpress_regains": cp,
            "field_tilt_pct": round(100 * (ft_all["team"] == team).mean(), 1) if len(ft_all) else np.nan,
        })
    return pd.DataFrame(rows).set_index("team")


def player_onball(e: pd.DataFrame, names: dict | None = None) -> pd.DataFrame:
    names = names or {}
    rows = []
    ids = pd.unique(pd.concat([e["track_id"], e["to_track"].dropna().astype(int)]))
    for tid in ids:
        mine = e[e["track_id"] == tid]
        if mine.empty and not (e["to_track"] == tid).any():
            continue
        team = mine["team"].iloc[0] if len(mine) else e.loc[e["to_track"] == tid, "to_team"].iloc[0]
        p = mine[mine["type"] == "pass"]
        rows.append({"track_id": int(tid), "name": names.get(int(tid), f"#{int(tid)}"), "team": team,
                     "passes": len(p), "completed": int((p["outcome"] == "complete").sum()),
                     "completion_pct": round(100 * (p["outcome"] == "complete").mean(), 0) if len(p) else np.nan,
                     "progressive": int(mine["progressive"].sum()), "key_passes": int(p["key_pass"].sum()),
                     "xa": round(float(p["xa"].sum()), 2), "xt_added": round(float(mine["xt_added"].sum()), 3),
                     "shots": int((mine["type"] == "shot").sum()), "xg": round(float(mine["xg"].sum()), 2),
                     "carries": int((mine["type"] == "carry").sum()),
                     "receptions": int(((e["to_track"] == tid) & (e["type"] == "pass") & (e["outcome"] == "complete")).sum()),
                     "ball_losses": int(((p["outcome"] == "intercepted")).sum() + ((e["to_track"] == tid) & (e["type"] == "tackle")).sum()),
                     "recoveries": int(((mine["type"] == "tackle")).sum() + ((e["to_track"] == tid) & (e["type"] == "pass") & (e["outcome"] == "intercepted")).sum())})
    cols = ["track_id", "name", "team", "passes", "completed", "completion_pct", "progressive", "key_passes", "xa",
            "xt_added", "shots", "xg", "carries", "receptions", "ball_losses", "recoveries"]
    return pd.DataFrame(rows, columns=cols).sort_values(["team", "xt_added"], ascending=[True, False]).reset_index(drop=True)


def pass_network(e: pd.DataFrame, avg: pd.DataFrame, team: str, min_passes: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(nodes, edges). Nodes: players at their average position (camera coordinates) with passes made; edges:
    completed passes between two players in either direction, at least min_passes."""
    p = e[(e["team"] == team) & (e["type"] == "pass") & (e["outcome"] == "complete")].dropna(subset=["to_track"])
    pair = p.assign(a=np.minimum(p["track_id"], p["to_track"].astype(int)), b=np.maximum(p["track_id"], p["to_track"].astype(int)))
    edges = pair.groupby(["a", "b"]).size().rename("n").reset_index()
    edges = edges[edges["n"] >= min_passes]
    nodes = avg[avg["team"] == team].copy()
    made = p.groupby("track_id").size()
    nodes["passes"] = nodes["track_id"].map(made).fillna(0).astype(int)
    pos = nodes.set_index("track_id")[["nx", "ny"]].rename(columns={"nx": "x", "ny": "y"})
    edges = edges[edges["a"].isin(pos.index) & edges["b"].isin(pos.index)].copy()
    for s, c in (("a", ""), ("b", "_b")):
        edges["x" + c] = edges[s].map(pos["x"])
        edges["y" + c] = edges[s].map(pos["y"])
    return nodes, edges


def xg_timeline(e: pd.DataFrame) -> pd.DataFrame:
    s = e[e["type"] == "shot"].sort_values("t")
    rows = []
    for team in TEAMS:
        g = s[s["team"] == team]
        rows.append(pd.DataFrame({"team": team, "t": np.r_[0.0, g["t"].to_numpy()], "xg": np.r_[0.0, g["xg"].cumsum().to_numpy()]}))
    return pd.concat(rows, ignore_index=True)


def by_half(e: pd.DataFrame, own: pd.DataFrame | None, sm: pd.DataFrame, split_t: float) -> dict[str, pd.DataFrame]:
    """Team stats and running for the two halves of the analysed period (split at split_t seconds)."""
    out = {}
    for lab, sel_e, sel_o in (("first", e["t"] < split_t, None if own is None else own["t"] < split_t),
                              ("second", e["t"] >= split_t, None if own is None else own["t"] >= split_t)):
        out[lab] = team_stats(e[sel_e], None if own is None else own[sel_o])
    return out


def shape_by_phase(shape: pd.DataFrame, own: pd.DataFrame | None, team: str) -> pd.DataFrame:
    """Median team shape with the ball and without it (per second, by who controlled the ball in that second)."""
    cols = ["width", "depth", "compactness", "def_line_height", "line_gap"]
    if shape is None or shape.empty or own is None or own.empty:
        return pd.DataFrame(columns=["phase"] + cols + ["seconds"])
    o = own[own["owner"] >= 0].assign(sec=lambda d: np.floor(d["t"]))
    who = o.groupby("sec")["owner_team"].agg(lambda s: s.mode().iloc[0])
    s = shape.assign(sec=np.floor(shape["t"]))
    s["phase"] = s["sec"].map(who).map(lambda v: "with the ball" if v == team else ("without the ball" if isinstance(v, str) else None))
    s = s.dropna(subset=["phase"])
    g = s.groupby("phase")
    return g[cols].median().round(1).join(g.size().rename("seconds")).reset_index()
