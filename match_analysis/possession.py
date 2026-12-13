"""Possession and on-ball events from player tracks and the ball path.

Rules (all on pitch metres, at the analysis rate):

- A player controls the ball when he or she is the nearest Team A / Team B player, within control_m (2 m, which
  allows for position error), and the ball moves slower than flight_ms (9 m/s), unless the player is within 1 m.
- A change of team right after a shot, or with the ball on the touchline or goal line, is a restart, not a tackle.
- Consecutive moments with the same player form a possession spell. Between two spells:
  * shot: from within 35 m, the ball travels faster than shot_ms and its path, projected onto the goal line, passes
    within 10 m of the goal centre (outcome: goal if it crosses the line between the posts, saved if the goalkeeper
    gets it within 4 s, blocked if another defender gets it within 2 s, otherwise off target);
  * pass: the next spell belongs to a team-mate (complete), or to an opponent after the ball travelled more than
    5 m (intercepted), or the ball left the pitch (out);
  * tackle: an opponent takes the ball after it moved less than 5 m.
- A carry is a spell in which the ball moved at least 5 m.
- Directions of play are found per period: the two teams' average positions swap sides at half-time.

Limits: a ball in the air is mapped as if on the ground, so long balls and crosses are placed wrongly while
airborne and headers are not recognised. Goals are marked "goal?" for the coach to confirm, because the camera
cannot see whether the ball went under the bar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from match_analysis.calibration import PitchSpec

TEAMS = ("Team A", "Team B")
EVENT_COLS = ["type", "t", "t_end", "track_id", "team", "x", "y", "ex", "ey", "outcome", "to_track", "to_team",
              "period", "auto"]


@dataclass
class PossessionConfig:
    control_m: float = 2.0
    close_m: float = 1.0
    flight_ms: float = 9.0
    shot_ms: float = 13.0
    shot_range_m: float = 35.0
    max_link_s: float = 6.0
    carry_m: float = 5.0
    tackle_m: float = 5.0


def play_directions(sm: pd.DataFrame, spec: PitchSpec, bin_s: float = 60.0, min_period_s: float = 300.0) -> pd.DataFrame:
    """Periods with the direction Team A attacks: +1 towards x = length, -1 towards x = 0.

    Per minute, Team A's average outfield x is compared with Team B's (the deeper team defends that end). Runs shorter
    than min_period_s are merged into the neighbouring period, so a high press does not look like a change of ends."""
    out = sm[sm["team"].isin(TEAMS)]
    if "role" in out:
        gk = out[out["role"] == "GK"]
        out = out[out["role"] != "GK"]
    else:
        gk = out.iloc[0:0]
    if out.empty:
        return pd.DataFrame({"period": [1], "t0": [0.0], "t1": [np.inf], "dir_a": [1]})
    b = (out["t"] // bin_s).astype(int)
    cx = out.groupby([b, "team"])["x"].mean().unstack()
    if "Team A" not in cx or "Team B" not in cx:
        return pd.DataFrame({"period": [1], "t0": [0.0], "t1": [np.inf], "dir_a": [1]})
    sign = np.sign((cx["Team B"] - cx["Team A"]).fillna(0)).replace(0, np.nan).ffill().bfill().fillna(1)
    if len(gk):                                           # a labelled goalkeeper is a stronger clue per minute
        gb = (gk["t"] // bin_s).astype(int)
        ga = gk[gk["team"] == "Team A"].groupby(gb[gk["team"] == "Team A"])["x"].mean()
        for k, v in ga.items():
            if k in sign.index:
                sign.loc[k] = 1.0 if v < spec.length / 2 else -1.0
    runs = []                                             # [sign, first bin, last bin]
    for k, v in sign.items():
        if runs and runs[-1][0] == v:
            runs[-1][2] = k
        else:
            runs.append([v, k, k])
    min_bins = max(1, int(min_period_s // bin_s))
    changed = True
    while changed and len(runs) > 1:                      # merge short runs into the longer neighbour
        changed = False
        for i, r in enumerate(runs):
            if r[2] - r[1] + 1 < min_bins:
                j = i - 1 if i > 0 and (i == len(runs) - 1 or runs[i - 1][2] - runs[i - 1][1] >= runs[i + 1][2] - runs[i + 1][1]) else i + 1
                runs[j][1], runs[j][2] = min(runs[j][1], r[1]), max(runs[j][2], r[2])
                runs.pop(i)
                merged = []
                for q in sorted(runs, key=lambda q: q[1]):
                    if merged and merged[-1][0] == q[0]:
                        merged[-1][2] = q[2]
                    else:
                        merged.append(q)
                runs = merged
                changed = True
                break
    rows = []
    for i, (v, a, b2) in enumerate(runs):
        rows.append({"period": i + 1, "t0": 0.0 if i == 0 else a * bin_s, "t1": np.inf if i == len(runs) - 1 else (b2 + 1) * bin_s,
                     "dir_a": int(v)})
    return pd.DataFrame(rows)


def direction_at(periods: pd.DataFrame, t: float, team: str) -> tuple[int, int]:
    """(period, +1/-1 direction of attack for team) at time t."""
    r = periods[(periods["t0"] <= t) & (t < periods["t1"])]
    r = r.iloc[0] if len(r) else periods.iloc[-1]
    d = int(r["dir_a"]) if team == "Team A" else -int(r["dir_a"])
    return int(r["period"]), d


def ball_speed(ball: pd.DataFrame) -> np.ndarray:
    b = ball.sort_values("t")
    t, x, y = b["t"].to_numpy(float), b["x"].to_numpy(float), b["y"].to_numpy(float)
    v = np.full(len(b), np.nan)
    if len(b) > 1:
        dx, dy, dt = np.diff(x), np.diff(y), np.diff(t)
        s = np.hypot(dx, dy) / np.where(dt > 0, dt, np.nan)
        v[1:] = s
        v[:-1] = np.where(np.isnan(v[:-1]), s, np.fmax(v[:-1], s))
    return v


def owners(sm: pd.DataFrame, ball: pd.DataFrame, cfg: PossessionConfig | None = None) -> pd.DataFrame:
    """Per analysed time: ball position and speed, nearest player and distance, and the controlling player (or -1)."""
    cfg = cfg or PossessionConfig()
    b = ball.sort_values("t").reset_index(drop=True).copy()
    b["speed"] = ball_speed(b)
    pl = sm[sm["team"].isin(TEAMS)][["t", "track_id", "team", "x", "y"]]
    by_t = {t: g for t, g in pl.groupby("t")}
    own, near, dist, team = [], [], [], []
    for t, x, y, v in b[["t", "x", "y", "speed"]].itertuples(index=False):
        g = by_t.get(t)
        if g is None or np.isnan(x):
            own.append(-1); near.append(-1); dist.append(np.nan); team.append(None)
            continue
        d = np.hypot(g["x"].to_numpy() - x, g["y"].to_numpy() - y)
        k = int(np.argmin(d))
        near.append(int(g["track_id"].iloc[k])); dist.append(float(d[k]))
        ctrl = d[k] <= cfg.close_m or (d[k] <= cfg.control_m and (np.isnan(v) or v < cfg.flight_ms))
        own.append(int(g["track_id"].iloc[k]) if ctrl else -1)
        team.append(g["team"].iloc[k] if ctrl else None)
    b["nearest"], b["dist"], b["owner"], b["owner_team"] = near, dist, own, team
    return b


def spells(own: pd.DataFrame) -> pd.DataFrame:
    """Runs of the same controlling player (short unknown gaps inside a run are bridged)."""
    rows = []
    cur = None
    for i, r in own.iterrows():
        if r["owner"] < 0:
            continue
        if cur is not None and cur["track_id"] == r["owner"] and r["t"] - cur["t1"] <= 0.6:
            cur.update(t1=r["t"], ex=r["x"], ey=r["y"], n=cur["n"] + 1)
        else:
            if cur is not None:
                rows.append(cur)
            cur = {"track_id": int(r["owner"]), "team": r["owner_team"], "t0": r["t"], "t1": r["t"], "x": r["x"],
                   "y": r["y"], "ex": r["x"], "ey": r["y"], "n": 1}
    if cur is not None:
        rows.append(cur)
    sp = pd.DataFrame(rows, columns=["track_id", "team", "t0", "t1", "x", "y", "ex", "ey", "n"])
    return clean_spells(sp)


def clean_spells(sp: pd.DataFrame, flicker_s: float = 0.6, keep_s: float = 1.0) -> pd.DataFrame:
    """Remove false changes of possession:
    - a short spell (under flicker_s) between two spells of the same player is a defender closing in, not a touch;
    - an opponent spell under keep_s, after which the original team has the ball again, is a challenge that did not
      win the ball."""
    if len(sp) < 3:
        return sp
    changed = True
    while changed:
        changed = False
        for i in range(1, len(sp) - 1):
            a, b, c = sp.iloc[i - 1], sp.iloc[i], sp.iloc[i + 1]
            short = b["t1"] - b["t0"] < flicker_s
            stayed = np.hypot(c["x"] - a["ex"], c["y"] - a["ey"]) < 5.0     # the ball did not travel in between
            if (short and a["track_id"] == c["track_id"] and stayed) or (b["team"] != a["team"] and c["team"] == a["team"]
                                                               and b["t1"] - b["t0"] < keep_s and c["t0"] - b["t1"] < 1.0):
                if a["track_id"] == c["track_id"] and stayed:
                    m = a.copy()
                    m["t1"], m["ex"], m["ey"], m["n"] = c["t1"], c["ex"], c["ey"], a["n"] + c["n"]
                    sp = pd.concat([sp.iloc[:i - 1], m.to_frame().T, sp.iloc[i + 2:]], ignore_index=True)
                else:
                    sp = sp.drop(index=sp.index[i]).reset_index(drop=True)
                changed = True
                break
    return sp.astype({"track_id": int, "n": int, "t0": float, "t1": float, "x": float, "y": float, "ex": float, "ey": float})


def detect_events(sm: pd.DataFrame, ball: pd.DataFrame, spec: PitchSpec, cfg: PossessionConfig | None = None,
                  roles: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (events, spells, owners). roles maps track_id -> role (GK / outfield) to tell saves from blocks."""
    cfg = cfg or PossessionConfig()
    L, W = spec.length, spec.width
    periods = play_directions(sm, spec)
    own = owners(sm, ball, cfg)
    sp = spells(own)
    if roles is None and "role" in sm:
        roles = sm.drop_duplicates("track_id").set_index("track_id")["role"].to_dict()
    roles = roles or {}
    ev = []
    bt, bx, by, bv = (own[c].to_numpy(float) for c in ("t", "x", "y", "speed"))

    def add(kind, t, t_end, s, x, y, ex, ey, outcome, to=None):
        per, _ = direction_at(periods, t, s["team"])
        ev.append({"type": kind, "t": t, "t_end": t_end, "track_id": int(s["track_id"]), "team": s["team"], "x": x, "y": y,
                   "ex": ex, "ey": ey, "outcome": outcome, "to_track": None if to is None else int(to["track_id"]),
                   "to_team": None if to is None else to["team"], "period": per, "auto": True})

    for i in range(len(sp)):
        s = sp.iloc[i]
        nxt = sp.iloc[i + 1] if i + 1 < len(sp) else None
        if np.hypot(s["ex"] - s["x"], s["ey"] - s["y"]) >= cfg.carry_m:
            add("carry", s["t0"], s["t1"], s, s["x"], s["y"], s["ex"], s["ey"], "kept")
        t_lim = s["t1"] + cfg.max_link_s if nxt is None else min(nxt["t0"], s["t1"] + cfg.max_link_s)
        w = (bt > s["t1"]) & (bt <= t_lim) & ~np.isnan(bx)
        _, d = direction_at(periods, s["t1"], s["team"])
        gx = L if d > 0 else 0.0
        start_goal = np.hypot(gx - s["ex"], W / 2 - s["ey"])
        if w.any():
            wx, wy, wv = bx[w], by[w], bv[w]
            k_end = len(wx) - 1
            # shot: a fast ball whose path, projected onto the goal line, is within 10 m of the goal centre
            fast = np.flatnonzero(wv >= cfg.shot_ms)
            is_shot = False
            if start_goal <= cfg.shot_range_m and len(fast):
                k0 = fast[0]
                k1 = min(k0 + 1, len(wx) - 1)
                vx, vy = wx[k1] - s["ex"], wy[k1] - s["ey"]
                if vx * d > 0.5:
                    y_line = s["ey"] + vy * (gx - s["ex"]) / vx
                    is_shot = abs(y_line - W / 2) <= 10.0
            if is_shot:
                stop = np.flatnonzero(wv[k0:] < 2.0)          # the ball's furthest point towards goal before it stops
                k_lim = k0 + stop[0] if len(stop) else len(wx) - 1
                k = int(np.argmax(((wx - gx) * d)[:k_lim + 1]))
                over_line = (wx[k] - gx) * d >= -1.0
                if over_line and abs(wy[k] - W / 2) <= 4.5:
                    outcome = "goal?"
                elif nxt is not None and nxt["team"] != s["team"] and nxt["t0"] - s["t1"] <= 4 and roles.get(int(nxt["track_id"])) == "GK":
                    outcome = "saved"
                elif nxt is not None and nxt["team"] != s["team"] and nxt["t0"] - s["t1"] <= 2:
                    outcome = "blocked"
                else:
                    outcome = "off target"
                add("shot", s["t1"], float(bt[w][k]), s, s["ex"], s["ey"], float(wx[k]), float(wy[k]), outcome, None)
                continue
            out_of_play = (wx[k_end] < 1.0 or wx[k_end] > L - 1.0 or wy[k_end] < 1.0 or wy[k_end] > W - 1.0)
        else:
            out_of_play = False
        if nxt is None or nxt["t0"] - s["t1"] > cfg.max_link_s:
            if out_of_play and w.any():
                add("pass", s["t1"], float(bt[w][-1]), s, s["ex"], s["ey"], float(bx[w][-1]), float(by[w][-1]), "out")
            continue
        if nxt["track_id"] == s["track_id"]:
            continue
        moved = np.hypot(nxt["x"] - s["ex"], nxt["y"] - s["ey"])
        if nxt["team"] == s["team"]:
            add("pass", s["t1"], nxt["t0"], s, s["ex"], s["ey"], nxt["x"], nxt["y"], "complete", nxt)
        elif moved > cfg.tackle_m or nxt["t0"] - s["t1"] > 0.6:
            add("pass", s["t1"], nxt["t0"], s, s["ex"], s["ey"], nxt["x"], nxt["y"], "intercepted", nxt)
        else:
            # a tackle only counts when the winning team keeps the ball for at least 1 s
            kept, j = 0.0, i + 1
            while j < len(sp) and sp.iloc[j]["team"] == nxt["team"] and kept < 1.0:
                kept += sp.iloc[j]["t1"] - sp.iloc[j]["t0"]
                if j + 1 < len(sp) and sp.iloc[j + 1]["team"] == nxt["team"]:
                    kept += sp.iloc[j + 1]["t0"] - sp.iloc[j]["t1"]
                j += 1
            near_line = min(nxt["x"], L - nxt["x"], nxt["y"], W - nxt["y"]) < 1.5   # a restart, not a tackle
            after_stop = bool(len(ev)) and ev[-1]["type"] == "shot" and nxt["t0"] - ev[-1]["t_end"] < 12
            if kept >= 1.0 and not near_line and not after_stop:
                add("tackle", nxt["t0"], nxt["t0"], nxt, nxt["x"], nxt["y"], nxt["x"], nxt["y"], "won", s)
    ev += _orphan_shots(ev, own, sm, periods, spec, cfg, roles, sp)
    events = pd.DataFrame(ev, columns=EVENT_COLS).sort_values("t").reset_index(drop=True)
    return events, sp, own


def _orphan_shots(ev: list, own: pd.DataFrame, sm: pd.DataFrame, periods: pd.DataFrame, spec: PitchSpec,
                  cfg: PossessionConfig, roles: dict, sp: pd.DataFrame) -> list:
    """Shots whose shooter was never seen with the ball (the ball was hidden at the feet and first seen in flight).

    A run of fast ball samples whose path, projected onto a goal line, passes within 10 m of the goal centre and
    starts within shot_range_m of that goal is a shot, if no shot was found within 1.5 s. The shooter is the
    player of the attacking team nearest to the point the ball came from (within 4 m)."""
    L, W = spec.length, spec.width
    t, x, y, v = (own[c].to_numpy(float) for c in ("t", "x", "y", "speed"))
    shot_t = [e["t"] for e in ev if e["type"] == "shot"]
    pl = sm[sm["team"].isin(TEAMS)]
    out = []
    i = 1
    while i < len(t) - 1:
        if not (v[i] >= cfg.shot_ms and not np.isnan(x[i]) and not np.isnan(x[i - 1]) and (np.isnan(v[i - 1]) or v[i - 1] < cfg.shot_ms or i == 1)):
            i += 1
            continue
        j = min(i + 1, len(t) - 1)
        if np.isnan(x[j]):
            i += 1
            continue
        vx, vy = x[j] - x[i - 1], y[j] - y[i - 1]
        found = False
        for gx, d in ((L, 1), (0.0, -1)):
            if vx * d <= 0.5:
                continue
            y_line = y[i - 1] + vy * (gx - x[i - 1]) / vx
            if abs(y_line - W / 2) > 10 or np.hypot(gx - x[i - 1], W / 2 - y[i - 1]) > cfg.shot_range_m:
                continue
            if any(abs(st - t[i - 1]) < 1.5 for st in shot_t):
                continue
            g = pl[np.isclose(pl["t"], t[i - 1])]
            if g.empty:
                continue
            dd = np.hypot(g["x"] - x[i - 1], g["y"] - y[i - 1])
            k = int(np.argmin(dd.to_numpy()))
            shooter = g.iloc[k]
            if dd.iloc[k] > 4.0 or direction_at(periods, t[i - 1], shooter["team"])[1] != d:
                continue
            # follow the flight to its furthest point towards this goal
            m = i
            while m + 1 < len(t) and not np.isnan(x[m + 1]) and (np.isnan(v[m + 1]) or v[m + 1] >= 2.0) and t[m + 1] - t[i] < 4:
                m += 1
            seg = np.arange(i - 1, m + 1)
            kk = seg[int(np.argmax((x[seg] - gx) * d))]
            nxt = sp[(sp["t0"] > t[i - 1]) & (sp["t0"] <= t[i - 1] + 4)]
            nxt = nxt.iloc[0] if len(nxt) else None
            if (x[kk] - gx) * d >= -1.0 and abs(y[kk] - W / 2) <= 4.5:
                outcome = "goal?"
            elif nxt is not None and nxt["team"] != shooter["team"] and roles.get(int(nxt["track_id"])) == "GK":
                outcome = "saved"
            elif nxt is not None and nxt["team"] != shooter["team"] and nxt["t0"] - t[i - 1] <= 2:
                outcome = "blocked"
            else:
                outcome = "off target"
            per, _ = direction_at(periods, t[i - 1], shooter["team"])
            out.append({"type": "shot", "t": float(t[i - 1]), "t_end": float(t[kk]), "track_id": int(shooter["track_id"]),
                        "team": shooter["team"], "x": float(x[i - 1]), "y": float(y[i - 1]), "ex": float(x[kk]),
                        "ey": float(y[kk]), "outcome": outcome, "to_track": None, "to_team": None, "period": per, "auto": True})
            shot_t.append(float(t[i - 1]))
            found = True
            i = m + 1
            break
        if not found:
            i += 1
    return out


def attack_coords(events: pd.DataFrame, periods: pd.DataFrame, spec: PitchSpec) -> pd.DataFrame:
    """Add ax, ay, aex, aey: positions with the event's team attacking towards x = 105, scaled to 105 x 68."""
    e = events.copy()
    if e.empty:
        for c in ("ax", "ay", "aex", "aey"):
            e[c] = pd.Series(dtype=float)
        return e
    d = np.array([direction_at(periods, t, team)[1] for t, team in zip(e["t"], e["team"])])
    sx, sy = 105.0 / spec.length, 68.0 / spec.width
    for src, dst, ln, sc in (("x", "ax", spec.length, sx), ("ex", "aex", spec.length, sx)):
        e[dst] = np.where(d > 0, e[src], ln - e[src]) * sc
    for src, dst in (("y", "ay"), ("ey", "aey")):
        e[dst] = np.where(d > 0, e[src], spec.width - e[src]) * sy
    return e
