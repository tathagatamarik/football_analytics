"""Synthetic match for demos and tests (no real footage needed).

Two 11-player teams and a referee move in formation, following a ball that is passed around. The scene is drawn
from an elevated camera on the halfway line. The ground truth (every player's true position) is kept, so the
pipeline's output can be checked against it: tracking continuity, position error and distance error.

The detector stand-in returns boxes around the drawn players with noise, missed detections, false detections and
merged boxes when players overlap. Shirt colours are read from the drawn pixels, so team assignment is tested
on real image data. Real broadcast or amateur footage is harder (occlusion, motion blur, lighting, lens
distortion), so accuracy figures from this demo are an upper bound, not a validation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from match_analysis.calibration import Calibration, PitchSpec, fit, landmarks, line_segments

# 4-4-2 anchor positions for a team defending the left goal (metres, x along length, y across from near touchline)
F442 = [(5, 34), (22, 10), (20, 26), (20, 42), (22, 58), (40, 10), (38, 27), (38, 41), (40, 58), (55, 28), (55, 40)]
COLOURS = {"Team A": (40, 40, 220), "Team B": (235, 235, 235), "Other": (20, 20, 20)}       # BGR: red, white, black
GK_COLOURS = {"Team A": (0, 200, 255), "Team B": (200, 120, 30)}                              # orange, blue


@dataclass
class SyntheticMatch:
    frames: list[np.ndarray]
    times: np.ndarray
    truth: pd.DataFrame            # t, pid, team, x, y, role
    cal_true: Calibration          # exact calibration
    marked: dict[str, tuple[float, float]]   # landmark pixels with a little click error
    spec: PitchSpec
    fps: float
    boxes: list[pd.DataFrame]      # true boxes per frame (pid, x1, y1, x2, y2)


def _camera(spec: PitchSpec, w: int, h: int) -> Calibration:
    """Elevated side-on camera on the halfway line; the far touchline appears narrower."""
    pts = {"Corner: near-left": (0.03 * w, 0.93 * h), "Corner: near-right": (0.97 * w, 0.93 * h),
           "Corner: far-right": (0.80 * w, 0.24 * h), "Corner: far-left": (0.20 * w, 0.24 * h)}
    return fit(pts, spec)


def _simulate(spec: PitchSpec, seconds: float, fps: float, rng: np.random.Generator) -> pd.DataFrame:
    L, W = spec.length, spec.width
    sx, sy = L / 105.0, W / 68.0
    n = int(seconds * fps)
    dt = 1.0 / fps
    # ball: random passes between waypoints, possession switches
    ball = np.zeros((n, 2))
    pos = np.array([L / 2, W / 2])
    target, poss, hold, sp = pos.copy(), 1, 0.0, 10.0
    for k in range(n):
        if hold > 0:                                   # ball held / dribbled slowly before the next pass
            hold -= dt
            target = pos + rng.normal(0, 0.3, 2)
            sp = 2.0
        elif np.linalg.norm(target - pos) < 1.0 or k == 0:
            poss = poss if rng.random() > 0.2 else -poss
            target = np.clip(pos + rng.normal([poss * 10, 0], [10, 12]), [3, 3], [L - 3, W - 3])
            hold, sp = rng.uniform(0.5, 3.0), rng.uniform(8, 14)
        step = target - pos
        pos = np.clip(pos + step / max(np.linalg.norm(step), 1e-6) * min(np.linalg.norm(step), sp * dt), [1, 1], [L - 1, W - 1])
        ball[k] = pos
    rows = []
    players = []
    for team, d in (("Team A", 1), ("Team B", -1)):
        for i, (ax, ay) in enumerate(F442):
            x0 = ax * sx if d > 0 else L - ax * sx
            players.append({"pid": len(players) + 1, "team": team, "role": "GK" if i == 0 else "outfield",
                            "anchor": np.array([x0, ay * sy]), "d": d, "pos": np.array([x0, ay * sy]),
                            "vel": np.zeros(2), "seed": rng.normal(size=2)})
    players.append({"pid": len(players) + 1, "team": "Other", "role": "referee", "anchor": np.array([L / 2, W / 2]),
                    "d": 0, "pos": np.array([L / 2, W / 2 - 8]), "vel": np.zeros(2), "seed": rng.normal(size=2)})
    for k in range(n):
        t = k * dt
        b = ball[k]
        for p in players:
            if p["role"] == "referee":
                tgt = b + np.array([-6, -10])
            else:
                # block shifts towards the ball: along the pitch about half the ball offset, across about 40 %
                shift = np.array([(b[0] - L / 2) * (0.3 if p["role"] == "GK" else 0.55), (b[1] - W / 2) * 0.4])
                fr = 0.35 + 0.1 * p["seed"]
                wob = 4.5 * np.array([np.sin(fr[0] * t + p["seed"][0] * 3), np.cos(fr[1] * t + p["seed"][1] * 3)])
                tgt = p["anchor"] + shift + wob
                tgt = np.clip(tgt, [6, 2], [L - 6, W - 2])
                if p["role"] == "GK":
                    tgt[1] = W / 2 + (b[1] - W / 2) * 0.15
                    tgt[0] = np.clip(tgt[0], 1, 12) if p["d"] > 0 else np.clip(tgt[0], L - 12, L - 1)
            # the nearest outfield player of each team presses the ball
            p["tgt"] = tgt
        for team in ("Team A", "Team B"):
            out = [p for p in players if p["team"] == team and p["role"] == "outfield"]
            for q in out:
                q["press"] = False
            near = min(out, key=lambda q: np.linalg.norm(q["pos"] - b))
            near["tgt"] = b + np.array([-near["d"] * 1.0, 0.5])
            near["press"] = True
        if k % int(6 * fps) == int(3 * fps):          # every 6 s a player makes a forward run (about 3 s)
            team = "Team A" if b[0] >= L / 2 else "Team B"
            cand = [q for q in players if q["team"] == team and q["role"] == "outfield"]
            runner = cand[int(rng.integers(len(cand)))]
            runner["run_until"] = t + 3.0
            runner["run_to"] = np.clip(runner["pos"] + np.array([runner["d"] * 24, rng.normal(0, 6)]), [2, 2], [L - 2, W - 2])
        for p in players:
            if p.get("run_until", -1) > t:
                p["tgt"], p["press"] = p["run_to"], True
        for p in players:
            to = p["tgt"] - p["pos"]
            want = to * (3.0 if p.get("run_until", -1) > t else 1.0)
            vmax = {"GK": 5.0, "referee": 6.0}.get(p["role"], 8.0) if p.get("press") else {"GK": 4.0, "referee": 5.0}.get(p["role"], 6.5)
            sp = np.linalg.norm(want)
            if sp > vmax:
                want = want * vmax / sp
            p["vel"] = p["vel"] + np.clip(want - p["vel"], -4.0 * dt, 4.0 * dt) * 1.0   # max acceleration 4 m/s2
            p["pos"] = np.clip(p["pos"] + p["vel"] * dt, [0.3, 0.3], [L - 0.3, W - 0.3])
            rows.append({"t": round(t, 4), "pid": p["pid"], "team": p["team"], "role": p["role"],
                         "x": float(p["pos"][0]), "y": float(p["pos"][1])})
    return pd.DataFrame(rows)


def _grass(w: int, h: int, cal: Calibration, rng: np.random.Generator) -> np.ndarray:
    import cv2
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (40, 120, 50)
    for i in range(12):                      # mowing stripes along the length, drawn in pitch space
        x0, x1 = i * cal.spec.length / 12, (i + 1) * cal.spec.length / 12
        quad = cal.to_image([(x0, 0), (x1, 0), (x1, cal.spec.width), (x0, cal.spec.width)]).astype(np.int32)
        cv2.fillPoly(img, [quad], (45, 135, 60) if i % 2 else (38, 115, 48))
    for a, b in line_segments(cal.spec):
        uv = cal.to_image([a, b]).round().astype(np.int32)
        cv2.line(img, tuple(uv[0]), tuple(uv[1]), (230, 230, 230), 2, cv2.LINE_AA)
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def _box(cal: Calibration, x: float, y: float) -> tuple[float, float, float, float]:
    """Image box of a 1.8 m player standing at (x, y): height from the local metres-per-pixel scale."""
    foot = cal.to_image([(x, y)])[0]
    side = cal.to_image([(x + 0.5, y)])[0]
    ppm = np.linalg.norm(side - foot) * 2           # horizontal pixels per metre at this point
    hgt = 1.8 * ppm * 1.15                          # elevated camera: vertical scale a little larger
    wid = 0.55 * ppm * 1.0
    return foot[0] - wid / 2, foot[1] - hgt, foot[0] + wid / 2, foot[1]


def _draw_player(img, box, shirt, rng):
    import cv2
    x1, y1, x2, y2 = box
    h = y2 - y1
    head_r = max(1, int(h * 0.08))
    cx = int((x1 + x2) / 2)
    cv2.circle(img, (cx, int(y1 + head_r)), head_r, (120, 160, 210), -1, cv2.LINE_AA)
    cv2.rectangle(img, (int(x1), int(y1 + 0.16 * h)), (int(x2), int(y1 + 0.55 * h)), shirt, -1)
    cv2.rectangle(img, (int(x1), int(y1 + 0.55 * h)), (int(x2), int(y1 + 0.72 * h)), (30, 30, 30), -1)
    lw = max(1, int((x2 - x1) * 0.3))
    cv2.line(img, (int(x1 + lw), int(y1 + 0.72 * h)), (int(x1 + lw), int(y2)), (90, 120, 160), lw)
    cv2.line(img, (int(x2 - lw), int(y1 + 0.72 * h)), (int(x2 - lw), int(y2)), (90, 120, 160), lw)


def make_match(seconds: float = 60.0, fps: float = 5.0, size=(1280, 720), seed: int = 7,
               spec: PitchSpec | None = None) -> SyntheticMatch:
    spec = spec or PitchSpec()
    rng = np.random.default_rng(seed)
    w, h = size
    cal = _camera(spec, w, h)
    truth = _simulate(spec, seconds, fps, rng)
    base = _grass(w, h, cal, rng)
    frames, boxes = [], []
    times = np.sort(truth["t"].unique())
    roles = truth.drop_duplicates("pid").set_index("pid")
    for t in times:
        f = truth[truth["t"] == t].copy()
        bx = np.array([_box(cal, x, y) for x, y in f[["x", "y"]].to_numpy()])
        f["x1"], f["y1"], f["x2"], f["y2"] = bx.T
        f = f.sort_values("y2")                        # far players first, near players drawn on top
        img = base.copy()
        for _, r in f.iterrows():
            team, role = r["team"], roles.loc[r["pid"], "role"]
            shirt = GK_COLOURS[team] if role == "GK" else COLOURS[team]
            _draw_player(img, (r["x1"], r["y1"], r["x2"], r["y2"]), shirt, rng)
        frames.append(img)
        boxes.append(f[["pid", "x1", "y1", "x2", "y2"]].reset_index(drop=True))
    # marked landmarks: true pixels plus a click error of about 2 px
    lm = landmarks(spec)
    names = ["Corner: near-left", "Corner: near-right", "Corner: far-right", "Corner: far-left",
             "Halfway line: near touchline", "Halfway line: far touchline"]
    marked = {n: tuple((cal.to_image([lm[n]])[0] + rng.normal(0, 2, 2)).round(1)) for n in names}
    return SyntheticMatch(frames, times, truth, cal, marked, spec, fps, boxes)


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls, self.id = xyxy, conf, cls, None


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class SyntheticDetector:
    """Stands in for a person detector on the synthetic match. Call predict() once per frame, in order.

    miss: chance a player is not detected in a frame; false_rate: false detections per frame (on the pitch);
    jitter: box noise as a share of box height. Overlapping players are sometimes merged into one box."""

    def __init__(self, match: SyntheticMatch, miss: float = 0.08, false_rate: float = 0.3, jitter: float = 0.06,
                 merge_iou: float = 0.3, seed: int = 1):
        self.m, self.k = match, 0
        self.miss, self.false_rate, self.jitter, self.merge_iou = miss, false_rate, jitter, merge_iou
        self.rng = np.random.default_rng(seed)

    def predict(self, frame, conf=0.2, classes=None, imgsz=None, verbose=False):
        from computer_vision.player_tracking import iou_matrix
        b = self.m.boxes[min(self.k, len(self.m.boxes) - 1)]
        self.k += 1
        xy = b[["x1", "y1", "x2", "y2"]].to_numpy(float)
        keep = self.rng.random(len(xy)) > self.miss
        xy = xy[keep]
        # merge overlapping pairs (a detector often returns one box for two players in contact)
        if len(xy) > 1:
            m = iou_matrix(xy, xy)
            np.fill_diagonal(m, 0)
            drop = set()
            for i, j in zip(*np.nonzero(np.triu(m) > self.merge_iou)):
                if i in drop or j in drop or self.rng.random() > 0.5:
                    continue
                xy[i] = [min(xy[i, 0], xy[j, 0]), min(xy[i, 1], xy[j, 1]), max(xy[i, 2], xy[j, 2]), max(xy[i, 3], xy[j, 3])]
                drop.add(j)
            xy = np.delete(xy, list(drop), axis=0)
        hgt = (xy[:, 3] - xy[:, 1])[:, None]
        xy = xy + self.rng.normal(0, 1, xy.shape) * hgt * self.jitter / 2
        cf = np.clip(self.rng.normal(0.7, 0.15, len(xy)), 0.21, 0.98)
        nf = self.rng.poisson(self.false_rate)
        if nf:
            fp = []
            for _ in range(nf):
                x, y = self.rng.uniform(5, self.m.spec.length - 5), self.rng.uniform(2, self.m.spec.width - 2)
                fp.append(_box(self.m.cal_true, x, y))
            xy = np.vstack([xy, np.array(fp)])
            cf = np.concatenate([cf, self.rng.uniform(0.2, 0.4, nf)])
        return [_Result(_Boxes(xy, cf, np.zeros(len(xy), int)))]


def evaluate(tracks: pd.DataFrame, truth: pd.DataFrame, max_dist_m: float = 3.0) -> dict:
    """Compare pipeline tracks to ground truth.

    Each track is matched to the true player it is nearest to most often. Reported: position error (median, p90),
    identity purity (share of a track's samples that belong to its matched player), the number of tracks per
    true player (fragmentation), and team accuracy (track team label against the true team, after matching the
    cluster names)."""
    from scipy.spatial import cKDTree
    pairs = []
    for t, g in tracks.groupby("t"):
        tt = truth[np.isclose(truth["t"], t)]
        if tt.empty:
            continue
        tree = cKDTree(tt[["x", "y"]].to_numpy())
        d, i = tree.query(g[["x", "y"]].to_numpy())
        pairs.append(pd.DataFrame({"track_id": g["track_id"].to_numpy(), "pid": tt["pid"].to_numpy()[i], "d": d,
                                   "true_team": tt["team"].to_numpy()[i],
                                   "team": g["team"].to_numpy() if "team" in g else ""}))
    if not pairs:
        return {}
    p = pd.concat(pairs, ignore_index=True)
    best = p[p["d"] <= max_dist_m].groupby("track_id")["pid"].agg(lambda s: s.value_counts().index[0])
    p["matched"] = p["track_id"].map(best)
    good = p[p["pid"] == p["matched"]]
    purity = float(len(good) / len(p)) if len(p) else np.nan
    per_track_team = p.groupby("track_id").agg(team=("team", "first"), true_team=("true_team", lambda s: s.mode()[0]))
    # team names are cluster labels: count agreement under the better of the two name mappings
    a = (per_track_team["team"] == per_track_team["true_team"]).mean()
    swap = per_track_team["team"].replace({"Team A": "Team B", "Team B": "Team A"})
    b = (swap == per_track_team["true_team"]).mean()
    n_true = truth["pid"].nunique()
    return {"median_pos_error_m": float(good["d"].median()), "p90_pos_error_m": float(good["d"].quantile(0.9)),
            "identity_purity": purity, "tracks": int(p["track_id"].nunique()),
            "tracks_per_player": float(p["track_id"].nunique() / n_true), "team_accuracy": float(max(a, b)),
            "players_matched": int(best.nunique())}


def true_distances(truth: pd.DataFrame) -> pd.Series:
    out = {}
    for pid, g in truth.sort_values("t").groupby("pid"):
        out[pid] = float(np.hypot(np.diff(g["x"]), np.diff(g["y"])).sum())
    return pd.Series(out)


def distance_check(players: pd.DataFrame, tracks: pd.DataFrame, truth: pd.DataFrame, min_minutes: float = 0.5) -> pd.DataFrame:
    """Estimated against true distance for tracks matched to one true player and tracked most of the clip.
    The true distance is measured over the same moments the track covers."""
    from scipy.spatial import cKDTree
    rows = []
    for tid, g in tracks.groupby("track_id"):
        votes = []
        for t, x, y in g[["t", "x", "y"]].to_numpy()[:: max(1, len(g) // 30)]:
            tt = truth[np.isclose(truth["t"], t)]
            if len(tt):
                votes.append(tt["pid"].to_numpy()[cKDTree(tt[["x", "y"]].to_numpy()).query([x, y])[1]])
        if not votes:
            continue
        pid = pd.Series(votes).mode()[0]
        tp = truth[(truth["pid"] == pid) & (truth["t"] >= g["t"].min()) & (truth["t"] <= g["t"].max())].sort_values("t")
        est = players.loc[players["track_id"] == tid]
        if est.empty or est["tracked_min"].iloc[0] < min_minutes or len(tp) < 3:
            continue
        true_d = float(np.hypot(np.diff(tp["x"]), np.diff(tp["y"])).sum())
        v = np.hypot(np.diff(tp["x"]), np.diff(tp["y"])) / np.diff(tp["t"])
        rows.append({"track_id": int(tid), "pid": int(pid), "est_m": float(est["distance_m"].iloc[0]), "true_m": true_d,
                     "err_pct": 100 * (float(est["distance_m"].iloc[0]) - true_d) / max(true_d, 1e-6),
                     "est_top_kmh": float(est["top_speed_kmh_guide"].iloc[0]), "true_top_kmh": float(v.max() * 3.6)})
    return pd.DataFrame(rows)
