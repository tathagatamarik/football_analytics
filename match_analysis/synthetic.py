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


class RenderedFrames:
    """Demo frames drawn when they are read instead of being stored: the 3-minute demo would otherwise hold 2.5 GB
    of raw frames, more than small hosts such as Streamlit Community Cloud (about 1 GB) allow. Each frame uses its
    own fixed random seed, so a frame looks the same every time it is read. Behaves like a read-only list of BGR
    images."""

    def __init__(self, n: int, render):
        self._n = n
        self._render = render

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(self._n))]
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError(i)
        return self._render(i)

    def __iter__(self):
        for k in range(self._n):
            yield self._render(k)


@dataclass
class SyntheticMatch:
    frames: RenderedFrames
    times: np.ndarray
    truth: pd.DataFrame            # t, pid, team, x, y, role
    cal_true: Calibration          # exact calibration
    marked: dict[str, tuple[float, float]]   # landmark pixels with a little click error
    spec: PitchSpec
    fps: float
    boxes: list[pd.DataFrame]      # true boxes per frame (pid, x1, y1, x2, y2)
    ball: pd.DataFrame = None      # t, x, y, carrier (pid or -1), speed
    true_events: pd.DataFrame = None   # passes, shots, tackles with outcome


def _camera(spec: PitchSpec, w: int, h: int) -> Calibration:
    """Elevated side-on camera on the halfway line; the far touchline appears narrower."""
    pts = {"Corner: near-left": (0.03 * w, 0.93 * h), "Corner: near-right": (0.97 * w, 0.93 * h),
           "Corner: far-right": (0.80 * w, 0.24 * h), "Corner: far-left": (0.20 * w, 0.24 * h)}
    return fit(pts, spec)


class _Ball:
    """Ball and possession state for the simulation. The ball is either at a carrier's feet or rolling free."""

    def __init__(self, pos):
        self.pos, self.vel = np.array(pos, float), np.zeros(2)
        self.carrier, self.hold, self.kind, self.kicker, self.kick_t, self.kick_xy = None, 0.0, None, None, 0.0, None
        self.to, self.target = None, None
        self.dead_until, self.restart = -1.0, None


def _simulate(spec: PitchSpec, seconds: float, fps: float, rng: np.random.Generator,
              sub: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Players in two 4-4-2 shapes and a referee. The ball is dribbled, passed, intercepted, tackled, shot, saved and
    kicked out, and every such action is recorded as a true event. Physics runs `sub` steps per recorded frame.

    Returns (player truth, ball truth, true events)."""
    L, W = spec.length, spec.width
    sx, sy = L / 105.0, W / 68.0
    n = int(seconds * fps)
    dt = 1.0 / (fps * sub)
    players = []
    for team, d in (("Team A", 1), ("Team B", -1)):
        for i, (ax, ay) in enumerate(F442):
            x0 = ax * sx if d > 0 else L - ax * sx
            players.append({"pid": len(players) + 1, "team": team, "role": "GK" if i == 0 else "outfield",
                            "anchor": np.array([x0, ay * sy]), "d": d, "pos": np.array([x0, ay * sy]),
                            "vel": np.zeros(2), "seed": rng.normal(size=2)})
    players.append({"pid": len(players) + 1, "team": "Other", "role": "referee", "anchor": np.array([L / 2, W / 2]),
                    "d": 0, "pos": np.array([L / 2, W / 2 - 8]), "vel": np.zeros(2), "seed": rng.normal(size=2)})
    by_pid = {p["pid"]: p for p in players}
    field = [p for p in players if p["team"] != "Other"]
    ball = _Ball((L / 2, W / 2))
    kickoff = {"Team A": 10, "Team B": 21}          # a central midfielder restarts after a goal

    def give(p, t):
        ball.carrier, ball.kind, ball.vel = p["pid"], None, np.zeros(2)
        ball.hold = rng.uniform(0.6, 2.2) if p["role"] != "GK" else rng.uniform(1.5, 3.0)

    events, prow, brow = [], [], []

    def log(kind, t, p, x0, y0, x1, y1, outcome="", to=None):
        events.append({"type": kind, "t": round(t, 3), "pid": p["pid"], "team": p["team"], "x": x0, "y": y0,
                       "ex": x1, "ey": y1, "outcome": outcome, "to_pid": to})

    give(by_pid[kickoff["Team A"]], 0.0)
    ball.pos = by_pid[kickoff["Team A"]]["pos"].copy()
    bs = ball.pos.copy()                               # ball position as the teams perceive it (2 s lag)
    att_s = 0.0                                        # who is attacking, smoothed (-1 Team B .. +1 Team A)
    for k in range(n * sub):
        t = k * dt
        b = ball.pos
        car = by_pid.get(ball.carrier) if ball.carrier else None
        att_team = car["team"] if car else (by_pid[ball.kicker]["team"] if ball.kicker else "Team A")
        bs = bs + (b - bs) * min(1.0, dt / 2.0)
        att_s = att_s + ((1.0 if att_team == "Team A" else -1.0) - att_s) * min(1.0, dt / 3.0)
        for p in players:
            if p["role"] == "referee":
                tgt = b + np.array([-6, -10])
            else:
                # block shifts towards the ball; the team in possession pushes up and spreads
                mine = att_s if p["team"] == "Team A" else -att_s          # +1 when this team has the ball
                push = (4.0 * mine if mine > 0 else 3.0 * mine) * p["d"]
                shift = np.array([(bs[0] - L / 2) * (0.3 if p["role"] == "GK" else 0.55) + (0 if p["role"] == "GK" else push),
                                  (bs[1] - W / 2) * 0.4])
                fr = 0.35 + 0.1 * p["seed"]
                wob = 3.0 * np.array([np.sin(fr[0] * t + p["seed"][0] * 3), np.cos(fr[1] * t + p["seed"][1] * 3)])
                tgt = np.clip(p["anchor"] + shift + wob, [6, 2], [L - 6, W - 2])
                if p["role"] == "GK":
                    tgt[1] = W / 2 + (b[1] - W / 2) * 0.15
                    tgt[0] = np.clip(tgt[0], 1, 12) if p["d"] > 0 else np.clip(tgt[0], L - 12, L - 1)
            p["tgt"], p["press"] = tgt, False
        # pressing: the nearest outfield defender closes the carrier down; when the ball is loose, the nearest
        # player of each team chases it; a pass receiver runs to the ball's path
        for team in ("Team A", "Team B"):
            out = [q for q in players if q["team"] == team and q["role"] == "outfield" and q["pid"] != ball.carrier]
            near = min(out, key=lambda q: np.linalg.norm(q["pos"] - b))
            if np.linalg.norm(near["pos"] - b) > 18:
                continue                                   # too far away to press; hold the shape
            if car is not None and car["team"] != team:
                near["tgt"], near["press"] = b + np.array([-near["d"] * 1.5, 0.0]), True
            elif car is None and ball.kind != "pass":      # loose ball: the nearest of each team goes for it
                near["tgt"], near["press"] = b + ball.vel * 0.4, True
        if car is not None:
            car["tgt"] = car["pos"] + np.array([car["d"] * 8.0, (W / 2 - car["pos"][1]) * 0.1])
            car["press"] = False
        elif ball.kind == "pass" and ball.to in by_pid:
            r = by_pid[ball.to]
            r["tgt"], r["press"] = ball.target, True
        if k % int(6 * fps * sub) == int(3 * fps * sub):      # every 6 s a player makes a forward run (about 3 s)
            cand = [q for q in players if q["team"] == att_team and q["role"] == "outfield" and q["pid"] != ball.carrier]
            runner = cand[int(rng.integers(len(cand)))]
            runner["run_until"] = t + 3.0
            runner["run_to"] = np.clip(runner["pos"] + np.array([runner["d"] * 24, rng.normal(0, 6)]), [2, 2], [L - 2, W - 2])
        for p in players:
            if p.get("run_until", -1) > t and p["pid"] != ball.carrier:
                p["tgt"], p["press"] = p["run_to"], True
        for p in players:
            to = p["tgt"] - p["pos"]
            want = to * (2.0 if p.get("press") else 0.8)
            vmax = {"GK": 5.0, "referee": 6.0}.get(p["role"], 7.5) if p.get("press") else {"GK": 4.0, "referee": 5.0}.get(p["role"], 6.0)
            if p["pid"] == ball.carrier:
                vmax = 5.0
            sp = np.linalg.norm(want)
            if sp > vmax:
                want = want * vmax / sp
            p["vel"] = p["vel"] + np.clip(want - p["vel"], -4.0 * dt, 4.0 * dt)
            p["pos"] = np.clip(p["pos"] + p["vel"] * dt, [0.3, 0.3], [L - 0.3, W - 0.3])

        # ---- ball ----
        if ball.dead_until > t:
            pass                                       # ball out of play; the restart comes after the pause
        elif ball.restart is not None:
            who, where = ball.restart
            who["pos"] = where.copy()
            ball.pos = where.copy()
            give(who, t)
            ball.hold = 1.0
            ball.restart = None
        elif car is not None:
            ball.pos = car["pos"] + np.array([car["d"] * 0.5, 0.0])
            ball.hold -= dt
            opp = [q for q in field if q["team"] != car["team"]]
            tackler = min(opp, key=lambda q: np.linalg.norm(q["pos"] - car["pos"]))
            if np.linalg.norm(tackler["pos"] - car["pos"]) < 1.8 and rng.random() < 0.25 * dt:
                log("tackle", t, tackler, *tackler["pos"], *tackler["pos"], "won", to=car["pid"])
                give(tackler, t)
                ball.hold = rng.uniform(0.4, 1.2)
            elif ball.hold <= 0:
                gx = L if car["d"] > 0 else 0.0
                dist_goal = np.hypot(gx - car["pos"][0], W / 2 - car["pos"][1])
                if car["role"] != "GK" and dist_goal < 30 and rng.random() < 0.6:
                    aim = np.array([gx + car["d"] * 1.0, W / 2 + rng.normal(0, 3.5)])
                    v = aim - ball.pos
                    ball.vel = v / np.linalg.norm(v) * rng.uniform(18, 26)
                    ball.kind, ball.kicker, ball.carrier, ball.kick_t, ball.kick_xy = "shot", car["pid"], None, t, ball.pos.copy()
                    ball.to = None
                else:
                    mates = [q for q in field if q["team"] == car["team"] and q["pid"] != car["pid"]]
                    dd = np.array([np.linalg.norm(q["pos"] - car["pos"]) for q in mates])
                    fwd = np.array([(q["pos"][0] - car["pos"][0]) * car["d"] for q in mates])
                    w = np.where((dd > 5) & (dd < 35), np.exp(0.06 * fwd), 0.0)
                    w = w * np.array([0.15 if q["role"] == "GK" else 1.0 for q in mates])
                    if w.sum() == 0:
                        ball.hold = 0.5
                    else:
                        r = mates[int(rng.choice(len(mates), p=w / w.sum()))]
                        spd = rng.uniform(11, 17)
                        lead = r["pos"] + r["vel"] * (np.linalg.norm(r["pos"] - ball.pos) / spd)
                        target = np.clip(lead + rng.normal(0, 1.5, 2), [0.5, 0.5], [L - 0.5, W - 0.5])
                        v = target - ball.pos
                        ball.vel = v / max(np.linalg.norm(v), 1e-6) * spd
                        ball.kind, ball.kicker, ball.carrier, ball.kick_t, ball.kick_xy = "pass", car["pid"], None, t, ball.pos.copy()
                        ball.to, ball.target = r["pid"], target
        else:
            ball.pos = ball.pos + ball.vel * dt
            ball.vel = ball.vel * (1 - 0.35 * dt)                     # rolling resistance
            kicker = by_pid.get(ball.kicker)
            gx_goal = None
            if kicker is not None and ball.kind == "shot":
                gx_goal = L if kicker["d"] > 0 else 0.0
            # someone gets to the ball (the kicker only after 0.5 s); goalkeepers reach further for a shot
            claim = None
            for q in field:
                if q["pid"] == ball.kicker and t - ball.kick_t < 0.5:
                    continue
                spd_b = np.linalg.norm(ball.vel)
                if q["role"] == "GK" and ball.kind == "shot":
                    reach, vmax_ctrl = 1.6, 30.0
                elif ball.kind == "pass" and q["pid"] == ball.to:
                    reach, vmax_ctrl = 1.5, 20.0               # the intended receiver is ready for it
                elif ball.kind == "pass":
                    reach, vmax_ctrl = 1.0, 13.0               # an opponent cuts out only a slow or close pass
                else:
                    reach, vmax_ctrl = 1.0, 16.0
                if np.linalg.norm(q["pos"] - ball.pos) < reach and spd_b < vmax_ctrl:
                    if claim is None or np.linalg.norm(q["pos"] - ball.pos) < np.linalg.norm(claim["pos"] - ball.pos):
                        claim = q
            out = not (0 <= ball.pos[0] <= L and 0 <= ball.pos[1] <= W)
            if claim is not None:
                if kicker is not None and ball.kind == "pass":
                    log("pass", ball.kick_t, kicker, *ball.kick_xy, *ball.pos,
                        "complete" if claim["team"] == kicker["team"] else "intercepted", to=claim["pid"])
                elif kicker is not None and ball.kind == "shot":
                    log("shot", ball.kick_t, kicker, *ball.kick_xy, *ball.pos,
                        "saved" if claim["role"] == "GK" else "blocked", to=claim["pid"])
                elif kicker is not None and ball.kind == "loose":
                    pass
                give(claim, t)
            elif out:
                if kicker is not None and ball.kind == "shot":
                    goal = abs(ball.pos[1] - W / 2) < 3.66 and (ball.pos[0] < 0 or ball.pos[0] > L)
                    log("shot", ball.kick_t, kicker, *ball.kick_xy, *np.clip(ball.pos, [0, 0], [L, W]), "goal" if goal else "off target")
                    ball.pos = np.clip(ball.pos, [0, 0], [L, W])
                    ball.vel, ball.kind, ball.kicker = np.zeros(2), None, None
                    if goal:
                        conceding = "Team B" if kicker["team"] == "Team A" else "Team A"
                        ball.restart = (by_pid[kickoff[conceding]], np.array([L / 2, W / 2]))
                        ball.dead_until = t + 8.0
                    else:
                        gk = [q for q in field if q["role"] == "GK" and q["team"] != kicker["team"]][0]
                        ball.restart = (gk, np.array([5.5 if gk["d"] > 0 else L - 5.5, W / 2]))
                        ball.dead_until = t + 5.0
                else:
                    if kicker is not None and ball.kind == "pass":
                        log("pass", ball.kick_t, kicker, *ball.kick_xy, *np.clip(ball.pos, [0, 0], [L, W]), "out")
                    last = kicker["team"] if kicker is not None else "Team A"
                    opp = [q for q in field if q["team"] != last and q["role"] == "outfield"]
                    edge = np.clip(ball.pos, [1, 0.5], [L - 1, W - 0.5])
                    thrower = min(opp, key=lambda q: np.linalg.norm(q["pos"] - edge))
                    ball.pos = np.clip(ball.pos, [0, 0], [L, W])
                    ball.vel, ball.kind, ball.kicker = np.zeros(2), None, None
                    ball.restart = (thrower, edge)
                    ball.dead_until = t + 4.0
            elif np.linalg.norm(ball.vel) < 2.0 and ball.kind in ("pass", "shot"):
                if kicker is not None:
                    log(ball.kind, ball.kick_t, kicker, *ball.kick_xy, *ball.pos,
                        "loose" if ball.kind == "pass" else "off target")
                ball.kind = "loose"
        if k % sub == 0:
            tr = round(k * dt, 4)
            for p in players:
                prow.append({"t": tr, "pid": p["pid"], "team": p["team"], "role": p["role"],
                             "x": float(p["pos"][0]), "y": float(p["pos"][1])})
            brow.append({"t": tr, "x": float(np.clip(ball.pos[0], 0, L)), "y": float(np.clip(ball.pos[1], 0, W)),
                         "carrier": int(ball.carrier) if ball.carrier else -1, "speed": float(np.linalg.norm(ball.vel))})
    ev = pd.DataFrame(events, columns=["type", "t", "pid", "team", "x", "y", "ex", "ey", "outcome", "to_pid"])
    return pd.DataFrame(prow), pd.DataFrame(brow), ev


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
    import cv2
    spec = spec or PitchSpec()
    rng = np.random.default_rng(seed)
    w, h = size
    cal = _camera(spec, w, h)
    truth, ball, true_events = _simulate(spec, seconds, fps, rng)
    base = _grass(w, h, cal, rng)
    times = np.sort(truth["t"].unique())
    roles = truth.drop_duplicates("pid").set_index("pid")
    boxes = []
    for t in times:
        f = truth[truth["t"] == t].copy()
        bx = np.array([_box(cal, x, y) for x, y in f[["x", "y"]].to_numpy()])
        f["x1"], f["y1"], f["x2"], f["y2"] = bx.T
        f = f.sort_values("y2")                        # far players first, near players drawn on top
        boxes.append(f[["pid", "x1", "y1", "x2", "y2", "team"]].reset_index(drop=True))
    ball_at = {round(float(t), 6): (float(x), float(y)) for t, x, y in ball[["t", "x", "y"]].to_numpy()}

    def render(i: int) -> np.ndarray:
        frng = np.random.default_rng([seed, i])        # fixed per frame: the same frame always looks the same
        img = base.copy()
        for r in draw[i].itertuples():
            role = roles.loc[r.pid, "role"]
            shirt = GK_COLOURS[r.team] if role == "GK" else COLOURS[r.team]
            _draw_player(img, (r.x1, r.y1, r.x2, r.y2), shirt, frng)
        xy = ball_at.get(round(float(times[i]), 6))
        if xy is not None:
            u, v = cal.to_image([list(xy)])[0]
            bb = _box(cal, *xy)
            rad = max(2, int(round(abs(bb[3] - bb[1]) * 0.07)))
            cv2.circle(img, (int(u), int(v - rad)), rad, (250, 250, 250), -1, cv2.LINE_AA)
        return img

    frames = RenderedFrames(len(times), render)
    draw = boxes
    boxes = [b.drop(columns="team") for b in draw]
    # marked landmarks: true pixels plus a click error of about 2 px
    lm = landmarks(spec)
    names = ["Corner: near-left", "Corner: near-right", "Corner: far-right", "Corner: far-left",
             "Halfway line: near touchline", "Halfway line: far touchline"]
    marked = {n: tuple((cal.to_image([lm[n]])[0] + rng.normal(0, 2, 2)).round(1)) for n in names}
    return SyntheticMatch(frames, times, truth, cal, marked, spec, fps, boxes, ball, true_events)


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
                 merge_iou: float = 0.3, seed: int = 1, ball_miss: float = 0.3, ball_miss_feet: float = 0.55,
                 ball_false: float = 0.05):
        """ball_miss: chance the ball is missed when rolling free; ball_miss_feet: when a player has it (often hidden
        by legs); ball_false: false ball detections per frame. Set ball_miss=1 for no ball detections."""
        self.ball_miss, self.ball_miss_feet, self.ball_false = ball_miss, ball_miss_feet, ball_false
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
        cls = np.zeros(len(xy), int)
        if self.ball_miss < 1 and self.m.ball is not None:
            bt = self.m.ball.iloc[min(self.k - 1, len(self.m.ball) - 1)]
            at_feet = bt["carrier"] > 0
            if self.rng.random() > (self.ball_miss_feet if at_feet else self.ball_miss):
                bx = self._ball_box(bt["x"], bt["y"])
                xy = np.vstack([xy, bx[None]])
                cf = np.append(cf, self.rng.uniform(0.25, 0.7))
                cls = np.append(cls, 32)
            if self.rng.random() < self.ball_false:        # a white sock, a line marking or a cone
                x, y = self.rng.uniform(0, self.m.spec.length), self.rng.uniform(0, self.m.spec.width)
                xy = np.vstack([xy, self._ball_box(x, y)[None]])
                cf = np.append(cf, self.rng.uniform(0.2, 0.4))
                cls = np.append(cls, 32)
        return [_Result(_Boxes(xy, cf, cls))]

    def _ball_box(self, x, y):
        u, v = self.m.cal_true.to_image([[x, y]])[0]
        b = _box(self.m.cal_true, x, y)
        r = max(2.0, abs(b[3] - b[1]) * 0.07)
        j = self.rng.normal(0, 1.0, 2)
        return np.array([u - r + j[0], v - 2 * r + j[1], u + r + j[0], v + j[1]])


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
