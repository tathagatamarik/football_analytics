"""Expected goals (xG) and expected threat (xT), fitted on StatsBomb open data and applied to video events.

Both models are fitted by tools/fit_expected_models.py and stored as small JSON files in config/expected_models/. Only the
coefficients and the grid are stored, not the event data.

xG: the chance that a shot is scored, from what a single camera can measure: distance to the goal centre, the angle
the goal mouth makes at the shot location, the number of opponents (goalkeeper excluded) inside the triangle between
the ball and the posts, and the distance to the nearest opponent. It is fitted on open-play shots with the foot;
headers cannot be told apart on video, so a headed chance gets a foot-shot value (too high). Penalties get the
penalty conversion rate of the training data.

xT: the chance that the team scores within its next few actions with the ball in a given zone (Singh's expected
threat, a 16 x 12 grid). A pass or carry is worth xT(end) - xT(start).

StatsBomb open data: https://github.com/statsbomb/open-data (free for non-commercial use, with attribution).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from config.settings import ROOT

MODEL_DIR = ROOT / "config" / "expected_models"
GOAL_W = 7.32
LEN, WID = 105.0, 68.0
ATTRIBUTION = "Models fitted on StatsBomb open data (github.com/statsbomb/open-data)."


# ---------- geometry ----------

def shot_geometry(x, y):
    """Distance (m) to the goal centre and goal-mouth angle (rad), for shots attacking x = 105 on 105 x 68."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    dx = LEN - x
    dist = np.hypot(dx, y - WID / 2)
    a1 = np.arctan2(WID / 2 + GOAL_W / 2 - y, dx)
    a2 = np.arctan2(WID / 2 - GOAL_W / 2 - y, dx)
    ang = np.abs(a1 - a2)
    return dist, ang


def _in_triangle(px, py, ax, ay, bx, by, cx, cy):
    def s(x1, y1, x2, y2, x3, y3):
        return (x1 - x3) * (y2 - y3) - (x2 - x3) * (y1 - y3)
    d1, d2, d3 = s(px, py, ax, ay, bx, by), s(px, py, bx, by, cx, cy), s(px, py, cx, cy, ax, ay)
    neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(neg & pos)


def defenders(x: float, y: float, opp_xy: np.ndarray) -> tuple[int, float]:
    """(opponents in the shooting triangle, distance to the nearest opponent capped at 10 m). opp_xy excludes the
    shooting team's goalkeeper-free set: pass outfield opponents only."""
    if opp_xy is None or len(opp_xy) == 0:
        return 0, 10.0
    o = np.asarray(opp_xy, float)
    inside = _in_triangle(o[:, 0], o[:, 1], x, y, LEN, WID / 2 - GOAL_W / 2, LEN, WID / 2 + GOAL_W / 2)
    near = float(np.min(np.hypot(o[:, 0] - x, o[:, 1] - y)))
    return int(inside.sum()), min(near, 10.0)


def xg_features(dist, ang, n_cone, near_m):
    dist, ang = np.asarray(dist, float), np.asarray(ang, float)
    n_cone, near_m = np.asarray(n_cone, float), np.asarray(near_m, float)
    return np.column_stack([np.log1p(dist), ang, dist, np.minimum(n_cone, 4), near_m, ang * np.minimum(n_cone, 4)])


XG_FEATURES = ["log(1+distance)", "angle", "distance", "opponents in triangle (max 4)", "nearest opponent (m, max 10)",
               "angle x opponents in triangle"]


# ---------- stored models ----------

@lru_cache(maxsize=4)
def _load(name: str) -> dict | None:
    p = MODEL_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def xg_model() -> dict | None:
    return _load("xg_model.json")


def xt_model() -> dict | None:
    return _load("xt_grid.json")


def predict_xg(x, y, n_cone=0, near_m=10.0, penalty=False) -> np.ndarray:
    """xG for shots at (x, y) on 105 x 68, attacking x = 105. Falls back to a distance-and-angle formula (labelled
    in the app) when the fitted model file is missing."""
    m = xg_model()
    shape = np.broadcast(np.asarray(x), np.asarray(y)).shape
    dist, ang = shot_geometry(np.atleast_1d(x).ravel(), np.atleast_1d(y).ravel())
    if m is None:
        z = -1.0 - 0.11 * dist + 1.3 * ang
        p = 1 / (1 + np.exp(-z))
    else:
        f = xg_features(dist, ang, np.broadcast_to(np.atleast_1d(n_cone).ravel(), dist.shape),
                        np.broadcast_to(np.atleast_1d(near_m).ravel(), dist.shape))
        z = (f - np.array(m["mean"])) / np.array(m["scale"]) @ np.array(m["coef"]) + m["intercept"]
        p = 1 / (1 + np.exp(-z))
    if np.any(penalty):
        pen = (m or {}).get("penalty_xg", 0.76)
        p = np.where(np.atleast_1d(penalty).ravel(), pen, p)
    return p.reshape(shape)


def xt_value(x, y) -> np.ndarray:
    """Expected threat at (x, y) on 105 x 68, attacking x = 105. Zero everywhere if the grid file is missing."""
    m = xt_model()
    x, y = np.asarray(x, float), np.asarray(y, float)
    if m is None:
        return np.zeros(np.broadcast(x, y).shape)
    g = np.array(m["grid"])                          # rows: y bins (ny), cols: x bins (nx)
    ny, nx = g.shape
    i = np.clip((x / LEN * nx).astype(int), 0, nx - 1)
    j = np.clip((y / WID * ny).astype(int), 0, ny - 1)
    return g[j, i]


def models_available() -> dict:
    return {"xg": xg_model() is not None, "xt": xt_model() is not None}


# ---------- fitting (used by tools/fit_expected_models.py) ----------

def fit_xt(moves_x, moves_y, moves_ex, moves_ey, moves_ok, shots_x, shots_y, goals, nx: int = 16, ny: int = 12,
           iters: int = 50) -> np.ndarray:
    """Singh's expected threat. Moves are passes and carries (ok = kept by the team); shots with goal flags."""
    def cell(x, y):
        i = np.clip((np.asarray(x) / LEN * nx).astype(int), 0, nx - 1)
        j = np.clip((np.asarray(y) / WID * ny).astype(int), 0, ny - 1)
        return j * nx + i
    nz = nx * ny
    c_mv, c_sh = cell(moves_x, moves_y), cell(shots_x, shots_y)
    n_mv = np.bincount(c_mv, minlength=nz).astype(float)
    n_sh = np.bincount(c_sh, minlength=nz).astype(float)
    n_g = np.bincount(c_sh, weights=np.asarray(goals, float), minlength=nz)
    tot = n_mv + n_sh
    s = np.divide(n_sh, tot, out=np.zeros(nz), where=tot > 0)
    mv = np.divide(n_mv, tot, out=np.zeros(nz), where=tot > 0)
    g = np.divide(n_g, n_sh, out=np.zeros(nz), where=n_sh > 0)
    ok = np.asarray(moves_ok, bool)
    T = np.zeros((nz, nz))
    np.add.at(T, (c_mv[ok], cell(np.asarray(moves_ex)[ok], np.asarray(moves_ey)[ok])), 1.0)
    T = np.divide(T, n_mv[:, None], out=np.zeros_like(T), where=n_mv[:, None] > 0)
    xt = np.zeros(nz)
    for _ in range(iters):
        xt = s * g + mv * (T @ xt)
    return xt.reshape(ny, nx)
