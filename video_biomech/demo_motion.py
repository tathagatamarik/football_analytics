"""Synthetic stick-figure pose sequences for the demo mode (no video, no model needed).

Two forward-kinematics views:
- side(): sagittal plane, the athlete moves toward image right (knee / hip / elbow flexion, trunk lean).
- front(): the athlete faces (or has the back to) the camera (knee alignment, trunk rotation from segment widths).
Segment lengths are standard fractions of stature. Output is a pose table in pixels (same format as pose.py).
Demo sequences are SIMULATED and labelled as such on the page.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from video_biomech.pose import KEYPOINTS, PoseResult, columns

TRUNK, HEAD, THIGH, SHANK, UPPER, FORE, ANKLE_H = 0.30, 0.13, 0.245, 0.246, 0.186, 0.146, 0.039
SH_HALF, HIP_HALF = 0.13, 0.085
W, H_IMG, SCALE = 1280, 720, 330.0  # canvas size and pixels per stature


def _u(deg):
    r = np.radians(deg)
    return np.sin(r), np.cos(r)


def side(t: np.ndarray, p: dict, x0: float = 0.0, speed: float = 0.0) -> pd.DataFrame:
    """Sagittal FK. p holds arrays (len t) in degrees: lean, hip_l, knee_l, hip_r, knee_r, sh_l, el_l, sh_r, el_r,
    and optional 'lift' (extra pelvis height, stature units). Hip angles: thigh from downward vertical, + = forward.
    Shoulder angles: upper arm from hanging, + = forward / up (180 = overhead). Elbow flexion bends the forearm up."""
    n = len(t)
    out = {}
    lean = p["lean"]
    pts = {}
    pelvis = np.zeros((n, 2))
    legs = {}
    for s in ("l", "r"):
        th = p[f"hip_{s}"]
        sx, sy = _u(th)
        knee = np.column_stack([THIGH * sx, -THIGH * sy])
        kx, ky = _u(th - p[f"knee_{s}"])
        ankle = knee + np.column_stack([SHANK * kx, -SHANK * ky])
        legs[s] = (knee, ankle)
    lowest = np.minimum(legs["l"][1][:, 1], legs["r"][1][:, 1])
    pelvis[:, 0] = x0 + speed * (t - t[0])
    pelvis[:, 1] = ANKLE_H - lowest + p.get("lift", np.zeros(n))
    lx, ly = _u(lean)
    sh = pelvis + np.column_stack([TRUNK * lx, TRUNK * ly])
    hx, hy = _u(lean + 12)
    nose = sh + np.column_stack([HEAD * hx, HEAD * hy])
    depth = 0.015  # small left / right offset so the two sides are distinguishable
    for s, off in (("l", -depth), ("r", depth)):
        pts[f"{s}_hip"] = pelvis + [off, 0]
        pts[f"{s}_knee"] = pelvis + legs[s][0] + [off, 0]
        pts[f"{s}_ankle"] = pelvis + legs[s][1] + [off, 0]
        a = p[f"sh_{s}"] + lean
        ax, ay = _u(a)
        elbow = sh + np.column_stack([UPPER * ax, -UPPER * ay])
        fx, fy = _u(a + p[f"el_{s}"])
        pts[f"{s}_shoulder"] = sh + [off, 0]
        pts[f"{s}_elbow"] = elbow + [off, 0]
        pts[f"{s}_wrist"] = elbow + np.column_stack([FORE * fx, -FORE * fy]) + [off, 0]
    pts["nose"] = nose
    for k in ("l_eye", "r_eye", "l_ear", "r_ear"):
        pts[k] = nose + [-0.01 if k.endswith("ear") else 0.005, 0.01]
    return _to_table(t, pts)


def front(t: np.ndarray, p: dict) -> pd.DataFrame:
    """Frontal FK (athlete faces the camera; their left side is on image right). p arrays: knee_l, knee_r (flexion,
    deg), inward_l, inward_r (knee shift toward midline, stature units), rot_sh, rot_hip (axial rotation, deg),
    abd_l, abd_r (arm abduction, deg), lift (pelvis lift), optional wrist_r_x / wrist_r_y overrides (stature units)."""
    n = len(t)
    pts = {}
    lift = p.get("lift", np.zeros(n))
    rsh, rhip = np.radians(p.get("rot_sh", np.zeros(n))), np.radians(p.get("rot_hip", np.zeros(n)))
    legs_h = {s: (THIGH + SHANK) * np.cos(np.radians(p[f"knee_{s}"]) / 2) for s in ("l", "r")}
    hip_y = ANKLE_H + np.minimum(legs_h["l"], legs_h["r"]) + lift
    sh_y = hip_y + TRUNK
    for s, sign in (("l", 1), ("r", -1)):
        hx = sign * HIP_HALF * np.cos(rhip)
        ankle_x = np.full(n, sign * 0.09)
        ankle_y = hip_y - legs_h[s]
        knee_x = (hx + ankle_x) / 2 - sign * p.get(f"inward_{s}", np.zeros(n))
        knee_y = hip_y - THIGH * np.cos(np.radians(p[f"knee_{s}"]) / 2)
        pts[f"{s}_hip"] = np.column_stack([hx, hip_y])
        pts[f"{s}_knee"] = np.column_stack([knee_x, knee_y])
        pts[f"{s}_ankle"] = np.column_stack([ankle_x, ankle_y])
        sx = sign * SH_HALF * np.cos(rsh)
        pts[f"{s}_shoulder"] = np.column_stack([sx, sh_y])
        ab = np.radians(p.get(f"abd_{s}", np.full(n, 12.0)))
        ex, ey = sx + sign * UPPER * np.sin(ab), sh_y - UPPER * np.cos(ab)
        pts[f"{s}_elbow"] = np.column_stack([ex, ey])
        pts[f"{s}_wrist"] = np.column_stack([ex + sign * FORE * np.sin(ab), ey - FORE * np.cos(ab)])
    if "wrist_r_x" in p:
        sh = pts["r_shoulder"]
        wr = np.column_stack([p["wrist_r_x"], p["wrist_r_y"]])
        pts["r_wrist"] = wr
        pts["r_elbow"] = sh + (wr - sh) * 0.55 + [0, -0.02]
    pts["nose"] = np.column_stack([np.zeros(n), sh_y + HEAD])
    for k, dx in (("l_eye", 0.02), ("r_eye", -0.02), ("l_ear", 0.045), ("r_ear", -0.045)):
        pts[k] = pts["nose"] + [dx, 0.015]
    return _to_table(t, pts)


def _to_table(t: np.ndarray, pts: dict, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = {"t": t, "frame": np.arange(len(t))}
    cx = W / 2 - SCALE * np.nanmean(pts["l_hip"][:, 0]) if np.ptp(pts["l_hip"][:, 0]) < 0.3 else W * 0.25
    for k in KEYPOINTS:
        xy = pts[k]
        rows[f"{k}_x"] = cx + xy[:, 0] * SCALE + rng.normal(0, 1.2, len(t))
        rows[f"{k}_y"] = H_IMG - 40 - xy[:, 1] * SCALE + rng.normal(0, 1.2, len(t))
        rows[f"{k}_c"] = np.clip(rng.normal(0.9, 0.04, len(t)), 0, 1)
    return pd.DataFrame(rows, columns=columns())


def as_result(table: pd.DataFrame, fps: float) -> PoseResult:
    return PoseResult(table, fps, W, H_IMG, len(table), len(table), "demo")


def ramp(t: np.ndarray, knots: list[tuple[float, float]]) -> np.ndarray:
    """Smooth piecewise curve through (time, value) knots (cosine easing between knots)."""
    ts, vs = zip(*knots)
    out = np.empty_like(t, dtype=float)
    for i, x in enumerate(t):
        if x <= ts[0]:
            out[i] = vs[0]
            continue
        if x >= ts[-1]:
            out[i] = vs[-1]
            continue
        j = int(np.searchsorted(ts, x)) - 1
        u = (x - ts[j]) / (ts[j + 1] - ts[j])
        out[i] = vs[j] + (vs[j + 1] - vs[j]) * (1 - np.cos(np.pi * u)) / 2
    return out
