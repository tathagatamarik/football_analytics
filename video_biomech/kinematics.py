"""Joint angles and segment kinematics from a 2D pose table.

All angles are 2D projections in the image plane, so they depend on camera position. A side-on camera gives
sagittal-plane angles (knee, hip, elbow flexion; trunk lean); a front or behind camera gives frontal-plane measures
(knee alignment, shoulder and hip line rotation). Every metric built on these carries that caveat.

Conventions
- Flexion angles: 0 deg = fully straight, larger = more bent.
- Heights: "body heights" (BH) above the ground line, so results do not depend on the camera distance. If the athlete's
  stature is known, BH converts to metres.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from video_biomech.pose import KEYPOINTS

MIN_CONF = 0.3


def clean(table: pd.DataFrame, fps: float, min_conf: float = MIN_CONF, max_gap_s: float = 0.15) -> pd.DataFrame:
    """Drop low-confidence keypoints, fill short gaps, and smooth (Savitzky-Golay, about 0.2 s window)."""
    df = table.copy()
    limit = max(1, int(round(max_gap_s * fps)))
    win = max(5, int(round(0.2 * fps)) | 1)
    for k in KEYPOINTS:
        bad = df[f"{k}_c"] < min_conf
        for ax in ("x", "y"):
            c = f"{k}_{ax}"
            s = df[c].mask(bad).interpolate(limit=limit, limit_area="inside")
            ok = s.notna().to_numpy()
            if ok.sum() > win:
                v = s.to_numpy().copy()
                v[ok] = savgol_filter(v[ok], min(win, ok.sum() - (1 - ok.sum() % 2)), 2)
                s = pd.Series(v, index=s.index)
            df[c] = s
    return df


def _pt(df: pd.DataFrame, k: str) -> np.ndarray:
    return df[[f"{k}_x", f"{k}_y"]].to_numpy(dtype=float)


def _mid(df: pd.DataFrame, a: str, b: str) -> np.ndarray:
    return (_pt(df, a) + _pt(df, b)) / 2


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Inner angle at b (deg) between segments b->a and b->c."""
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    cos = np.einsum("ij,ij->i", v1, v2) / np.where(n == 0, np.nan, n)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def line_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Orientation of the line a->b in the image (deg, -180..180, y up)."""
    d = b - a
    return np.degrees(np.arctan2(-d[:, 1], d[:, 0]))


def wrap180(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x) + 180) % 360 - 180


def body_height_px(df: pd.DataFrame) -> float:
    """Stature estimate in pixels: robust nose-to-ankle distance plus about 7 % for the top of the head."""
    d = np.linalg.norm(_pt(df, "nose") - _mid(df, "l_ankle", "r_ankle"), axis=1)
    d = d[np.isfinite(d)]
    return float(np.percentile(d, 90) * 1.07) if len(d) else float("nan")


def compute(table: pd.DataFrame, fps: float, stature_m: float | None = None) -> pd.DataFrame:
    """Per-frame kinematics. Returns a DataFrame aligned with `table` (same rows)."""
    df = clean(table, fps)
    out = pd.DataFrame({"t": df["t"].to_numpy(), "frame": df["frame"].to_numpy()})
    for s in ("l", "r"):
        sh, el, wr, hp, kn, an = (_pt(df, f"{s}_{k}") for k in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"))
        out[f"knee_flex_{s}"] = 180 - joint_angle(hp, kn, an)
        out[f"hip_flex_{s}"] = 180 - joint_angle(sh, hp, kn)
        out[f"elbow_flex_{s}"] = 180 - joint_angle(sh, el, wr)
        out[f"shoulder_elev_{s}"] = joint_angle(hp, sh, el)
        d = kn - hp  # thigh angle from the downward vertical, independent of trunk lean (0 = hanging)
        out[f"thigh_lift_{s}"] = np.degrees(np.arctan2(np.abs(d[:, 0]), d[:, 1]))
    mid_sh, mid_hp = _mid(df, "l_shoulder", "r_shoulder"), _mid(df, "l_hip", "r_hip")
    trunk = mid_sh - mid_hp
    out["trunk_lean"] = np.degrees(np.arctan2(np.abs(trunk[:, 0]), -trunk[:, 1]))  # 0 = upright
    out["trunk_lean_signed"] = np.degrees(np.arctan2(trunk[:, 0], -trunk[:, 1]))  # + = leaning toward image right
    out["shoulder_line"] = line_angle(_pt(df, "l_shoulder"), _pt(df, "r_shoulder"))
    out["hip_line"] = line_angle(_pt(df, "l_hip"), _pt(df, "r_hip"))
    bh = body_height_px(df)
    # Axial rotation from a front / behind camera: a segment turned by angle a shows cos(a) of its full width.
    # Magnitude only (direction is ambiguous in 2D); full width = 95th percentile over the clip.
    for seg, (a, b) in {"shoulder": ("l_shoulder", "r_shoulder"), "hip": ("l_hip", "r_hip")}.items():
        w = np.abs(df[f"{a}_x"] - df[f"{b}_x"]).to_numpy()
        wmax = np.nanpercentile(w, 95) if np.isfinite(w).any() else np.nan
        out[f"{seg}_rot"] = np.degrees(np.arccos(np.clip(w / wmax, 0, 1)))
    out["shoulder_hip_sep"] = np.abs(out["shoulder_rot"] - out["hip_rot"])

    ank_y = np.nanmax(np.column_stack([df["l_ankle_y"], df["r_ankle_y"]]), axis=1)
    ground = np.nanpercentile(ank_y, 90) if np.isfinite(ank_y).any() else np.nan
    out.attrs.update(body_height_px=bh, ground_y=ground, fps=fps, stature_m=stature_m)
    for k in ("l_wrist", "r_wrist", "l_ankle", "r_ankle", "nose"):
        out[f"{k}_h"] = (ground - df[f"{k}_y"].to_numpy()) / bh
    out["hip_h"] = (ground - mid_hp[:, 1]) / bh
    out["hip_x"] = mid_hp[:, 0] / bh
    dt = np.gradient(out["t"].to_numpy()) if len(out) > 1 else np.ones(len(out))
    dt = np.where(dt <= 0, np.nan, dt)
    for k in ("l_wrist", "r_wrist", "l_ankle", "r_ankle"):
        p = _pt(df, k) / bh
        v = np.linalg.norm(np.gradient(p, axis=0), axis=1) / dt if len(p) > 1 else np.zeros(len(p))
        out[f"{k}_speed_bh"] = v
        if stature_m:
            out[f"{k}_speed_ms"] = v * stature_m
    for s in ("l", "r"):
        out[f"knee_angvel_{s}"] = np.gradient(out[f"knee_flex_{s}"].to_numpy()) / dt if len(out) > 1 else 0.0
    # frontal-plane knee alignment: signed distance of the knee from the hip-ankle line, in body heights.
    # Positive = knee toward the body midline (inward) when the athlete faces the camera.
    mid_x = mid_hp[:, 0]
    for s in ("l", "r"):
        hp, kn, an = _pt(df, f"{s}_hip"), _pt(df, f"{s}_knee"), _pt(df, f"{s}_ankle")
        frac = np.clip((kn[:, 1] - hp[:, 1]) / np.where(an[:, 1] - hp[:, 1] == 0, np.nan, an[:, 1] - hp[:, 1]), 0, 1)
        line_x = hp[:, 0] + frac * (an[:, 0] - hp[:, 0])
        inward = np.sign(mid_x - line_x) * (kn[:, 0] - line_x)
        out[f"knee_inward_{s}"] = inward / bh
    out["mean_conf"] = table[[f"{k}_c" for k in KEYPOINTS]].mean(axis=1).to_numpy()
    return out


def conf_at(table: pd.DataFrame, i: int, joints: list[str]) -> float:
    """Mean keypoint confidence of the listed joints at row i (0-1)."""
    if i is None or i < 0 or i >= len(table):
        return 0.0
    return float(np.nanmean([table.iloc[i][f"{k}_c"] for k in joints]))


def asymmetry_pct(left: float, right: float) -> float:
    m = (abs(left) + abs(right)) / 2
    return float(abs(left - right) / m * 100) if m else float("nan")


def nan_argmax(x) -> int | None:
    x = np.asarray(x, dtype=float)
    return None if not np.isfinite(x).any() else int(np.nanargmax(x))


def nan_argmin(x) -> int | None:
    x = np.asarray(x, dtype=float)
    return None if not np.isfinite(x).any() else int(np.nanargmin(x))
