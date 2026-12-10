"""Shared signal-processing primitives used by both device-side summaries and analytics.

Keeping these in utils (not analytics) lets the simulator produce device-style daily
summaries with exactly the same definitions the analytics layer uses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KMH = 3.6


def band_edges_ms(preset: dict, player_max_speed_ms: float | None = None) -> dict[str, tuple[float, float]]:
    """Return {band: (lo_ms, hi_ms)} for a thresholds preset.

    absolute presets are in km/h; relative presets are % of the player's profile max speed.
    """
    out = {}
    for band, (lo, hi) in preset["bands"].items():
        if preset["mode"] == "absolute":
            out[band] = (lo / KMH, hi / KMH)
        else:
            vmax = player_max_speed_ms or 9.0
            out[band] = (lo / 100.0 * vmax, hi / 100.0 * vmax)
    return out


def assign_bands(speed: np.ndarray, edges: dict[str, tuple[float, float]]) -> np.ndarray:
    """Label each speed sample with its band (lower edge inclusive)."""
    labels = np.empty(speed.shape, dtype=object)
    labels[:] = list(edges.keys())[0]
    for band, (lo, _hi) in edges.items():
        labels[speed >= lo] = band
    return labels


def runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end (exclusive) index pairs of consecutive True runs."""
    m = np.asarray(mask, dtype=int)
    idx = np.flatnonzero(np.diff(np.concatenate([[0], m, [0]])))
    return list(zip(idx[0::2].tolist(), idx[1::2].tolist()))


def count_efforts(speed: np.ndarray, threshold_ms: float, dt: float = 1.0, min_dwell_s: float = 1.0,
                  merge_gap_s: float = 1.0) -> list[tuple[int, int]]:
    """Efforts = runs with speed >= threshold lasting >= min_dwell_s; gaps < merge_gap_s are merged.

    Returns list of (start_idx, end_idx_exclusive).
    """
    runs = runs_of(np.asarray(speed) >= threshold_ms)
    merged: list[list[int]] = []
    for s, e in runs:
        if merged and (s - merged[-1][1]) * dt < merge_gap_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if (e - s) * dt >= min_dwell_s]


def count_accel_events(accel: np.ndarray, threshold_ms2: float = 3.0, min_duration_s: float = 0.5,
                       dt: float = 1.0) -> tuple[int, int]:
    """(accel_count, decel_count): runs with a >= +thr or a <= -thr lasting >= min_duration_s.

    With 1 Hz samples one sample represents 1 s, so any single sample satisfies a 0.5 s minimum.
    """
    a = np.asarray(accel, dtype=float)
    acc = [r for r in runs_of(a >= threshold_ms2) if (r[1] - r[0]) * dt >= min_duration_s]
    dec = [r for r in runs_of(a <= -threshold_ms2) if (r[1] - r[0]) * dt >= min_duration_s]
    return len(acc), len(dec)


def summarize_player_session(gps: pd.DataFrame, imu: pd.DataFrame | None, thresholds: dict,
                             preset_name: str = "absolute_default", player_max_speed_ms: float | None = None) -> dict:
    """Device-style session summary for one player (gps rows for one player and session, sorted by t)."""
    preset = thresholds["presets"][preset_name]
    edges = band_edges_ms(preset, player_max_speed_ms)
    sp = gps["speed_ms"].to_numpy(float)
    dist = gps["dist_m"].to_numpy(float)
    bands = assign_bands(sp, edges)
    acc, dec = 0, 0
    for _, g in gps.groupby("period", sort=True):
        a, d = count_accel_events(g["accel_ms2"].to_numpy(float), thresholds["accel_events"]["threshold_ms2"],
                                  thresholds["accel_events"]["min_duration_s"])
        acc += a
        dec += d
    return {
        "total_dist": float(dist.sum()),
        "hsr_dist": float(dist[bands == "hsr"].sum()),
        "sprint_dist": float(dist[bands == "sprint"].sum()),
        "accel_count": int(acc),
        "decel_count": int(dec),
        "max_speed_ms": float(sp.max()) if sp.size else 0.0,
        "player_load": float(imu["player_load_inc"].sum()) if imu is not None and len(imu) else 0.0,
        "duration_min": float(len(gps) / 60.0),
    }


def _cv(v: pd.Series | np.ndarray) -> float:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 3 or np.mean(v) == 0:
        return float("nan")
    return float(np.std(v, ddof=1) / abs(np.mean(v)))


def aggregate_biomech(ev: pd.DataFrame) -> dict:
    """Session aggregates of biomechanical event features (definitions in METHODOLOGY.md section 3)."""
    ad = ev[ev["type"].isin(["accel", "decel"])]
    de = ev[ev["type"] == "decel"]
    sym = ev[ev["type"].isin(["accel", "decel", "sprint", "cod"])]
    cod = ev[ev["type"] == "cod"]
    land = ev[ev["type"] == "landing"]
    ang = ad["trunk_ang_vel_dps"].to_numpy(float)
    ret = (cod["cod_exit_speed"] / cod["cod_entry_speed"]).to_numpy(float) if len(cod) else np.array([])
    return {
        "n_events": int(len(ev)),
        "trunk_pitch_mean_deg": float(ad["trunk_pitch_deg"].mean()) if len(ad) else float("nan"),
        "trunk_angvel_rms_dps": float(np.sqrt(np.mean(ang ** 2))) if ang.size else float("nan"),
        "decel_peak_cv": _cv(de["decel_peak_ms2"]),
        "decel_pitch_cv": _cv(de["trunk_pitch_deg"]),
        "asymmetry_mean_pct": float(sym["lr_asymmetry_pct"].mean()) if len(sym) else float("nan"),
        "cod_retention_mean": float(np.nanmean(ret)) if ret.size else float("nan"),
        "cod_angvel_mean_dps": float(cod["cod_yaw_rate_dps"].mean()) if len(cod) else float("nan"),
        "landing_impact_cv": _cv(land["landing_impact_g"]),
        "ground_contact_cv": _cv(land["ground_contact_proxy"]),
    }


def fill_short_gaps(df: pd.DataFrame, cols: tuple[str, ...] = ("x", "y", "speed_ms", "accel_ms2"),
                    max_gap_s: float = 3.0, key: tuple[str, ...] = ("session_id", "player_id")) -> tuple[pd.DataFrame, int]:
    """Linearly interpolate NaN gaps <= max_gap_s per player-session; returns (df, n_long_gaps_flagged)."""
    if not df[list(cols)].isna().any().any():
        return df, 0
    out = df.copy()
    long_gaps = 0
    for _, idx in out.groupby(list(key), sort=False, observed=True).groups.items():
        sub = out.loc[idx, list(cols)]
        for c in cols:
            s = sub[c]
            if not s.isna().any():
                continue
            na = s.isna().to_numpy()
            for a, b in runs_of(na):
                if (b - a) > max_gap_s:
                    long_gaps += 1
            out.loc[idx, c] = s.interpolate(limit=int(max_gap_s), limit_area="inside").to_numpy()
    return out, long_gaps
