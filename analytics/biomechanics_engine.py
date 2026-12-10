"""Module 3 - biomechanics scorecard from trunk-IMU event features (simulated indicators).

Score mapping: piecewise linear, 100 at the 'good' reference value, 0 at 'poor', clipped;
dimension score = mean of its feature scores (config/scoring.yaml).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from core.schema import Provenance
from utils.helpers import piecewise_score
from utils.preprocessing import aggregate_biomech

EST = Provenance.ALGORITHMIC_ESTIMATE.value
FEATURE_COLS = ("trunk_pitch_deg", "trunk_ang_vel_dps", "lr_asymmetry_pct", "decel_peak_ms2", "landing_impact_g",
                "ground_contact_proxy", "cod_yaw_rate_dps", "stride_cv_pct")
MULTI_SEGMENT_COLS = ("ms_knee_flexion_landing_deg", "ms_shank_peak_angvel_dps")


def score_dimension(features: dict, dim_cfg: dict) -> dict:
    """Score one dimension. Returns {score, contributions: [{feature, value, good, poor, score}]}."""
    contrib = []
    for feat, band in dim_cfg["features"].items():
        val = features.get(feat, np.nan)
        val = float(val) if val is not None else np.nan
        contrib.append({"feature": feat, "value": val, "good": band["good"], "poor": band["poor"],
                        "score": piecewise_score(val, band["good"], band["poor"])})
    scores = [c["score"] for c in contrib if np.isfinite(c["score"])]
    return {"score": float(np.mean(scores)) if scores else np.nan, "contributions": contrib}


def score_all(features: dict, scoring: dict) -> dict[str, dict]:
    return {dim: score_dimension(features, cfg) for dim, cfg in scoring["biomech_dimensions"].items()}


def window_aggregate(biomech_daily: pd.DataFrame, player_id: str, day_from: int, day_to: int) -> dict:
    """Mean of session aggregates for one player over [day_from, day_to] (day indices)."""
    d = biomech_daily[(biomech_daily["player_id"].astype(str) == player_id) &
                      (biomech_daily["day_index"] >= day_from) & (biomech_daily["day_index"] <= day_to)]
    cols = [c for c in d.columns if c.endswith(("_deg", "_dps", "_cv", "_pct", "_mean"))]
    return {c: float(d[c].mean()) for c in cols} if len(d) else {}


def scorecard_table(biomech_daily: pd.DataFrame, players: pd.DataFrame, scoring: dict,
                    day_from: int = -6, day_to: int = 0) -> pd.DataFrame:
    """Scores for every player using the 7-day window of session aggregates (robust to few events)."""
    rows = []
    for pid in players["player_id"].astype(str):
        feats = window_aggregate(biomech_daily, pid, day_from, day_to)
        if not feats:
            continue
        sc = score_all(feats, scoring)
        row = {"player_id": pid, **{dim: v["score"] for dim, v in sc.items()}}
        row["overall"] = float(np.nanmean([v["score"] for v in sc.values()]))
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.merge(players[["player_id", "team_id", "position"]].astype({"player_id": str}), on="player_id")
        out["provenance"] = EST
    return out


def score_trend(biomech_daily: pd.DataFrame, player_id: str, scoring: dict) -> pd.DataFrame:
    """Per-session dimension scores for one player (chronological)."""
    d = biomech_daily[biomech_daily["player_id"].astype(str) == player_id].sort_values("day_index")
    rows = []
    for r in d.to_dict("records"):
        sc = score_all(r, scoring)
        rows.append({"day_index": r["day_index"], "date": r["date"], "session_id": r["session_id"],
                     **{dim: v["score"] for dim, v in sc.items()}})
    return pd.DataFrame(rows)


def session_scores(biomech_features: pd.DataFrame, session_id: str, player_id: str, scoring: dict) -> dict:
    """Dimension scores from one session's event features (may be NaN where events are too few)."""
    ev = biomech_features[(biomech_features["session_id"].astype(str) == session_id) &
                          (biomech_features["player_id"].astype(str) == player_id)]
    return score_all(aggregate_biomech(ev), scoring) if len(ev) else {}


def fatigue_comparison(biomech_features: pd.DataFrame, session_id: str, window_s: float,
                       player_id: str | None = None) -> pd.DataFrame:
    """First-window vs last-window feature distributions within a session.

    Reports means, difference (last - first) and a two-sided Mann-Whitney U p-value (descriptive only).
    """
    ev = biomech_features[biomech_features["session_id"].astype(str) == session_id]
    if player_id:
        ev = ev[ev["player_id"].astype(str) == player_id]
    if ev.empty:
        return pd.DataFrame()
    t_end = ev["t"].max()
    first = ev[ev["t"] <= window_s]
    last = ev[ev["t"] >= t_end - window_s]
    rows = []
    for c in FEATURE_COLS:
        a, b = first[c].dropna().to_numpy(), last[c].dropna().to_numpy()
        if a.size < 3 or b.size < 3:
            continue
        p = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
        rows.append({"feature": c, "first_mean": a.mean(), "last_mean": b.mean(), "change": b.mean() - a.mean(),
                     "change_pct": (b.mean() - a.mean()) / abs(a.mean()) * 100 if a.mean() else np.nan,
                     "n_first": a.size, "n_last": b.size, "mwu_p": p})
    return pd.DataFrame(rows)


def baseline_comparison(biomech_daily: pd.DataFrame, player_id: str) -> pd.DataFrame:
    """Current 7-day mean vs the prior 28-day mean and SD for each session aggregate."""
    cur = window_aggregate(biomech_daily, player_id, -6, 0)
    d = biomech_daily[(biomech_daily["player_id"].astype(str) == player_id) &
                      (biomech_daily["day_index"] >= -34) & (biomech_daily["day_index"] <= -7)]
    rows = []
    for k, v in cur.items():
        if k not in d.columns:
            continue
        m, s = d[k].mean(), d[k].std(ddof=1)
        rows.append({"feature": k, "current_7d": v, "baseline_28d_mean": m, "baseline_28d_sd": s,
                     "z": (v - m) / s if s and np.isfinite(s) and s > 0 else np.nan})
    return pd.DataFrame(rows)


def features_from_window(win: pd.DataFrame, ev_type: str) -> dict:
    """Re-extract embedded features from a 100 Hz IMU window (used for consistency checks and the viewer)."""
    t = win["t_rel"].to_numpy(float)
    out = {"trunk_pitch_deg": float(win["pitch"].max() - win["pitch"].iloc[0]),
           "trunk_ang_vel_dps": float(np.abs(win["gy"]).max())}
    if ev_type == "landing":
        az = win["az"].to_numpy(float)
        out["landing_impact_g"] = float(az.max())
        rate = 1.0 / np.median(np.diff(t))
        k0 = int(np.argmax(az))
        lo = k0
        while lo > 0 and az[lo - 1] > 1.5:
            lo -= 1
        hi = k0
        while hi < az.size - 1 and az[hi + 1] > 1.5:
            hi += 1
        out["ground_contact_proxy"] = float((hi - lo + 1) / rate * 1000.0)
    if ev_type == "cod":
        out["cod_yaw_rate_dps"] = float(np.abs(win["gz"]).max())
    if ev_type == "decel":
        out["decel_peak_ms2"] = float(-win["ax"].min() * 9.81)
    return out
