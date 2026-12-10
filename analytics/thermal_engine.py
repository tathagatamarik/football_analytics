"""Module 5 - thermal (simulated surface-temperature research indicator)."""
from __future__ import annotations

import pandas as pd

THERMAL_CAPTION = ("Simulated surface-temperature research indicator. Skin temperature cannot establish injury, "
                   "inflammation or tissue temperature.")


def session_regions(thermal: pd.DataFrame, session_id: str, lr_flag_c: float) -> pd.DataFrame:
    """Region rows for one session with an 'observation for review' flag when |L/R difference| >= lr_flag_c (degC)."""
    d = thermal[thermal["session_id"].astype(str) == session_id].copy()
    d["player_id"] = d["player_id"].astype(str)
    d["observation"] = d["lr_diff_c"].abs() >= lr_flag_c
    return d


def lr_table(thermal: pd.DataFrame, session_id: str, player_id: str) -> pd.DataFrame:
    """Left vs right post-session temperature per region for one player."""
    d = thermal[(thermal["session_id"].astype(str) == session_id) & (thermal["player_id"].astype(str) == player_id)]
    w = d.pivot_table(index="region", columns="side", values=["pre_c", "post_c", "delta_c"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    if {"post_c_L", "post_c_R"} <= set(w.columns):
        w["lr_diff_c"] = w["post_c_L"] - w["post_c_R"]
    return w


def trend(thermal: pd.DataFrame, player_id: str) -> pd.DataFrame:
    """Per session: max |L/R difference| across regions and mean delta (post - pre)."""
    d = thermal[thermal["player_id"].astype(str) == player_id]
    g = d.groupby(["day_index", "session_id"], observed=True).agg(
        max_abs_lr_c=("lr_diff_c", lambda s: s.abs().max()), mean_delta_c=("delta_c", "mean")).reset_index()
    return g.sort_values("day_index")


def observations(thermal: pd.DataFrame, session_id: str, lr_flag_c: float) -> pd.DataFrame:
    """One row per (player, region) whose |L/R difference| >= threshold in the session."""
    d = session_regions(thermal, session_id, lr_flag_c)
    d = d[d["observation"] & (d["side"] == "L")]
    return d[["player_id", "region", "lr_diff_c", "post_c"]].sort_values("lr_diff_c", key=lambda s: -s.abs())
