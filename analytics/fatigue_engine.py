"""Module 4 - workload: acute/chronic load (rolling sums and EWMA) and within-match intensity decline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schema import Provenance

EST = Provenance.ALGORITHMIC_ESTIMATE.value


def daily_series(load_history: pd.DataFrame, player_id: str, metric: str) -> pd.Series:
    """Daily values (rest days = 0) indexed by day_index, for one player."""
    d = load_history[load_history["player_id"].astype(str) == player_id].sort_values("day_index")
    return d.set_index("day_index")[metric].astype(float)


def acute_chronic(load_history: pd.DataFrame, player_id: str, metric: str = "player_load",
                  acute_days: int = 7, chronic_days: int = 28) -> pd.DataFrame:
    """Rolling and EWMA acute/chronic load for one player.

    acute = 7-day rolling sum; chronic = 28-day rolling sum / 4 (weekly equivalent);
    ratio_rolling = acute / chronic. EWMA uses spans 7 and 28 on daily values; ratio_ewma = ewma7 / ewma28.
    The ratio is a workload-change descriptor only; its predictive value is debated in the literature.
    """
    s = daily_series(load_history, player_id, metric)
    acute = s.rolling(acute_days, min_periods=acute_days).sum()
    chronic = s.rolling(chronic_days, min_periods=chronic_days).sum() / (chronic_days / acute_days)
    e_a = s.ewm(span=acute_days, adjust=False).mean()
    e_c = s.ewm(span=chronic_days, adjust=False).mean()
    out = pd.DataFrame({"day_index": s.index, "daily": s.values, "acute": acute.values, "chronic": chronic.values,
                        "ratio_rolling": (acute / chronic.replace(0, np.nan)).values,
                        "ewma_acute": e_a.values, "ewma_chronic": e_c.values,
                        "ratio_ewma": (e_a / e_c.replace(0, np.nan)).values})
    out["provenance"] = EST
    return out


def acwr_snapshot(load_history: pd.DataFrame, players: pd.DataFrame, metric: str = "player_load") -> pd.DataFrame:
    """Day-0 acute, chronic and ratios for every player."""
    rows = []
    for pid in players["player_id"].astype(str):
        ac = acute_chronic(load_history, pid, metric)
        if ac.empty:
            continue
        last = ac.iloc[-1]
        rows.append({"player_id": pid, "acute": last["acute"], "chronic": last["chronic"],
                     "ratio_rolling": last["ratio_rolling"], "ratio_ewma": last["ratio_ewma"]})
    return pd.DataFrame(rows)


def half_comparison(gps: pd.DataFrame, session_id: str, hsr_ms: float = 5.5) -> pd.DataFrame:
    """Per player: m/min and high-speed m/min in period 1 vs period 2 (fatigue indicator)."""
    g = gps[gps["session_id"].astype(str) == session_id]
    rows = []
    for (pid, per), f in g.groupby(["player_id", "period"], observed=True):
        mins = len(f) / 60.0
        rows.append({"player_id": str(pid), "period": int(per), "m_per_min": f["dist_m"].sum() / mins,
                     "hs_m_per_min": f.loc[f["speed_ms"] >= hsr_ms, "dist_m"].sum() / mins})
    df = pd.DataFrame(rows)
    if df.empty or df["period"].nunique() < 2:
        return pd.DataFrame()
    w = df.pivot(index="player_id", columns="period")
    out = pd.DataFrame({"player_id": w.index, "m_per_min_1H": w[("m_per_min", 1)].values,
                        "m_per_min_2H": w[("m_per_min", 2)].values,
                        "hs_m_per_min_1H": w[("hs_m_per_min", 1)].values, "hs_m_per_min_2H": w[("hs_m_per_min", 2)].values})
    out["hs_change_pct"] = (out["hs_m_per_min_2H"] / out["hs_m_per_min_1H"].replace(0, np.nan) - 1) * 100
    return out
