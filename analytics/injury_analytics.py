"""Module 4 - injury-related monitoring flags (rule-based, individual baselines).

Outputs monitoring classes and explanations only. There is no probability output and no ML
model; see docs/METHODOLOGY.md section 4.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from core.schema import MonitoringStatus

STATUS_ORDER = [MonitoringStatus.NORMAL.value, MonitoringStatus.ATTENTION.value, MonitoringStatus.REVIEW.value]


@dataclass
class FlagExplanation:
    variable: str
    current_value: float
    baseline_mean: float
    baseline_sd: float
    z: float
    rule_triggered: str
    plain_language_text: str


def session_variables(load_history: pd.DataFrame, biomech_daily: pd.DataFrame, thermal: pd.DataFrame) -> pd.DataFrame:
    """Daily table per player with the raw monitored values (NaN where no session that day)."""
    lh = load_history[["player_id", "day_index", "hsr_dist", "sprint_dist", "decel_count", "max_speed_ms"]].copy()
    lh["player_id"] = lh["player_id"].astype(str)
    bd = biomech_daily[["player_id", "day_index", "asymmetry_mean_pct", "decel_peak_cv", "landing_impact_cv"]].copy()
    bd["player_id"] = bd["player_id"].astype(str)
    bd["consistency_cv"] = bd[["decel_peak_cv", "landing_impact_cv"]].mean(axis=1, skipna=True)
    bd = bd.rename(columns={"asymmetry_mean_pct": "asymmetry_pct"})[["player_id", "day_index", "asymmetry_pct", "consistency_cv"]]
    th = thermal.assign(abs_lr=thermal["lr_diff_c"].abs()).groupby(["player_id", "day_index"], observed=True)["abs_lr"].max()
    th = th.rename("thermal_lr_c").reset_index()
    th["player_id"] = th["player_id"].astype(str)
    out = lh.merge(bd, on=["player_id", "day_index"], how="left").merge(th, on=["player_id", "day_index"], how="left")
    return out.sort_values(["player_id", "day_index"]).reset_index(drop=True)


def rolling_values(daily: pd.DataFrame, var: str, source: str, window: int = 7) -> pd.Series:
    """7-day value at each day: sum for load variables, mean of available sessions otherwise."""
    s = daily.set_index("day_index")[var].astype(float)
    if source == "load_sum":
        return s.fillna(0.0).rolling(window, min_periods=window).sum()
    return s.rolling(window, min_periods=1).mean()


def deviation(daily_player: pd.DataFrame, var: str, cfg: dict, sd_floor_cv: float) -> dict:
    """z of the current (day 0) 7-day value against the player's prior 28 days (days -34..-7).

    Load variables: current 7-day sum vs the distribution of 7-day rolling sums.
    Session-level variables (biomechanics, thermal): current 7-day mean of sessions vs the
    distribution of individual session values.
    z = (current - mean) / max(sd, sd_floor_cv * |mean|).
    """
    roll = rolling_values(daily_player, var, cfg["source"])
    cur = float(roll.get(0, np.nan))
    if cfg["source"] == "load_sum":
        base = roll.loc[(roll.index >= -34) & (roll.index <= -7)].dropna()
    else:
        s = daily_player.set_index("day_index")[var].astype(float)
        base = s.loc[(s.index >= -34) & (s.index <= -7)].dropna()
    if base.size < 5 or not np.isfinite(cur):
        return {"current": cur, "mean": np.nan, "sd": np.nan, "z": np.nan, "dz": np.nan}
    m = float(base.mean())
    sd = float(base.std(ddof=1))
    sd_eff = max(sd, sd_floor_cv * abs(m), 1e-9)
    z = (cur - m) / sd_eff
    dz = z if cfg["direction"] == "up" else (-z if cfg["direction"] == "down" else abs(z))
    return {"current": cur, "mean": m, "sd": sd_eff, "z": float(z), "dz": float(dz)}


def monotonic_trend(daily_player: pd.DataFrame, var: str, direction: str, n_sessions: int, min_change_sd: float,
                    baseline_sd: float) -> bool:
    """True when the last n session values move monotonically in the monitored direction and the
    total change is >= min_change_sd baseline SDs (session-level variables only)."""
    s = daily_player[["day_index", var]].dropna().sort_values("day_index")[var].to_numpy(float)
    if s.size < n_sessions or not np.isfinite(baseline_sd) or baseline_sd <= 0:
        return False
    last = s[-n_sessions:]
    d = np.diff(last)
    up = bool(np.all(d > 0)) and (last[-1] - last[0]) >= min_change_sd * baseline_sd
    down = bool(np.all(d < 0)) and (last[0] - last[-1]) >= min_change_sd * baseline_sd
    return up if direction == "up" else (down if direction == "down" else (up or down))


def classify(dz: dict[str, float], trends: list[str], rules: dict) -> tuple[str, list[str]]:
    """Monitoring classification from directional z-scores and trend flags.

    Review: any dz >= review_z, or >= review_min_variables_at_attention variables with dz >= attention_z.
    Attention: one variable with dz >= attention_z, or any qualifying monotonic trend.
    Normal: otherwise.
    """
    att, rev = rules["attention_z"], rules["review_z"]
    valid = {k: v for k, v in dz.items() if v is not None and np.isfinite(v)}
    at_att = [k for k, v in valid.items() if v >= att]
    at_rev = [k for k, v in valid.items() if v >= rev]
    triggered = []
    if at_rev:
        triggered += [f"{k}: z >= {rev}" for k in at_rev]
    if len(at_att) >= rules["review_min_variables_at_attention"]:
        triggered.append(f"{len(at_att)} variables with z >= {att}")
    if triggered:
        return MonitoringStatus.REVIEW.value, triggered
    if at_att:
        return MonitoringStatus.ATTENTION.value, [f"{k}: z >= {att}" for k in at_att]
    if trends:
        return MonitoringStatus.ATTENTION.value, [f"{k}: monotonic trend over {rules['trend_min_sessions']} sessions" for k in trends]
    return MonitoringStatus.NORMAL.value, []


def _text(label: str, cur: float, m: float, z: float, unit: str, rule: str) -> str:
    direction = "above" if z > 0 else "below"
    return (f"{label} is {cur:,.2f} {unit}, {abs(z):.1f} baseline SD {direction} this player's own 28-day "
            f"baseline ({m:,.2f} {unit}). Rule: {rule}. This is a monitoring observation for sports-science review, "
            f"not a medical finding.")


def monitoring_board(load_history: pd.DataFrame, biomech_daily: pd.DataFrame, thermal: pd.DataFrame,
                     players: pd.DataFrame, scoring: dict) -> tuple[pd.DataFrame, dict[str, list[dict]], pd.DataFrame]:
    """Returns (status table, {player_id: [FlagExplanation dicts]}, long z-score table)."""
    rules = scoring["monitoring"]
    variables = rules["variables"]
    daily = session_variables(load_history, biomech_daily, thermal)
    status_rows, flags, zrows = [], {}, []
    for pid in players["player_id"].astype(str):
        dp = daily[daily["player_id"] == pid]
        if dp.empty:
            continue
        dz, trends, devs = {}, [], {}
        for var, cfg in variables.items():
            dv = deviation(dp, var, cfg, rules["sd_floor_cv"])
            devs[var] = dv
            dz[var] = dv["dz"]
            zrows.append({"player_id": pid, "variable": var, "label": cfg["label"], "z": dv["z"], "dz": dv["dz"],
                          "current": dv["current"], "baseline_mean": dv["mean"], "baseline_sd": dv["sd"],
                          "direction": cfg["direction"]})
            if cfg["source"] != "load_sum":
                base_sess = dp[(dp["day_index"] >= -34) & (dp["day_index"] <= -7)][var].dropna()
                bsd = float(base_sess.std(ddof=1)) if base_sess.size > 2 else np.nan
                if monotonic_trend(dp, var, cfg["direction"], rules["trend_min_sessions"], rules["trend_min_change_sd"], bsd):
                    trends.append(var)
        status, triggered = classify(dz, trends, rules)
        expl = []
        for var, cfg in variables.items():
            dv = devs[var]
            hit_z = np.isfinite(dv["dz"]) and dv["dz"] >= rules["attention_z"]
            if hit_z or var in trends:
                rule = (f"z >= {rules['review_z']}" if hit_z and dv["dz"] >= rules["review_z"] else
                        f"z >= {rules['attention_z']}" if hit_z else f"monotonic trend over {rules['trend_min_sessions']} sessions")
                expl.append(asdict(FlagExplanation(var, dv["current"], dv["mean"], dv["sd"], dv["z"], rule,
                                                   _text(cfg["label"], dv["current"], dv["mean"], dv["z"], cfg["unit"], rule))))
        flags[pid] = expl
        top = max((v for v in dz.values() if np.isfinite(v)), default=np.nan)
        status_rows.append({"player_id": pid, "status": status, "n_flags": len(expl), "max_directional_z": top,
                            "rules": "; ".join(triggered)})
    st = pd.DataFrame(status_rows)
    if not st.empty:
        st = st.merge(players[["player_id", "team_id", "position"]].astype({"player_id": str}), on="player_id")
        st["status_rank"] = st["status"].map({s: i for i, s in enumerate(STATUS_ORDER)})
        st["provenance"] = "algorithmic_estimate"
    return st, flags, pd.DataFrame(zrows)
