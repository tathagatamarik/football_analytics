"""Facade that runs the analytics over a DataBundle (no Streamlit; used by pages, reports and tests)."""
from __future__ import annotations

import pandas as pd

from analytics import biomechanics_engine as bio
from analytics import injury_analytics as inj
from analytics import performance_engine as perf
from analytics import tactical_engine as tac
from analytics import thermal_engine as thm
from analytics.recommendation_engine import RecContext, max_speed_slope, run_rules
from core.data_bundle import DataBundle


def session_summary(b: DataBundle, thresholds: dict, preset: str, session_id: str) -> pd.DataFrame:
    g = b.gps[b.gps["session_id"].astype(str) == session_id]
    i = b.imu_summary[b.imu_summary["session_id"].astype(str) == session_id]
    return perf.player_session_summary(g, i, b.players, thresholds, preset)


def monitoring(b: DataBundle, scoring: dict):
    return inj.monitoring_board(b.load_history, b.biomech_daily, b.thermal, b.players, scoring)


def scorecards(b: DataBundle, scoring: dict) -> dict[str, pd.DataFrame]:
    return {"now": bio.scorecard_table(b.biomech_daily, b.players, scoring, -6, 0),
            "recent": bio.scorecard_table(b.biomech_daily, b.players, scoring, -13, 0),
            "prior": bio.scorecard_table(b.biomech_daily, b.players, scoring, -34, -15)}


def tactical_tables(b: DataBundle, thresholds: dict) -> pd.DataFrame:
    ev = b.match_events
    frames = []
    for team in ("HOM", "AWY"):
        t = tac.player_tactical_table(ev, team, thresholds["tactical"]["min_edge_passes"])
        if not t.empty:
            t["team_id"] = team
            frames.append(t)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def recommendations(b: DataBundle, thresholds: dict, scoring: dict) -> list:
    _, _, z = monitoring(b, scoring)
    sc = scorecards(b, scoring)
    obs = thm.observations(b.thermal, b.match_session_id, scoring["thermal"]["lr_flag_c"])
    ctx = RecContext(players=b.players.assign(player_id=b.players["player_id"].astype(str)), zscores=z,
                     scorecard_now=sc["now"], scores_recent=sc["recent"], scores_prior=sc["prior"],
                     max_speed_slope=max_speed_slope(b.load_history), tactical=tactical_tables(b, thresholds),
                     thermal_obs=obs, scoring=scoring)
    return run_rules(ctx)
