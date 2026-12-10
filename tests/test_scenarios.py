"""Each scenario moves its target metric in the expected direction and leaves non-targeted players unchanged."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analytics import pipeline
from analytics.recommendation_engine import max_speed_slope
from conftest import get_bundle
from simulation.scenarios import MATCH_KINDS, SCENARIO_DEFAULT_TARGETS

INJECTORS = sorted(k for k, v in SCENARIO_DEFAULT_TARGETS.items() if v)


def _z(b, scoring, pid, var):
    _, _, z = pipeline.monitoring(b, scoring)
    return z[(z["player_id"] == pid) & (z["variable"] == var)].iloc[0]


def _inv(b, thresholds, pid):
    t = pipeline.tactical_tables(b, thresholds)
    return t.set_index("player_id").loc[pid]


@pytest.mark.parametrize("scenario", INJECTORS)
def test_target_direction(scenario, thresholds, scoring):
    base, sc = get_bundle("baseline"), get_bundle(scenario)
    pid = SCENARIO_DEFAULT_TARGETS[scenario][0]
    if scenario == "high_workload":
        assert _z(sc, scoring, pid, "hsr_dist")["current"] > 1.3 * _z(base, scoring, pid, "hsr_dist")["current"]
        assert _z(sc, scoring, pid, "sprint_dist")["current"] > _z(base, scoring, pid, "sprint_dist")["current"]
    elif scenario == "reduced_consistency":
        assert _z(sc, scoring, pid, "consistency_cv")["z"] > _z(base, scoring, pid, "consistency_cv")["z"] + 1
    elif scenario == "asymmetry_increase":
        assert _z(sc, scoring, pid, "asymmetry_pct")["current"] > _z(base, scoring, pid, "asymmetry_pct")["current"] + 2
        assert _z(sc, scoring, pid, "thermal_lr_c")["current"] > _z(base, scoring, pid, "thermal_lr_c")["current"]
    elif scenario == "declining_sprint":
        assert _z(sc, scoring, pid, "sprint_dist")["current"] < _z(base, scoring, pid, "sprint_dist")["current"]
        assert max_speed_slope(sc.load_history)[pid] < max_speed_slope(base.load_history)[pid]
    elif scenario == "high_decel_exposure":
        assert _z(sc, scoring, pid, "decel_count")["current"] > 1.2 * _z(base, scoring, pid, "decel_count")["current"]
    elif scenario == "tactical_underperformance":
        assert _inv(sc, thresholds, pid)["involvement"] < 0.7 * _inv(base, thresholds, pid)["involvement"]
        assert _inv(sc, thresholds, pid)["betweenness"] < _inv(base, thresholds, pid)["betweenness"]
    elif scenario == "post_intervention_improvement":
        def gain(b):
            s = pipeline.scorecards(b, scoring)
            r, p = s["recent"].set_index("player_id"), s["prior"].set_index("player_id")
            return r.loc[pid, ["trunk_stability", "cod_quality"]] - p.loc[pid, ["trunk_stability", "cod_quality"]]
        assert (gain(sc) > gain(base) + 5).all()
    else:
        pytest.fail(f"no direction check for {scenario}")


def _rows(df: pd.DataFrame, pids: set[str]) -> pd.DataFrame:
    from core.data_bundle import _plain
    d = _plain(df)
    return d[d["player_id"].astype(str).isin(pids)].reset_index(drop=True)


@pytest.mark.parametrize("scenario", INJECTORS)
def test_non_targets_unchanged(scenario):
    base, sc = get_bundle("baseline"), get_bundle(scenario)
    targets = set(SCENARIO_DEFAULT_TARGETS[scenario])
    others = set(base.players["player_id"].astype(str)) - targets
    training = set(base.sessions.loc[base.sessions["type"] == "training", "session_id"])
    if scenario in MATCH_KINDS:
        # the coupled match diverges for everyone and history is re-based on it (DECISIONS.md D-scenarios);
        # full-resolution training data must not change
        for name in ("gps", "biomech_features"):
            a, b = _rows(getattr(base, name), others), _rows(getattr(sc, name), others)
            a, b = a[a["session_id"].isin(training)], b[b["session_id"].isin(training)]
            pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    else:
        for name in ("gps", "imu_summary", "biomech_features", "biomech_daily", "thermal", "load_history"):
            pd.testing.assert_frame_equal(_rows(getattr(base, name), others), _rows(getattr(sc, name), others),
                                          obj=f"{scenario}:{name}")
        pd.testing.assert_frame_equal(base.match_events.reset_index(drop=True), sc.match_events.reset_index(drop=True))


def test_scenario_log_records_injection():
    sc = get_bundle("high_workload")
    log = sc.scenario_log
    assert len(log) >= 1 and set(log["player_id"].astype(str)) == {"HOM-08"}
    assert get_bundle("baseline").scenario_log.empty


def test_combined_demo_flags_intended_targets(scoring):
    st, _, _ = pipeline.monitoring(get_bundle("combined_demo"), scoring)
    flagged = set(st.loc[st["status"] != "Normal monitoring", "player_id"])
    assert {"HOM-06", "HOM-07", "HOM-08", "HOM-09"} <= flagged
    assert np.isfinite(st["max_directional_z"]).all()
