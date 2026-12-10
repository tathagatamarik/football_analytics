"""Monitoring classification boundaries, flag explanations, biomech score range and monotonicity."""
from __future__ import annotations

import numpy as np
import pytest

from analytics import biomechanics_engine as bio
from analytics.injury_analytics import classify, monitoring_board
from core.schema import MonitoringStatus
from utils.helpers import piecewise_score

N, A, R = (MonitoringStatus.NORMAL.value, MonitoringStatus.ATTENTION.value, MonitoringStatus.REVIEW.value)


@pytest.fixture()
def rules(scoring):
    return scoring["monitoring"]


@pytest.mark.parametrize("dz,trends,expected", [
    ({"a": 0.0, "b": 1.49}, [], N),
    ({"a": 1.5, "b": 0.0}, [], A),          # exactly at attention boundary
    ({"a": 1.99, "b": 1.0}, [], A),
    ({"a": 2.0, "b": 0.0}, [], R),          # exactly at review boundary
    ({"a": 1.5, "b": 1.5}, [], R),          # two variables at attention
    ({"a": 1.49, "b": 1.49}, [], N),
    ({"a": 0.2}, ["a"], A),                 # monotonic trend alone
    ({"a": -3.0, "b": -2.5}, [], N),        # negative directional z never flags
    ({"a": float("nan"), "b": 1.6}, [], A),  # missing values are ignored
    ({}, [], N),
])
def test_classification_boundaries(dz, trends, expected, rules):
    status, triggered = classify(dz, trends, rules)
    assert status == expected
    assert bool(triggered) == (expected != N)


def test_flag_explanations_complete(scoring):
    from conftest import get_bundle
    b = get_bundle("high_workload")
    st, flags, z = monitoring_board(b.load_history, b.biomech_daily, b.thermal, b.players, scoring)
    fl = flags["HOM-08"]
    assert fl, "high_workload target must be flagged"
    for e in fl:
        assert set(e) == {"variable", "current_value", "baseline_mean", "baseline_sd", "z", "rule_triggered",
                          "plain_language_text"}
        assert np.isfinite(e["z"]) and e["plain_language_text"]
    assert st.set_index("player_id").loc["HOM-08", "status"] == R
    assert not any(c in st.columns for c in ("probability", "risk_pct"))


def test_baseline_has_few_flags(bundle, scoring):
    st, _, _ = monitoring_board(bundle.load_history, bundle.biomech_daily, bundle.thermal, bundle.players, scoring)
    assert (st["status"] != N).sum() <= 5


@pytest.mark.parametrize("good,poor", [(10, 30), (0.85, 0.5), (3, 14)])
def test_piecewise_score_range_and_monotonic(good, poor):
    xs = np.linspace(min(good, poor) - abs(poor - good), max(good, poor) + abs(poor - good), 101)
    s = np.array([piecewise_score(x, good, poor) for x in xs])
    assert s.min() >= 0 and s.max() <= 100
    d = np.diff(s)
    assert (d <= 1e-9).all() if poor > good else (d >= -1e-9).all()
    assert piecewise_score(good, good, poor) == 100 and piecewise_score(poor, good, poor) == 0


def test_dimension_scores_range_and_monotonic(scoring):
    for dim, cfg in scoring["biomech_dimensions"].items():
        for feat, band in cfg["features"].items():
            lo, hi = sorted((band["good"], band["poor"]))
            vals = np.linspace(lo - (hi - lo), hi + (hi - lo), 40)
            sc = [bio.score_dimension({feat: v}, {"features": {feat: band}})["score"] for v in vals]
            assert min(sc) >= 0 and max(sc) <= 100, (dim, feat)
            d = np.diff(sc)
            worse_up = band["poor"] > band["good"]
            assert ((d <= 1e-9).all() if worse_up else (d >= -1e-9).all()), (dim, feat)


def test_scorecard_values_in_range(bundle, scoring):
    t = bio.scorecard_table(bundle.biomech_daily, bundle.players, scoring)
    v = t[["trunk_stability", "deceleration_consistency", "movement_symmetry", "cod_quality", "landing_consistency", "overall"]]
    assert ((v >= 0) & (v <= 100)).all().all()
    assert v["overall"].median() > 50  # baseline squad scores mostly in the good half


def test_imu_window_consistent_with_event_features(bundle):
    w = bundle.imu_windows
    ev = bundle.biomech_features.set_index("event_id")
    checked = 0
    for eid, g in w.groupby("event_id"):
        if eid not in ev.index:
            continue
        etype = ev.loc[eid, "type"]
        fw = bio.features_from_window(g, etype)
        if "trunk_pitch_deg" in fw:
            assert abs(fw["trunk_pitch_deg"] - ev.loc[eid, "trunk_pitch_deg"]) < 1.5
            checked += 1
    assert checked >= 5
