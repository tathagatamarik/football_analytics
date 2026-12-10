"""Distance, speed bands, efforts, accel/decel counting and KPI cross-checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics import performance_engine as perf
from analytics.pipeline import session_summary
from utils.preprocessing import assign_bands, band_edges_ms, count_accel_events, count_efforts

KMH = 3.6


def test_total_distance_matches_manual_sum(bundle, thresholds):
    sid = bundle.match_session_id
    s = session_summary(bundle, thresholds, "absolute_default", sid).set_index("player_id")
    g = bundle.gps[bundle.gps["session_id"] == sid]
    manual = g.groupby("player_id", observed=True)["dist_m"].sum()
    for pid, v in manual.items():
        assert abs(s.loc[str(pid), "total_dist"] - v) <= 0.001 * v
    # and the increments themselves equal the step between stored positions
    one = g[g["player_id"] == "HOM-08"].sort_values("t")
    one = one[one["period"] == 1]
    step = np.hypot(np.diff(one["x"]), np.diff(one["y"]))
    assert np.allclose(step, one["dist_m"].to_numpy()[1:], atol=1e-3)


def test_band_assignment_known_series(thresholds):
    edges = band_edges_ms(thresholds["presets"]["absolute_default"])
    sp = np.array([0.0, 1.9, 2.1, 4.1, 5.6, 6.9, 7.1, 9.5])  # m/s
    # 7.2 km/h = 2.0 m/s, 14.4 = 4.0, 19.8 = 5.5, 25.2 = 7.0
    assert list(assign_bands(sp, edges)) == ["walk", "walk", "jog", "run", "hsr", "hsr", "sprint", "sprint"]


def test_relative_preset_scales_with_player_max(thresholds):
    e = band_edges_ms(thresholds["presets"]["relative_individual"], 8.0)
    assert np.isclose(e["hsr"][0], 0.70 * 8.0) and np.isclose(e["sprint"][0], 0.85 * 8.0)


def test_effort_detection_known_series():
    s = np.array([0, 6, 6, 6, 0, 0, 0, 6, 0, 6, 6, 0, 0, 0, 6, 0], dtype=float)
    # dwell >= 2 s, merge gaps < 1 s (no merging at 1 Hz with a full 1 s gap)
    assert count_efforts(s, 5.5, 1.0, min_dwell_s=2.0, merge_gap_s=1.0) == [(1, 4), (9, 11)]
    # dwell >= 1 s counts single samples too
    assert len(count_efforts(s, 5.5, 1.0, min_dwell_s=1.0, merge_gap_s=1.0)) == 4
    # merge gaps up to 1 sample when merge_gap_s = 2
    assert count_efforts(s, 5.5, 1.0, min_dwell_s=1.0, merge_gap_s=2.0)[1] == (7, 11)


def test_accel_events_known_series():
    a = np.array([0, 3.2, 3.5, 0, -3.1, 0, 2.9, -2.0, -3.0, -4.0, 0, 3.0])
    assert count_accel_events(a, 3.0, 0.5, 1.0) == (2, 2)
    assert count_accel_events(a, 2.0, 0.5, 1.0) == (3, 2)
    assert count_accel_events(a, 3.0, 1.5, 1.0) == (1, 1)


def test_kpis_hand_verified_for_two_players(bundle, thresholds):
    """Recompute two players' KPIs directly from raw GPS rows and compare with the engine."""
    sid = bundle.match_session_id
    s = session_summary(bundle, thresholds, "absolute_default", sid).set_index("player_id")
    for pid in ("HOM-08", "AWY-09"):
        g = bundle.gps[(bundle.gps["session_id"] == sid) & (bundle.gps["player_id"] == pid)].sort_values(["period", "t"])
        sp = g["speed_ms"].to_numpy()
        d = g["dist_m"].to_numpy()
        assert np.isclose(s.loc[pid, "hsr_dist"], d[(sp >= 19.8 / KMH) & (sp < 25.2 / KMH)].sum())
        assert np.isclose(s.loc[pid, "sprint_dist"], d[sp >= 25.2 / KMH].sum())
        assert np.isclose(s.loc[pid, "max_speed_ms"], sp.max())
        assert np.isclose(s.loc[pid, "minutes"], len(g) / 60)
        acc = dec = 0
        for _, gp in g.groupby("period"):
            a = gp["accel_ms2"].to_numpy()
            up = np.diff(np.concatenate([[0], (a >= 3).astype(int), [0]]))
            dn = np.diff(np.concatenate([[0], (a <= -3).astype(int), [0]]))
            acc += int((up == 1).sum())
            dec += int((dn == 1).sum())
        assert (s.loc[pid, "accel_count"], s.loc[pid, "decel_count"]) == (acc, dec)


def test_threshold_change_propagates(bundle, thresholds):
    import copy
    sid = bundle.match_session_id
    a = session_summary(bundle, thresholds, "absolute_default", sid)
    t2 = copy.deepcopy(thresholds)
    t2["presets"]["absolute_default"]["bands"]["hsr"] = [18.0, 25.2]
    t2["presets"]["absolute_default"]["bands"]["run"] = [14.4, 18.0]
    b = session_summary(bundle, t2, "absolute_default", sid)
    assert b["hsr_dist"].sum() > a["hsr_dist"].sum()
    rel = session_summary(bundle, thresholds, "relative_individual", sid)
    assert not np.allclose(rel["sprint_dist"].to_numpy(), a["sprint_dist"].to_numpy())


def test_player_load_proxy_formula():
    ax = np.array([0.0, 1.0, 1.0, 3.0])
    ay = np.zeros(4)
    az = np.array([9.81, 9.81, 10.81, 9.81])
    expected = (np.sqrt(1) + np.sqrt(1) + np.sqrt(4 + 1)) / 100
    assert np.isclose(perf.player_load_from_raw(ax, ay, az), expected)


def test_interval_trends_cover_session(bundle, thresholds):
    g = bundle.gps[bundle.gps["session_id"] == bundle.match_session_id]
    it = perf.interval_trends(g, bundle.players, thresholds, "absolute_default", 5)
    tot = it.groupby("player_id")["dist"].sum()
    man = g.groupby("player_id", observed=True)["dist_m"].sum()
    man.index = man.index.astype(str)
    assert np.allclose(tot.sort_index().to_numpy(), man.sort_index().to_numpy(), rtol=1e-6)
    assert isinstance(it, pd.DataFrame)
