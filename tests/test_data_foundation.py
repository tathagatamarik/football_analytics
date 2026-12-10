"""Determinism, schema validation, corruption detection, bounds and physical plausibility."""
from __future__ import annotations

import numpy as np
import pandas as pd

from conftest import get_bundle
from core.schema import PITCH_LENGTH, PITCH_WIDTH, TABLE_SPECS
from utils.data_validation import validate_tables


def test_same_seed_identical_hash_and_csv_bytes():
    from core.data_bundle import build_simulated_bundle
    a = get_bundle()
    b = build_simulated_bundle(42, "baseline", 20)
    assert a.hash() == b.hash()
    ca, cb = a.csv_bytes(), b.csv_bytes()
    assert ca.keys() == cb.keys()
    for name in ca:
        assert ca[name] == cb[name], f"{name}.csv differs between runs with the same seed"


def test_different_seed_different_hash():
    assert get_bundle(seed=42).hash() != get_bundle(seed=7).hash()


def test_default_bundle_passes_validation(bundle):
    rep = bundle.validation
    assert rep.ok, rep.to_frame()[~rep.to_frame()["passed"]].to_string()
    for name, spec in TABLE_SPECS.items():
        assert set(spec) <= set(bundle.tables()[name].columns), name


def _tables(bundle) -> dict[str, pd.DataFrame]:
    from core.data_bundle import _plain
    return {k: _plain(v) for k, v in bundle.tables().items()}


def test_corrupted_data_is_caught(bundle, thresholds):
    base = _tables(bundle)
    cases = {
        "speed": lambda t: t["gps"].assign(speed_ms=t["gps"]["speed_ms"].where(t["gps"].index != 5, 25.0)),
        "bounds": lambda t: t["gps"].assign(x=t["gps"]["x"].where(t["gps"].index != 9, 150.0)),
        "accel": lambda t: t["gps"].assign(accel_ms2=t["gps"]["accel_ms2"].where(t["gps"].index != 3, -15.0)),
        "monotonic": lambda t: t["gps"].assign(t=t["gps"]["t"].where(t["gps"].index != 20, 0.0)),
        "missing_col": lambda t: t["gps"].drop(columns=["speed_ms"]),
    }
    for name, mutate in cases.items():
        t = dict(base)
        t["gps"] = mutate(base)
        rep = validate_tables(t, thresholds)
        assert not rep.ok, f"corruption '{name}' was not detected"
    t = dict(base)
    ev = base["match_events"].copy()
    ev.loc[ev.index[0], "player_id"] = "XXX-99"
    t["match_events"] = ev
    assert not validate_tables(t, thresholds).ok
    t = dict(base)
    t["thermal"] = base["thermal"].assign(provenance="made_up")
    assert not validate_tables(t, thresholds).ok


def test_coordinates_speeds_accels_plausible(bundle):
    g = bundle.gps
    assert g["x"].between(0, PITCH_LENGTH).all() and g["y"].between(0, PITCH_WIDTH).all()
    assert g["speed_ms"].max() <= 11.0 and g["speed_ms"].min() >= 0
    assert g["accel_ms2"].abs().max() <= 8.0
    # realistic orders of magnitude for a 20-minute match (outfield starters)
    m = g[g["session_id"] == bundle.match_session_id]
    per = m.groupby("player_id", observed=True)["dist_m"].sum()
    assert 1200 < per.median() < 3200
    assert g["speed_ms"].max() > 7.5  # someone sprints


def test_monotonic_time_per_player(bundle):
    for (_, _), g in bundle.gps.groupby(["session_id", "player_id"], observed=True):
        assert np.all(np.diff(g["t"].to_numpy()) > 0)


def test_dataset_shape(bundle):
    p = bundle.players
    assert len(p) == 28 and p["is_starter"].sum() == 22
    assert set(p.loc[p["team_id"] == "HOM", "position"]) >= {"GK", "CB", "FB", "CM", "ST"}
    lh = bundle.load_history
    assert lh["day_index"].min() == -41 and lh["day_index"].max() == 0
    assert set(lh["md_label"]) >= {"MD", "MD+1", "MD-4", "MD-3", "MD-2", "MD-1"}
