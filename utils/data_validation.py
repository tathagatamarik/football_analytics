"""Schema, bounds, monotonicity, plausibility and missing-value checks for DataBundle tables."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.schema import TABLE_SPECS


@dataclass
class Check:
    name: str
    table: str
    passed: bool
    detail: str


@dataclass
class ValidationReport:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, table: str, passed: bool, detail: str = "") -> None:
        self.checks.append(Check(name, table, bool(passed), detail))

    @property
    def ok(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([c.__dict__ for c in self.checks])


_KIND_OK = {
    "str": lambda s: pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype),
    "float": lambda s: pd.api.types.is_numeric_dtype(s),
    "int": lambda s: pd.api.types.is_integer_dtype(s) or (pd.api.types.is_float_dtype(s) and np.all(np.mod(s.dropna(), 1) == 0)),
    "bool": lambda s: pd.api.types.is_bool_dtype(s) or set(pd.unique(s.dropna())) <= {0, 1, True, False},
    "date": lambda s: pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or pd.api.types.is_datetime64_any_dtype(s),
}


def validate_tables(tables: dict[str, pd.DataFrame], thresholds: dict) -> ValidationReport:
    """Run every check; never raises. Failures are surfaced on the Data page."""
    rep = ValidationReport()
    v = thresholds["validation"]
    for name, spec in TABLE_SPECS.items():
        df = tables.get(name)
        if df is None:
            rep.add("table present", name, False, "missing table")
            continue
        missing = [c for c in spec if c not in df.columns]
        rep.add("required columns", name, not missing, f"missing: {missing}" if missing else f"{len(spec)} columns")
        if df.empty or missing:
            continue
        bad = [c for c, kind in spec.items() if not _KIND_OK[kind](df[c])]
        rep.add("dtypes", name, not bad, f"unexpected dtype: {bad}" if bad else "ok")
        if "provenance" in df.columns:
            allowed = {"simulated", "video_derived", "algorithmic_estimate", "sensor_measured"}
            bad_p = set(df["provenance"].astype(str).unique()) - allowed
            rep.add("provenance values", name, not bad_p, f"unknown: {sorted(bad_p)}" if bad_p else "ok")

    gps = tables.get("gps")
    if gps is not None and not gps.empty and {"x", "y", "speed_ms", "accel_ms2", "t"} <= set(gps.columns):
        oob = ((gps["x"] < v["x_min"]) | (gps["x"] > v["x_max"]) | (gps["y"] < v["y_min"]) | (gps["y"] > v["y_max"])).sum()
        rep.add("coordinates in pitch bounds", "gps", oob == 0, f"{int(oob)} rows out of bounds")
        fast = int((gps["speed_ms"] > v["max_speed_ms"]).sum())
        rep.add(f"speed <= {v['max_speed_ms']} m/s", "gps", fast == 0, f"{fast} implausible rows")
        acc = int((gps["accel_ms2"].abs() > v["max_abs_accel_ms2"]).sum())
        rep.add(f"|accel| <= {v['max_abs_accel_ms2']} m/s^2", "gps", acc == 0, f"{acc} implausible rows")
        nonmono = 0
        for _, g in gps.groupby(["session_id", "player_id"], sort=False, observed=True):
            if not g["t"].is_monotonic_increasing or g["t"].duplicated().any():
                nonmono += 1
        rep.add("monotonic timestamps per player", "gps", nonmono == 0, f"{nonmono} player-sessions not monotonic")
        nan_rows = int(gps[["x", "y", "speed_ms"]].isna().any(axis=1).sum())
        rep.add("no missing positions (after gap fill)", "gps", nan_rows == 0, f"{nan_rows} rows with NaN")
    ev = tables.get("match_events")
    pl = tables.get("players")
    if ev is not None and pl is not None and not ev.empty:
        ids = set(pl["player_id"].astype(str))
        unknown = (set(ev["player_id"].astype(str)) | (set(ev["receiver_id"].astype(str)) - {""})) - ids
        rep.add("event players exist", "match_events", not unknown, f"unknown ids: {sorted(unknown)[:5]}" if unknown else "ok")
    return rep
