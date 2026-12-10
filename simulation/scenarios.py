"""Scenario definitions and per-player modifiers (injectors).

A scenario is a named, parameterised injector. After the shared match is generated, each
player's wearable streams are generated with `modifiers(player_id, day_index)`; only targeted
players receive non-default modifiers, so non-targeted players stay byte-identical.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

DEFAULT_MODS = {
    "hsr_mult": 1.0, "sprint_mult": 1.0, "total_mult": 1.0, "decel_mult": 1.0, "vmax_mult": 1.0,
    "burst_mult": 1.0, "asym_add": 0.0, "consistency_mult": 1.0, "trunk_add": 0.0, "angvel_add": 0.0,
    "cod_ret_add": 0.0, "cod_angvel_add": 0.0, "thermal_lr_add": 0.0, "receive_mult": 1.0,
}

SCENARIO_DEFAULT_TARGETS = {
    "baseline": [],
    "high_workload": ["HOM-08"],
    "reduced_consistency": ["HOM-06"],
    "asymmetry_increase": ["HOM-07"],
    "declining_sprint": ["HOM-09"],
    "high_decel_exposure": ["HOM-04"],
    "tactical_underperformance": ["HOM-10"],
    "post_intervention_improvement": ["HOM-05"],
}
COMBINED_DEMO = {
    "high_workload": ["HOM-08"],
    "reduced_consistency": ["HOM-06"],
    "asymmetry_increase": ["HOM-07"],
    "declining_sprint": ["HOM-09"],
    "tactical_underperformance": ["HOM-10"],
    "post_intervention_improvement": ["HOM-05"],
}
SCENARIOS = list(SCENARIO_DEFAULT_TARGETS) + ["combined_demo"]
MATCH_KINDS = {"tactical_underperformance", "declining_sprint", "high_workload"}  # the only injectors allowed to alter the shared match

SCENARIO_DESCRIPTIONS = {
    "baseline": "Clean data, no injected changes.",
    "high_workload": "+35-50 % HSR and sprint exposure over the last 7 days.",
    "reduced_consistency": "Higher variability in deceleration and landing features over the last 10 days.",
    "asymmetry_increase": "L/R asymmetry drifts upward over the last 2 weeks, with a mild thermal L/R difference.",
    "declining_sprint": "Maximum speed and sprint output decline across sessions over the last 2 weeks.",
    "high_decel_exposure": "Deceleration counts above the individual baseline over the last 7 days.",
    "tactical_underperformance": "Low pass involvement and network centrality in the selected match.",
    "post_intervention_improvement": "Trunk-stability and COD scores improve after day -14.",
    "combined_demo": "Curated mix of the scenarios above for demonstrations.",
}


def _ramp(day: int, start: int, end: int = 0) -> float:
    """0 before start, linear to 1 at end (day indices are <= 0)."""
    if day < start:
        return 0.0
    return float(np.clip((day - start) / max(end - start, 1), 0.0, 1.0))


def _mods_for(kind: str, day: int, pid: str, seed: int) -> dict:
    m: dict = {}
    if kind == "high_workload" and day >= -6:
        k = 1.35 + 0.15 * (((seed * 7919 + sum(map(ord, pid))) % 100) / 100.0)  # deterministic 1.35-1.50
        m.update(hsr_mult=k, sprint_mult=k, total_mult=1.08, burst_mult=1.3)
    elif kind == "reduced_consistency" and day >= -9:
        m.update(consistency_mult=1.0 + 1.3 * _ramp(day, -9, -2))
    elif kind == "asymmetry_increase" and day >= -13:
        r = _ramp(day, -13, 0)
        m.update(asym_add=8.0 * r, thermal_lr_add=0.75 * r)
    elif kind == "declining_sprint" and day >= -13:
        r = _ramp(day, -13, 0)
        m.update(sprint_mult=1.0 - 0.65 * r, vmax_mult=1.0 - 0.10 * r, hsr_mult=1.0 - 0.15 * r)
    elif kind == "high_decel_exposure" and day >= -6:
        m.update(decel_mult=1.7, burst_mult=2.2)
    elif kind == "tactical_underperformance" and day == 0:
        m.update(receive_mult=0.22)
    elif kind == "post_intervention_improvement":
        if day < -14:
            m.update(trunk_add=6.0, angvel_add=35.0, cod_ret_add=-0.12, cod_angvel_add=45.0)
        else:
            r = _ramp(day, -14, -4)
            m.update(trunk_add=6.0 - 9.0 * r, angvel_add=35.0 - 50.0 * r, cod_ret_add=-0.12 + 0.2 * r,
                     cod_angvel_add=45.0 - 70.0 * r)
    return m


@dataclass
class ScenarioSpec:
    name: str
    seed: int
    assignments: dict[str, list[str]] = field(default_factory=dict)  # kind -> target players

    @classmethod
    def build(cls, name: str, seed: int, targets: list[str] | None = None) -> "ScenarioSpec":
        if name not in SCENARIOS:
            raise ValueError(f"Unknown scenario '{name}'")
        if name == "combined_demo":
            assign = {k: list(v) for k, v in COMBINED_DEMO.items()}
        elif name == "baseline":
            assign = {}
        else:
            assign = {name: list(targets) if targets else list(SCENARIO_DEFAULT_TARGETS[name])}
        return cls(name=name, seed=seed, assignments=assign)

    def targets(self) -> list[str]:
        out: list[str] = []
        for v in self.assignments.values():
            out.extend(v)
        return sorted(set(out))

    def modifiers(self, pid: str, day: int) -> dict:
        mods = dict(DEFAULT_MODS)
        for kind, pids in self.assignments.items():
            if pid in pids:
                for k, v in _mods_for(kind, day, pid, self.seed).items():
                    if k.endswith("_add"):
                        mods[k] += v
                    else:
                        mods[k] *= v
        return mods

    def is_modified(self, pid: str, day: int) -> bool:
        return self.modifiers(pid, day) != DEFAULT_MODS

    def match_mods(self) -> dict[str, dict]:
        """Per-player modifiers that alter the shared match simulation (day 0): receive weight,
        max speed and high-intensity fractions. Empty for scenarios that leave the match unchanged."""
        out = {}
        for kind, pids in self.assignments.items():
            if kind not in MATCH_KINDS:
                continue
            for pid in pids:
                m = dict(DEFAULT_MODS)
                m.update(_mods_for(kind, 0, pid, self.seed))
                sub = {k: m[k] for k in ("receive_mult", "vmax_mult", "hsr_mult", "sprint_mult")}
                if any(v != 1.0 for v in sub.values()):
                    out[pid] = sub
        return out

    def log_rows(self, applied_at: str) -> list[dict]:
        rows = []
        for kind, pids in self.assignments.items():
            for pid in pids:
                params = {"kind": kind, "example_day0": _mods_for(kind, 0, pid, self.seed),
                          "example_day_minus7": _mods_for(kind, -7, pid, self.seed)}
                rows.append({"scenario_id": self.name, "player_id": pid, "parameters": json.dumps(params, sort_keys=True),
                             "applied_at": applied_at, "provenance": "simulated"})
        return rows
