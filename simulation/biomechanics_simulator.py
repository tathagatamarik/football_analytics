"""Per-event biomechanical features from player traits + fatigue state + scenario modifiers."""
from __future__ import annotations

import numpy as np

from simulation.imu_simulator import window_sigma_for
from simulation.player_simulator import PlayerTraits

NAN = float("nan")


def event_features(tr: PlayerTraits, ev: dict, fatigue_state: float, mods: dict, rng: np.random.Generator) -> dict:
    """Generate one event's features. fatigue_state in [0, 1]. Units: deg, deg/s, %, ms, g, m/s, m/s^2."""
    typ = ev["type"]
    cons = mods["consistency_mult"]
    fs = float(np.clip(fatigue_state, 0, 1))
    adj = {"decel": 3.0, "accel": 1.0, "cod": 2.0, "sprint": 0.0, "jump": 0.5, "landing": 1.5}[typ]
    pitch = tr.trunk_pitch_base + 4.0 * fs + adj + mods["trunk_add"]
    if typ == "decel":
        pitch *= 1 + rng.normal(0, tr.decel_cv_base * 0.9 * cons)
    else:
        pitch += rng.normal(0, 1.2)
    pitch = float(np.clip(pitch, 2.0, 45.0))
    angvel_target = float(np.clip(tr.trunk_angvel_base + 25 * fs + mods["angvel_add"] + rng.normal(0, 9), 15, 300))
    s = window_sigma_for(pitch, angvel_target)
    angvel = pitch / (s * np.sqrt(np.e))
    f = {
        "trunk_pitch_deg": pitch,
        "trunk_ang_vel_dps": float(angvel),
        "lr_asymmetry_pct": float(abs(tr.asym_base + mods["asym_add"] + 1.5 * fs + rng.normal(0, 1.1))),
        "ground_contact_proxy": NAN, "landing_impact_g": NAN, "cod_entry_speed": NAN, "cod_exit_speed": NAN,
        "cod_yaw_rate_dps": NAN, "decel_peak_ms2": NAN,
        "stride_cv_pct": float(max(0.5, tr.stride_cv_base * (1 + 0.4 * fs) + rng.normal(0, 0.4))),
        "ms_knee_flexion_landing_deg": NAN, "ms_shank_peak_angvel_dps": NAN,
    }
    if typ == "decel":
        base = 4.4 + 0.3 * (float(ev.get("intensity", 3.6)) - 3.6)
        f["decel_peak_ms2"] = float(np.clip(base * (1 + rng.normal(0, tr.decel_cv_base * cons)), 1.5, 9.5))
    if typ == "landing":
        f["landing_impact_g"] = float(np.clip(tr.landing_impact_base * (1 + 0.1 * fs) *
                                              (1 + rng.normal(0, tr.landing_cv_base * cons)), 1.8, 12.0))
        f["ground_contact_proxy"] = float(np.clip(tr.gc_base_ms * (1 + rng.normal(0, tr.gc_cv_base * cons)), 90, 450))
        f["ms_knee_flexion_landing_deg"] = float(tr.knee_flex_base - 4 * fs + rng.normal(0, 3))
    if typ == "cod":
        entry = max(float(ev.get("speed_before", 4.0)), 3.0)
        ret = float(np.clip(tr.cod_retention_base + mods["cod_ret_add"] - 0.08 * fs + rng.normal(0, 0.06), 0.3, 1.0))
        f["cod_entry_speed"] = entry
        f["cod_exit_speed"] = entry * ret
        f["cod_yaw_rate_dps"] = float(np.clip(tr.cod_angvel_base + mods["cod_angvel_add"] +
                                              0.3 * float(ev.get("turn_deg", 60)) + rng.normal(0, 12), 30, 400))
    if typ in ("sprint", "accel"):
        f["ms_shank_peak_angvel_dps"] = float(tr.shank_angvel_base * (0.85 + 0.03 * float(ev.get("speed_before", 5)))
                                              + rng.normal(0, 25))
    return f


def synthetic_session_events(counts: dict[str, int], duration_s: float, rng: np.random.Generator) -> list[dict]:
    """Event list for history sessions without full-resolution kinematics (types, times, intensities)."""
    evs = []
    for typ, k in counts.items():
        for _ in range(int(k)):
            evs.append({"type": typ, "t": float(rng.uniform(0, duration_s)), "intensity": float(rng.uniform(3.0, 4.5)),
                        "speed_before": float(rng.uniform(3.5, 7.5)), "turn_deg": float(rng.uniform(45, 150))})
    return evs
