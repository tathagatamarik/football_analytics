"""Squad generation: players table plus hidden per-player traits used by the generators."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.schema import Provenance, player_id
from simulation.rng import child_rng

MODES = ("walk", "jog", "run", "hsr", "sprint")
MODE_SPEED_RANGE = {  # m/s, sampled uniformly when a mode is entered (sprint upper bound = player max)
    "walk": (0.3, 1.9),
    "jog": (2.1, 3.9),
    "run": (4.1, 5.4),
    "hsr": (5.6, 6.9),
    "sprint": (7.1, None),
}
MODE_DWELL_S = {"walk": 7.0, "jog": 6.0, "run": 4.0, "hsr": 3.0, "sprint": 3.0}

# Stationary time fraction per mode during ball-in-play, by position.
POSITION_MODE_FRACTIONS = {
    "GK": (0.86, 0.12, 0.018, 0.002, 0.0),
    "CB": (0.62, 0.27, 0.075, 0.027, 0.008),
    "FB": (0.56, 0.29, 0.090, 0.045, 0.015),
    "DM": (0.55, 0.32, 0.090, 0.032, 0.008),
    "CM": (0.52, 0.33, 0.100, 0.038, 0.012),
    "AM": (0.54, 0.31, 0.100, 0.038, 0.012),
    "W": (0.56, 0.28, 0.090, 0.050, 0.020),
    "ST": (0.58, 0.27, 0.090, 0.045, 0.015),
}
POSITION_MAX_SPEED = {  # m/s range for profile max speed
    "GK": (7.2, 7.9), "CB": (8.2, 9.0), "FB": (8.7, 9.6), "DM": (8.2, 9.0),
    "CM": (8.3, 9.1), "AM": (8.4, 9.2), "W": (8.9, 9.8), "ST": (8.6, 9.5),
}
RECEIVE_WEIGHT = {"GK": 0.35, "CB": 0.9, "FB": 1.0, "DM": 1.2, "CM": 1.25, "AM": 1.2, "W": 1.0, "ST": 0.8}

# (shirt, position, role, anchor_x, anchor_y) in a team-normalised frame (own goal at x=0, attacking +x).
FORMATIONS = {
    "HOM": {
        "name": "4-3-3",
        "starters": [
            (1, "GK", "goalkeeper", 5, 34), (2, "FB", "right_back", 30, 10), (4, "CB", "right_centre_back", 22, 26),
            (5, "CB", "left_centre_back", 22, 42), (3, "FB", "left_back", 30, 58), (6, "DM", "holding_midfielder", 38, 34),
            (8, "CM", "box_to_box", 48, 22), (10, "AM", "advanced_eight", 52, 46), (7, "W", "right_winger", 68, 10),
            (9, "ST", "centre_forward", 74, 34), (11, "W", "left_winger", 68, 58),
        ],
        "subs": [(12, "GK", "goalkeeper"), (14, "CM", "box_to_box"), (17, "W", "winger")],
    },
    "AWY": {
        "name": "4-2-3-1",
        "starters": [
            (1, "GK", "goalkeeper", 5, 34), (2, "FB", "right_back", 30, 10), (4, "CB", "right_centre_back", 22, 26),
            (5, "CB", "left_centre_back", 22, 42), (3, "FB", "left_back", 30, 58), (6, "DM", "holding_midfielder", 40, 28),
            (8, "CM", "deep_playmaker", 40, 40), (10, "AM", "number_ten", 58, 34), (7, "W", "right_winger", 62, 12),
            (11, "W", "left_winger", 62, 56), (9, "ST", "centre_forward", 74, 34),
        ],
        "subs": [(12, "GK", "goalkeeper"), (15, "CB", "centre_back"), (19, "ST", "centre_forward")],
    },
}


@dataclass
class PlayerTraits:
    player_id: str
    team_id: str
    position: str
    max_speed_ms: float
    aerobic_capacity: float  # 0.8 .. 1.2, scales fatigue decline (higher = less decline)
    work_rate: float  # multiplier on high-intensity fractions
    mode_fractions: tuple
    anchor: tuple | None
    receive_weight: float
    # biomechanics traits
    trunk_pitch_base: float
    trunk_angvel_base: float
    asym_base: float
    decel_cv_base: float
    landing_cv_base: float
    gc_cv_base: float
    cod_retention_base: float
    cod_angvel_base: float
    landing_impact_base: float
    gc_base_ms: float
    stride_cv_base: float
    knee_flex_base: float
    shank_angvel_base: float
    # thermal
    thermal_offset: float
    extra: dict = field(default_factory=dict)


def build_squads(seed: int) -> tuple[pd.DataFrame, dict[str, PlayerTraits]]:
    """Create both squads (11 starters + 3 subs each) with stable per-player traits.

    Traits depend only on (seed, player_id), never on the scenario.
    """
    rows = []
    traits: dict[str, PlayerTraits] = {}
    for team_id, form in FORMATIONS.items():
        entries = [(s, p, r, ax, ay, True) for s, p, r, ax, ay in form["starters"]]
        entries += [(s, p, r, None, None, False) for s, p, r in form["subs"]]
        for shirt, pos, role, ax, ay, starter in entries:
            pid = player_id(team_id, shirt)
            rng = child_rng(seed, "player", pid)
            lo, hi = POSITION_MAX_SPEED[pos]
            vmax = float(rng.uniform(lo, hi))
            aer = float(np.clip(rng.normal(1.0, 0.08), 0.8, 1.2))
            work = float(np.clip(rng.normal(1.0, 0.07), 0.85, 1.15))
            fr = np.array(POSITION_MODE_FRACTIONS[pos], dtype=float)
            fr[3:] *= work
            fr[0] = 1.0 - fr[1:].sum()
            height = float(np.round(rng.normal(186 if pos in ("GK", "CB") else 179, 5), 1))
            mass = float(np.round(22.5 * (height / 100) ** 2 + rng.normal(0, 2.5), 1))
            t = PlayerTraits(
                player_id=pid, team_id=team_id, position=pos, max_speed_ms=round(vmax, 2),
                aerobic_capacity=round(aer, 3), work_rate=round(work, 3), mode_fractions=tuple(fr),
                anchor=(ax, ay) if ax is not None else None, receive_weight=RECEIVE_WEIGHT[pos],
                trunk_pitch_base=float(rng.uniform(11.0, 15.0)),
                trunk_angvel_base=float(rng.uniform(60.0, 85.0)),
                asym_base=float(rng.uniform(2.5, 6.0)),
                decel_cv_base=float(rng.uniform(0.14, 0.22)),
                landing_cv_base=float(rng.uniform(0.12, 0.19)),
                gc_cv_base=float(rng.uniform(0.11, 0.18)),
                cod_retention_base=float(rng.uniform(0.66, 0.78)),
                cod_angvel_base=float(rng.uniform(95.0, 125.0)),
                landing_impact_base=float(rng.uniform(3.8, 5.2)),
                gc_base_ms=float(rng.uniform(190.0, 235.0)),
                stride_cv_base=float(rng.uniform(2.5, 4.5)),
                knee_flex_base=float(rng.uniform(38.0, 50.0)),
                shank_angvel_base=float(rng.uniform(650.0, 850.0)),
                thermal_offset=float(rng.normal(0.0, 0.3)),
            )
            traits[pid] = t
            rows.append({
                "player_id": pid, "team_id": team_id, "name": f"Player {shirt:02d}", "shirt": shirt,
                "position": pos, "role": role, "age": int(rng.integers(19, 34)), "height_cm": height,
                "mass_kg": mass, "max_speed_ms": round(vmax, 2), "aerobic_capacity": round(aer, 3),
                "is_starter": starter, "baseline_flags": "none", "provenance": Provenance.SIMULATED.value,
            })
    players = pd.DataFrame(rows).sort_values(["team_id", "shirt"], ascending=[False, True]).reset_index(drop=True)
    return players, traits
