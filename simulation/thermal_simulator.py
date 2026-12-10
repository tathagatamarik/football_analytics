"""Regional skin-surface temperature (simulated research indicator)."""
from __future__ import annotations

import numpy as np

from core.schema import SIDES, THERMAL_REGIONS
from simulation.player_simulator import PlayerTraits

BASELINE_C = {"quadriceps": 32.0, "hamstring": 31.6, "calf": 31.2, "knee": 30.8, "adductor": 32.6}
RESPONSE_C = {"quadriceps": 0.9, "hamstring": 0.7, "calf": 0.8, "knee": 0.4, "adductor": 0.6}
ASYM_REGIONS = {"hamstring": 1.0, "calf": 0.6}  # regions affected by the asymmetry scenario (left side)


def session_thermal(tr: PlayerTraits, load_rel: float, mods: dict, rng: np.random.Generator) -> list[dict]:
    """Rows (region x side) with pre, post, delta and L/R difference (this side minus contralateral)."""
    day_noise = rng.normal(0, 0.15)
    pre = {}
    post = {}
    for reg in THERMAL_REGIONS:
        for side in SIDES:
            p = BASELINE_C[reg] + tr.thermal_offset + day_noise + rng.normal(0, 0.08)
            q = p + RESPONSE_C[reg] * float(np.clip(load_rel, 0, 1.6)) + rng.normal(0, 0.12)
            if side == "L" and reg in ASYM_REGIONS:
                q += mods["thermal_lr_add"] * ASYM_REGIONS[reg]
            pre[(reg, side)] = p
            post[(reg, side)] = q
    rows = []
    for reg in THERMAL_REGIONS:
        for side in SIDES:
            other = "R" if side == "L" else "L"
            rows.append({"region": reg, "side": side, "pre_c": round(pre[(reg, side)], 3),
                         "post_c": round(post[(reg, side)], 3),
                         "delta_c": round(post[(reg, side)] - pre[(reg, side)], 3),
                         "lr_diff_c": round(post[(reg, side)] - post[(reg, other)], 3)})
    return rows
