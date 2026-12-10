"""On-ball decision rules used by the match model: receiver choice, pass success, shots, tackles."""
from __future__ import annotations

import numpy as np


def choose_receiver(carrier: int, pos: np.ndarray, team: np.ndarray, attack_sign: np.ndarray,
                    receive_weight: np.ndarray, rng: np.random.Generator) -> int | None:
    """Pick a teammate by proximity, role weight, forward gain and openness.

    weight = role_weight * exp(-d/18) * (1.6 if forward else 1) * clip(nearest_opp/5, 0.3, 1.5)
    Candidates farther than 45 m are excluded.
    """
    tm = team[carrier]
    cand = np.flatnonzero((team == tm) & (np.arange(team.size) != carrier))
    d = np.hypot(*(pos[cand] - pos[carrier]).T)
    keep = d <= 45.0
    cand, d = cand[keep], d[keep]
    if cand.size == 0:
        return None
    opp = np.flatnonzero(team != tm)
    opp_d = np.min(np.hypot(pos[cand, None, 0] - pos[None, opp, 0], pos[cand, None, 1] - pos[None, opp, 1]), axis=1)
    fwd = (pos[cand, 0] - pos[carrier, 0]) * attack_sign[carrier] > 0
    w = receive_weight[cand] * np.exp(-d / 18.0) * np.where(fwd, 1.6, 1.0) * np.clip(opp_d / 5.0, 0.3, 1.5)
    w = w / w.sum()
    return int(rng.choice(cand, p=w))


def pass_success_probability(length: float, opp_near_receiver: float, opp_near_carrier: float) -> float:
    """p = 0.97 - 0.0075*length - 0.18*[opp within 2.5 m of receiver] - 0.08*[opp within 2 m of carrier]."""
    p = 0.97 - 0.0075 * length - 0.18 * (opp_near_receiver < 2.5) - 0.08 * (opp_near_carrier < 2.0)
    return float(np.clip(p, 0.30, 0.97))


def nearest(pos: np.ndarray, idx: np.ndarray, point: np.ndarray) -> tuple[int, float]:
    d = np.hypot(pos[idx, 0] - point[0], pos[idx, 1] - point[1])
    k = int(np.argmin(d))
    return int(idx[k]), float(d[k])
