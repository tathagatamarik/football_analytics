"""Training sessions (full-resolution kinematics) and the 42-day daily load history."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from core.schema import Provenance
from simulation.kinematics import MotionState, apply_fatigue
from simulation.player_simulator import PlayerTraits

MD_PROFILES = {
    "MD+1": dict(fr=(0.82, 0.16, 0.02, 0.0, 0.0), dur=40, intensity=0.35, burst=0.0, jump=0.0, desc="recovery"),
    "MD-4": dict(fr=(0.62, 0.26, 0.08, 0.03, 0.01), dur=70, intensity=0.70, burst=1.4, jump=0.25, desc="strength / deceleration"),
    "MD-3": dict(fr=(0.52, 0.32, 0.10, 0.045, 0.015), dur=80, intensity=0.85, burst=0.8, jump=0.20, desc="volume"),
    "MD-2": dict(fr=(0.62, 0.24, 0.07, 0.04, 0.03), dur=60, intensity=0.75, burst=0.6, jump=0.10, desc="speed"),
    "MD-1": dict(fr=(0.74, 0.19, 0.045, 0.018, 0.007), dur=45, intensity=0.50, burst=0.2, jump=0.05, desc="activation"),
}
MD_BY_MOD = {0: "MD", 6: "MD-1", 5: "MD-2", 4: "MD-3", 3: "MD-4", 2: "MD+2", 1: "MD+1"}
STOP = np.array([0.9, 0.1, 0.0, 0.0, 0.0])
N_U = 10


def md_label(day_index: int) -> str:
    return MD_BY_MOD[day_index % 7]


def build_sessions(reference_date: str, history_days: int, duration_min: float, n_full_res_training: int) -> pd.DataFrame:
    """Chronological sessions over the history window. Day 0 is the selected match."""
    ref = date.fromisoformat(reference_date)
    scale = duration_min / 90.0
    rows = []
    m_i = t_i = 0
    training_days = [d for d in range(-(history_days - 1), 0) if md_label(d) not in ("MD", "MD+2")]
    full_res_train = set(training_days[-n_full_res_training:])
    for d in range(-(history_days - 1), 1):
        lbl = md_label(d)
        if lbl == "MD+2":
            continue
        if lbl == "MD":
            m_i += 1
            sid, typ, dur, inten, opp = f"M{m_i:03d}", "match", 90 * scale, 1.0, "AWY" if d == 0 else f"Opponent {m_i}"
        else:
            t_i += 1
            prof = MD_PROFILES[lbl]
            sid, typ, dur, inten, opp = f"T{t_i:03d}", "training", prof["dur"] * scale, prof["intensity"], ""
        rows.append({"session_id": sid, "type": typ, "date": (ref + timedelta(days=d)).isoformat(), "day_index": d,
                     "md_label": lbl, "duration_min": round(dur, 2), "opponent": opp, "intensity_target": inten,
                     "has_full_res": (d == 0) or (d in full_res_train), "provenance": Provenance.SIMULATED.value})
    return pd.DataFrame(rows)


@dataclass
class TrainingResult:
    x: np.ndarray
    y: np.ndarray
    speed: np.ndarray
    heading: np.ndarray
    fatigue: np.ndarray
    jumps: list[tuple[int, int]]


def training_fractions(tr: PlayerTraits, md: str, mods: dict) -> np.ndarray:
    fr = np.array(MD_PROFILES[md]["fr"], dtype=float)
    fr[3:] *= tr.work_rate * (0.25 if tr.position == "GK" else 1.0)
    fr[1] *= mods["total_mult"]
    fr[3] *= mods["hsr_mult"]
    fr[4] *= mods["sprint_mult"]
    fr[0] = max(1.0 - fr[1:].sum(), 0.05)
    return fr / fr.sum()


def simulate_training_batch(traits: list[PlayerTraits], mods: list[dict], md: str, duration_min: float,
                            rngs: list[np.random.Generator]) -> TrainingResult:
    """Independent drill-based training for several players in one vectorised loop.

    Each player consumes a pre-drawn random tape from its own generator, so results for one
    player do not depend on which other players are in the batch.
    """
    n = len(traits)
    T = max(int(round(duration_min * 60)), 30)
    prof = MD_PROFILES[md]
    tapes = np.stack([r.random((T, N_U)) for r in rngs], axis=1)       # (T, n, N_U)
    znoise = np.stack([r.normal(size=T) for r in rngs], axis=1)          # (T, n)
    init = np.stack([r.random(5) for r in rngs], axis=0)                 # (n, 5)
    # drill (4-8 min) / rest (1-2 min) schedule per player
    in_drill = np.zeros((T, n), dtype=bool)
    for j, r in enumerate(rngs):
        t, scale = 0, duration_min / 90.0
        sched = r.random(64)
        k = 0
        while t < T:
            dl = int((240 + 240 * sched[k % 64]) * max(scale, 0.25))
            rl = int((60 + 60 * sched[(k + 1) % 64]) * max(scale, 0.25))
            in_drill[t:t + dl, j] = True
            t += dl + rl
            k += 2
    centre = np.array([52.5, 34.0])
    pos0 = centre + (init[:, 3:5] - 0.5) * np.array([40.0, 26.0])
    vmax = np.array([tr.max_speed_ms * m["vmax_mult"] for tr, m in zip(traits, mods)])
    motion = MotionState(n, pos0, vmax, init[:, :3])
    base_fr = np.stack([training_fractions(tr, md, m) for tr, m in zip(traits, mods)])
    burst_rate = np.array([prof["burst"] * m["burst_mult"] * m["decel_mult"] for m in mods]) / 60.0
    jump_rate = np.array([prof["jump"] * (1.0 if tr.position in ("CB", "ST", "GK") else 0.5) for tr in traits]) / 60.0
    targets = pos0.copy()
    stop_timer = np.zeros(n)
    X = np.zeros((T, n)); Y = np.zeros((T, n)); S = np.zeros((T, n)); H = np.zeros((T, n)); FAT = np.zeros((T, n))
    jumps: list[tuple[int, int]] = []
    for t in range(T):
        U = tapes[t]
        f = 1.0 - 0.08 * t / T
        FAT[t] = f
        drill = in_drill[t]
        frac = np.where(drill[:, None], apply_fatigue(base_fr, np.full(n, f)), STOP[None, :])
        redraw = U[:, 4] < 1 / 6.0
        new_t = centre + (U[:, 5:7] - 0.5) * np.array([50.0, 34.0])
        targets = np.where(redraw[:, None], new_t, targets)
        motion.update_modes(frac, U, vmax)
        # deceleration-emphasis bursts: 2 s high-speed effort followed by an abrupt stop
        stop_timer = np.maximum(stop_timer - 1, 0)
        ending = np.flatnonzero((stop_timer == 1))
        motion.force_mode(ending, 0, np.full(ending.size, 2.0), U[ending, 8], vmax)
        burst = np.flatnonzero(drill & (U[:, 7] < burst_rate) & (motion.forced <= 0) & (stop_timer == 0))
        motion.force_mode(burst, 3, np.full(burst.size, 2.0), U[burst, 2], vmax)
        stop_timer[burst] = 3
        for j in np.flatnonzero(drill & (U[:, 9] < jump_rate)):
            jumps.append((int(j), t))
        motion.step(np.where(drill[:, None], targets, motion.pos), vmax, U[:, 3], znoise[t])
        X[t], Y[t], S[t], H[t] = motion.pos[:, 0], motion.pos[:, 1], motion.speed, motion.heading
    return TrainingResult(X, Y, S, H, FAT, jumps)


DERIVED_MD = {  # synthetic day labels derived from measured full-resolution labels
    "MD-4": ("MD-3", dict(total_dist=0.85, hsr_dist=0.6, sprint_dist=0.5, accel_count=1.3, decel_count=1.5,
                          player_load=0.95, max_speed_ms=0.95, duration_min=70 / 80)),
    "MD+1": ("MD-1", dict(total_dist=0.8, hsr_dist=0.3, sprint_dist=0.1, accel_count=0.6, decel_count=0.6,
                          player_load=0.75, max_speed_ms=0.8, duration_min=40 / 45)),
}
METRICS = ("total_dist", "hsr_dist", "sprint_dist", "accel_count", "decel_count", "player_load", "max_speed_ms",
           "duration_min")
# day-to-day coefficient of variation of synthetic history values (high-speed metrics vary most)
DAY_NOISE_CV = {"total_dist": 0.06, "hsr_dist": 0.16, "sprint_dist": 0.28, "accel_count": 0.15,
                "decel_count": 0.15, "player_load": 0.07, "max_speed_ms": 0.03, "duration_min": 0.0}


def history_profile(measured: dict[str, dict]) -> dict[str, dict]:
    """Per-md expected metrics for one player, from base (unmodified) full-resolution measurements."""
    prof = {k: dict(v) for k, v in measured.items()}
    for lbl, (src, mult) in DERIVED_MD.items():
        prof[lbl] = {m: measured[src][m] * mult.get(m, 1.0) for m in METRICS}
    return prof


def simulate_history(pid: str, profile: dict[str, dict], sessions: pd.DataFrame, stored_full_res: dict[int, dict],
                     mods_fn, rng: np.random.Generator, team_week_factor: dict[int, float], vmax: float,
                     reference_date: str) -> list[dict]:
    """Daily rows for one player. Full-resolution days use stored (possibly scenario-modified) values."""
    ref = date.fromisoformat(reference_date)
    rows = []
    by_day = {int(r.day_index): r for r in sessions.itertuples()}
    days = sorted(set(sessions["day_index"]) | set(range(int(sessions["day_index"].min()), 1)))
    noise = rng.normal(0, 1, (len(days), len(METRICS)))
    match_load = max(profile["MD"]["player_load"], 1e-6)
    for k, d in enumerate(days):
        s = by_day.get(d)
        if s is None:
            rows.append({"player_id": pid, "date": (ref + timedelta(days=d)).isoformat(), "day_index": d, "session_id": "", "session_type": "off",
                         "md_label": "MD+2", "duration_min": 0.0, **{m: 0.0 for m in METRICS if m != "duration_min"},
                         "rpe_sim": 0.0})
            continue
        if d in stored_full_res:
            vals = dict(stored_full_res[d])
        else:
            base = profile[s.md_label]
            wf = team_week_factor[(d - 1) // 7]
            vals = {}
            for j, m in enumerate(METRICS):
                if m == "duration_min":
                    vals[m] = float(s.duration_min)
                    continue
                sd = DAY_NOISE_CV[m]
                vals[m] = base[m] * (wf if m != "max_speed_ms" else 1.0) * float(np.exp(sd * noise[k, j] - sd * sd / 2))
            mods = mods_fn(pid, d)
            vals["hsr_dist"] *= mods["hsr_mult"]
            vals["sprint_dist"] *= mods["sprint_mult"]
            vals["total_dist"] *= mods["total_mult"] if mods["hsr_mult"] >= 1 else 1.0
            vals["decel_count"] *= mods["decel_mult"]
            vals["max_speed_ms"] = min(vals["max_speed_ms"] * mods["vmax_mult"], vmax * mods["vmax_mult"])
            if mods["hsr_mult"] > 1:
                vals["player_load"] *= 1 + 0.25 * (mods["hsr_mult"] - 1)
            vals["accel_count"] = int(round(vals["accel_count"]))
            vals["decel_count"] = int(round(vals["decel_count"]))
        rel = vals["player_load"] / match_load
        rpe = float(np.clip(1.5 + 7.5 * rel + 0.4 * noise[k, 0], 1, 10))
        rows.append({"player_id": pid, "date": s.date, "day_index": d, "session_id": s.session_id,
                     "session_type": s.type, "md_label": s.md_label, "rpe_sim": round(rpe, 1),
                     **{m: (int(vals[m]) if m in ("accel_count", "decel_count") else float(vals[m])) for m in METRICS}})
    return rows
