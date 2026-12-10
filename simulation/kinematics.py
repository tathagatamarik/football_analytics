"""Shared 1 Hz locomotion engine: speed-mode semi-Markov chain plus steering toward targets.

Random inputs are passed in explicitly as per-step arrays (a "tape"), so that independent
players can be simulated in one vectorised loop while each consumes only its own random stream.
"""
from __future__ import annotations

import numpy as np

from core.schema import PITCH_LENGTH, PITCH_WIDTH
from simulation.player_simulator import MODE_DWELL_S, MODE_SPEED_RANGE, MODES

DWELL = np.array([MODE_DWELL_S[m] for m in MODES])
LOW = np.array([MODE_SPEED_RANGE[m][0] for m in MODES])
HIGH_FIXED = np.array([MODE_SPEED_RANGE[m][1] or 0.0 for m in MODES])
ACC_MAX = 4.2   # m/s per second
DEC_MAX = 5.2
N_UNIFORM = 8   # uniforms per player per step consumed by the engines


class MotionState:
    """Vectorised motion state for N players."""

    def __init__(self, n: int, pos: np.ndarray, vmax: np.ndarray, u0: np.ndarray):
        self.n = n
        self.pos = pos.astype(float).copy()
        self.heading = (u0[:, 0] * 2 - 1) * np.pi
        self.speed = np.zeros(n)
        self.mode = np.zeros(n, dtype=int)
        self.remaining = 1 + 5 * u0[:, 1]
        self.target_speed = 0.5 + u0[:, 2]
        self.vmax = vmax.astype(float)
        self.forced = np.zeros(n)  # seconds of forced mode remaining
        self.run_target = self.pos.copy()
        self.run_active = np.zeros(n, dtype=bool)

    def _sample_speed(self, idx: np.ndarray, u: np.ndarray, vcap: np.ndarray) -> None:
        m = self.mode[idx]
        lo = LOW[m]
        hi = np.where(m == 4, np.maximum(vcap[idx] * 0.97, 7.2), HIGH_FIXED[m])
        self.target_speed[idx] = lo + u * (np.maximum(hi, lo + 0.05) - lo)

    def update_modes(self, fractions: np.ndarray, U: np.ndarray, vcap: np.ndarray) -> None:
        """Advance the semi-Markov chain. fractions: (N,5) stationary time fractions; U: (N, >=3) uniforms."""
        self.remaining -= 1.0
        self.forced = np.maximum(self.forced - 1.0, 0.0)
        due = np.flatnonzero((self.remaining <= 0) & (self.forced <= 0))
        if due.size:
            w = fractions[due] / DWELL[None, :]
            w[np.arange(due.size), self.mode[due]] *= 0.15  # mostly switch mode
            w = w / w.sum(axis=1, keepdims=True)
            new_mode = np.minimum((U[due, 0][:, None] > np.cumsum(w, axis=1)).sum(axis=1), 4)
            self.mode[due] = new_mode
            self.remaining[due] = -np.log(1 - U[due, 1] * 0.999) * DWELL[new_mode] + 1.0
            self._sample_speed(due, U[due, 2], vcap)

    def force_mode(self, idx: np.ndarray, mode: int, duration: np.ndarray, u_speed: np.ndarray,
                   vcap: np.ndarray) -> None:
        if idx.size == 0:
            return
        self.mode[idx] = mode
        self.forced[idx] = duration
        self.remaining[idx] = duration
        self.run_active[idx] = False
        self._sample_speed(idx, u_speed, vcap)

    def _update_runs(self, targets: np.ndarray, u_ang: np.ndarray) -> np.ndarray:
        """High-intensity modes get a far run destination held for the duration of the run."""
        hi = self.mode >= 3
        self.run_active &= hi
        start = hi & ~self.run_active
        if start.any():
            idx = np.flatnonzero(start)
            d = targets[idx] - self.pos[idx]
            dist = np.hypot(d[:, 0], d[:, 1])
            ang = np.where(dist > 3.0, np.arctan2(d[:, 1], d[:, 0]), self.heading[idx] + (u_ang[idx] - 0.5))
            length = self.target_speed[idx] * np.maximum(self.remaining[idx], 2.0) + 6.0
            rt = self.pos[idx] + np.stack([np.cos(ang), np.sin(ang)], axis=1) * length[:, None]
            rt[:, 0] = np.where(rt[:, 0] > PITCH_LENGTH - 3, 2 * (PITCH_LENGTH - 3) - rt[:, 0], rt[:, 0])
            rt[:, 0] = np.where(rt[:, 0] < 3, 6 - rt[:, 0], rt[:, 0])
            rt[:, 1] = np.where(rt[:, 1] > PITCH_WIDTH - 3, 2 * (PITCH_WIDTH - 3) - rt[:, 1], rt[:, 1])
            rt[:, 1] = np.where(rt[:, 1] < 3, 6 - rt[:, 1], rt[:, 1])
            rt[:, 0] = np.clip(rt[:, 0], 3, PITCH_LENGTH - 3)
            rt[:, 1] = np.clip(rt[:, 1], 3, PITCH_WIDTH - 3)
            self.run_target[idx] = rt
            self.run_active[idx] = True
        out = targets.copy()
        out[self.run_active] = self.run_target[self.run_active]
        return out

    def step(self, targets: np.ndarray, vcap: np.ndarray, u_ang: np.ndarray, z_noise: np.ndarray) -> None:
        """Steer toward targets, update speed (accel-limited) and integrate position by 1 s."""
        targets = self._update_runs(targets, u_ang)
        d = targets - self.pos
        dist = np.hypot(d[:, 0], d[:, 1])
        desired = np.arctan2(d[:, 1], d[:, 0])
        diff = (desired - self.heading + np.pi) % (2 * np.pi) - np.pi
        # turn-rate limit falls with speed: ~200 deg/s walking, ~35 deg/s sprinting
        max_turn = np.deg2rad(np.interp(self.speed, [1.5, 7.0], [200.0, 35.0]))
        turn = np.clip(diff, -max_turn, max_turn)
        self.heading = (self.heading + turn + np.pi) % (2 * np.pi) - np.pi
        tgt = np.minimum(self.target_speed, vcap)
        cut = (np.abs(diff) > np.deg2rad(100)) & (self.speed > 4.0)  # must slow to re-orient
        tgt = np.where(cut, np.minimum(tgt, 3.0), tgt)
        tgt = np.where(dist < 2.0, np.minimum(tgt, np.maximum(dist, 0.6)), tgt)
        new_speed = np.clip(tgt, self.speed - DEC_MAX, self.speed + ACC_MAX)
        self.speed = np.clip(new_speed + 0.08 * z_noise, 0.0, self.vmax)
        self.pos[:, 0] += self.speed * np.cos(self.heading)
        self.pos[:, 1] += self.speed * np.sin(self.heading)
        out_x = (self.pos[:, 0] < 0.5) | (self.pos[:, 0] > PITCH_LENGTH - 0.5)
        out_y = (self.pos[:, 1] < 0.5) | (self.pos[:, 1] > PITCH_WIDTH - 0.5)
        self.heading = np.where(out_x, np.pi - self.heading, self.heading)
        self.heading = np.where(out_y, -self.heading, self.heading)
        self.pos[:, 0] = np.clip(self.pos[:, 0], 0.5, PITCH_LENGTH - 0.5)
        self.pos[:, 1] = np.clip(self.pos[:, 1], 0.5, PITCH_WIDTH - 0.5)


def fatigue_factor(t: np.ndarray | float, total_s: float, aerobic: np.ndarray | float,
                   final_window_s: float) -> np.ndarray:
    """F(t) = 1 - a*(t/T) - b*max(0,(t-(T-w))/w), a = 0.10 / aerobic capacity, b = 0.07."""
    t = np.asarray(t, dtype=float)
    a = 0.10 / np.asarray(aerobic, dtype=float)
    late = np.clip((t - (total_s - final_window_s)) / max(final_window_s, 1.0), 0.0, 1.0)
    return 1.0 - a * (t / total_s) - 0.07 * late


def apply_fatigue(fractions: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Scale run/HSR/sprint fractions by fatigue (F, F^3, F^4) and renormalise into walk."""
    out = fractions.copy()
    out[:, 2] *= f
    out[:, 3] *= f ** 3
    out[:, 4] *= f ** 4
    out[:, 0] = 1.0 - out[:, 1:].sum(axis=1)
    return out


def detect_movement_events(speed: np.ndarray, heading: np.ndarray, t0: float = 0.0) -> list[dict]:
    """Device-side event detection on true 1 Hz kinematics for one player.

    accel/decel: |dv/dt| >= 3 m/s^2 (a 1 s step satisfies the 0.5 s minimum); sprint: start of a
    run with speed >= 7 m/s; cod: heading change >= 45 deg in 1 s with entry speed >= 3 m/s.
    """
    events: list[dict] = []
    dv = np.diff(speed, prepend=speed[0])
    dh = np.abs((np.diff(heading, prepend=heading[0]) + np.pi) % (2 * np.pi) - np.pi)
    n = speed.size

    def runs(mask: np.ndarray) -> list[tuple[int, int]]:
        idx = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
        return list(zip(idx[0::2], idx[1::2]))

    for typ, mask, sgn in (("accel", dv >= 3.0, 1), ("decel", dv <= -3.0, -1)):
        for s, e in runs(mask):
            events.append({"type": typ, "i": int(s), "intensity": float(np.abs(dv[s:e]).max()),
                           "speed_before": float(speed[max(s - 1, 0)]), "speed_after": float(speed[min(e, n - 1)]),
                           "turn_deg": 0.0})
    for s, e in runs(speed >= 7.0):
        events.append({"type": "sprint", "i": int(s), "intensity": float(speed[s:e].max()),
                       "speed_before": float(speed[max(s - 1, 0)]), "speed_after": float(speed[min(e, n - 1)]),
                       "turn_deg": 0.0})
    prev_speed = np.concatenate([[speed[0]], speed[:-1]])
    for i in np.flatnonzero((dh >= np.deg2rad(45)) & (prev_speed >= 3.0)):
        events.append({"type": "cod", "i": int(i), "intensity": float(np.rad2deg(dh[i])),
                       "speed_before": float(prev_speed[i]), "speed_after": float(speed[min(i + 1, n - 1)]),
                       "turn_deg": float(np.rad2deg(dh[i]))})
    for ev in events:
        ev["t"] = float(t0 + ev["i"])
    return events
