"""Time-stepped (1 Hz) team-shape match model with possession, passes, shots, tackles and duels.

Simulated in a 'home frame' where HOM always attacks +x; raw output coordinates mirror
period 2 so that teams swap ends at half-time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.schema import PITCH_LENGTH, PITCH_WIDTH
from simulation.event_generator import choose_receiver, nearest, pass_success_probability
from simulation.kinematics import MotionState, apply_fatigue, fatigue_factor
from simulation.player_simulator import PlayerTraits

STOP_FRACTIONS = np.array([0.88, 0.12, 0.0, 0.0, 0.0])


@dataclass
class MatchResult:
    player_ids: list[str]
    team_ids: list[str]
    t: np.ndarray            # (T,)
    period: np.ndarray       # (T,)
    x: np.ndarray            # (T, N) home frame, true
    y: np.ndarray
    speed: np.ndarray        # (T, N) true
    heading: np.ndarray      # (T, N) radians, home frame
    in_play: np.ndarray      # (T,)
    events: list[dict]       # home-frame coordinates
    jumps: list[tuple[int, int]]  # (player index, t)
    fatigue: np.ndarray      # (T, N)


def _to_home(xn: np.ndarray, yn: np.ndarray, is_away: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.where(is_away, PITCH_LENGTH - xn, xn), np.where(is_away, PITCH_WIDTH - yn, yn)


def simulate_match(traits: list[PlayerTraits], duration_min: float, rng: np.random.Generator,
                   player_mods: dict[str, dict] | None = None) -> MatchResult:
    """Run the coupled match simulation for 22 starters.

    player_mods: optional {player_id: {receive_mult, vmax_mult, hsr_mult, sprint_mult}} (scenario injection).
    """
    player_mods = player_mods or {}
    pm = [player_mods.get(p.player_id, {}) for p in traits]
    n = len(traits)
    total = int(round(duration_min * 60))
    half = total // 2
    final_window = 15 * 60 * duration_min / 90.0
    pids = [p.player_id for p in traits]
    team_ids = [p.team_id for p in traits]
    is_away = np.array([tid == "AWY" for tid in team_ids])
    team = is_away.astype(int)
    sign = np.where(is_away, -1.0, 1.0)  # attack direction in home frame
    anchor = np.array([p.anchor for p in traits], dtype=float)
    is_gk = np.array([p.position == "GK" for p in traits])
    fwd_role = np.array([p.position in ("W", "ST", "AM", "FB") for p in traits])
    base_frac = np.array([p.mode_fractions for p in traits])
    base_frac[:, 3] *= np.array([m.get("hsr_mult", 1.0) for m in pm])
    base_frac[:, 4] *= np.array([m.get("sprint_mult", 1.0) for m in pm])
    base_frac[:, 0] = 1.0 - base_frac[:, 1:].sum(axis=1)
    vmax = np.array([p.max_speed_ms * m.get("vmax_mult", 1.0) for p, m in zip(traits, pm)])
    aerobic = np.array([p.aerobic_capacity for p in traits])
    rweight = np.array([p.receive_weight * m.get("receive_mult", 1.0) for p, m in zip(traits, pm)])
    st_idx = {tm: int(np.flatnonzero((team == tm) & np.array([p.position == "ST" for p in traits]))[0]) for tm in (0, 1)}
    gk_idx = {tm: int(np.flatnonzero((team == tm) & is_gk)[0]) for tm in (0, 1)}

    def kickoff_positions(kick_team: int) -> np.ndarray:
        xn = np.clip(anchor[:, 0] * 0.5, 3, 50)
        yn = anchor[:, 1]
        hx, hy = _to_home(xn, yn, is_away)
        p = np.stack([hx, hy], axis=1)
        p[st_idx[kick_team]] = [PITCH_LENGTH / 2 - 0.5 * sign[st_idx[kick_team]], PITCH_WIDTH / 2]
        return p

    motion = MotionState(n, kickoff_positions(0), vmax, rng.random((n, 3)))
    wander = rng.normal(0, 3.0, (n, 2))

    X = np.zeros((total, n)); Y = np.zeros((total, n)); S = np.zeros((total, n)); H = np.zeros((total, n))
    FAT = np.zeros((total, n))
    in_play_arr = np.zeros(total, dtype=bool)
    period_arr = np.where(np.arange(total) < half, 1, 2)
    events: list[dict] = []
    jumps: list[tuple[int, int]] = []

    poss_team = 0
    carrier = st_idx[0]
    in_play = True
    stoppage = 0
    hold = rng.exponential(3.0) + 1.0
    possession_id = 1
    restart_team = None
    restart_carrier = None

    def turnover(new_carrier: int, t: int) -> None:
        nonlocal poss_team, carrier, hold, possession_id
        poss_team = team[new_carrier]
        carrier = new_carrier
        hold = rng.exponential(3.0) + 1.0
        possession_id += 1
        f = fatigue_factor(t, total, aerobic, final_window)
        att = np.flatnonzero((team == poss_team) & fwd_role & (rng.random(n) < 0.45 * f))
        dfn = np.flatnonzero((team != poss_team) & ~is_gk & (rng.random(n) < 0.35 * f))
        motion.force_mode(att, 4 if rng.random() < 0.5 else 3, rng.uniform(2, 5, att.size), rng.random(att.size), vmax)
        motion.force_mode(dfn, 3, rng.uniform(2, 4, dfn.size), rng.random(dfn.size), vmax)

    def start_stoppage(seconds: int, next_team: int, next_carrier: int) -> None:
        nonlocal in_play, stoppage, restart_team, restart_carrier
        in_play = False
        stoppage = seconds
        restart_team = next_team
        restart_carrier = next_carrier

    for t in range(total):
        if t == half:
            motion.pos = kickoff_positions(1)
            poss_team, carrier, in_play, stoppage = 1, st_idx[1], True, 0
            possession_id += 1
            hold = rng.exponential(3.0) + 1.0
        f = fatigue_factor(t, total, aerobic, final_window)
        FAT[t] = f
        ball = motion.pos[carrier].copy()
        ball_xn = np.where(is_away, PITCH_LENGTH - ball[0], ball[0])
        ball_yn = np.where(is_away, PITCH_WIDTH - ball[1], ball[1])
        has_ball = team == poss_team
        shift = (ball_xn - 52.5) * 0.45 + np.where(has_ball, 8.0, -6.0)
        width = np.where(has_ball, 1.15, 0.82)
        wander += -wander / 20.0 + rng.normal(0, 3.0 * np.sqrt(2 / 20.0), (n, 2))
        xn = np.where(is_gk, np.clip(anchor[:, 0] + shift * 0.2, 3, 18), np.clip(anchor[:, 0] + shift, 3, 102))
        yn = np.clip(34 + (anchor[:, 1] - 34) * width + (ball_yn - 34) * 0.25, 2, 66)
        xn = xn + np.where(is_gk, 0.3, 1.0) * wander[:, 0]
        yn = yn + np.where(is_gk, 0.3, 1.0) * wander[:, 1]
        tx, ty = _to_home(xn, yn, is_away)
        targets = np.stack([np.clip(tx, 1, PITCH_LENGTH - 1), np.clip(ty, 1, PITCH_WIDTH - 1)], axis=1)

        if in_play:
            frac = apply_fatigue(base_frac, f)
            # carrier dribbles toward goal
            targets[carrier] = [ball[0] + 10 * sign[carrier], ball[1] + (PITCH_WIDTH / 2 - ball[1]) * 0.2]
            # nearest 2 defenders press
            opp = np.flatnonzero((team != poss_team) & ~is_gk)
            d_opp = np.hypot(motion.pos[opp, 0] - ball[0], motion.pos[opp, 1] - ball[1])
            pressers = opp[np.argsort(d_opp)[:2]]
            targets[pressers] = ball
        else:
            frac = np.tile(STOP_FRACTIONS, (n, 1))
        U = rng.random((n, 4))
        motion.update_modes(frac, U, vmax)
        if in_play:
            motion.target_speed[carrier] = min(motion.target_speed[carrier], 5.5)
        vcap = vmax * (1 - 0.3 * (1 - f))
        motion.step(targets, vcap, U[:, 3], rng.normal(size=n))
        X[t], Y[t], S[t], H[t] = motion.pos[:, 0], motion.pos[:, 1], motion.speed, motion.heading
        in_play_arr[t] = in_play
        pos = motion.pos
        period = 1 if t < half else 2

        if not in_play:
            stoppage -= 1
            if stoppage <= 0:
                in_play = True
                poss_team = restart_team
                carrier = restart_carrier
                hold = rng.exponential(3.0) + 1.0
                possession_id += 1
            continue

        ball = pos[carrier]
        opp_idx = np.flatnonzero(team != team[carrier])
        mate_idx = np.flatnonzero(team == team[carrier])
        tackler, d_tackle = nearest(pos, opp_idx, ball)
        bxn = ball[0] if team[carrier] == 0 else PITCH_LENGTH - ball[0]
        byn = ball[1] if team[carrier] == 0 else PITCH_WIDTH - ball[1]

        # 1) tackle attempt
        if d_tackle < 2.0 and rng.random() < 0.10:
            won = rng.random() < 0.55
            events.append(dict(t=t, period=period, possession_id=possession_id, team=team[tackler], type="tackle",
                               player=tackler, receiver=carrier, x=pos[tackler, 0], y=pos[tackler, 1],
                               end_x=pos[tackler, 0], end_y=pos[tackler, 1], success=won))
            if won:
                turnover(tackler, t)
            continue
        # 2) shot
        if bxn > 86 and abs(byn - 34) < 20 and rng.random() < 0.12:
            goal = rng.random() < 0.12
            gx = PITCH_LENGTH if sign[carrier] > 0 else 0.0
            gy = PITCH_WIDTH / 2 + rng.uniform(-3.5, 3.5)
            events.append(dict(t=t, period=period, possession_id=possession_id, team=team[carrier], type="shot",
                               player=carrier, receiver=-1, x=ball[0], y=ball[1], end_x=gx, end_y=gy, success=goal))
            other = 1 - team[carrier]
            if goal:
                start_stoppage(35, other, st_idx[other])
            else:
                start_stoppage(20, other, gk_idx[other])
            continue
        # 3) out of play
        if rng.random() < 0.008:
            other = 1 - team[carrier]
            nc, _ = nearest(pos, np.flatnonzero((team == other) & ~is_gk), ball)
            start_stoppage(int(rng.integers(12, 35)), other, nc)
            continue
        # 4) pass
        hold -= 1
        if hold > 0:
            continue
        recv = choose_receiver(carrier, pos, team, sign, rweight, rng)
        if recv is None:
            hold = 1.0
            continue
        length = float(np.hypot(*(pos[recv] - ball)))
        _, d_rec_opp = nearest(pos, opp_idx, pos[recv])
        p = pass_success_probability(length, d_rec_opp, d_tackle)
        ok = rng.random() < p
        events.append(dict(t=t, period=period, possession_id=possession_id, team=team[carrier], type="pass",
                           player=carrier, receiver=recv, x=ball[0], y=ball[1], end_x=pos[recv, 0],
                           end_y=pos[recv, 1], success=ok))
        if length > 28 and d_rec_opp < 3.0:
            opp_duel, _ = nearest(pos, opp_idx, pos[recv])
            for who, won in ((recv, ok), (opp_duel, not ok)):
                events.append(dict(t=t, period=period, possession_id=possession_id, team=team[who],
                                   type="aerial_duel", player=who, receiver=-1, x=pos[who, 0], y=pos[who, 1],
                                   end_x=pos[who, 0], end_y=pos[who, 1], success=won))
                jumps.append((who, t))
        if ok:
            carrier = recv
            hold = rng.exponential(3.0) + 1.0
        else:
            interceptor, _ = nearest(pos, opp_idx, pos[recv])
            events.append(dict(t=t, period=period, possession_id=possession_id + 1,
                               team=team[interceptor], type="interception", player=interceptor, receiver=-1,
                               x=pos[interceptor, 0], y=pos[interceptor, 1], end_x=pos[interceptor, 0],
                               end_y=pos[interceptor, 1], success=True))
            turnover(interceptor, t)
        _ = mate_idx

    return MatchResult(player_ids=pids, team_ids=team_ids, t=np.arange(total, dtype=float), period=period_arr,
                       x=X, y=Y, speed=S, heading=H, in_play=in_play_arr, events=events, jumps=jumps, fatigue=FAT)
