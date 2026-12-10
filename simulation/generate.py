"""Orchestrates one coherent simulated dataset: match -> training -> IMU -> biomech -> history -> thermal."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import SETTINGS, SimulationSettings, load_thresholds
from core.schema import PITCH_LENGTH, PITCH_WIDTH, Provenance
from simulation.biomechanics_simulator import event_features, synthetic_session_events
from simulation.gps_simulator import derive_gps
from simulation.history_simulator import (build_sessions, history_profile, simulate_history,
                                          simulate_training_batch)
from simulation.imu_simulator import imu_summary, synthesize_window
from simulation.kinematics import detect_movement_events
from simulation.match_simulator import simulate_match
from simulation.player_simulator import build_squads
from simulation.rng import child_rng
from simulation.scenarios import DEFAULT_MODS, ScenarioSpec
from simulation.thermal_simulator import session_thermal
from utils.helpers import is_progressive, normalise_xy
from utils.preprocessing import aggregate_biomech, assign_bands, band_edges_ms, summarize_player_session

SIM = Provenance.SIMULATED.value
WINDOW_TYPES = ("accel", "decel", "cod", "sprint", "jump", "landing")


def _gps_frame(sid: str, pid: str, team: str, x, y, period, rng, edges, sigma) -> pd.DataFrame:
    g = derive_gps(x, y, period, rng, sigma)
    t = np.arange(x.size, dtype=float)
    df = pd.DataFrame({
        "session_id": sid, "player_id": pid, "team_id": team, "t": t, "period": period.astype(int),
        "match_minute": (t // 60).astype(int), "x": np.round(g["x"], 3), "y": np.round(g["y"], 3),
        "speed_ms": np.round(g["speed_ms"], 4), "accel_ms2": np.round(g["accel_ms2"], 4),
        "heading_deg": np.round(g["heading_deg"], 2), "dist_m": np.round(g["dist_m"], 4),
    })
    df["dist_m"] = np.round(np.concatenate([[0.0], np.hypot(np.diff(df["x"]), np.diff(df["y"]))]), 6)
    df.loc[df["period"].diff().fillna(0) != 0, "dist_m"] = 0.0
    df["speed_band"] = assign_bands(df["speed_ms"].to_numpy(), edges)
    df["provenance"] = SIM
    return df


def _imu_frame(sid: str, pid: str, speed, heading, asym, rng, rate) -> pd.DataFrame:
    s = imu_summary(speed, heading, asym, rng, rate)
    return pd.DataFrame({"session_id": sid, "player_id": pid, "t": np.arange(speed.size, dtype=float),
                         "acc_mag_mean": np.round(s["acc_mag_mean"], 4), "gyro_mag_mean": np.round(s["gyro_mag_mean"], 3),
                         "player_load_inc": np.round(s["player_load_inc"], 5), "activity_class": s["activity_class"],
                         "provenance": SIM})


def _events_and_features(seed, sid, pid, tr, speed, heading, fatigue, jumps_t, mods, total_s):
    raw = detect_movement_events(speed, heading)
    for jt in jumps_t:
        raw.append({"type": "jump", "i": jt, "t": float(jt), "intensity": 1.0, "speed_before": float(speed[jt]),
                    "speed_after": float(speed[jt]), "turn_deg": 0.0})
        raw.append({"type": "landing", "i": jt, "t": float(jt) + 0.5, "intensity": 1.0,
                    "speed_before": float(speed[jt]), "speed_after": float(speed[jt]), "turn_deg": 0.0})
    raw.sort(key=lambda e: (e["t"], e["type"]))
    rng = child_rng(seed, "biomech", pid, sid)
    mov, feats = [], []
    for k, ev in enumerate(raw):
        eid = f"{sid}-{pid}-E{k:04d}"
        fs = float(np.clip((1 - fatigue[min(int(ev["t"]), fatigue.size - 1)]) / 0.17, 0, 1))
        f = event_features(tr, ev, fs, mods, rng)
        mov.append({"event_id": eid, "player_id": pid, "session_id": sid, "t": ev["t"], "type": ev["type"],
                    "intensity": round(ev["intensity"], 4), "speed_before": round(ev["speed_before"], 4),
                    "speed_after": round(ev["speed_after"], 4), "turn_deg": round(ev["turn_deg"], 2),
                    "minute_in_session": round(ev["t"] / 60.0, 3), "provenance": SIM})
        feats.append({"event_id": eid, "player_id": pid, "session_id": sid, "t": ev["t"], "type": ev["type"],
                      "fatigue_state": round(fs, 4), **{k2: (round(v, 5) if np.isfinite(v) else np.nan) for k2, v in f.items()},
                      "provenance": SIM, "_speed_before": ev["speed_before"], "_intensity": ev["intensity"]})
    return mov, feats


def generate_dataset(seed: int = 42, scenario: str = "baseline", duration_min: float = 20,
                     targets: list[str] | None = None, cfg: SimulationSettings | None = None) -> dict[str, pd.DataFrame]:
    """Generate every DataBundle table. Deterministic in (seed, scenario, duration_min, targets)."""
    cfg = cfg or SETTINGS.simulation
    th = load_thresholds()
    edges = band_edges_ms(th["presets"]["absolute_default"])
    players, traits = build_squads(seed)
    sessions = build_sessions(cfg.reference_date, cfg.history_days, duration_min, cfg.full_res_training_sessions)
    spec = ScenarioSpec.build(scenario, seed, targets)
    match_row = sessions[(sessions["type"] == "match") & (sessions["day_index"] == 0)].iloc[0]
    msid = match_row.session_id
    starters = [traits[p] for p in players.loc[players["is_starter"], "player_id"]]
    all_pids = list(players["player_id"])

    base_match = simulate_match(starters, duration_min, child_rng(seed, "match"))
    mmods = spec.match_mods()
    match = simulate_match(starters, duration_min, child_rng(seed, "match"), mmods) if mmods else base_match
    total_s = match.t.size

    gps_frames, imu_frames, mov_rows, feat_rows = [], [], [], []
    stored: dict[str, dict[int, dict]] = {p: {} for p in all_pids}
    base: dict[str, dict[str, dict]] = {p: {} for p in all_pids}

    def kin(res, j, sid, pid, period, day, raw_mirror):
        X, Y, S, H = res.x[:, j], res.y[:, j], res.speed[:, j], res.heading[:, j]
        if raw_mirror:
            X = np.where(period == 1, X, PITCH_LENGTH - X)
            Y = np.where(period == 1, Y, PITCH_WIDTH - Y)
        mods = spec.modifiers(pid, day)
        tr = traits[pid]
        g = _gps_frame(sid, pid, tr.team_id, X, Y, period, child_rng(seed, "gnss", pid, sid), edges, cfg.gnss_sigma_m)
        im = _imu_frame(sid, pid, S, H, tr.asym_base + mods["asym_add"], child_rng(seed, "imu", pid, sid), cfg.imu_rate_hz)
        met = summarize_player_session(g, im, th)
        return g, im, met, S, H

    # ---- selected match -------------------------------------------------------------------
    for j, pid in enumerate(match.player_ids):
        g, im, met, S, H = kin(match, j, msid, pid, match.period, 0, True)
        gps_frames.append(g); imu_frames.append(im)
        stored[pid][0] = met
        if match is base_match or pid not in mmods:
            base[pid]["MD"] = met  # history is based on the match as stored
        else:  # match-modified target: baseline comes from the unmodified match
            base[pid]["MD"] = kin(base_match, j, msid, pid, base_match.period, 0, True)[2]
        jt = [t for (jj, t) in match.jumps if jj == j]
        mv, ft = _events_and_features(seed, msid, pid, traits[pid], S, H, match.fatigue[:, j], jt,
                                      spec.modifiers(pid, 0), total_s)
        mov_rows += mv; feat_rows += ft

    # ---- full-resolution training sessions ------------------------------------------------
    for srow in sessions[(sessions["type"] == "training") & sessions["has_full_res"]].itertuples():
        sid, day, md = srow.session_id, int(srow.day_index), srow.md_label
        batch_tr, batch_mod, batch_rng, owner = [], [], [], []
        for pid in all_pids:
            batch_tr.append(traits[pid]); batch_mod.append(dict(DEFAULT_MODS))
            batch_rng.append(child_rng(seed, "training", pid, sid)); owner.append((pid, "base"))
        for pid in all_pids:
            if spec.is_modified(pid, day):
                batch_tr.append(traits[pid]); batch_mod.append(spec.modifiers(pid, day))
                batch_rng.append(child_rng(seed, "training", pid, sid)); owner.append((pid, "mod"))
        res = simulate_training_batch(batch_tr, batch_mod, md, srow.duration_min, batch_rng)
        period = np.ones(res.x.shape[0], dtype=int)
        idx = {o: k for k, o in enumerate(owner)}
        for pid in all_pids:
            j_store = idx.get((pid, "mod"), idx[(pid, "base")])
            g, im, met, S, H = kin(res, j_store, sid, pid, period, day, False)
            gps_frames.append(g); imu_frames.append(im)
            stored[pid][day] = met
            base[pid][md] = met if j_store == idx[(pid, "base")] else kin(res, idx[(pid, "base")], sid, pid, period, day, False)[2]
            jt = [t for (jj, t) in res.jumps if jj == j_store]
            mv, ft = _events_and_features(seed, sid, pid, traits[pid], S, H, res.fatigue[:, j_store], jt,
                                          spec.modifiers(pid, day), res.x.shape[0])
            mov_rows += mv; feat_rows += ft

    gps = pd.concat(gps_frames, ignore_index=True)
    imu = pd.concat(imu_frames, ignore_index=True)
    movement_events = pd.DataFrame(mov_rows)
    feats = pd.DataFrame(feat_rows)

    # ---- IMU windows (selected match, capped per type per player) ---------------------------
    win_frames = []
    mfeat = feats[feats["session_id"] == msid]
    for (pid, typ), grp in mfeat.groupby(["player_id", "type"], sort=True):
        if typ not in WINDOW_TYPES:
            continue
        k = min(len(grp), cfg.imu_window_events_per_type)
        pick = grp.iloc[np.unique(np.linspace(0, len(grp) - 1, k).round().astype(int))]
        for r in pick.itertuples():
            f = {c: getattr(r, c) for c in ("trunk_pitch_deg", "trunk_ang_vel_dps", "lr_asymmetry_pct",
                                            "landing_impact_g", "ground_contact_proxy", "cod_yaw_rate_dps",
                                            "decel_peak_ms2")}
            f["speed_before"] = float(grp.loc[r.Index, "_speed_before"])
            f["intensity"] = float(grp.loc[r.Index, "_intensity"])
            w = synthesize_window(typ, f, child_rng(seed, "imuwin", r.event_id), cfg.imu_rate_hz, cfg.imu_window_half_s)
            wdf = pd.DataFrame({k2: np.round(v, 4) for k2, v in w.items()})
            wdf.insert(0, "sample", np.arange(len(wdf)))
            wdf.insert(0, "event_id", r.event_id)
            wdf["provenance"] = SIM
            win_frames.append(wdf)
    imu_windows = pd.concat(win_frames, ignore_index=True) if win_frames else pd.DataFrame()
    biomech_features = feats.drop(columns=["_speed_before", "_intensity"])

    # ---- history ----------------------------------------------------------------------------
    week = {}
    for team in ("HOM", "AWY"):
        wf = child_rng(seed, "week", team).normal(1.0, 0.06, 8)
        week[team] = {w: float(wf[w + 7]) for w in range(-7, 1)}
    hist_rows = []
    for pid in all_pids:
        prof = base[pid]
        if "MD" not in prof:  # unused substitute: compensatory session on match day
            prof["MD"] = {m: v * (0.6 if m != "max_speed_ms" else 0.95) for m, v in prof["MD-3"].items()}
            stored[pid][0] = dict(prof["MD"])
        prof = history_profile(prof)
        hist_rows += simulate_history(pid, prof, sessions, stored[pid], spec.modifiers, child_rng(seed, "history", pid),
                                      week[traits[pid].team_id], traits[pid].max_speed_ms, cfg.reference_date)
        base[pid] = prof
    load_history = pd.DataFrame(hist_rows)
    load_history["provenance"] = SIM
    for c in ("total_dist", "hsr_dist", "sprint_dist", "player_load", "max_speed_ms", "duration_min"):
        load_history[c] = load_history[c].astype(float).round(3)

    # ---- biomech daily + thermal ------------------------------------------------------------
    bd_rows, th_rows = [], []
    feat_groups = {k: g for k, g in biomech_features.groupby(["player_id", "session_id"], sort=False)}
    for r in load_history[load_history["session_type"] != "off"].itertuples():
        pid, sid, day = r.player_id, r.session_id, int(r.day_index)
        tr = traits[pid]
        mods = spec.modifiers(pid, day)
        if (pid, sid) in feat_groups:
            ev = feat_groups[(pid, sid)]
        else:
            rng = child_rng(seed, "biomech_hist", pid, sid)
            counts = {"accel": max(int(r.accel_count), 3), "decel": max(int(r.decel_count), 3),
                      "cod": int(round(0.5 * r.accel_count + 3)), "sprint": max(1, int(round(r.sprint_dist / 40.0))),
                      "landing": int(rng.poisson(4)) + 3}
            evs = synthetic_session_events(counts, r.duration_min * 60, rng)
            ev = pd.DataFrame([{"type": e["type"], **event_features(tr, e, float(rng.uniform(0, 0.6)), mods, rng)}
                               for e in evs])
        agg = aggregate_biomech(ev)
        bd_rows.append({"player_id": pid, "session_id": sid, "date": r.date, "day_index": day,
                        **{k: (round(v, 5) if isinstance(v, float) and np.isfinite(v) else v) for k, v in agg.items()},
                        "provenance": SIM})
        load_rel = r.player_load / max(base[pid]["MD"]["player_load"], 1e-6)
        for row in session_thermal(tr, load_rel, mods, child_rng(seed, "thermal", pid, sid)):
            th_rows.append({"player_id": pid, "session_id": sid, "date": r.date, "day_index": day, **row,
                            "provenance": SIM})
    biomech_daily = pd.DataFrame(bd_rows)
    thermal = pd.DataFrame(th_rows)

    # ---- match events -----------------------------------------------------------------------
    tcfg = th["tactical"]
    ev_rows = []
    for k, e in enumerate(sorted(match.events, key=lambda e: e["t"])):
        per = int(e["period"])
        team = "HOM" if e["team"] == 0 else "AWY"
        x, y, ex, ey = e["x"], e["y"], e["end_x"], e["end_y"]
        if per == 2:
            x, y, ex, ey = PITCH_LENGTH - x, PITCH_WIDTH - y, PITCH_LENGTH - ex, PITCH_WIDTH - ey
        nx, ny = normalise_xy(x, y, team, per)
        enx, eny = normalise_xy(ex, ey, team, per)
        dx, dy = float(enx - nx), float(eny - ny)
        prog = bool(is_progressive(nx, ny, enx, eny, tcfg["progressive_min_gain_m"], tcfg["progressive_rel_gain"])) \
            if e["type"] == "pass" else False
        ev_rows.append({"event_id": f"{msid}-EV{k:05d}", "session_id": msid, "t": float(e["t"]), "period": per,
                        "match_minute": int(e["t"] // 60), "possession_id": int(e["possession_id"]), "team_id": team,
                        "type": e["type"], "player_id": match.player_ids[e["player"]],
                        "receiver_id": match.player_ids[e["receiver"]] if e["receiver"] >= 0 else "",
                        "x": round(float(x), 3), "y": round(float(y), 3), "end_x": round(float(ex), 3),
                        "end_y": round(float(ey), 3), "success": bool(e["success"]),
                        "length_m": round(float(np.hypot(dx, dy)), 3),
                        "angle_deg": round(float(np.degrees(np.arctan2(dy, dx))), 2), "progressive": prog,
                        "provenance": SIM})
    match_events = pd.DataFrame(ev_rows)

    # ---- fusion demo (one player, simulated truth + two measurement models) -------------------
    fj = match.player_ids.index("HOM-08")
    t0, t1 = min(60, total_s - 2), min(total_s, 360)
    per = match.period[t0:t1]
    tx = np.where(per == 1, match.x[t0:t1, fj], PITCH_LENGTH - match.x[t0:t1, fj])
    ty = np.where(per == 1, match.y[t0:t1, fj], PITCH_WIDTH - match.y[t0:t1, fj])
    fr = child_rng(seed, "fusion")
    lag = 2.0
    vx = tx + fr.normal(0, 1.0, tx.size) + 0.02 * (ty - 34)
    vy = ty + fr.normal(0, 1.0, ty.size)
    drop = fr.random(tx.size) < 0.12
    vx[drop] = np.nan; vy[drop] = np.nan
    fusion_demo = pd.DataFrame({"player_id": "HOM-08", "t": np.arange(t0, t1, dtype=float),
                                "truth_x": np.round(tx, 3), "truth_y": np.round(ty, 3),
                                "gnss_x": np.round(tx + fr.normal(0, 0.4, tx.size), 3),
                                "gnss_y": np.round(ty + fr.normal(0, 0.4, ty.size), 3),
                                "video_t": np.arange(t0, t1, dtype=float) + lag,
                                "video_x": np.round(vx, 3), "video_y": np.round(vy, 3), "provenance": SIM})

    scenario_log = pd.DataFrame(spec.log_rows(f"{cfg.reference_date}T00:00:00"),
                                columns=["scenario_id", "player_id", "parameters", "applied_at", "provenance"])
    meta = pd.DataFrame([{"seed": seed, "scenario": scenario, "duration_min": duration_min,
                          "targets": ",".join(spec.targets()), "match_session_id": msid,
                          "reference_date": cfg.reference_date}])
    return {
        "players": players, "sessions": sessions, "gps": gps, "imu_summary": imu, "imu_windows": imu_windows,
        "movement_events": movement_events, "biomech_features": biomech_features, "biomech_daily": biomech_daily,
        "thermal": thermal, "match_events": match_events, "load_history": load_history,
        "scenario_log": scenario_log, "fusion_demo": fusion_demo, "meta": meta,
    }
