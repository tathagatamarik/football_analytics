"""Module 2 - physical performance metrics from GPS and IMU tables.

All thresholds come from config/thresholds.yaml (see docs/METHODOLOGY.md section 2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.schema import SPEED_BANDS, Provenance
from utils.preprocessing import (assign_bands, band_edges_ms, count_accel_events, count_efforts)

EST = Provenance.ALGORITHMIC_ESTIMATE.value


def player_load_from_raw(ax: np.ndarray, ay: np.ndarray, az: np.ndarray) -> float:
    """Accelerometer-based player-load proxy: sum(sqrt(dax^2 + day^2 + daz^2)) / 100.

    Inputs in g at 100 Hz. Arbitrary units (AU). Vendor-agnostic proxy, not a proprietary metric.
    """
    d = np.sqrt(np.diff(ax) ** 2 + np.diff(ay) ** 2 + np.diff(az) ** 2)
    return float(d.sum() / 100.0)


def band_edges_for(players: pd.DataFrame, thresholds: dict, preset_name: str) -> dict[str, dict]:
    """{player_id: {band: (lo_ms, hi_ms)}} for the chosen preset (relative presets use profile max speed)."""
    preset = thresholds["presets"][preset_name]
    vmax = dict(zip(players["player_id"].astype(str), players["max_speed_ms"].astype(float)))
    return {pid: band_edges_ms(preset, v) for pid, v in vmax.items()}


def player_session_summary(gps: pd.DataFrame, imu: pd.DataFrame, players: pd.DataFrame, thresholds: dict,
                           preset_name: str = "absolute_default") -> pd.DataFrame:
    """One row per (session, player).

    total_dist = sum(dist_m) [m]; m_per_min = total_dist / minutes; band distance = sum(dist_m) where
    speed is in band; efforts = runs above the band floor lasting >= efforts.min_dwell_s; accel/decel =
    runs with |a| >= accel_events.threshold_ms2 lasting >= min_duration_s; player_load = sum of
    per-second accelerometer load increments (AU, proxy).
    """
    edges_by_player = band_edges_for(players, thresholds, preset_name)
    eff = thresholds["efforts"]
    acc_cfg = thresholds["accel_events"]
    load = (imu.groupby(["session_id", "player_id"], observed=True)["player_load_inc"].sum()
            if imu is not None and len(imu) else pd.Series(dtype=float))
    rows = []
    for (sid, pid), g in gps.groupby(["session_id", "player_id"], sort=True, observed=True):
        pid, sid = str(pid), str(sid)
        edges = edges_by_player.get(pid) or band_edges_ms(thresholds["presets"]["absolute_default"])
        sp = g["speed_ms"].to_numpy(float)
        dist = g["dist_m"].to_numpy(float)
        bands = assign_bands(sp, edges)
        row = {"session_id": sid, "player_id": pid}
        for b in SPEED_BANDS:
            row[f"dist_{b}"] = float(dist[bands == b].sum())
        hsr_e = spr_e = acc = dec = 0
        for _, gp in g.groupby("period", sort=True):
            s = gp["speed_ms"].to_numpy(float)
            hsr_e += len(count_efforts(s, edges["hsr"][0], 1.0, eff["min_dwell_s"], eff["merge_gap_s"]))
            spr_e += len(count_efforts(s, edges["sprint"][0], 1.0, eff["min_dwell_s"], eff["merge_gap_s"]))
            a, d = count_accel_events(gp["accel_ms2"].to_numpy(float), acc_cfg["threshold_ms2"], acc_cfg["min_duration_s"])
            acc += a
            dec += d
        minutes = len(g) / 60.0
        total = float(dist.sum())
        row.update({
            "minutes": minutes, "total_dist": total, "m_per_min": total / minutes if minutes else 0.0,
            "max_speed_ms": float(sp.max()) if sp.size else 0.0, "avg_speed_ms": float(sp.mean()) if sp.size else 0.0,
            "hsr_dist": row["dist_hsr"], "sprint_dist": row["dist_sprint"], "hsr_sprint_dist": row["dist_hsr"] + row["dist_sprint"],
            "hsr_efforts": hsr_e, "sprint_efforts": spr_e, "accel_count": acc, "decel_count": dec,
            "player_load": float(load.get((sid, pid), 0.0)) if len(load) else 0.0,
        })
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.merge(players[["player_id", "team_id", "position", "name"]].astype({"player_id": str}), on="player_id", how="left")
    out["max_speed_kmh"] = out["max_speed_ms"] * 3.6
    out["provenance"] = EST
    return out


def interval_trends(gps: pd.DataFrame, players: pd.DataFrame, thresholds: dict, preset_name: str,
                    bin_min: int = 15) -> pd.DataFrame:
    """Per player per time bin: distance, m/min, HSR+sprint distance. Bins are minutes from session start."""
    edges_by_player = band_edges_for(players, thresholds, preset_name)
    rows = []
    for (sid, pid), g in gps.groupby(["session_id", "player_id"], sort=True, observed=True):
        edges = edges_by_player[str(pid)]
        b = (g["t"].to_numpy() // (bin_min * 60)).astype(int)
        sp = g["speed_ms"].to_numpy(float)
        dist = g["dist_m"].to_numpy(float)
        hi = sp >= edges["hsr"][0]
        df = pd.DataFrame({"bin": b, "dist": dist, "hi": np.where(hi, dist, 0.0)})
        agg = df.groupby("bin").agg(dist=("dist", "sum"), hsr_sprint=("hi", "sum"), n=("dist", "size")).reset_index()
        agg["m_per_min"] = agg["dist"] / (agg["n"] / 60.0)
        agg["session_id"] = str(sid)
        agg["player_id"] = str(pid)
        rows.append(agg)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not out.empty:
        out["bin_label"] = (out["bin"] * bin_min).astype(str) + "-" + ((out["bin"] + 1) * bin_min).astype(str)
        out["provenance"] = EST
    return out


def team_kpis(summary: pd.DataFrame) -> dict:
    """Team-level KPI tiles for a session summary (sums and means across players)."""
    if summary.empty:
        return {}
    return {
        "players": int(summary["player_id"].nunique()),
        "total_dist": float(summary["total_dist"].sum()),
        "avg_dist": float(summary["total_dist"].mean()),
        "hsr_dist": float(summary["hsr_dist"].sum()),
        "sprint_efforts": int(summary["sprint_efforts"].sum()),
        "max_speed_ms": float(summary["max_speed_ms"].max()),
        "accel_count": int(summary["accel_count"].sum()),
        "decel_count": int(summary["decel_count"].sum()),
        "player_load": float(summary["player_load"].sum()),
    }


def band_distribution(summary: pd.DataFrame) -> pd.DataFrame:
    """Long format distance per speed band per player."""
    cols = [f"dist_{b}" for b in SPEED_BANDS]
    long = summary.melt(id_vars=["player_id", "team_id", "position"], value_vars=cols, var_name="band", value_name="dist_m")
    long["band"] = long["band"].str.replace("dist_", "", regex=False)
    return long
