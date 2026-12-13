"""Football sensor registry and the mapping from connector records to the app's tables (core/schema.py).

The mapped tables have exactly the columns of TABLE_SPECS, so a DeviceSource can hand them to the existing analytics
unchanged. Provenance is 'measured' only in device mode; placeholder records are labelled 'simulated'.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from connectors import base as B
from connectors import protocols as P
from core.schema import TABLE_SPECS

SPORT = "football"


@dataclass
class Slot:
    key: str
    connector: type
    feeds: str          # app tables / pages it feeds
    budget_item: str    # matching row in the lean budget sheet
    phase: str          # Phase 1 (buy now) / Phase 2 (deferred)


SLOTS = [
    Slot("vest_log", B.SdCardLogConnector, "gps, imu_summary -> Team Performance, Player Intelligence, Load",
         "Vest unit: L76K GNSS + MPU-6050 + ESP32-S3 + microSD", "Phase 1"),
    Slot("gnss_live", B.GnssSerialConnector, "gps (bench test or live laptop link)", "L76K GNSS module", "Phase 1"),
    Slot("heart_rate", B.HeartRateBleConnector, "load_history (internal load)", "BLE heart-rate strap", "Phase 2"),
    Slot("thermal", B.ThermalExportConnector, "thermal -> Thermal Intelligence", "HIKMICRO Mini2 / TOPDON TC001",
         "Phase 1"),
    Slot("gateway", B.MqttGatewayConnector, "live summaries during training", "ESP32-S3 Wi-Fi (no extra cost)",
         "Phase 2"),
]


def _prov(mode: str) -> str:
    return "measured" if mode == "device" else "simulated"


def log_to_tables(log: pd.DataFrame, player_id: str, session_id: str, mode: str,
                  team_id: str = "HOME") -> dict[str, pd.DataFrame]:
    """SD-card log (10 Hz GNSS + IMU) -> gps (1 Hz) and imu_summary (1 Hz) tables."""
    from config.settings import load_thresholds
    from utils.preprocessing import assign_bands, band_edges_ms

    df = log.copy()
    df = df[(df["fix"].fillna(1) > 0) & df["lat"].notna() & df["lon"].notna()]
    if df.empty:
        return {"gps": pd.DataFrame(columns=list(TABLE_SPECS["gps"])),
                "imu_summary": pd.DataFrame(columns=list(TABLE_SPECS["imu_summary"]))}
    df["t"] = (df["t_ms"] - df["t_ms"].iloc[0]) / 1000.0
    df["sec"] = df["t"].astype(int)
    x, y = P.latlon_to_local(df["lat"].to_numpy(), df["lon"].to_numpy(), df["lat"].iloc[0], df["lon"].iloc[0])
    df["x"], df["y"] = x, y
    g = df.groupby("sec").agg(x=("x", "mean"), y=("y", "mean"), speed_kmh=("speed_kmh", "mean")).reset_index()
    sp = (g["speed_kmh"] / 3.6).to_numpy()
    gps = pd.DataFrame({
        "session_id": session_id, "player_id": player_id, "team_id": team_id, "t": g["sec"].astype(float),
        "period": 1, "match_minute": (g["sec"] // 60).astype(int), "x": g["x"].round(3), "y": g["y"].round(3),
        "speed_ms": np.round(sp, 4), "accel_ms2": np.round(np.gradient(sp) if len(sp) > 1 else np.zeros(len(sp)), 4),
        "heading_deg": np.round(np.degrees(np.arctan2(np.gradient(g["y"]), np.gradient(g["x"])))
                                if len(g) > 1 else np.zeros(len(g)), 2),
        "dist_m": np.round(np.concatenate([[0.0], np.hypot(np.diff(g["x"]), np.diff(g["y"]))]), 4),
    })
    edges = band_edges_ms(load_thresholds()["presets"]["absolute_default"])
    gps["speed_band"] = assign_bands(gps["speed_ms"].to_numpy(), edges)
    gps["provenance"] = _prov(mode)

    acc = np.sqrt(df["ax"] ** 2 + df["ay"] ** 2 + df["az"] ** 2)
    gyr = np.sqrt(df["gx"] ** 2 + df["gy"] ** 2 + df["gz"] ** 2)
    jerk = np.sqrt(df["ax"].diff() ** 2 + df["ay"].diff() ** 2 + df["az"].diff() ** 2).fillna(0)
    df["acc"], df["gyr"], df["jerk"] = acc, gyr, jerk
    s = df.groupby("sec").agg(acc=("acc", "mean"), gyr=("gyr", "mean"), load=("jerk", "sum")).reset_index()
    imu = pd.DataFrame({"session_id": session_id, "player_id": player_id, "t": s["sec"].astype(float),
                        "acc_mag_mean": s["acc"].round(4), "gyro_mag_mean": s["gyr"].round(3),
                        "player_load_inc": (s["load"] / 100).round(5),
                        "activity_class": np.where(gps.set_index("t")["speed_ms"].reindex(s["sec"].astype(float))
                                                   .fillna(0).to_numpy() > 4.0, "running", "low"),
                        "provenance": _prov(mode)})
    return {"gps": gps[list(TABLE_SPECS["gps"])], "imu_summary": imu[list(TABLE_SPECS["imu_summary"])]}


def map_records(slot_key: str, records: list[dict], mode: str, player_id: str = "P01",
                session_id: str = "S-LIVE") -> dict[str, pd.DataFrame]:
    """Map connector records to app tables (or a summary table where no app table exists yet)."""
    if not records:
        return {}
    if slot_key == "vest_log":
        return log_to_tables(pd.DataFrame(records), player_id, session_id, mode)
    if slot_key == "gnss_live":
        r = pd.DataFrame([x for x in records if x.get("type") == "RMC"])
        if r.empty:
            return {}
        log = pd.DataFrame({"t_ms": np.arange(len(r)) * 100, "lat": r["lat"], "lon": r["lon"],
                            "speed_kmh": r["speed_ms"] * 3.6, "fix": 1, "sats": np.nan, "ax": 0.0, "ay": 0.0,
                            "az": 1.0, "gx": 0.0, "gy": 0.0, "gz": 0.0})
        return {"gps": log_to_tables(log, player_id, session_id, mode)["gps"]}
    if slot_key == "heart_rate":
        hr = pd.DataFrame(records)
        return {"heart_rate_summary": pd.DataFrame([{
            "player_id": player_id, "session_id": session_id, "hr_mean_bpm": hr["hr_bpm"].mean(),
            "hr_max_bpm": hr["hr_bpm"].max(), "samples": len(hr), "provenance": _prov(mode)}])}
    if slot_key == "thermal":
        s = records[0]
        return {"thermal": pd.DataFrame([{
            "player_id": player_id, "session_id": session_id, "date": pd.Timestamp.today().normalize(),
            "day_index": 0, "region": "thigh_front", "side": "both", "pre_c": np.nan, "post_c": s["mean_c"],
            "delta_c": np.nan, "lr_diff_c": s["left_mean_c"] - s["right_mean_c"], "provenance": _prov(mode)}])}
    if slot_key == "gateway":
        return {"live_summaries": pd.DataFrame(records)}
    return {}
