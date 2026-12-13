"""Wire formats of the prototype sensors. Pure functions, no hardware needed, unit-tested.

- NMEA 0183 ($GNRMC / $GNGGA and other talkers) from the GNSS module over UART (Quectel L76K, u-blox M10).
- Bluetooth Heart Rate Measurement characteristic 0x2A37 (standard GATT, works with Polar / Garmin / Coospo straps).
- The prototype IMU packet our firmware sends over BLE notify (see firmware/), 20 bytes, little endian:
    uint32 t_ms | int16 ax ay az (mg) | int16 gx gy gz (0.1 dps) | uint16 seq | 2 padding bytes
- The SD-card log CSV written by the vest / wrist firmware.
- Temperature-matrix CSV exported by thermal camera apps (one temperature per cell, deg C).
"""
from __future__ import annotations

import io
import math
import struct
from dataclasses import dataclass

import numpy as np
import pandas as pd

KNOT_MS = 0.514444
IMU_FMT = "<IhhhhhhHxx"  # 2 padding bytes
IMU_LEN = struct.calcsize(IMU_FMT)  # 20 bytes
HR_SERVICE = "0000180d-0000-1000-8000-00805f9b34fb"
HR_MEASUREMENT = "00002a37-0000-1000-8000-00805f9b34fb"
IMU_SERVICE = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"   # placeholder UUIDs used by firmware/ (Nordic UART style)
IMU_NOTIFY = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"
LOG_COLUMNS = ["t_ms", "lat", "lon", "speed_kmh", "fix", "sats", "ax", "ay", "az", "gx", "gy", "gz"]


# ---------------------------------------------------------------- NMEA
def nmea_checksum_ok(sentence: str) -> bool:
    s = sentence.strip()
    if not s.startswith("$") or "*" not in s:
        return False
    body, cs = s[1:].split("*", 1)
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(cs[:2], 16)
    except ValueError:
        return False


def _deg(v: str, hemi: str) -> float:
    if not v:
        return float("nan")
    d = float(v)
    deg = int(d // 100)
    out = deg + (d - deg * 100) / 60
    return -out if hemi in ("S", "W") else out


def _utc_s(v: str) -> float:
    if not v:
        return float("nan")
    return int(v[0:2]) * 3600 + int(v[2:4]) * 60 + float(v[4:])


def parse_nmea(sentence: str) -> dict | None:
    """Parse one RMC or GGA sentence. Returns None for other sentence types or a bad checksum."""
    if not nmea_checksum_ok(sentence):
        return None
    f = sentence.strip()[1:].split("*")[0].split(",")
    kind = f[0][2:]
    if kind == "RMC" and len(f) >= 8:
        return {"type": "RMC", "utc_s": _utc_s(f[1]), "valid": f[2] == "A", "lat": _deg(f[3], f[4]),
                "lon": _deg(f[5], f[6]), "speed_ms": float(f[7]) * KNOT_MS if f[7] else float("nan")}
    if kind == "GGA" and len(f) >= 10:
        return {"type": "GGA", "utc_s": _utc_s(f[1]), "lat": _deg(f[2], f[3]), "lon": _deg(f[4], f[5]),
                "fix": int(f[6] or 0), "sats": int(f[7] or 0), "hdop": float(f[8]) if f[8] else float("nan"),
                "alt_m": float(f[9]) if f[9] else float("nan")}
    return None


def make_nmea(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}"


def latlon_to_local(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular projection to metres east / north of (lat0, lon0); fine over a pitch-sized area."""
    r = 6371000.0
    x = np.radians(np.asarray(lon) - lon0) * r * math.cos(math.radians(lat0))
    y = np.radians(np.asarray(lat) - lat0) * r
    return x, y


# ---------------------------------------------------------------- BLE heart rate (0x2A37)
def parse_heart_rate(data: bytes) -> dict:
    """Decode the standard Heart Rate Measurement characteristic."""
    flags = data[0]
    i = 1
    if flags & 0x01:
        hr = int.from_bytes(data[i:i + 2], "little")
        i += 2
    else:
        hr = data[i]
        i += 1
    contact = None
    if flags & 0x04:
        contact = bool(flags & 0x02)
    energy = None
    if flags & 0x08:
        energy = int.from_bytes(data[i:i + 2], "little")
        i += 2
    rr = []
    if flags & 0x10:
        while i + 1 < len(data):
            rr.append(int.from_bytes(data[i:i + 2], "little") / 1024 * 1000)  # 1/1024 s -> ms
            i += 2
    return {"hr_bpm": hr, "contact": contact, "energy_kj": energy, "rr_ms": rr}


# ---------------------------------------------------------------- prototype IMU packet
def pack_imu(t_ms: int, acc_g: tuple, gyro_dps: tuple, seq: int) -> bytes:
    a = [int(round(v * 1000)) for v in acc_g]
    g = [int(round(v * 10)) for v in gyro_dps]
    return struct.pack(IMU_FMT, t_ms, *a, *g, seq & 0xFFFF)


def parse_imu(data: bytes) -> dict:
    if len(data) != IMU_LEN:
        raise ValueError(f"IMU packet must be {IMU_LEN} bytes, got {len(data)}")
    t, ax, ay, az, gx, gy, gz, seq = struct.unpack(IMU_FMT, data)
    return {"t_ms": t, "ax": ax / 1000, "ay": ay / 1000, "az": az / 1000, "gx": gx / 10, "gy": gy / 10,
            "gz": gz / 10, "seq": seq}


# ---------------------------------------------------------------- SD-card log
def read_log_csv(data: bytes | str) -> pd.DataFrame:
    """Read the firmware log. Missing columns are added as NaN so partial loggers still load."""
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    df = pd.read_csv(io.StringIO(text), comment="#")
    df.columns = [c.strip().lower() for c in df.columns]
    for c in LOG_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df[LOG_COLUMNS].apply(pd.to_numeric, errors="coerce")


# ---------------------------------------------------------------- thermal matrix
@dataclass
class ThermalStats:
    rows: int
    cols: int
    min_c: float
    max_c: float
    mean_c: float
    left_mean_c: float
    right_mean_c: float


def read_thermal_matrix(data: bytes | str) -> np.ndarray:
    """Read a temperature-matrix CSV (comma or semicolon separated, decimal point or comma)."""
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    sep = ";" if ";" in text else ("\t" if "\t" in text else ",")  # ";" files use decimal commas
    rows = []
    for line in text.splitlines():
        cells = [c.strip().replace(",", ".") if sep == ";" else c.strip() for c in line.split(sep)]
        vals = []
        for c in cells:
            try:
                vals.append(float(c))
            except ValueError:
                pass
        if len(vals) >= 4:
            rows.append(vals)
    if not rows:
        raise ValueError("No numeric temperature rows found")
    width = min(len(r) for r in rows)
    return np.array([r[:width] for r in rows], dtype=float)


def thermal_stats(m: np.ndarray) -> ThermalStats:
    half = m.shape[1] // 2
    return ThermalStats(m.shape[0], m.shape[1], float(np.nanmin(m)), float(np.nanmax(m)), float(np.nanmean(m)),
                        float(np.nanmean(m[:, :half])), float(np.nanmean(m[:, half:])))
