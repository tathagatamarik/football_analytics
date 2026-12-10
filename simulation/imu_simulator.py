"""Trunk-mounted IMU model (upper back), 100 Hz, units: g and deg/s.

Signals: gravity on the vertical axis, step-frequency vertical oscillation whose amplitude
rises with speed, mediolateral sway at half step frequency, forward acceleration from
kinematics, yaw rate from heading change and sensor noise. Alternate steps carry a
left/right amplitude ratio that encodes the asymmetry trait.
"""
from __future__ import annotations

import numpy as np

G = 9.81


def _stride(v: np.ndarray, rate: int, asym_pct: float, phase0: float = 0.0):
    cadence = np.clip(1.6 + 0.42 * v, 1.6, 4.6)  # steps per second
    amp = np.clip(0.04 + 0.26 * v, 0.0, 2.4) * (v > 0.3)
    phase = phase0 + 2 * np.pi * np.cumsum(cadence) / rate
    side = np.sign(np.sin(phase / 2.0))
    side[side == 0] = 1
    amp_side = amp * (1 + (asym_pct / 100.0) / 2.0 * side)
    return phase, amp, amp_side


def imu_summary(speed: np.ndarray, heading_rad: np.ndarray, asym_pct: float, rng: np.random.Generator,
                rate: int = 100, chunk_s: int = 600) -> dict[str, np.ndarray]:
    """Per-second summary from a synthesised 100 Hz stream.

    player_load_inc = sum(sqrt(dax^2 + day^2 + daz^2)) / 100 over the second's consecutive samples.
    """
    n = speed.size
    acc_mean = np.zeros(n); gyr_mean = np.zeros(n); load = np.zeros(n)
    yaw_rate = np.degrees((np.diff(heading_rad, prepend=heading_rad[0]) + np.pi) % (2 * np.pi) - np.pi)
    fwd = np.diff(speed, prepend=speed[0]) / G
    phase_carry = 0.0
    prev = None
    for c0 in range(0, n, chunk_s):
        c1 = min(n, c0 + chunk_s)
        m = (c1 - c0) * rate
        tt = c0 + np.arange(m) / rate
        v = np.interp(tt, np.arange(n), speed).astype(np.float32)
        phase, amp, amp_side = _stride(v, rate, asym_pct, phase_carry)
        phase_carry = float(phase[-1])
        a_f = np.interp(tt, np.arange(n), fwd)
        yr = np.interp(tt, np.arange(n), yaw_rate)
        az = 1.0 + amp_side * np.sin(phase) + rng.normal(0, 0.02, m)
        ax = a_f + 0.3 * amp * np.sin(phase + 1.0) + rng.normal(0, 0.02, m)
        ay = 0.2 * amp * np.sin(phase / 2.0) + rng.normal(0, 0.02, m)
        gz = yr + 12 * amp * np.sin(phase / 2.0) + rng.normal(0, 2.0, m)
        gx = 35 * amp * np.sin(phase / 2.0 + 0.5) + rng.normal(0, 2.0, m)
        gy = 25 * amp * np.sin(phase + 0.3) + rng.normal(0, 2.0, m)
        A = np.stack([ax, ay, az], axis=1)
        if prev is None:
            prev = A[0]
        dA = np.diff(np.vstack([prev[None, :], A]), axis=0)
        prev = A[-1]
        inc = np.sqrt((dA ** 2).sum(axis=1)) / 100.0
        sec = (c1 - c0)
        load[c0:c1] = inc.reshape(sec, rate).sum(axis=1)
        acc_mean[c0:c1] = np.sqrt((A ** 2).sum(axis=1)).reshape(sec, rate).mean(axis=1)
        gyr_mean[c0:c1] = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2).reshape(sec, rate).mean(axis=1)
    activity = np.select([speed < 0.5, speed < 2.0, speed < 5.5], ["stationary", "walking", "running"], "high_intensity")
    return {"acc_mag_mean": acc_mean, "gyro_mag_mean": gyr_mean, "player_load_inc": load, "activity_class": activity}


def window_sigma_for(pitch_amp: float, angvel_peak: float) -> float:
    """Gaussian width s so that a pitch bump of amplitude A has peak rate A/(s*sqrt(e)) = angvel."""
    return float(np.clip(pitch_amp / (max(angvel_peak, 1e-3) * np.sqrt(np.e)), 0.04, 0.8))


def synthesize_window(ev_type: str, feat: dict, rng: np.random.Generator, rate: int = 100,
                      half_s: float = 1.5) -> dict[str, np.ndarray]:
    """Synthesise a +/-half_s window that embeds the event's biomechanical feature values.

    Embedded: pitch excursion = trunk_pitch_deg; peak |gy| = trunk_ang_vel_dps; for landings peak
    az = landing_impact_g and time above 1.5 g = ground_contact_proxy (ms); for COD peak |gz| =
    cod_yaw_rate_dps; decel/accel peak forward acceleration = decel_peak_ms2 / accel intensity.
    """
    t = np.round(np.arange(-half_s, half_s + 1e-9, 1 / rate), 4)
    m = t.size
    v0 = float(feat.get("speed_before", 4.0) or 4.0)
    if ev_type == "accel":
        v = v0 + 3.0 / (1 + np.exp(-t / 0.25))
    elif ev_type == "decel":
        v = np.maximum(v0 - min(v0, 4.0) / (1 + np.exp(-t / 0.25)), 0.5)
    elif ev_type in ("landing", "jump"):
        v = np.full(m, 2.0)
    else:
        v = np.full(m, max(v0, 3.0))
    asym = feat.get("lr_asymmetry_pct")
    asym = float(asym) if asym is not None and np.isfinite(asym) else 3.0
    phase, amp, amp_side = _stride(v, rate, asym, rng.uniform(0, 2 * np.pi))
    nz = lambda s: rng.normal(0, s, m)  # noqa: E731
    az = 1.0 + amp_side * np.sin(phase) + nz(0.015)
    ax = 0.3 * amp * np.sin(phase + 1.0) + nz(0.015)
    ay = 0.2 * amp * np.sin(phase / 2.0) + nz(0.015)
    gz = 12 * amp * np.sin(phase / 2.0) + nz(1.5)
    gx = 35 * amp * np.sin(phase / 2.0 + 0.5) + nz(1.5)
    pitch_amp = float(feat.get("trunk_pitch_deg") or 8.0)
    angvel = float(feat.get("trunk_ang_vel_dps") or 60.0)
    s = window_sigma_for(pitch_amp, angvel)
    bump = np.exp(-t ** 2 / (2 * s ** 2))
    pitch = 5.0 + pitch_amp * bump
    gy = np.gradient(pitch, 1 / rate)  # exact derivative of the embedded pitch trace
    if ev_type == "decel":
        ax += -(float(feat.get("decel_peak_ms2") or 4.0) / 9.81) * np.exp(-t ** 2 / (2 * 0.2 ** 2))
    elif ev_type == "accel":
        ax += (float(feat.get("intensity") or 3.5) / 9.81) * np.exp(-t ** 2 / (2 * 0.25 ** 2))
    elif ev_type == "cod":
        yr = float(feat.get("cod_yaw_rate_dps") or 100.0)
        gz = gz * 0.2 + yr * np.exp(-t ** 2 / (2 * 0.18 ** 2))
    elif ev_type == "landing":
        impact = float(feat.get("landing_impact_g") or 4.0)
        gc_s = float(feat.get("ground_contact_proxy") or 200.0) / 1000.0
        width = gc_s / (2 * np.sqrt(2 * np.log(max(impact - 1.0, 0.6) / 0.5)))
        flight = (t > -0.45) & (t < -0.02)
        az = np.where(flight, 0.0 + nz(0.01), az * 0.3 + 0.7)
        az = np.maximum(az, 1.0 + (impact - 1.0) * np.exp(-t ** 2 / (2 * width ** 2)))
        az[np.argmin(np.abs(t))] = impact
    elif ev_type == "jump":
        flight = (t > 0.05) & (t < 0.5)
        az = np.where(flight, 0.0 + nz(0.01), az)
        az += 1.2 * np.exp(-(t + 0.05) ** 2 / (2 * 0.06 ** 2))
    roll = np.cumsum(gx) / rate
    roll -= roll.mean()
    yaw = np.cumsum(gz) / rate
    return {"t_rel": t, "ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz, "roll": roll, "pitch": pitch, "yaw": yaw}
