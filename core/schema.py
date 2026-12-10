"""Canonical data schema: enums, column specs and shared constants."""
from __future__ import annotations

from enum import Enum

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0


class Provenance(str, Enum):
    SIMULATED = "simulated"
    VIDEO_DERIVED = "video_derived"
    ALGORITHMIC_ESTIMATE = "algorithmic_estimate"
    SENSOR_MEASURED = "sensor_measured"


class Position(str, Enum):
    GK = "GK"
    CB = "CB"
    FB = "FB"
    DM = "DM"
    CM = "CM"
    AM = "AM"
    W = "W"
    ST = "ST"


class MonitoringStatus(str, Enum):
    NORMAL = "Normal monitoring"
    ATTENTION = "Attention required"
    REVIEW = "Sports-science review recommended"


TEAMS = ("HOM", "AWY")
SPEED_BANDS = ("walk", "jog", "run", "hsr", "sprint")
MOVEMENT_EVENT_TYPES = ("accel", "decel", "cod", "jump", "landing", "sprint")
MATCH_EVENT_TYPES = ("pass", "shot", "tackle", "interception", "aerial_duel")
THERMAL_REGIONS = ("quadriceps", "hamstring", "calf", "knee", "adductor")
SIDES = ("L", "R")

# Column specs: name -> pandas dtype kind ("str", "float", "int", "bool", "date").
TABLE_SPECS: dict[str, dict[str, str]] = {
    "players": {
        "player_id": "str", "team_id": "str", "name": "str", "shirt": "int", "position": "str",
        "role": "str", "age": "int", "height_cm": "float", "mass_kg": "float", "max_speed_ms": "float",
        "aerobic_capacity": "float", "is_starter": "bool", "baseline_flags": "str", "provenance": "str",
    },
    "sessions": {
        "session_id": "str", "type": "str", "date": "date", "day_index": "int", "md_label": "str",
        "duration_min": "float", "opponent": "str", "intensity_target": "float", "has_full_res": "bool",
        "provenance": "str",
    },
    "gps": {
        "session_id": "str", "player_id": "str", "team_id": "str", "t": "float", "period": "int",
        "match_minute": "int", "x": "float", "y": "float", "speed_ms": "float", "accel_ms2": "float",
        "heading_deg": "float", "dist_m": "float", "speed_band": "str", "provenance": "str",
    },
    "imu_summary": {
        "session_id": "str", "player_id": "str", "t": "float", "acc_mag_mean": "float",
        "gyro_mag_mean": "float", "player_load_inc": "float", "activity_class": "str", "provenance": "str",
    },
    "imu_windows": {
        "event_id": "str", "sample": "int", "t_rel": "float", "ax": "float", "ay": "float", "az": "float",
        "gx": "float", "gy": "float", "gz": "float", "roll": "float", "pitch": "float", "yaw": "float",
        "provenance": "str",
    },
    "movement_events": {
        "event_id": "str", "player_id": "str", "session_id": "str", "t": "float", "type": "str",
        "intensity": "float", "speed_before": "float", "speed_after": "float", "turn_deg": "float",
        "minute_in_session": "float", "provenance": "str",
    },
    "biomech_features": {
        "event_id": "str", "player_id": "str", "session_id": "str", "t": "float", "type": "str",
        "fatigue_state": "float", "trunk_pitch_deg": "float", "trunk_ang_vel_dps": "float",
        "lr_asymmetry_pct": "float", "ground_contact_proxy": "float", "landing_impact_g": "float",
        "cod_entry_speed": "float", "cod_exit_speed": "float", "cod_yaw_rate_dps": "float",
        "decel_peak_ms2": "float", "stride_cv_pct": "float", "ms_knee_flexion_landing_deg": "float",
        "ms_shank_peak_angvel_dps": "float", "provenance": "str",
    },
    "biomech_daily": {
        "player_id": "str", "session_id": "str", "date": "date", "day_index": "int", "n_events": "int",
        "trunk_pitch_mean_deg": "float", "trunk_angvel_rms_dps": "float", "decel_peak_cv": "float",
        "decel_pitch_cv": "float", "asymmetry_mean_pct": "float", "cod_retention_mean": "float",
        "cod_angvel_mean_dps": "float", "landing_impact_cv": "float", "ground_contact_cv": "float",
        "provenance": "str",
    },
    "thermal": {
        "player_id": "str", "session_id": "str", "date": "date", "day_index": "int", "region": "str",
        "side": "str", "pre_c": "float", "post_c": "float", "delta_c": "float", "lr_diff_c": "float",
        "provenance": "str",
    },
    "match_events": {
        "event_id": "str", "session_id": "str", "t": "float", "period": "int", "match_minute": "int",
        "possession_id": "int", "team_id": "str", "type": "str", "player_id": "str", "receiver_id": "str",
        "x": "float", "y": "float", "end_x": "float", "end_y": "float", "success": "bool",
        "length_m": "float", "angle_deg": "float", "progressive": "bool", "provenance": "str",
    },
    "load_history": {
        "player_id": "str", "date": "date", "day_index": "int", "session_id": "str", "session_type": "str",
        "md_label": "str", "duration_min": "float", "total_dist": "float", "hsr_dist": "float",
        "sprint_dist": "float", "accel_count": "int", "decel_count": "int", "player_load": "float",
        "rpe_sim": "float", "max_speed_ms": "float", "provenance": "str",
    },
    "scenario_log": {
        "scenario_id": "str", "player_id": "str", "parameters": "str", "applied_at": "str", "provenance": "str",
    },
    "fusion_demo": {
        "player_id": "str", "t": "float", "truth_x": "float", "truth_y": "float", "gnss_x": "float",
        "gnss_y": "float", "video_t": "float", "video_x": "float", "video_y": "float", "provenance": "str",
    },
}

CATEGORICAL_COLUMNS = ("session_id", "player_id", "team_id", "speed_band", "activity_class", "provenance", "type")


def player_id(team_id: str, shirt: int) -> str:
    return f"{team_id}-{shirt:02d}"
