"""Central configuration: dataclass settings plus YAML threshold / scoring loaders."""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "app.db"


@dataclass(frozen=True)
class SimulationSettings:
    default_seed: int = 42
    full_duration_min: int = 90
    demo_duration_min: int = 20
    startup_duration_min: int = int(os.environ.get("FI_DURATION_MIN", "20"))
    history_days: int = 42
    reference_date: str = "2026-11-28"  # date of the selected match (day 0); fixed for determinism
    full_res_training_sessions: int = 3
    imu_window_events_per_type: int = 5
    imu_window_half_s: float = 1.5
    imu_rate_hz: int = 100
    gnss_sigma_m: float = 0.4


@dataclass(frozen=True)
class CVSettings:
    max_video_seconds: int = 300
    resize_long_side: int = 640
    frame_stride: int = 3
    max_processed_frames: int = 600
    confidence: float = 0.30
    max_upload_mb: int = 200
    weights_primary: str = "yolo11n.pt"
    weights_fallback: str = "yolov8n.pt"
    person_class: int = 0
    ball_class: int = 32


@dataclass(frozen=True)
class Settings:
    simulation: SimulationSettings = field(default_factory=SimulationSettings)
    cv: CVSettings = field(default_factory=CVSettings)


SETTINGS = Settings()


@lru_cache(maxsize=1)
def _load_yaml(name: str) -> dict[str, Any]:
    with open(CONFIG_DIR / name, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_thresholds() -> dict[str, Any]:
    """Return a deep copy of config/thresholds.yaml (callers may mutate freely)."""
    return copy.deepcopy(_load_yaml("thresholds.yaml"))


def load_scoring() -> dict[str, Any]:
    """Return a deep copy of config/scoring.yaml."""
    return copy.deepcopy(_load_yaml("scoring.yaml"))


def thresholds_key(thresholds: dict[str, Any]) -> str:
    """Stable string key for a thresholds dict (used in cache keys)."""
    return json.dumps(thresholds, sort_keys=True, default=str)
