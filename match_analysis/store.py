"""Match projects on disk: one folder per match holding calibration, detections, coach edits and events.

Videos are never copied into the project (only their path is stored). The default root, matches/, is git-ignored
because detections and names describe real people.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config.settings import ROOT
from match_analysis.calibration import Calibration, PitchSpec, fit

DEFAULT_ROOT = ROOT / "matches"


def calibration_to_json(cal: Calibration, video: str = "", frame_size: tuple[int, int] | None = None) -> str:
    return json.dumps({"length": cal.spec.length, "width": cal.spec.width, "video": video,
                       "frame_size": list(frame_size) if frame_size else None,
                       "points": {k: [float(v[0]), float(v[1])] for k, v in cal.points.items()}}, indent=2)


def calibration_from_json(text: str) -> tuple[Calibration, dict]:
    d = json.loads(text)
    spec = PitchSpec(float(d.get("length", 105)), float(d.get("width", 68)))
    return fit({k: tuple(v) for k, v in d["points"].items()}, spec), d


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())[:60] or "match"


@dataclass
class Project:
    path: Path
    cal: Calibration
    meta: dict
    detections: pd.DataFrame
    edits: pd.DataFrame | None = None
    events: pd.DataFrame | None = None
    onball: pd.DataFrame | None = None       # coach-corrected passes, shots and tackles


def save(root: Path, name: str, cal: Calibration, detections: pd.DataFrame, meta: dict,
         edits: pd.DataFrame | None = None, events: pd.DataFrame | None = None) -> Path:
    p = Path(root) / slug(name)
    p.mkdir(parents=True, exist_ok=True)
    (p / "calibration.json").write_text(calibration_to_json(cal, meta.get("video", ""), meta.get("frame_size")),
                                        encoding="utf-8")
    (p / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    detections.to_pickle(p / "detections.pkl")
    save_edits(p, edits, events)
    return p


def save_edits(p: Path, edits: pd.DataFrame | None, events: pd.DataFrame | None,
               onball: pd.DataFrame | None = None) -> None:
    if onball is not None:
        onball.to_csv(Path(p) / "onball_events.csv", index=False)
    if edits is not None:
        edits.to_csv(Path(p) / "edits.csv", index=False)
    if events is not None:
        events.to_csv(Path(p) / "events.csv", index=False)


def load(p: Path) -> Project:
    p = Path(p)
    cal, _ = calibration_from_json((p / "calibration.json").read_text(encoding="utf-8"))
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8")) if (p / "meta.json").exists() else {}
    det = pd.read_pickle(p / "detections.pkl")
    edits = pd.read_csv(p / "edits.csv") if (p / "edits.csv").exists() else None
    events = pd.read_csv(p / "events.csv").fillna({"note": ""}) if (p / "events.csv").exists() else None
    onball = pd.read_csv(p / "onball_events.csv") if (p / "onball_events.csv").exists() else None
    return Project(p, cal, meta, det, edits, events, onball)


def list_projects(root: Path = DEFAULT_ROOT) -> list[Path]:
    root = Path(root)
    return sorted([d for d in root.iterdir() if (d / "detections.pkl").exists()]) if root.exists() else []


def list_folders(root: Path = DEFAULT_ROOT) -> list[Path]:
    """All project folders, including ones still being processed."""
    root = Path(root)
    return sorted([d for d in root.iterdir() if d.is_dir()]) if root.exists() else []
