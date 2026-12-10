"""Guarded ultralytics import and YOLO weights resolution.

Nothing here imports ultralytics at module import time: the CV Lab page stays usable (status panel,
explanations) when the package is missing, and the model loads only when the user starts processing.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path

from config.settings import ROOT, SETTINGS

WEIGHT_DIRS = (ROOT / "models", ROOT, Path.cwd())


class CVUnavailable(RuntimeError):
    """Raised when the detection backend cannot be used."""


@dataclass
class BackendStatus:
    ultralytics: bool
    ultralytics_version: str
    cv2: bool
    weights_path: str | None
    weights_found: bool
    message: str


def _import(name: str):
    return importlib.import_module(name)


def ultralytics_available() -> tuple[bool, str]:
    try:
        mod = _import("ultralytics")
        return True, str(getattr(mod, "__version__", "unknown"))
    except Exception as exc:  # ImportError, or broken install (e.g. missing libGL)
        return False, f"{type(exc).__name__}: {exc}"


def cv2_available() -> bool:
    try:
        _import("cv2")
        return True
    except Exception:
        return False


def find_weights(custom_path: str | None = None) -> str | None:
    """Return the first existing weights file: custom path, then yolo11n.pt / yolov8n.pt in models/, repo root, cwd."""
    if custom_path:
        p = Path(custom_path).expanduser()
        return str(p) if p.is_file() else None
    for name in (SETTINGS.cv.weights_primary, SETTINGS.cv.weights_fallback):
        for d in WEIGHT_DIRS:
            if (d / name).is_file():
                return str(d / name)
    return None


def backend_status(custom_path: str | None = None) -> BackendStatus:
    ok, ver = ultralytics_available()
    w = find_weights(custom_path)
    if not ok:
        msg = ("The ultralytics package is not importable, so detection is disabled. Install it with "
               "`pip install ultralytics` (it is in requirements.txt). The rest of this page still works.")
    elif custom_path and not w:
        msg = f"Custom weights not found at {custom_path}."
    elif w:
        msg = f"Weights found: {w}."
    else:
        msg = (f"No local weights. On first run ultralytics downloads {SETTINGS.cv.weights_primary} (about 6 MB, "
               "internet required). Alternatively place the file in models/ or give a custom path.")
    return BackendStatus(ok, ver if ok else "", cv2_available(), w, w is not None, msg)


def load_model(weights: str | None = None):
    """Load a YOLO model. `weights` may be a local path or a model name that ultralytics can download."""
    try:
        ul = _import("ultralytics")
    except Exception as exc:
        raise CVUnavailable(f"ultralytics is not available: {exc}") from exc
    name = weights or find_weights() or SETTINGS.cv.weights_primary
    try:
        return ul.YOLO(name)
    except Exception as exc:
        if weights is None and name == SETTINGS.cv.weights_primary:
            try:
                return ul.YOLO(SETTINGS.cv.weights_fallback)
            except Exception:
                pass
        raise CVUnavailable(f"Could not load weights '{name}': {exc}") from exc
