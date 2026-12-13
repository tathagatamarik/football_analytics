"""Full-match processing: chunked, resumable, and runnable in the background from the app.

A match project (matches/<name>/) can hold several parts: a whole match in one file, two halves, or 15-minute files
uploaded one by one. Each part is processed in chunks of chunk_min minutes; every finished chunk is saved at once, so
a stopped or crashed run continues where it stopped. A progress file (progress.json) tells the app how far it is.

Times in the project are match times: each part is placed after the previous one (or at an offset the coach gives),
so part 2 of a match that starts at 45:00 shows as minute 45 onwards.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from config.settings import ROOT
from match_analysis import store
from match_analysis.calibration import Calibration
from match_analysis.pipeline import MatchConfig, detect_match

CLI = ROOT / "tools" / "process_match.py"


def _write_progress(p: Path, **kw) -> None:
    cur = read_progress(p)
    cur.update(kw, updated=time.time())
    tmp = p / "progress.json.tmp"
    tmp.write_text(json.dumps(cur, default=str), encoding="utf-8")
    os.replace(tmp, p / "progress.json")


def read_progress(project: Path) -> dict:
    f = Path(project) / "progress.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except (json.JSONDecodeError, OSError):
        return {}


def parts(meta: dict) -> list[dict]:
    """Parts of a project; projects saved before parts existed are one part at offset 0."""
    if meta.get("parts"):
        return meta["parts"]
    return [{"label": "Part 1", "video": meta.get("video", ""), "offset_s": 0.0}] if meta.get("video") else []


def part_at(meta: dict, t: float) -> tuple[str, float] | None:
    """(video path, time in that video) for match time t."""
    ps = sorted(parts(meta), key=lambda q: q["offset_s"])
    best = None
    for q in ps:
        if q["offset_s"] <= t + 1e-6:
            best = q
    return (best["video"], t - best["offset_s"]) if best else None


def process_video(video: str, cal: Calibration, name: str, model, cfg: MatchConfig, root: Path = store.DEFAULT_ROOT,
                  part_label: str | None = None, offset_s: float | None = None, chunk_min: float = 5.0,
                  frame_size: tuple[int, int] | None = None,
                  progress: Callable[[float, str], None] | None = None) -> Path:
    """Detect players and ball over [cfg.start_s, cfg.end_s] of video in chunks, then add the result to project `name`
    as a part. Returns the project folder."""
    from computer_vision.video_io import video_info
    info = video_info(video)
    end = cfg.end_s if cfg.end_s is not None else info.duration_s
    p = Path(root) / store.slug(name)
    p.mkdir(parents=True, exist_ok=True)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8")) if (p / "meta.json").exists() else {"name": name}
    existing = parts(meta)
    label = part_label or f"Part {len(existing) + 1}"
    same = [q for q in existing if q["label"] == label]
    if offset_s is None:
        if same:
            offset_s = same[0]["offset_s"]
        else:
            prev_end = max([q["offset_s"] + q.get("end_s", 0) - q.get("start_s", 0) for q in existing], default=0.0)
            offset_s = prev_end - cfg.start_s if existing else 0.0
    chunks = p / "chunks"
    chunks.mkdir(exist_ok=True)
    key = store.slug(label)
    step = chunk_min * 60
    bounds = []
    s = cfg.start_s
    while s < end - 1e-6:
        bounds.append((s, min(end, s + step)))
        s += step
    t0 = time.time()
    done_before = sum((chunks / f"{key}_{k:03d}.pkl").exists() for k in range(len(bounds)))
    _write_progress(p, status="running", part=label, total_min=(end - cfg.start_s) / 60, done_min=0.0, pid=os.getpid(),
                    started=t0, message="Starting")
    try:
        for k, (a, b) in enumerate(bounds):
            f = chunks / f"{key}_{k:03d}.pkl"
            if f.exists():
                continue
            c = MatchConfig(**{**cfg.__dict__, "start_s": a, "end_s": b})

            def prog(frac, msg, a=a, b=b):
                done = (a - cfg.start_s + frac * (b - a)) / 60
                total = (end - cfg.start_s) / 60
                el = time.time() - t0
                new_done = done - sum(q[1] - q[0] for q in bounds[:done_before]) / 60
                eta = el / new_done * (total - done) if new_done > 0.05 else None
                _write_progress(p, done_min=done, eta_s=eta, elapsed_s=el, message=msg)
                if progress:
                    progress(min(done / total, 1.0), msg)
            det = detect_match(video, model, cal, c, prog)
            det.to_pickle(f)
        allp = [pd.read_pickle(chunks / f"{key}_{k:03d}.pkl") for k in range(len(bounds))]
        det = pd.concat([d for d in allp if len(d)], ignore_index=True) if any(len(d) for d in allp) else allp[0]
        det = det.assign(t=det["t"] + offset_s, part=label)
        if (p / "detections.pkl").exists():
            old = pd.read_pickle(p / "detections.pkl")
            if "part" in old:
                old = old[old["part"] != label]
            elif same or existing:
                old = old.assign(part=existing[0]["label"]) if existing else old
            det = pd.concat([old, det], ignore_index=True).sort_values("t").reset_index(drop=True)
        new_part = {"label": label, "video": str(Path(video).resolve()), "offset_s": float(offset_s),
                    "start_s": float(cfg.start_s), "end_s": float(end),
                    "frame_size": list(frame_size or (info.width, info.height))}
        meta["parts"] = [q for q in existing if q["label"] != label] + [new_part]
        meta.update(name=name, source="video", analysis_fps=cfg.analysis_fps, imgsz=cfg.imgsz, conf=cfg.conf,
                    frame_size=new_part["frame_size"], video=meta.get("video") or new_part["video"])
        edits = pd.read_csv(p / "edits.csv") if (p / "edits.csv").exists() else None
        events = pd.read_csv(p / "events.csv") if (p / "events.csv").exists() else None
        store.save(Path(root), name, cal, det, meta, edits, events)
        (p / f"calibration_{key}.json").write_text(store.calibration_to_json(cal, video, new_part["frame_size"]), encoding="utf-8")
        _write_progress(p, status="done", done_min=(end - cfg.start_s) / 60, elapsed_s=time.time() - t0,
                        message=f"Finished {label}: {len(det):,} detections in the project")
    except Exception as exc:                          # reported to the app; the finished chunks are kept
        _write_progress(p, status="error", message=f"{type(exc).__name__}: {exc}")
        raise
    return p


def start_background(video: str, calibration_json: str, name: str, fps: float, imgsz: int, conf: float,
                     start_min: float, end_min: float | None, part_label: str | None = None,
                     offset_min: float | None = None, weights: str | None = None,
                     root: Path = store.DEFAULT_ROOT) -> Path:
    """Start tools/process_match.py as a separate process that keeps running if the browser is closed."""
    p = Path(root) / store.slug(name)
    p.mkdir(parents=True, exist_ok=True)
    cal_file = p / "calibration_pending.json"
    cal_file.write_text(calibration_json, encoding="utf-8")
    args = [sys.executable, str(CLI), "--video", video, "--calibration", str(cal_file), "--name", name,
            "--fps", str(fps), "--imgsz", str(imgsz), "--conf", str(conf), "--start", str(start_min),
            "--root", str(root)]
    if end_min is not None:
        args += ["--end", str(end_min)]
    if part_label:
        args += ["--part", part_label]
    if offset_min is not None:
        args += ["--offset", str(offset_min)]
    if weights:
        args += ["--weights", weights]
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    log = open(p / "process.log", "a", encoding="utf-8")
    proc = subprocess.Popen(args, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    _write_progress(p, status="starting", pid=proc.pid, part=part_label or "", message="Loading the detector",
                    started=time.time(), done_min=0.0)
    return p


def is_running(project: Path) -> bool:
    pr = read_progress(project)
    pid = pr.get("pid")
    if not pid or pr.get("status") not in ("starting", "running"):
        return False
    try:
        import psutil
        return psutil.pid_exists(int(pid)) and psutil.Process(int(pid)).status() != psutil.STATUS_ZOMBIE
    except Exception:
        return time.time() - pr.get("updated", 0) < 120


def stop(project: Path) -> bool:
    """Stop a background run started from the app (finished chunks are kept; starting again resumes)."""
    pr = read_progress(project)
    pid = pr.get("pid")
    if not pid:
        return False
    try:
        import psutil
        psutil.Process(int(pid)).terminate()
    except Exception:
        return False
    _write_progress(Path(project), status="stopped", message="Stopped by the user; start again to continue")
    return True
