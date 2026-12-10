"""End-to-end video pipeline: frames -> detection + tracking -> team colours -> annotated frames.

The model object is injected (real YOLO, or a mock in tests). Every output row carries
provenance = 'video_derived'.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from computer_vision import player_detection as pdet
from computer_vision.player_tracking import IoUTracker, assign_ids
from computer_vision.team_identification import cluster_tracks, hsv_histogram, mean_bgr, torso_crop
from computer_vision.video_io import iter_frames, video_info

PROV = "video_derived"


@dataclass
class CVConfig:
    start_s: float = 0.0
    end_s: float | None = None
    stride: int = 3
    long_side: int = 640
    max_frames: int = 600
    conf: float = 0.30
    person_class: int = 0
    ball_class: int = 32
    use_bytetrack: bool = True
    gallery_size: int = 12


@dataclass
class CVResult:
    detections: pd.DataFrame
    teams: pd.DataFrame
    gallery: list[np.ndarray] = field(default_factory=list)   # RGB annotated frames (subset)
    annotated: list[np.ndarray] = field(default_factory=list)  # BGR annotated frames (all processed)
    fps: float = 25.0
    stride: int = 1
    n_frames: int = 0
    scale: float = 1.0          # processed-frame pixels -> original pixels
    tracker: str = "bytetrack"
    frame_size: tuple[int, int] = (0, 0)


def _draw(frame: np.ndarray, det: pd.DataFrame, colours: dict[int, tuple[int, int, int]], ball_class: int) -> np.ndarray:
    import cv2
    out = frame.copy()
    for r in det.itertuples():
        p1, p2 = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
        if r.cls == ball_class:
            cv2.circle(out, ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2), max((p2[0] - p1[0]) // 2, 4), (0, 230, 240), 2)
            continue
        c = colours.get(int(r.track_id), (175, 184, 63))
        cv2.rectangle(out, p1, p2, c, 2)
        cv2.putText(out, str(int(r.track_id)), (p1[0], max(p1[1] - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    return out


def _hex_to_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def process_video(path: str, model, cfg: CVConfig, progress: Callable[[float, str], None] | None = None) -> CVResult:
    """Run detection + tracking over the selected frame range."""
    info = video_info(path)
    end = cfg.end_s if cfg.end_s is not None else info.duration_s
    expected = max(1, min(cfg.max_frames, int((end - cfg.start_s) * info.fps / max(cfg.stride, 1)) + 1))
    classes = [cfg.person_class, cfg.ball_class]
    iou = IoUTracker()
    frames, fids, rows, feats = [], [], [], {}
    tracker_used = "bytetrack" if cfg.use_bytetrack and hasattr(model, "track") else "iou_fallback"
    scale = 1.0
    for k, (idx, t, frame) in enumerate(iter_frames(path, cfg.start_s, end, cfg.stride, cfg.long_side, cfg.max_frames)):
        scale = max(info.width, info.height) / max(frame.shape[:2])
        det = None
        if tracker_used == "bytetrack":
            try:
                det = pdet.track(model, frame, idx, t, cfg.conf, classes)
            except Exception:
                tracker_used = "iou_fallback"
        if det is None:
            det = pdet.detect(model, frame, idx, t, cfg.conf, classes)
        det = assign_ids(det, iou, cfg.person_class)
        for r in det[det["cls"] == cfg.person_class].itertuples():
            crop = torso_crop(frame, r.x1, r.y1, r.x2, r.y2)
            f = feats.setdefault(int(r.track_id), {"hist": [], "bgr": []})
            if len(f["hist"]) < 15 and crop.size:
                f["hist"].append(hsv_histogram(crop))
                f["bgr"].append(mean_bgr(crop))
        rows.append(det)
        frames.append(frame)
        fids.append(idx)
        if progress:
            progress(min((k + 1) / expected, 1.0), f"Processed frame {idx} ({t:.1f} s)")
    detections = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=pdet.DET_COLUMNS)
    detections["provenance"] = PROV
    tf = pd.DataFrame([{"track_id": tid, "hist": np.nanmean(np.stack(v["hist"]), axis=0) if v["hist"] else np.nan,
                        "bgr": np.nanmean(np.stack(v["bgr"]), axis=0) if v["bgr"] else np.full(3, np.nan)}
                       for tid, v in feats.items()])
    teams = cluster_tracks(tf) if len(tf) else pd.DataFrame(columns=["track_id", "cluster", "label", "colour"])
    res = CVResult(detections=detections, teams=teams, fps=info.fps, stride=cfg.stride, n_frames=len(frames),
                   scale=scale, tracker=tracker_used, frame_size=(info.width, info.height))
    annotate(res, frames, fids, cfg)
    return res


def annotate(res: CVResult, frames: list[np.ndarray], frame_ids: list[int], cfg: CVConfig) -> None:
    colours = {int(r.track_id): _hex_to_bgr(r.colour) for r in res.teams.itertuples()} if len(res.teams) else {}
    by_frame = dict(tuple(res.detections.groupby("frame"))) if len(res.detections) else {}
    empty = res.detections.iloc[0:0]
    res.annotated = [_draw(f, by_frame.get(i, empty), colours, cfg.ball_class) for f, i in zip(frames, frame_ids)]
    pick = np.linspace(0, len(res.annotated) - 1, min(cfg.gallery_size, len(res.annotated))).astype(int) if res.annotated else []
    res.gallery = [res.annotated[i][:, :, ::-1] for i in pick]


def tracks_with_teams(res: CVResult, relabel: dict[int, str] | None = None) -> pd.DataFrame:
    t = res.detections[res.detections["cls"] == 0].merge(res.teams[["track_id", "label"]], on="track_id", how="left")
    if relabel:
        t["label"] = t.apply(lambda r: relabel.get(int(r["track_id"]), r["label"]), axis=1)
    t["label"] = t["label"].fillna("Unassigned")
    return t
