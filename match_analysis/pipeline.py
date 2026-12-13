"""Match-length pipeline: video -> person detections -> pitch positions -> tracks -> teams.

Detection runs on the laptop (any ultralytics-compatible detector is injected; tests use a mock). It samples the video
at a fixed analysis rate (default 5 frames per second). The detector is run at a higher input size (default 1280 px),
because players on a wide match camera are small. Each box's bottom-centre (the feet) is mapped to the pitch with
the calibration. People outside the pitch lines (spectators, substitutes, coaches) are dropped before tracking.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from computer_vision.player_detection import parse_result
from computer_vision.team_identification import H_BINS, S_BINS, V_BINS
from computer_vision.video_io import iter_frames, video_info
from match_analysis.calibration import Calibration
from match_analysis.teams import assign_goalkeepers, assign_teams
from match_analysis.tracker import TrackerConfig, track_detections

PROV = "video_derived"


@dataclass
class MatchConfig:
    start_s: float = 0.0
    end_s: float | None = None
    analysis_fps: float = 5.0
    imgsz: int = 1280
    conf: float = 0.20
    pitch_margin_m: float = 1.5
    person_class: int = 0
    ball_class: int | None = 32        # COCO "sports ball"; None turns ball detection off
    ball_conf: float = 0.10            # balls are small and score low; the ball tracker removes false ones


def shirt_histogram(frame: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    """HSV histogram of the shirt area (20-50 % of the box height, central 50 % of the width), with grass pixels
    removed so that small, loosely fitting boxes still describe the shirt and not the pitch."""
    import cv2
    h, w = y2 - y1, x2 - x1
    ya, yb = int(y1 + 0.20 * h), int(y1 + 0.50 * h)
    xa, xb = int(x1 + 0.25 * w), int(x2 - 0.25 * w)
    H, W = frame.shape[:2]
    ya, yb, xa, xb = max(ya, 0), min(yb, H), max(xa, 0), min(xb, W)
    if yb - ya < 2 or xb - xa < 2:
        return np.full(H_BINS * S_BINS * V_BINS, np.nan)
    hsv = cv2.cvtColor(frame[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (35, 60, 40), (85, 255, 255))
    mask = cv2.bitwise_not(grass)
    if int(mask.sum() / 255) < 4:
        mask = None
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [H_BINS, S_BINS, V_BINS], [0, 180, 0, 256, 0, 256]).ravel()
    s = hist.sum()
    return hist / s if s > 0 else np.full(H_BINS * S_BINS * V_BINS, np.nan)


def to_pitch(det: pd.DataFrame, cal: Calibration, margin: float = 1.5) -> pd.DataFrame:
    """Add foot pixel (u, v), pitch position (x, y) and on_pitch to a detection table in original pixels."""
    d = det.copy()
    d["u"] = (d["x1"] + d["x2"]) / 2
    d["v"] = d["y2"]
    xy = cal.to_pitch(d[["u", "v"]].to_numpy()) if len(d) else np.empty((0, 2))
    d["x"], d["y"] = xy[:, 0], xy[:, 1]
    d["on_pitch"] = cal.on_pitch(xy, margin) if len(d) else np.zeros(0, bool)
    return d


def detect_match(path: str, model, cal: Calibration, cfg: MatchConfig,
                 progress: Callable[[float, str], None] | None = None) -> pd.DataFrame:
    """Run the detector over the selected part of the match. Boxes are returned in original-video pixels."""
    info = video_info(path)
    stride = max(1, int(round(info.fps / cfg.analysis_fps)))
    end = cfg.end_s if cfg.end_s is not None else info.duration_s
    n_expected = max(1, int((end - cfg.start_s) * info.fps / stride))
    frames = iter_frames(path, cfg.start_s, end, stride, long_side=None, max_frames=10 ** 7)
    return detect_frames(frames, model, cal, cfg, n_expected, progress)


def detect_frames(frames, model, cal: Calibration, cfg: MatchConfig, n_expected: int = 1,
                  progress: Callable[[float, str], None] | None = None) -> pd.DataFrame:
    """Same as detect_match for any iterable of (frame_index, t_seconds, BGR frame)."""
    rows = []
    classes = [cfg.person_class] + ([cfg.ball_class] if cfg.ball_class is not None else [])
    conf = min(cfg.conf, cfg.ball_conf) if cfg.ball_class is not None else cfg.conf
    for k, (idx, t, frame) in enumerate(frames):
        res = model.predict(frame, conf=conf, classes=classes, imgsz=cfg.imgsz, verbose=False)
        d = parse_result(res[0], idx, t) if res else pd.DataFrame()
        if len(d):
            people = d[(d["cls"] == cfg.person_class) & (d["conf"] >= cfg.conf)]
            people = to_pitch(people, cal, cfg.pitch_margin_m)
            people = people[people["on_pitch"]].copy()
            people["hist"] = [shirt_histogram(frame, *b) for b in people[["x1", "y1", "x2", "y2"]].to_numpy()]
            people["cls"] = cfg.person_class
            rows.append(people)
            if cfg.ball_class is not None:
                balls = to_pitch(d[d["cls"] == cfg.ball_class], cal, 3.0)
                balls = balls[balls["on_pitch"]].copy()
                if len(balls):
                    balls["hist"] = None
                    balls["cls"] = cfg.ball_class
                    rows.append(balls)
        if progress and k % 10 == 0:
            progress(min(1.0, (k + 1) / n_expected), f"Detecting players and ball: {t / 60:.1f} min of video")
    if progress:
        progress(1.0, "Detection finished")
    cols = ["frame", "t", "conf", "x1", "y1", "x2", "y2", "u", "v", "x", "y", "on_pitch", "hist", "cls"]
    return pd.concat(rows, ignore_index=True)[cols] if rows else pd.DataFrame(columns=cols)


def split_detections(det: pd.DataFrame, ball_class: int = 32) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(people, ball candidates). Projects saved before ball detection have no cls column: all people."""
    if "cls" not in det:
        return det, det.iloc[0:0]
    is_ball = det["cls"] == ball_class
    return det[~is_ball], det[is_ball]


@dataclass
class MatchTracks:
    tracks: pd.DataFrame          # t, frame, track_id, x, y, conf, team, (u, v)
    teams: pd.DataFrame           # track_id, team, colour, n
    n_frames: int
    n_detections: int

    @property
    def track_ids(self) -> list[int]:
        return sorted(self.tracks["track_id"].unique().tolist())


def build_tracks(det: pd.DataFrame, tracker_cfg: TrackerConfig | None = None, min_track_s: float = 2.0,
                 pitch: tuple[float, float] = (105.0, 68.0)) -> MatchTracks:
    """Track on-pitch detections, drop very short tracks (mostly false detections), then assign teams by shirt colour."""
    n_frames = int(det["t"].nunique()) if len(det) else 0
    det, _ = split_detections(det)
    if det.empty:
        empty = pd.DataFrame(columns=["t", "frame", "track_id", "x", "y", "conf", "team", "role"])
        return MatchTracks(empty, pd.DataFrame(columns=["track_id", "team", "colour", "n", "role"]), 0, 0)
    tr = track_detections(det, tracker_cfg)
    tr = tr[tr["track_id"] > 0]
    span = tr.groupby("track_id")["t"].agg(lambda s: s.max() - s.min())
    tr = tr[tr["track_id"].isin(span[span >= min_track_s].index)]
    teams = assign_goalkeepers(tr, assign_teams(tr), *pitch)
    tr = tr.merge(teams[["track_id", "team", "role"]], on="track_id", how="left")
    keep = [c for c in ["t", "frame", "track_id", "x", "y", "conf", "team", "role", "u", "v"] if c in tr]
    return MatchTracks(tr[keep].sort_values(["t", "track_id"]).reset_index(drop=True), teams, n_frames, len(det))
