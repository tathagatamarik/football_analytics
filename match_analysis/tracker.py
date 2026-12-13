"""Multi-player tracker in pitch coordinates (metres).

It follows the ByteTrack idea: confident detections are matched first, then weak detections may extend existing
tracks. It works on the pitch rather than in the image, which suits a wide match camera where players are only
20-60 px tall and boxes from frame to frame often do not overlap. Each track keeps a constant-velocity prediction.
A match must fall inside a gate that grows with the time since the track was last seen (players cannot move
faster than about 10 m/s). Shirt colour adds a cost, so tracks rarely swap between teams when players cross.

Matching uses the Hungarian algorithm (scipy). Tracks are confirmed after a few hits; unconfirmed ids are never
reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

BIG = 1e6


@dataclass
class TrackerConfig:
    high_conf: float = 0.45
    low_conf: float = 0.20
    base_gate_m: float = 1.6        # position noise from detection + calibration
    max_speed_ms: float = 10.0      # gate growth per second unseen
    max_lost_s: float = 2.5         # drop a confirmed track after this long unseen
    tentative_lost_s: float = 0.5   # a new (unconfirmed) track survives a short miss, e.g. one missed detection
    confirm_hits: int = 3
    colour_weight: float = 4.0      # metres of cost per unit of colour distance (0-1)
    vel_smoothing: float = 0.5


@dataclass
class _Track:
    tid: int
    pos: np.ndarray
    vel: np.ndarray
    t: float
    hits: int = 1
    confirmed: bool = False
    colour: np.ndarray | None = None
    history: list = field(default_factory=list)

    def predict(self, t: float) -> np.ndarray:
        return self.pos + self.vel * min(t - self.t, 1.0)    # do not extrapolate velocity for long gaps


def colour_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Half L1 distance between normalised histograms (0 = identical, 1 = disjoint)."""
    if a is None or b is None or not np.isfinite(a).all() or not np.isfinite(b).all():
        return 0.0
    return float(0.5 * np.abs(a - b).sum())


class PitchTracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.tracks: list[_Track] = []
        self.next_id = 1
        self.confirmed_ids: set[int] = set()

    def _cost(self, tracks: list[_Track], xy: np.ndarray, feats, t: float) -> np.ndarray:
        c = np.full((len(tracks), len(xy)), BIG)
        for i, tr in enumerate(tracks):
            dt = max(t - tr.t, 1e-3)
            gate = self.cfg.base_gate_m + self.cfg.max_speed_ms * dt
            d = np.hypot(*(xy - tr.predict(t)).T)
            for j in np.flatnonzero(d <= gate):
                cd = colour_distance(tr.colour, feats[j]) if feats is not None else 0.0
                c[i, j] = d[j] + self.cfg.colour_weight * cd
        return c

    def _match(self, tracks: list[_Track], idx: np.ndarray, xy, feats, t) -> tuple[list[tuple[int, int]], set[int]]:
        if not tracks or len(idx) == 0:
            return [], set(range(len(tracks)))
        f = [feats[j] for j in idx] if feats is not None else None
        c = self._cost(tracks, xy[idx], f, t)
        r, k = linear_sum_assignment(c)
        pairs = [(i, int(idx[j])) for i, j in zip(r, k) if c[i, j] < BIG]
        return pairs, set(range(len(tracks))) - {i for i, _ in pairs}

    def _update(self, tr: _Track, xy: np.ndarray, feat, t: float) -> None:
        dt = t - tr.t
        if dt > 0:
            v = (xy - tr.pos) / dt
            sp = np.hypot(*v)
            if sp > self.cfg.max_speed_ms:
                v = v * self.cfg.max_speed_ms / sp
            a = self.cfg.vel_smoothing
            tr.vel = a * tr.vel + (1 - a) * v
        tr.pos, tr.t = xy.astype(float), t
        tr.hits += 1
        if feat is not None and np.isfinite(feat).all():
            tr.colour = feat if tr.colour is None else 0.9 * tr.colour + 0.1 * feat
        if not tr.confirmed and tr.hits >= self.cfg.confirm_hits:
            tr.confirmed = True
            self.confirmed_ids.add(tr.tid)

    def update(self, t: float, xy: np.ndarray, conf: np.ndarray, feats: list | None = None) -> np.ndarray:
        """Assign track ids to the detections of one frame. Returns an id per detection (-1 = not tracked)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        conf = np.asarray(conf, float).ravel()
        ids = np.full(len(xy), -1, dtype=int)
        cfg = self.cfg
        hi = np.flatnonzero(conf >= cfg.high_conf)
        lo = np.flatnonzero((conf >= cfg.low_conf) & (conf < cfg.high_conf))

        # stage 1: confident detections against all live tracks (confirmed first in cost ties)
        pairs, unmatched = self._match(self.tracks, hi, xy, feats, t)
        for i, j in pairs:
            self._update(self.tracks[i], xy[j], feats[j] if feats is not None else None, t)
            ids[j] = self.tracks[i].tid
        # stage 2: weak detections may only extend confirmed tracks that are still unmatched
        rest = [self.tracks[i] for i in sorted(unmatched) if self.tracks[i].confirmed]
        pairs2, _ = self._match(rest, lo, xy, feats, t)
        for i, j in pairs2:
            self._update(rest[i], xy[j], feats[j] if feats is not None else None, t)
            ids[j] = rest[i].tid
        # new tentative tracks from unmatched confident detections
        for j in hi:
            if ids[j] < 0:
                tr = _Track(self.next_id, xy[j].astype(float), np.zeros(2), t,
                            colour=feats[j] if feats is not None else None)
                self.tracks.append(tr)
                ids[j] = tr.tid
                self.next_id += 1
        # retire tracks: tentative ones after tentative_lost_s unseen, confirmed ones after max_lost_s
        seen = set(ids[ids > 0])
        keep = []
        for tr in self.tracks:
            limit = cfg.max_lost_s if tr.confirmed else cfg.tentative_lost_s
            if tr.tid in seen or t - tr.t <= limit:
                keep.append(tr)
        self.tracks = keep
        return ids


def track_detections(det, cfg: TrackerConfig | None = None, feature_col: str | None = "hist"):
    """Run the tracker over a detection table (columns t, x, y, conf, optional feature column).

    Returns a copy with track_id (-1 for detections never part of a confirmed track)."""
    tracker = PitchTracker(cfg)
    det = det.sort_values(["t"]).reset_index(drop=True).copy()
    out = np.full(len(det), -1, dtype=int)
    has_feat = feature_col is not None and feature_col in det
    for t, g in det.groupby("t", sort=True):
        feats = list(g[feature_col]) if has_feat else None
        out[g.index.to_numpy()] = tracker.update(float(t), g[["x", "y"]].to_numpy(), g["conf"].to_numpy(), feats)
    det["track_id"] = np.where(np.isin(out, list(tracker.confirmed_ids)), out, -1)
    return det
