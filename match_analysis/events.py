"""Events: coach tags, moments suggested from tracking, and annotated video clips.

Passes, shots and tackles are detected from the ball in possession.py. This module holds the coach's own tags (set
pieces, fouls, anything else, one click at the right time). The tracking adds "moments to review": high-intensity runs, and the times the
team shape was most stretched or the defensive line highest or deepest. These are prompts for video review, not
judgements of good or bad play.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from match_analysis.calibration import Calibration, line_segments

EVENT_TYPES = ["Goal", "Shot", "Chance created", "Turnover won", "Turnover lost", "Press", "Counter-attack",
               "Set piece", "Defensive transition", "Build-up", "Other"]
EVENT_COLUMNS = ["t", "type", "team", "note"]
HI_KMH = 19.8


def empty_events() -> pd.DataFrame:
    return pd.DataFrame(columns=EVENT_COLUMNS)


def add_event(events: pd.DataFrame, t: float, kind: str, team: str, note: str = "") -> pd.DataFrame:
    row = pd.DataFrame([{"t": float(t), "type": kind, "team": team, "note": note}])
    out = row if events is None or events.empty else pd.concat([events, row], ignore_index=True)
    return out.sort_values("t").reset_index(drop=True)


def high_intensity_runs(sm: pd.DataFrame, min_kmh: float = HI_KMH, min_s: float = 1.0) -> pd.DataFrame:
    """Runs above min_kmh lasting at least min_s, per track (from smoothed speeds)."""
    rows = []
    for (tid, seg), g in sm.sort_values("t").groupby(["track_id", "segment"]):
        fast = (g["speed_ms"] * 3.6 >= min_kmh).to_numpy()
        if not fast.any():
            continue
        t = g["t"].to_numpy()
        edges = np.flatnonzero(np.diff(np.r_[0, fast.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if t[b - 1] - t[a] >= min_s:
                h = g.iloc[a:b]
                rows.append({"t": float(t[a]), "t_end": float(t[b - 1]), "track_id": int(tid),
                             "name": h["name"].iloc[0] if "name" in h else f"#{tid}", "team": h["team"].iloc[0],
                             "peak_kmh": float(h["speed_ms"].max() * 3.6),
                             "distance_m": float(np.hypot(np.diff(h["x"]), np.diff(h["y"])).sum())})
    return pd.DataFrame(rows, columns=["t", "t_end", "track_id", "name", "team", "peak_kmh", "distance_m"])


def shape_moments(shapes: dict[str, pd.DataFrame], min_gap_s: float = 20.0, per_kind: int = 2) -> pd.DataFrame:
    """For each team: the most stretched (largest compactness), the most compact, the highest and the deepest
    defensive line moments, at least min_gap_s apart."""
    rows = []
    specs = [("compactness", False, "Most stretched shape"), ("compactness", True, "Most compact shape"),
             ("def_line_height", False, "Highest defensive line"), ("def_line_height", True, "Deepest defensive line")]
    for team, sh in shapes.items():
        if sh is None or sh.empty:
            continue
        for col, asc, label in specs:
            picked: list[float] = []
            for _, r in sh.sort_values(col, ascending=asc).iterrows():
                if all(abs(r["t"] - p) >= min_gap_s for p in picked):
                    picked.append(r["t"])
                    rows.append({"t": float(r["t"]), "team": team, "moment": label, "value_m": float(r[col])})
                if len(picked) >= per_kind:
                    break
    return pd.DataFrame(rows, columns=["t", "team", "moment", "value_m"]).sort_values("t").reset_index(drop=True)


# ---------- drawing ----------

def _hex_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)) if len(h) == 6 else (200, 200, 200)


def team_colours(teams: pd.DataFrame) -> dict[str, tuple[int, int, int]]:
    """BGR drawing colour per team label (from the outfield shirt colour), with readable fallbacks."""
    fallback = {"Team A": (180, 119, 31), "Team B": (14, 127, 255), "Other": (160, 160, 160)}
    out = dict(fallback)
    if teams is not None and len(teams) and "colour" in teams:
        src = teams[teams.get("role", pd.Series("outfield", index=teams.index)) != "GK"] if "role" in teams else teams
        for team, g in src.groupby("team"):
            out[team] = _hex_bgr(g["colour"].mode()[0])
    return out


def minimap(positions: pd.DataFrame, cal: Calibration, colours: dict, width: int = 260) -> np.ndarray:
    """Top-down pitch with player dots (BGR image)."""
    import cv2
    L, W = cal.spec.length, cal.spec.width
    s = width / (L + 6)
    h = int((W + 6) * s)
    img = np.full((h, width, 3), (40, 95, 45), np.uint8)

    def px(x, y):
        return int((x + 3) * s), int(h - (y + 3) * s)
    for a, b in line_segments(cal.spec):
        cv2.line(img, px(*a), px(*b), (220, 220, 220), 1, cv2.LINE_AA)
    for _, r in positions.iterrows():
        cv2.circle(img, px(r["x"], r["y"]), max(3, int(s * 1.4)), colours.get(r.get("team", ""), (200, 200, 200)), -1,
                   cv2.LINE_AA)
    return img


def annotate(frame: np.ndarray, positions: pd.DataFrame, cal: Calibration, colours: dict,
             show_ids: bool = True, with_minimap: bool = True, label: str = "") -> np.ndarray:
    """Team-coloured foot markers and ids on the video frame, a minimap in the corner and an optional caption."""
    import cv2
    out = frame.copy()
    if len(positions):
        uv = cal.to_image(positions[["x", "y"]].to_numpy(float))
        for (u, v), (_, r) in zip(uv, positions.iterrows()):
            c = colours.get(r.get("team", ""), (200, 200, 200))
            cv2.ellipse(out, (int(u), int(v)), (9, 4), 0, 0, 360, c, 2, cv2.LINE_AA)
            if show_ids:
                txt = str(r.get("name", f"#{int(r['track_id'])}"))
                cv2.putText(out, txt, (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(out, txt, (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1, cv2.LINE_AA)
    if with_minimap:
        mm = minimap(positions, cal, colours, width=max(160, out.shape[1] // 5))
        mh, mw = mm.shape[:2]
        y0, x0 = 8, out.shape[1] - mw - 8
        out[y0:y0 + mh, x0:x0 + mw] = mm
        cv2.rectangle(out, (x0, y0), (x0 + mw, y0 + mh), (230, 230, 230), 1)
    if label:
        cv2.rectangle(out, (0, out.shape[0] - 30), (out.shape[1], out.shape[0]), (20, 20, 20), -1)
        cv2.putText(out, label, (10, out.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    return out


def positions_at(tracks: pd.DataFrame, t: float, tol: float = 0.3, max_gap: float = 1.0) -> pd.DataFrame:
    """Each track's position at time t. Between two analysed samples less than max_gap apart the position is
    interpolated, so a player the detector missed for a frame or two stays marked; otherwise the nearest sample
    within tol seconds is used."""
    if tracks.empty:
        return tracks
    win = tracks[(tracks["t"] >= t - max_gap) & (tracks["t"] <= t + max_gap)]
    rows = []
    for _, g in win.sort_values("t").groupby("track_id"):
        tt = g["t"].to_numpy()
        i = int(np.searchsorted(tt, t))
        if 0 < i < len(tt) and tt[i] - tt[i - 1] <= max_gap:
            a, b = g.iloc[i - 1], g.iloc[i]
            w = 0.0 if tt[i] == tt[i - 1] else (t - tt[i - 1]) / (tt[i] - tt[i - 1])
            r = a.copy()
            r["x"], r["y"], r["t"] = a["x"] + w * (b["x"] - a["x"]), a["y"] + w * (b["y"] - a["y"]), t
            rows.append(r)
        else:
            k = int(np.argmin(np.abs(tt - t)))
            if abs(tt[k] - t) <= tol:
                rows.append(g.iloc[k])
    return pd.DataFrame(rows).reset_index(drop=True) if rows else tracks.iloc[0:0]


def render_clip(frame_source, tracks: pd.DataFrame, cal: Calibration, colours: dict, t0: float, t1: float,
                fps: float, out_path: str | Path, label: str = "") -> str | None:
    """Write an annotated clip. frame_source yields (frame_index, t, BGR frame) between t0 and t1."""
    tol = 1.0 / max(fps, 1) + 0.25
    frames = [annotate(f, positions_at(tracks, t, tol), cal, colours, label=f"{label}  {t // 60:02.0f}:{t % 60:04.1f}")
              for _, t, f in frame_source if t0 <= t <= t1]
    return write_playable(frames, fps, out_path)


def write_playable(frames: list[np.ndarray], fps: float, path: str | Path) -> str | None:
    """Write an mp4 that browsers can play. H.264 through Windows Media Foundation first (no extra codec needed on
    Windows), then the FFmpeg H.264 encoder, then mp4v (plays in VLC but often not in a browser)."""
    import cv2
    if not frames:
        return None
    h, w = frames[0].shape[:2]
    attempts = []
    if hasattr(cv2, "CAP_MSMF"):
        attempts.append((cv2.CAP_MSMF, "H264"))
    attempts += [(cv2.CAP_FFMPEG, "avc1"), (cv2.CAP_FFMPEG, "mp4v")]
    for api, codec in attempts:
        try:
            vw = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*codec), max(fps, 1.0), (w, h))
        except cv2.error:
            continue
        if not vw.isOpened():
            continue
        for f in frames:
            vw.write(f)
        vw.release()
        if Path(path).exists() and Path(path).stat().st_size > 0:
            return str(path)
    return None
