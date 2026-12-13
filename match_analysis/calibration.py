"""Pitch calibration for a fixed match camera.

The coach marks four or more pitch landmarks on one video frame. A homography then maps image pixels to pitch metres.
The coordinate frame has its origin at the left corner of the near touchline (the touchline closest to the camera).
x runs along the length towards the right goal and y runs across the width towards the far touchline.
Pitch size is set per ground, because youth and academy pitches are often smaller than 105 x 68 m.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from computer_vision.pitch_mapping import apply_homography, compute_homography

STANDARD = (105.0, 68.0)


@dataclass(frozen=True)
class PitchSpec:
    length: float = 105.0
    width: float = 68.0

    def to_standard(self, x, y):
        """Scale positions to a 105 x 68 m drawing (metrics are always computed in true metres)."""
        return np.asarray(x, float) * STANDARD[0] / self.length, np.asarray(y, float) * STANDARD[1] / self.width


def landmarks(spec: PitchSpec) -> dict[str, tuple[float, float]]:
    """Named pitch points (metres). Penalty and goal areas use the standard 40.32 m / 18.32 m widths."""
    L, W = spec.length, spec.width
    pa, ga = min(40.32, W - 4) / 2, min(18.32, W - 4) / 2
    pd_, gd = min(16.5, L / 5), min(5.5, L / 15)
    pts = {
        "Corner: near-left": (0, 0), "Corner: near-right": (L, 0), "Corner: far-right": (L, W), "Corner: far-left": (0, W),
        "Halfway line: near touchline": (L / 2, 0), "Halfway line: far touchline": (L / 2, W), "Centre spot": (L / 2, W / 2),
        "Centre circle: near point": (L / 2, W / 2 - 9.15), "Centre circle: far point": (L / 2, W / 2 + 9.15),
    }
    for side, x0, s in (("left", 0.0, 1.0), ("right", L, -1.0)):
        pts[f"Penalty area {side}: near goal-line corner"] = (x0, W / 2 - pa)
        pts[f"Penalty area {side}: far goal-line corner"] = (x0, W / 2 + pa)
        pts[f"Penalty area {side}: near edge corner"] = (x0 + s * pd_, W / 2 - pa)
        pts[f"Penalty area {side}: far edge corner"] = (x0 + s * pd_, W / 2 + pa)
        pts[f"Goal area {side}: near edge corner"] = (x0 + s * gd, W / 2 - ga)
        pts[f"Goal area {side}: far edge corner"] = (x0 + s * gd, W / 2 + ga)
        pts[f"Penalty spot {side}"] = (x0 + s * min(11.0, L / 9), W / 2)
    return pts


def line_segments(spec: PitchSpec) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Pitch markings as straight segments in metres (circles approximated) for drawing on video frames."""
    L, W = spec.length, spec.width
    p = landmarks(spec)
    segs = [((0, 0), (L, 0)), ((L, 0), (L, W)), ((L, W), (0, W)), ((0, W), (0, 0)), ((L / 2, 0), (L / 2, W))]
    for side in ("left", "right"):
        a, b = p[f"Penalty area {side}: near goal-line corner"], p[f"Penalty area {side}: near edge corner"]
        c, d = p[f"Penalty area {side}: far edge corner"], p[f"Penalty area {side}: far goal-line corner"]
        segs += [(a, b), (b, c), (c, d)]
        e, f = p[f"Goal area {side}: near edge corner"], p[f"Goal area {side}: far edge corner"]
        segs += [((a[0], e[1]), e), (e, f), (f, (a[0], f[1]))]
    ang = np.linspace(0, 2 * np.pi, 37)
    circ = [(L / 2 + 9.15 * np.cos(t), W / 2 + 9.15 * np.sin(t)) for t in ang]
    segs += list(zip(circ[:-1], circ[1:]))
    return segs


@dataclass
class Calibration:
    H: np.ndarray                      # image pixels -> pitch metres
    error_m: float                     # mean reprojection error of the marked points
    spec: PitchSpec
    points: dict[str, tuple[float, float]] = field(default_factory=dict)  # landmark name -> (u, v) pixels

    @property
    def H_inv(self) -> np.ndarray:
        return np.linalg.inv(self.H)

    def to_pitch(self, uv) -> np.ndarray:
        return apply_homography(self.H, uv)

    def to_image(self, xy) -> np.ndarray:
        return apply_homography(self.H_inv, xy)

    def on_pitch(self, xy, margin: float = 1.5) -> np.ndarray:
        """True for positions inside the pitch plus a margin (players can be just over a line)."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        return ((xy[:, 0] >= -margin) & (xy[:, 0] <= self.spec.length + margin) &
                (xy[:, 1] >= -margin) & (xy[:, 1] <= self.spec.width + margin))


def fit(points: dict[str, tuple[float, float]], spec: PitchSpec) -> Calibration:
    """Fit the homography from >= 4 marked landmarks (name -> pixel). Raises ValueError with a readable message."""
    lm = landmarks(spec)
    names = [n for n in points if n in lm]
    unknown = [n for n in points if n not in lm]
    if unknown:
        raise ValueError(f"Unknown landmark(s): {', '.join(unknown)}")
    if len(names) < 4:
        raise ValueError(f"Mark at least 4 landmarks; {len(names)} marked so far.")
    px = np.array([points[n] for n in names], float)
    pt = np.array([lm[n] for n in names], float)
    if np.linalg.matrix_rank(pt - pt.mean(axis=0)) < 2:
        raise ValueError("The marked landmarks lie on one line. Use points spread over the pitch.")
    H, err = compute_homography(px, pt)
    cal = Calibration(H=H, error_m=err, spec=spec, points={n: tuple(points[n]) for n in names})
    check_geometry(cal)
    return cal


def check_geometry(cal: Calibration) -> None:
    """Physical checks that a perfect-looking fit can still fail. With exactly 4 points any labelling fits exactly,
    so these catch swapped names:
    - the pitch must not appear mirrored (a camera above the ground never sees a mirror image);
    - the whole pitch must be in front of the camera (the horizon must not cross the pitch)."""
    L, W = cal.spec.length, cal.spec.width
    Hi = cal.H_inv
    corners = np.array([[0, 0, 1], [L, 0, 1], [L, W, 1], [0, W, 1], [L / 2, W / 2, 1]], float)
    w = corners @ Hi[2]
    if not (np.all(w > 0) or np.all(w < 0)):
        raise ValueError("With these points part of the pitch would lie behind the camera. A point is probably "
                         "marked in the wrong place or under the wrong name; check the table.")
    c = np.array([[L / 2, W / 2]])
    d = 1.0
    f0, fx, fy = cal.to_image(c)[0], cal.to_image(c + [d, 0])[0], cal.to_image(c + [0, d])[0]
    jx, jy = (fx - f0) / d, (fy - f0) / d
    det = jx[0] * (-jy[1]) - jy[0] * (-jx[1])          # in (u, -v): image y points down
    if det <= 0:
        raise ValueError("These points give a mirror image of the pitch, which a camera above the pitch cannot see: "
                         "two point names are probably swapped (near and far, or left and right). Check the table.")


def residuals(cal: Calibration) -> dict[str, float]:
    """Distance in metres between each marked point's projection and its true pitch position."""
    lm = landmarks(cal.spec)
    return {n: float(np.linalg.norm(cal.to_pitch([uv])[0] - np.array(lm[n]))) for n, uv in cal.points.items()}


def draw_overlay(frame: np.ndarray, cal: Calibration, colour=(0, 255, 255), thickness: int = 2) -> np.ndarray:
    """Project the pitch markings into the frame so the coach can check the calibration by eye."""
    import cv2
    out = frame.copy()
    h, w = out.shape[:2]
    for a, b in line_segments(cal.spec):
        seg = np.linspace(a, b, 12)                     # subdivide: straight in metres, may bend with lens distortion
        uv = cal.to_image(seg)
        ok = np.isfinite(uv).all(axis=1) & (np.abs(uv) < 4 * max(h, w)).all(axis=1)
        pts = uv[ok].round().astype(np.int32)
        if len(pts) >= 2:
            cv2.polylines(out, [pts], False, colour, thickness, cv2.LINE_AA)
    for name, (u, v) in cal.points.items():
        cv2.circle(out, (int(u), int(v)), 6, (0, 0, 255), -1, cv2.LINE_AA)
    return out
