"""CV module: imports cleanly without ultralytics, mocked detector pipeline, IoU tracker, homography round-trip."""
from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")


# ---------------------------------------------------------------- import-absent
def test_cv_imports_without_ultralytics(monkeypatch):
    real = importlib.import_module

    def fake(name, *a, **k):
        if name == "ultralytics" or name.startswith("ultralytics."):
            raise ImportError("No module named 'ultralytics' (mocked)")
        return real(name, *a, **k)

    monkeypatch.setitem(sys.modules, "ultralytics", None)
    monkeypatch.setattr(importlib, "import_module", fake)
    for m in [m for m in list(sys.modules) if m.startswith("computer_vision")]:
        monkeypatch.delitem(sys.modules, m)
    ml = importlib.import_module("computer_vision.model_loader")
    importlib.import_module("computer_vision.pipeline")
    importlib.import_module("computer_vision.pitch_mapping")
    st = ml.backend_status()
    assert st.ultralytics is False and "not importable" in st.message
    with pytest.raises(ml.CVUnavailable):
        ml.load_model()


# ---------------------------------------------------------------- mocked pipeline
def _synthetic_video(path, n=24, w=320, h=180):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    boxes = []
    for i in range(n):
        f = np.full((h, w, 3), (40, 120, 40), np.uint8)
        fb = []
        for k, (col, y0) in enumerate((((0, 0, 220), 40), ((220, 0, 0), 100), ((0, 0, 220), 120))):
            x0 = 20 + 4 * i + 80 * k
            cv2.rectangle(f, (x0, y0), (x0 + 20, y0 + 50), col, -1)
            fb.append([x0, y0, x0 + 20, y0 + 50])
        vw.write(f)
        boxes.append(fb)
    vw.release()
    return boxes


class _Boxes:
    def __init__(self, xyxy, cls, conf, ids=None):
        self.xyxy, self.cls, self.conf, self.id = np.asarray(xyxy, float), np.asarray(cls), np.asarray(conf), ids


class MockModel:
    """Returns the ground-truth rectangles of the synthetic video as detections (scaled to the processed frame)."""

    def __init__(self, boxes, with_ids: bool):
        self.boxes, self.with_ids, self.calls = boxes, with_ids, 0

    def _res(self, frame):
        i = min(self.calls, len(self.boxes) - 1)
        self.calls += 1
        b = np.asarray(self.boxes[i], float)
        ids = np.arange(1, len(b) + 1) if self.with_ids else None
        return [SimpleNamespace(boxes=_Boxes(b, [0] * len(b), [0.9] * len(b), ids))]

    def predict(self, frame, **kw):
        return self._res(frame)

    def track(self, frame, **kw):
        if not self.with_ids:
            raise RuntimeError("tracker unavailable")
        return self._res(frame)


@pytest.mark.parametrize("with_ids", [True, False])
def test_mocked_pipeline(tmp_path, with_ids):
    from computer_vision.pipeline import CVConfig, process_video, tracks_with_teams
    path = tmp_path / "clip.avi"
    boxes = _synthetic_video(path)
    model = MockModel(boxes, with_ids)
    res = process_video(str(path), model, CVConfig(stride=1, long_side=320, max_frames=50, gallery_size=4))
    d = res.detections
    assert res.n_frames == 24 and len(d) == 24 * 3
    assert (d["provenance"] == "video_derived").all()
    assert d["track_id"].nunique() == 3, d["track_id"].unique()
    assert res.tracker == ("bytetrack" if with_ids else "iou_fallback")
    # team identification: the two red boxes share a team label, the blue one differs
    t = res.teams.set_index("track_id")
    first = d[d["frame"] == d["frame"].min()].sort_values("x1")["track_id"].tolist()
    assert t.loc[first[0], "label"] == t.loc[first[2], "label"] != t.loc[first[1], "label"]
    assert len(res.gallery) == 4 and res.gallery[0].shape == (180, 320, 3)
    assert len(tracks_with_teams(res)) == 72


def test_iou_tracker_keeps_ids():
    from computer_vision.player_tracking import IoUTracker
    tr = IoUTracker()
    a = tr.update(np.array([[0, 0, 10, 10], [50, 50, 60, 60]], float))
    b = tr.update(np.array([[52, 51, 62, 61], [1, 0, 11, 10]], float))
    assert list(b) == [a[1], a[0]]


# ---------------------------------------------------------------- homography
def test_homography_round_trip():
    from computer_vision.pitch_mapping import add_pitch_coords, apply_homography, compute_homography, track_kinematics
    H_true = np.array([[0.08, 0.02, -3.0], [0.001, 0.12, -2.0], [0.0001, 0.0009, 1.0]])
    pitch = np.array([[0, 0], [0, 68], [105, 68], [105, 0], [52.5, 34], [16.5, 13.84]], float)
    px = apply_homography(np.linalg.inv(H_true), pitch)
    H, err = compute_homography(px[:4], pitch[:4])
    assert err < 1e-6
    assert np.allclose(apply_homography(H, px), pitch, atol=1e-6)
    assert np.allclose(apply_homography(np.linalg.inv(H), pitch), px, atol=1e-4)
    with pytest.raises(ValueError):
        compute_homography(px[:3], pitch[:3])
    # kinematics on a calibrated straight-line track: 5 m/s for 10 s
    import pandas as pd
    t = np.arange(11.0)
    pts = np.column_stack([10 + 5 * t, np.full(11, 30.0)])
    p = apply_homography(np.linalg.inv(H), pts)
    df = pd.DataFrame({"track_id": 1, "t": t, "x1": p[:, 0] - 5, "x2": p[:, 0] + 5, "y1": p[:, 1] - 30, "y2": p[:, 1]})
    k = track_kinematics(add_pitch_coords(df, H))
    assert np.isclose(k.loc[0, "distance_m"], 50, rtol=0.02) and np.isclose(k.loc[0, "mean_speed_ms"], 5, rtol=0.02)
