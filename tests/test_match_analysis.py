"""Team Match Lab: calibration, tracking, teams, metrics, events, project storage and the page, tested on the
synthetic match (known ground truth) with the detector stand-in. No real footage or model download is needed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from match_analysis import calibration as cb
from match_analysis import events as ev
from match_analysis import metrics as mt
from match_analysis import report as rp
from match_analysis import store
from match_analysis import synthetic as syn
from match_analysis.pipeline import MatchConfig, build_tracks, detect_frames
from match_analysis.teams import apply_edits
from match_analysis.tracker import PitchTracker

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def match():
    return syn.make_match(40.0, 5.0)


@pytest.fixture(scope="module")
def run(match):
    cal = cb.fit(match.marked, match.spec)
    frames = [(i, float(t), f) for i, (t, f) in enumerate(zip(match.times, match.frames))]
    det = detect_frames(frames, syn.SyntheticDetector(match), cal, MatchConfig())
    return cal, det, build_tracks(det)


def test_calibration_recovers_pitch_points(match):
    cal = cb.fit(match.marked, match.spec)
    assert cal.error_m < 0.5
    lm = cb.landmarks(match.spec)
    for name in ("Centre spot", "Penalty spot left", "Penalty area right: far edge corner"):
        uv = match.cal_true.to_image([lm[name]])
        assert np.linalg.norm(cal.to_pitch(uv)[0] - np.array(lm[name])) < 1.0


def test_calibration_rejects_bad_input():
    spec = cb.PitchSpec()
    with pytest.raises(ValueError, match="at least 4"):
        cb.fit({"Corner: near-left": (0, 0), "Corner: far-left": (0, 10), "Centre spot": (5, 5)}, spec)
    halfway = {"Halfway line: near touchline": (640, 700), "Centre circle: near point": (640, 450),
               "Centre spot": (640, 400), "Halfway line: far touchline": (640, 170)}
    with pytest.raises(ValueError, match="one line"):
        cb.fit(halfway, spec)
    with pytest.raises(ValueError, match="Unknown"):
        cb.fit(halfway | {"Corner flag": (1, 1)}, spec)


def test_calibration_rejects_swapped_labels(match):
    good = {k: match.marked[k] for k in ("Corner: near-left", "Corner: near-right", "Corner: far-right", "Corner: far-left")}
    cb.fit(good, match.spec)
    # a mirror: near-left and near-right labels swapped, far ones too
    mirror = {"Corner: near-left": good["Corner: near-right"], "Corner: near-right": good["Corner: near-left"],
              "Corner: far-right": good["Corner: far-left"], "Corner: far-left": good["Corner: far-right"]}
    with pytest.raises(ValueError, match="mirror"):
        cb.fit(mirror, match.spec)
    # labels rotated by one corner going the wrong way round (the mistake a coach makes when clicking in another order)
    rotated = {"Corner: near-left": good["Corner: near-left"], "Corner: far-left": good["Corner: near-right"],
               "Corner: far-right": good["Corner: far-right"], "Corner: near-right": good["Corner: far-left"]}
    with pytest.raises(ValueError):
        cb.fit(rotated, match.spec)


def test_residuals_flag_a_misplaced_fifth_point(match):
    pts = dict(match.marked)
    cal = cb.fit(pts, match.spec)
    assert max(cb.residuals(cal).values()) < 0.6
    pts["Halfway line: far touchline"] = (pts["Halfway line: far touchline"][0] + 60, pts["Halfway line: far touchline"][1])
    res = cb.residuals(cb.fit(pts, match.spec))
    assert max(res, key=res.get) == "Halfway line: far touchline"


def test_small_pitch_landmarks_scale():
    lm = cb.landmarks(cb.PitchSpec(60, 40))
    assert lm["Corner: far-right"] == (60, 40)
    assert lm["Centre spot"] == (30, 20)
    assert 0 < lm["Penalty area left: near edge corner"][0] <= 12


def test_tracker_keeps_identities_through_a_crossing():
    tr = PitchTracker()
    ids = {}
    for k in range(40):
        t = k * 0.2
        a = np.array([10 + 5 * t, 30.0])          # running right
        b = np.array([30 - 5 * t, 31.0])          # running left, crosses a at t = 2 s
        feats = [np.r_[1.0, 0, 0], np.r_[0, 1.0, 0]]
        out = tr.update(t, np.vstack([a, b]), np.array([0.9, 0.9]), feats)
        ids.setdefault("a", set()).add(int(out[0]))
        ids.setdefault("b", set()).add(int(out[1]))
    assert len(ids["a"]) == 1 and len(ids["b"]) == 1 and ids["a"] != ids["b"]


def test_tracker_bridges_short_gaps_and_drops_noise():
    tr = PitchTracker()
    seen = set()
    for k in range(30):
        t = k * 0.2
        xy = [np.array([20 + 3 * t, 20.0])] if not 10 <= k < 14 else []     # 0.8 s missing
        if k == 5:
            xy.append(np.array([80.0, 60.0]))                                  # one-frame false detection
        if xy:
            out = tr.update(t, np.vstack(xy), np.full(len(xy), 0.8))
            seen.add(int(out[0]))
    assert seen == {1}
    assert tr.confirmed_ids == {1}


def test_pipeline_against_ground_truth(match, run):
    _, det, mtr = run
    assert len(det) > 0 and det["on_pitch"].all()
    acc = syn.evaluate(mtr.tracks, match.truth)
    assert acc["median_pos_error_m"] < 0.6
    assert acc["identity_purity"] > 0.95
    assert acc["tracks_per_player"] < 1.3
    assert acc["team_accuracy"] >= 0.9


def test_teams_and_goalkeepers(run):
    _, _, mtr = run
    counts = mtr.teams["team"].value_counts()
    assert 9 <= counts.get("Team A", 0) <= 13 and 9 <= counts.get("Team B", 0) <= 13
    gk = mtr.teams[mtr.teams["role"] == "GK"]
    assert set(gk["team"]) == {"Team A", "Team B"}


def test_distances_close_to_truth(match, run):
    _, _, mtr = run
    r = rp.analyse(mtr.tracks, match.spec)
    dc = syn.distance_check(r.players, r.tracks, match.truth)
    assert len(dc) >= 15
    assert dc["err_pct"].abs().median() < 10


def test_team_shape_and_direction(match, run):
    _, _, mtr = run
    r = rp.analyse(mtr.tracks, match.spec)
    assert mt.attacking_direction(r.rs, "Team A", match.spec.length) != mt.attacking_direction(r.rs, "Team B", match.spec.length)
    for team in ("Team A", "Team B"):
        s = r.summaries[team]
        assert 20 < s["width"] < 68 and 5 < s["compactness"] < 35
        assert 5 < s["def_line_height"] < 60
        assert s["seconds"] >= 30


def test_team_shape_formula_on_a_known_block():
    spec = cb.PitchSpec()
    xs = [10, 10, 10, 10, 30, 30, 30, 30, 50, 50]
    ys = [10, 25, 40, 55, 10, 25, 40, 55, 25, 40]
    rs = pd.DataFrame({"t": 0.0, "track_id": range(10), "team": "Team A", "x": xs, "y": ys})
    sh = mt.team_shape(rs, "Team A", spec, direction=1, exclude_gk=False)
    r = sh.iloc[0]
    assert r["def_line_height"] == pytest.approx(10.0)
    assert r["line_gap"] == pytest.approx((50 + 50 + 30) / 3 - 10)
    assert r["block_height"] == pytest.approx(np.mean(xs))


def test_edits_merge_rename_and_reassign(run):
    _, _, mtr = run
    ids = mtr.track_ids
    a, b = ids[0], ids[1]
    edits = pd.DataFrame({"track_id": [a, b], "name": ["Captain", ""], "team": ["Team B", None],
                          "merge_into": [np.nan, a]})
    t = apply_edits(mtr.tracks, edits)
    assert b not in set(t["track_id"])
    assert (t.loc[t["track_id"] == a, "name"] == "Captain").all()
    assert not t.duplicated(["t", "track_id"]).any()


def test_events_runs_and_clip(match, run, tmp_path):
    cal, _, mtr = run
    r = rp.analyse(mtr.tracks, match.spec)
    e = ev.add_event(ev.empty_events(), 12.0, "Press", "Team A", "front two")
    assert list(e.columns) == ev.EVENT_COLUMNS and len(e) == 1
    assert len(r.runs) >= 1 and (r.runs["peak_kmh"] >= 19.8).all()
    assert {"Most compact shape", "Highest defensive line"} <= set(r.moments["moment"])
    frames = ((i, float(t), f) for i, (t, f) in enumerate(zip(match.times, match.frames)))
    p = ev.render_clip(frames, r.tracks, cal, ev.team_colours(mtr.teams), 10, 14, 5, tmp_path / "c.mp4", "Press")
    assert p and Path(p).stat().st_size > 0


def test_html_report_is_self_contained_and_honest(match, run):
    _, _, mtr = run
    r = rp.analyse(mtr.tracks, match.spec, team_names={"Team A": "Reds"})
    html = rp.build_html(r, "Demo")
    assert html.startswith("<!DOCTYPE html>") and "Reds" in html
    assert "Single-camera estimates" in html
    import re
    assert not re.search(r"<script[^>]+src=", html)          # nothing loaded from the internet: opens offline
    assert "Plotly.newPlot" in html


def test_project_round_trip(match, run, tmp_path):
    cal, det, _ = run
    ev_ = ev.add_event(ev.empty_events(), 3.0, "Shot", "Team B", "")
    p = store.save(tmp_path, "U17 v City / 14 Dec", cal, det, {"name": "x", "source": "demo"}, None, ev_)
    assert p.name == "U17_v_City_14_Dec"
    pr = store.load(p)
    assert len(pr.detections) == len(det) and isinstance(pr.detections["hist"].iloc[0], np.ndarray)
    assert np.allclose(pr.cal.H, cal.H, atol=1e-6)
    assert pr.events.iloc[0]["type"] == "Shot"
    assert store.list_projects(tmp_path) == [p]


def test_process_match_cli_rejects_wrong_frame_size(tmp_path, match):
    import cv2
    from tools.process_match import main
    vid = tmp_path / "v.avi"
    vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 5, (640, 360))
    for f in match.frames[:5]:
        vw.write(cv2.resize(f, (640, 360)))
    vw.release()
    cal = cb.fit(match.marked, match.spec)
    cj = tmp_path / "calibration.json"
    cj.write_text(store.calibration_to_json(cal, "", (1280, 720)), encoding="utf-8")
    assert main(["--video", str(vid), "--calibration", str(cj), "--name", "t", "--root", str(tmp_path)]) == 2


def test_page_demo_flow():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.switch_page("dashboard/14_team_match_lab.py")
    at.run()
    assert not at.exception and not at.error
    at.button(key="tm_fit").click().run()
    assert any("Calibration fitted" in s.value for s in at.success)
    at.button(key="tm_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    labels = {m.label: m.value for m in at.metric}
    assert "ID purity" in labels and "Compact." in labels
    at.button(key="tm_mkclip").click().run()
    assert not at.exception and not at.error
