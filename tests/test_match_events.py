"""Ball tracking, on-ball events, xG / xT / xA, team stats, coach insights and chunked full-match processing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from match_analysis import insights as ins
from match_analysis import jobs
from match_analysis import match_stats as ms
from match_analysis import report as rp
from match_analysis import store
from match_analysis import synthetic as syn
from match_analysis import xmodels as xm
from match_analysis.ball import track_ball
from match_analysis.calibration import PitchSpec, fit
from match_analysis.pipeline import MatchConfig, build_tracks, detect_frames, split_detections

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ["diagnos", "injury probability", "injury risk %", "predicts injury", "clinically validated", "medical-grade"]


@pytest.fixture(scope="module")
def game():
    m = syn.make_match(300, seed=3)
    cal = fit(m.marked, m.spec)
    det = detect_frames([(i, t, f) for i, (t, f) in enumerate(zip(m.times, m.frames))], syn.SyntheticDetector(m), cal,
                        MatchConfig())
    mtr = build_tracks(det)
    _, balls = split_detections(det)
    r = rp.analyse(mtr.tracks, m.spec, ball_candidates=balls)
    return m, det, mtr, balls, r


def _match_events(true, det, kind, tol):
    T, D = true[true["type"] == kind], det[det["type"] == kind]
    used = set()
    for x in T.itertuples():
        c = D[(np.abs(D["t"] - x.t) <= tol) & ~D.index.isin(used)]
        if len(c):
            used.add((np.abs(c["t"] - x.t)).idxmin())
    return len(T), len(D), len(used)


def test_simulation_has_football_actions(game):
    m = game[0]
    e = m.true_events
    passes = e[e["type"] == "pass"]
    assert len(passes) > 50
    assert 0.65 <= (passes["outcome"] == "complete").mean() <= 0.92
    assert (e["type"] == "shot").sum() >= 1
    d = m.truth.sort_values(["pid", "t"]).groupby("pid")[["x", "y", "t"]].apply(
        lambda g: np.hypot(g["x"].diff(), g["y"].diff()).sum() / (g["t"].max() / 60))
    assert 80 < d.median() < 160                      # metres per minute, realistic


def test_ball_detections_are_separated_from_players(game):
    _, det, mtr, balls, _ = game
    assert (balls["cls"] == 32).all() and len(balls) > 0
    assert "hist" in det and det.loc[det["cls"] == 0, "hist"].notna().all()
    assert set(mtr.tracks["team"].dropna()) <= {"Team A", "Team B", "Other"}


def test_ball_path_accuracy(game):
    m, _, _, _, r = game
    b = r.ball.merge(m.ball, on="t", suffixes=("", "_t"))
    known = b[b["x"].notna()]
    err = np.hypot(known["x"] - known["x_t"], known["y"] - known["y_t"])
    assert len(known) / len(b) > 0.85                 # seen or filled
    assert np.median(err) < 0.8 and np.percentile(err, 95) < 3.0


def test_ball_tracker_rejects_isolated_false_detections():
    times = np.round(np.arange(0, 4, 0.2), 1)
    path = pd.DataFrame({"t": times, "x": 50 + 2 * times, "y": 30.0, "conf": 0.5})
    path = path[~np.isin(path["t"], [1.0, 2.4, 2.6])]                         # missed frames, to be filled
    sock = pd.DataFrame({"t": [1.0, 3.0], "x": [10.0, 90.0], "y": [5.0, 60.0], "conf": [0.9, 0.9]})  # confident but far
    b = track_ball(pd.concat([path, sock]), times)
    assert (b["source"] != "none").all()
    assert np.allclose(b["x"], 50 + 2 * b["t"], atol=0.01)
    assert set(b.loc[np.isin(b["t"], [1.0, 2.4, 2.6]), "source"]) == {"filled"}


def test_pass_and_shot_detection_against_truth(game):
    m, _, _, _, r = game
    nt, nd, nh = _match_events(m.true_events, r.onball_events, "pass", 0.8)
    assert nh / nt > 0.7 and nh / nd > 0.85
    st, sd, sh = _match_events(m.true_events, r.onball_events, "shot", 1.5)
    if st:
        assert sh / st >= 0.5
    poss_true = m.ball[m.ball["carrier"] > 0].merge(m.truth[["t", "pid", "team"]], left_on=["t", "carrier"], right_on=["t", "pid"])
    assert abs(r.stats["possession_pct"].sum() - 100) < 0.5
    share = poss_true["team"].value_counts(normalize=True)
    assert abs(sorted(r.stats["possession_pct"] / 100)[0] - sorted(share)[0]) < 0.1


def test_xg_model_file_and_behaviour():
    m = xm.xg_model()
    assert m is not None, "config/models/xg_model.json missing"
    assert m["cv_by_match"]["auc"] > 0.75 and m["n_shots"] > 5000
    assert abs(m["cv_by_match"]["mean_pred"] - m["cv_by_match"]["goal_rate"]) < 0.01
    near, far = xm.predict_xg(99.0, 34.0), xm.predict_xg(80.0, 34.0)
    assert near > far
    assert xm.predict_xg(94.0, 34.0, 3, 1.0) < xm.predict_xg(94.0, 34.0, 0, 10.0)
    assert xm.predict_xg(94.0, 5.0) < xm.predict_xg(94.0, 34.0)          # tight angle
    assert 0.6 < float(xm.predict_xg(94.0, 34.0, penalty=True)) < 0.85
    assert np.all((xm.predict_xg(np.linspace(60, 104, 20), np.full(20, 34.0)) > 0))


def test_xt_grid_rises_towards_goal():
    assert xm.xt_model() is not None
    own_half = xm.xt_value(np.full(10, 20.0), np.linspace(5, 63, 10)).mean()
    near_goal = xm.xt_value(np.full(3, 100.0), np.array([30.0, 34.0, 38.0])).mean()
    assert near_goal > 10 * own_half and near_goal < 1


def _ev(rows):
    base = {"t_end": None, "x": 50.0, "y": 34.0, "ex": 50.0, "ey": 34.0, "to_track": None, "to_team": None,
            "period": 1, "auto": False}
    out = []
    for r in rows:
        d = {**base, **r}
        d["t_end"] = d["t_end"] if d["t_end"] is not None else d["t"] + 0.5
        out.append(d)
    return pd.DataFrame(out)


def test_xa_key_pass_and_progressive_flags():
    spec = PitchSpec()
    sm = pd.DataFrame({"t": [0.0] * 4, "track_id": [1, 2, 11, 12], "team": ["Team A", "Team A", "Team B", "Team B"],
                       "role": ["GK", "outfield", "outfield", "GK"], "x": [2.0, 50, 80, 103], "y": [34.0, 34, 34, 34]})
    e = _ev([{"type": "pass", "t": 10.0, "t_end": 11.0, "track_id": 2, "team": "Team A", "x": 60.0, "y": 34.0,
              "ex": 95.0, "ey": 34.0, "outcome": "complete", "to_track": 3, "to_team": "Team A"},
             {"type": "shot", "t": 12.0, "track_id": 3, "team": "Team A", "x": 95.0, "y": 34.0, "ex": 105.0, "ey": 34.0,
              "outcome": "goal"}])
    out = ms.enrich(e, sm, spec)
    p, s = out.iloc[0], out.iloc[1]
    assert s["xg"] > 0.2 and p["xa"] == pytest.approx(s["xg"]) and p["key_pass"]
    assert p["progressive"] and p["box_entry"] and p["final_third_entry"]
    assert p["xt_added"] > 0


def test_team_stats_formulas():
    spec = PitchSpec()
    sm = pd.DataFrame({"t": [0.0, 0.0], "track_id": [1, 12], "team": ["Team A", "Team B"], "role": ["GK", "GK"],
                       "x": [2.0, 103.0], "y": [34.0, 34.0]})
    rows = [{"type": "pass", "t": float(i), "track_id": 20, "team": "Team B", "x": 90.0, "y": 34.0, "ex": 80.0,
             "ey": 34.0, "outcome": "complete", "to_track": 21, "to_team": "Team B"} for i in range(10)]
    rows.append({"type": "pass", "t": 20.0, "track_id": 20, "team": "Team B", "x": 90.0, "y": 34.0, "ex": 85.0,
                 "ey": 30.0, "outcome": "intercepted", "to_track": 5, "to_team": "Team A"})
    rows.append({"type": "pass", "t": 22.0, "track_id": 5, "team": "Team A", "x": 85.0, "y": 30.0, "ex": 60.0,
                 "ey": 30.0, "outcome": "intercepted", "to_track": 21, "to_team": "Team B"})
    rows.append({"type": "tackle", "t": 24.0, "track_id": 6, "team": "Team A", "x": 62.0, "y": 30.0, "ex": 62.0,
                 "ey": 30.0, "outcome": "won", "to_track": 21, "to_team": "Team B"})
    e = ms.enrich(_ev(rows), sm, spec)
    st = ms.team_stats(e)
    a = st.loc["Team A"]
    # Team B attacks towards x = 0; its 11 passes from x = 90 are in its own first 60 %; Team A won the ball twice there
    assert a["recoveries"] == 2 and a["ppda"] == pytest.approx(11 / 2)
    assert a["ball_losses"] == 1 and a["counterpress_regains"] == 1
    assert st.loc["Team B", "passes"] == 11 and st.loc["Team B", "pass_completion_pct"] == pytest.approx(100 * 10 / 11, abs=0.1)


def test_insights_plain_language_and_quality_warning(game):
    r = game[4]
    items = ins.build(r.stats, 5.0, 0.3)
    assert items[0].area == "Data quality"
    text = " ".join(GL for GL in ins.GLOSSARY.values()) + " ".join(i.saw + i.means + i.try_this for i in items)
    assert not any(f in text.lower() for f in FORBIDDEN)
    fake = r.stats.copy()
    fake.loc["Team A", ["shots", "xg", "xg_per_shot"]] = [12, 0.6, 0.05]
    titles = [i.title for i in ins.build(fake, 15.0, 0.8)]
    assert any("poor positions" in t for t in titles)


def test_report_html_has_coach_summary(game):
    r = game[4]
    h = rp.build_html(r, "Test")
    assert "Coach summary" in h and "What the terms mean" in h and "StatsBomb" in h
    assert "<script src" not in h
    assert not any(f in h.lower() for f in ("diagnos", "clinically validated", "medical-grade"))


def test_chunked_processing_resumes_and_adds_parts(tmp_path):
    import cv2
    m = syn.make_match(60, seed=4)
    vid = tmp_path / "m.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (1280, 720))
    for f in m.frames:
        w.write(f)
    w.release()
    cal = fit(m.marked, m.spec)

    class Crash(syn.SyntheticDetector):
        def predict(self, *a, **k):
            if self.k == 200:
                raise RuntimeError("simulated crash")
            return super().predict(*a, **k)
    root = tmp_path / "matches"
    with pytest.raises(RuntimeError):
        jobs.process_video(str(vid), cal, "T", Crash(m), MatchConfig(), root, chunk_min=0.25)
    kept = sorted(p.name for p in (root / "T" / "chunks").iterdir())
    assert kept == ["Part_1_000.pkl", "Part_1_001.pkl"] and jobs.read_progress(root / "T")["status"] == "error"
    resume = syn.SyntheticDetector(m)
    resume.k = 150
    jobs.process_video(str(vid), cal, "T", resume, MatchConfig(), root, chunk_min=0.25)
    jobs.process_video(str(vid), cal, "T", syn.SyntheticDetector(m), MatchConfig(), root, part_label="2nd half", chunk_min=0.25)
    pr = store.load(root / "T")
    assert [q["label"] for q in pr.meta["parts"]] == ["Part 1", "2nd half"]
    assert pr.meta["parts"][1]["offset_s"] == pytest.approx(60.0)
    assert pr.detections["t"].max() > 115 and set(pr.detections["part"]) == {"Part 1", "2nd half"}
    assert jobs.part_at(pr.meta, 70.0) == (str(vid.resolve()), pytest.approx(10.0))
    assert jobs.read_progress(root / "T")["status"] == "done"


def test_fit_xt_on_a_toy_markov_chain():
    # moves from zone near the goal always end in a shot zone where half the shots score
    mx, my = np.full(100, 80.0), np.full(100, 34.0)
    g = xm.fit_xt(mx, my, np.full(100, 100.0), np.full(100, 34.0), np.ones(100, bool), np.full(100, 100.0),
                  np.full(100, 34.0), np.r_[np.ones(50), np.zeros(50)], nx=16, ny=12)
    assert g.max() == pytest.approx(0.5, abs=0.01)
    assert xm.LEN and g[6, int(80 / 105 * 16)] == pytest.approx(0.5, abs=0.01)


def test_page_coach_summary_and_onball_tabs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.switch_page("dashboard/14_team_match_lab.py")
    at.run()
    at.button(key="tm_fit").click().run()
    at.button(key="tm_run").click().run()
    assert not at.exception, [e.value for e in at.exception]
    labels = {m.label for m in at.metric}
    assert {"Possession", "xG", "PPDA", "Passes found", "Shots found"} <= labels, labels
    assert any("What the match tells us" in md.value for md in at.markdown)
    at.button(key="tm_ob_save").click().run()
    assert not at.exception, [e.value for e in at.exception]
