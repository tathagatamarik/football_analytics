"""CSVSource round-trip, fusion demo, persistence and reports."""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics import fusion, pipeline
from core.data_bundle import load_csv_bundle


def test_csv_source_round_trip(bundle, thresholds, scoring, tmp_path):
    bundle.export_csv(tmp_path)
    rb = load_csv_bundle(tmp_path)
    assert rb.validation.ok
    sid = bundle.match_session_id
    a = pipeline.session_summary(bundle, thresholds, "absolute_default", sid).sort_values("player_id").reset_index(drop=True)
    b = pipeline.session_summary(rb, thresholds, "absolute_default", sid).sort_values("player_id").reset_index(drop=True)
    num = a.select_dtypes("number").columns
    pd.testing.assert_frame_equal(a[num], b[num], check_exact=False, rtol=1e-9)
    za = pipeline.monitoring(bundle, scoring)[2].sort_values(["player_id", "variable"]).reset_index(drop=True)
    zb = pipeline.monitoring(rb, scoring)[2].sort_values(["player_id", "variable"]).reset_index(drop=True)
    assert np.allclose(za["z"].to_numpy(float), zb["z"].to_numpy(float), equal_nan=True)
    ra = [(r.rule, r.player_id) for r in pipeline.recommendations(bundle, thresholds, scoring)]
    rb_ = [(r.rule, r.player_id) for r in pipeline.recommendations(rb, thresholds, scoring)]
    assert ra == rb_
    ta = pipeline.tactical_tables(bundle, thresholds)
    tb = pipeline.tactical_tables(rb, thresholds)
    assert np.allclose(ta["betweenness"], tb["betweenness"])


def test_fusion_demo_recovers_lag_and_improves(bundle):
    res = fusion.run_demo(bundle.fusion_demo)
    assert res["lag_s"] == 2
    r = res["rmse"]
    assert r["video_aligned"] < r["video_unaligned"]
    assert r["fused"] < r["video_aligned"]
    assert r["fused"] <= r["gnss_only"] * 1.15


def test_estimate_lag_synthetic():
    t = np.arange(300.0)
    sp = np.abs(np.sin(t / 7)) + 0.3 * np.abs(np.sin(t / 3.1))
    shifted = np.roll(sp, 3)
    assert fusion.estimate_lag(sp, shifted, 8) == 3


def test_persistence_round_trip(bundle, tmp_path):
    from core import persistence as p
    db = tmp_path / "t.db"
    bundle.meta.setdefault("build_seconds", 1.0)
    rid = p.log_run(bundle, db)
    p.log_report("Player report", "HOM-08", bundle.key, "x.pdf", 123, db)
    assert rid == 1
    assert p.read_table("dataset_runs", path=db).iloc[0]["scenario"] == "baseline"
    assert p.read_table("report_history", path=db).iloc[0]["subject"] == "HOM-08"


def test_reports_have_three_sections(bundle, thresholds, scoring):
    from reports.pdf_base import SECTIONS
    from reports.player_report import build_player_report
    from reports.team_report import build_team_report
    rp = build_player_report(bundle, "HOM-08", bundle.match_session_id, thresholds, scoring, "absolute_default")
    rt = build_team_report(bundle, "HOM", bundle.match_session_id, thresholds, scoring, "absolute_default")
    for rep in (rp, rt):
        assert list(rep.sections) == list(SECTIONS)
        assert all(rep.sections[s] for s in SECTIONS)
        pdf = rep.to_pdf()
        assert pdf[:4] == b"%PDF" and len(pdf) > 2000
        csv = rep.to_csv().decode()
        assert csv.startswith("table,") and "session_summary" in csv
