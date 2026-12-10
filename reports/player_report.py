"""Player report: structured content rendered to PDF (fpdf2) and CSV, with the same content used for the preview.

Sections are kept separate: Observed / simulated data, Algorithmic estimates, Interpretation & recommendations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analytics import pipeline
from analytics import thermal_engine as thm
from reports.pdf_base import REPORT_DISCLAIMER, SECTIONS, ReportPDF


@dataclass
class Report:
    title: str
    meta: dict
    sections: dict[str, list[tuple]] = field(default_factory=lambda: {s: [] for s in SECTIONS})
    csv_tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    def add(self, section: str, kind: str, *payload) -> None:
        self.sections[section].append((kind, *payload))

    def to_pdf(self) -> bytes:
        pdf = ReportPDF(self.title, self.meta)
        pdf.h1(self.title)
        pdf.para(REPORT_DISCLAIMER, size=8, italic=True)
        for sec in SECTIONS:
            pdf.section(sec)
            for block in self.sections[sec]:
                kind = block[0]
                if kind == "h":
                    pdf.h2(block[1])
                elif kind == "p":
                    pdf.para(block[1])
                elif kind == "kv":
                    pdf.kv(block[1])
                elif kind == "table":
                    pdf.table(block[1], max_rows=block[2] if len(block) > 2 else 40)
        return pdf.output_bytes()

    def to_csv(self) -> bytes:
        parts = []
        for name, df in self.csv_tables.items():
            d = df.copy()
            d.insert(0, "table", name)
            parts.append(d)
        out = pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()
        return out.to_csv(index=False).encode("utf-8")


def _fmt(v, nd=1, unit=""):
    try:
        if v is None or not np.isfinite(float(v)):
            return "n/a"
        return f"{float(v):,.{nd}f}{(' ' + unit) if unit else ''}"
    except (TypeError, ValueError):
        return str(v)


def build_player_report(b, player_id: str, session_id: str, thresholds: dict, scoring: dict, preset: str,
                        summary: pd.DataFrame | None = None, monitoring: tuple | None = None,
                        scorecards: dict | None = None, recs: list | None = None,
                        tactical: pd.DataFrame | None = None) -> Report:
    summary = summary if summary is not None else pipeline.session_summary(b, thresholds, preset, session_id)
    status, flags, z = monitoring if monitoring is not None else pipeline.monitoring(b, scoring)
    scorecards = scorecards if scorecards is not None else pipeline.scorecards(b, scoring)
    recs = recs if recs is not None else pipeline.recommendations(b, thresholds, scoring)
    tactical = tactical if tactical is not None else pipeline.tactical_tables(b, thresholds)

    p = b.players[b.players["player_id"].astype(str) == player_id].iloc[0]
    sess = b.sessions[b.sessions["session_id"] == session_id].iloc[0]
    rep = Report(f"Player report: {p['name']} ({player_id})", dict(b.meta))
    O, A, I = SECTIONS

    rep.add(O, "kv", [("Player", f"{p['name']} ({player_id})"), ("Team / position", f"{p['team_id']} / {p['position']}"),
                      ("Age", str(p["age"])), ("Height / mass", f"{p['height_cm']} cm / {p['mass_kg']} kg"),
                      ("Session", f"{session_id} ({sess['type']}, {sess['md_label']})"), ("Date", str(sess["date"]))])
    row = summary[summary["player_id"] == player_id]
    if len(row):
        r = row.iloc[0]
        rep.add(O, "h", "Session output (from simulated 1 Hz GNSS positions)")
        rep.add(O, "kv", [("Minutes", _fmt(r["minutes"], 0)), ("Total distance", _fmt(r["total_dist"], 0, "m")),
                          ("Distance per minute", _fmt(r["m_per_min"], 1, "m/min")), ("Max speed", _fmt(r["max_speed_kmh"], 1, "km/h")),
                          ("High-speed running", _fmt(r["hsr_dist"], 0, "m")), ("Sprint distance", _fmt(r["sprint_dist"], 0, "m")),
                          ("HSR / sprint efforts", f"{int(r['hsr_efforts'])} / {int(r['sprint_efforts'])}"),
                          ("Accelerations / decelerations", f"{int(r['accel_count'])} / {int(r['decel_count'])}")])
        rep.csv_tables["session_summary"] = row
    lh = b.load_history[b.load_history["player_id"].astype(str) == player_id]
    week = lh[lh["day_index"] > -7]
    rep.add(O, "h", "Last 7 days (daily history)")
    rep.add(O, "table", week[["date", "md_label", "session_type", "total_dist", "hsr_dist", "sprint_dist",
                              "decel_count", "player_load"]].round(1))
    rep.csv_tables["load_history_42d"] = lh
    lr = thm.lr_table(b.thermal, session_id, player_id)
    if len(lr):
        rep.add(O, "h", "Thermal capture (simulated surface temperature, deg C)")
        rep.add(O, "table", lr[["region", "pre_c_L", "post_c_L", "pre_c_R", "post_c_R", "lr_diff_c"]].round(2))
        rep.add(O, "p", thm.THERMAL_CAPTION)
        rep.csv_tables["thermal"] = lr

    rep.add(A, "p", f"Speed-band preset: {preset}. Player-load is an accelerometer-based proxy. "
                    "Methods and thresholds: docs/METHODOLOGY.md and config/*.yaml.")
    sc = scorecards["now"]
    srow = sc[sc["player_id"] == player_id]
    if len(srow):
        s = srow.iloc[0]
        rep.add(A, "h", "Movement scorecard, last 7 days (0-100)")
        rep.add(A, "kv", [(k.replace("_", " ").capitalize(), _fmt(s[k], 0)) for k in
                          ("trunk_stability", "deceleration_consistency", "movement_symmetry", "cod_quality",
                           "landing_consistency", "overall")])
        rep.add(A, "p", scoring["biomech_label"])
        rep.csv_tables["scorecard"] = srow
    st_row = status[status["player_id"] == player_id]
    rep.add(A, "h", f"Monitoring status: {st_row['status'].iloc[0] if len(st_row) else 'n/a'}")
    zp = z[z["player_id"] == player_id][["label", "current", "baseline_mean", "baseline_sd", "z", "direction"]]
    rep.add(A, "table", zp.round(2))
    rep.csv_tables["deviation_z"] = z[z["player_id"] == player_id]
    tt = tactical[tactical["player_id"] == player_id]
    if len(tt):
        t = tt.iloc[0]
        rep.add(A, "h", "Tactical contribution (match)")
        rep.add(A, "kv", [("Involvement", _fmt(t["involvement"], 0)), ("Completion", _fmt(t["completion"] * 100, 0, "%")),
                          ("Progressive passes", _fmt(t["progressive_passes"], 0)), ("Betweenness", _fmt(t["betweenness"], 2)),
                          ("Degree", _fmt(t["degree"], 0)), ("Eigenvector", _fmt(t["eigenvector"], 2))])
        rep.csv_tables["tactical"] = tt

    for e in flags.get(player_id, []):
        rep.add(I, "p", e["plain_language_text"])
    pr = [r for r in recs if r.player_id == player_id]
    if not pr and not flags.get(player_id):
        rep.add(I, "p", "No monitoring flag and no rule-based recommendation is triggered for this player.")
    for r in pr:
        rep.add(I, "h", f"[{r.severity}] {r.category}: {r.rule}")
        rep.add(I, "p", f"Observation: {r.observation}")
        rep.add(I, "p", f"Why it matters: {r.why_it_matters}")
        rep.add(I, "p", f"Suggested intervention: {r.suggested_intervention}")
        rep.add(I, "p", f"Monitoring plan: {r.monitoring_plan}")
    if pr:
        rep.csv_tables["recommendations"] = pd.DataFrame([{**r.to_dict(), "triggering_metrics": str(r.triggering_metrics)}
                                                          for r in pr])
    rep.add(I, "p", REPORT_DISCLAIMER)
    return rep
