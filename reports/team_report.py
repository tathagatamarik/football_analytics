"""Team report: squad output, monitoring board, tactical summary and recommendations."""
from __future__ import annotations

import pandas as pd

from analytics import performance_engine as perf
from analytics import pipeline
from analytics import tactical_engine as tac
from reports.pdf_base import REPORT_DISCLAIMER, SECTIONS
from reports.player_report import Report, _fmt


def build_team_report(b, team_id: str, session_id: str, thresholds: dict, scoring: dict, preset: str,
                      summary: pd.DataFrame | None = None, monitoring: tuple | None = None,
                      recs: list | None = None, tactical: pd.DataFrame | None = None) -> Report:
    summary = summary if summary is not None else pipeline.session_summary(b, thresholds, preset, session_id)
    status, flags, _ = monitoring if monitoring is not None else pipeline.monitoring(b, scoring)
    recs = recs if recs is not None else pipeline.recommendations(b, thresholds, scoring)
    tactical = tactical if tactical is not None else pipeline.tactical_tables(b, thresholds)
    sess = b.sessions[b.sessions["session_id"] == session_id].iloc[0]
    s = summary[summary["team_id"] == team_id]
    rep = Report(f"Team report: {team_id}, session {session_id}", dict(b.meta))
    O, A, I = SECTIONS

    k = perf.team_kpis(s)
    rep.add(O, "kv", [("Team", team_id), ("Session", f"{session_id} ({sess['type']}, {sess['md_label']}, {sess['date']})"),
                      ("Players", str(k["players"])), ("Total distance", _fmt(k["total_dist"] / 1000, 1, "km")),
                      ("Average distance", _fmt(k["avg_dist"], 0, "m")), ("High-speed running", _fmt(k["hsr_dist"], 0, "m")),
                      ("Sprint efforts", str(k["sprint_efforts"])), ("Max speed", _fmt(k["max_speed_ms"] * 3.6, 1, "km/h")),
                      ("Accelerations", str(k["accel_count"])), ("Decelerations", str(k["decel_count"]))])
    cols = ["player_id", "position", "minutes", "total_dist", "m_per_min", "hsr_dist", "sprint_dist", "max_speed_kmh",
            "accel_count", "decel_count"]
    rep.add(O, "table", s[cols].sort_values("total_dist", ascending=False).round(1))
    rep.csv_tables["session_summary"] = s
    ev = b.match_events
    m = tac.team_metrics(ev, team_id)
    rep.add(O, "h", f"Match events ({b.match_session_id})")
    rep.add(O, "kv", [("Passes", str(m["passes"])), ("Completion", _fmt(m["completion"] * 100, 0, "%")),
                      ("Possessions", str(m["possessions"])), ("Progressive passes", str(m["progressive"]))])

    st_ = status[status["team_id"] == team_id]
    rep.add(A, "p", f"Speed-band preset: {preset}. Methods and thresholds: docs/METHODOLOGY.md and config/*.yaml.")
    rep.add(A, "h", "Monitoring board (individual-baseline deviation rules)")
    counts = st_["status"].value_counts()
    rep.add(A, "kv", [(k_, str(int(v))) for k_, v in counts.items()])
    flagged = st_[st_["status"] != "Normal monitoring"][["player_id", "position", "status", "max_directional_z", "rules"]]
    rep.add(A, "table", flagged.round(2))
    rep.csv_tables["monitoring"] = st_
    tt = tactical[tactical["team_id"] == team_id]
    _, edges = tac.passing_network(ev, team_id, thresholds["tactical"]["min_edge_passes"])
    rep.add(A, "h", "Passing network")
    rep.add(A, "table", tt[["player_id", "involvement", "completion", "progressive_passes", "betweenness", "eigenvector"]]
            .round(3), 15)
    rep.csv_tables["tactical"] = tt
    for ins in tac.insights(tt, edges, m, thresholds["tactical"]["low_involvement_percentile"]):
        rep.add(I, "p", f"{ins['title']}: {ins['text']}")
    tr = [r for r in recs if r.player_id.startswith(team_id)]
    rep.add(I, "h", f"Rule-based recommendations ({len(tr)})")
    for r in tr:
        rep.add(I, "p", f"[{r.severity}] {r.player_id} - {r.category}: {r.observation} Suggested: {r.suggested_intervention}")
    if tr:
        rep.csv_tables["recommendations"] = pd.DataFrame([{**r.to_dict(), "triggering_metrics": str(r.triggering_metrics)}
                                                          for r in tr])
    rep.add(I, "p", REPORT_DISCLAIMER)
    return rep
