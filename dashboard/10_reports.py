"""Reports: player and team report generation (PDF plus CSV) with a preview."""
from __future__ import annotations

import streamlit as st

from core import state
from reports.pdf_base import REPORT_DISCLAIMER
from reports.player_report import build_player_report
from reports.team_report import build_team_report


def preview(rep) -> None:
    st.markdown(f"### {rep.title}")
    st.caption(REPORT_DISCLAIMER)
    for sec, blocks in rep.sections.items():
        st.markdown(f"#### {sec}")
        for b in blocks:
            if b[0] == "h":
                st.markdown(f"**{b[1]}**")
            elif b[0] == "p":
                st.markdown(b[1])
            elif b[0] == "kv":
                st.markdown("  \n".join(f"{k}: **{v}**" for k, v in b[1]))
            elif b[0] == "table":
                st.dataframe(b[1], hide_index=True, width="stretch")


def body(b, f):
    T, S = state.thresholds(), state.scoring()
    kind = st.radio("Report type", ["Player report", "Team report"], horizontal=True, key="rp_kind")
    common = dict(summary=state.summary(f.session_id), monitoring=state.monitoring(), recs=state.recommendations(),
                  tactical=state.tactical())
    if kind == "Player report":
        st.caption(f"Player {f.player_id}, session {f.session_id} (change in the sidebar).")
        rep = build_player_report(b, f.player_id, f.session_id, T, S, state.preset(), scorecards=state.scorecards(), **common)
        subject = f.player_id
    else:
        team = f.team if f.team != "All" else st.radio("Team", ["HOM", "AWY"], horizontal=True, key="rp_team")
        rep = build_team_report(b, team, f.session_id, T, S, state.preset(), **common)
        subject = team
    stem = f"{kind.split()[0].lower()}_report_{subject}_{f.session_id}_seed{b.meta['seed']}_{b.meta['scenario']}"
    c1, c2 = st.columns(2)
    pdf = rep.to_pdf()
    csv = rep.to_csv()
    if c1.download_button("Download PDF", pdf, f"{stem}.pdf", "application/pdf", key="rp_pdf", type="primary"):
        _log(kind, subject, b.key, f"{stem}.pdf", len(pdf))
    if c2.download_button("Download CSV", csv, f"{stem}.csv", "text/csv", key="rp_csv"):
        _log(kind, subject, b.key, f"{stem}.csv", len(csv))
    st.caption(f"PDF {len(pdf) / 1024:.0f} KB | CSV {len(csv) / 1024:.0f} KB")
    st.divider()
    preview(rep)
    with st.expander("Report history (data/app.db)"):
        try:
            from core.persistence import read_table
            st.dataframe(read_table("report_history"), hide_index=True, width="stretch")
        except Exception as exc:
            st.caption(f"Persistence unavailable: {exc}")


def _log(kind, subject, key, name, n):
    try:
        from core.persistence import log_report
        log_report(kind, subject, key, name, n)
    except Exception:
        pass


state.page("Reports", body, "Player and team reports with separated observed, algorithmic and interpretation sections")
