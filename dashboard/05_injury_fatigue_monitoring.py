"""Injury & Fatigue Monitoring: status board, individual deviation chart, acute/chronic load, explanation cards."""
from __future__ import annotations

import streamlit as st

from analytics import fatigue_engine as fat
from core import state
from dashboard.common import DISCLAIMER, explanation_card, status_badge, team_filter
from visualizations import performance_charts as pc
from visualizations.theme import STATUS


def body(b, f):
    st.warning(DISCLAIMER)
    S = state.scoring()["monitoring"]
    status, flags, z = state.monitoring()
    status = team_filter(status, f.team)
    if f.position != "All":
        status = status[status["position"] == f.position]

    st.markdown("#### Status board")
    cols = st.columns(3)
    for col, s in zip(cols, STATUS):
        g = status[status["status"] == s].sort_values("max_directional_z", ascending=False)
        with col:
            st.markdown(f"{status_badge(s)} &nbsp; **{len(g)}**", unsafe_allow_html=True)
            for r in g.itertuples():
                st.markdown(f"<div class='fi-card' style='border-left:4px solid {STATUS[s]}'><b>{r.player_id}</b> "
                            f"({r.position})<br><span style='color:#8B949E;font-size:0.8rem'>{r.rules or 'within baseline'}"
                            f"</span></div>", unsafe_allow_html=True)
    st.caption(f"Rules (config/scoring.yaml): Attention required = one variable at z >= {S['attention_z']} in the monitored "
               f"direction, or a monotonic trend over {S['trend_min_sessions']} sessions; Sports-science review recommended = "
               f"z >= {S['review_z']} in any variable, or >= {S['review_min_variables_at_attention']} variables at "
               f"z >= {S['attention_z']}.")
    state.provenance("algorithmic_estimate")

    st.markdown(f"#### Individual deviation: {f.player_id}")
    c1, c2 = st.columns([3, 2])
    zp = z[z["player_id"] == f.player_id]
    c1.plotly_chart(pc.zscore_chart(zp, S["attention_z"], S["review_z"]), width="stretch")
    with c2:
        fl = flags.get(f.player_id, [])
        if not fl:
            st.success("No flag for this player.")
        for e in fl:
            explanation_card(e)
    st.caption("Load variables compare the current 7-day sum with rolling 7-day sums over the prior 28 days; "
               "session variables compare the 7-day mean with individual session values. SD floor: "
               f"{S['sd_floor_cv'] * 100:.0f}% of the baseline mean.")

    st.markdown("#### Acute and chronic load")
    metric = st.radio("Load metric", ["player_load", "total_dist", "hsr_dist"], horizontal=True, key="if_metric",
                      format_func={"player_load": "Player-load proxy", "total_dist": "Total distance",
                                   "hsr_dist": "High-speed running"}.get)
    ac = fat.acute_chronic(b.load_history, f.player_id, metric)
    st.plotly_chart(pc.acute_chronic_chart(ac), width="stretch")
    st.caption("The acute:chronic ratio is shown as a workload-change descriptor only. Its predictive value for injury "
               "is debated in the literature (e.g. coupling and statistical artefacts), so no threshold on it drives a flag.")
    snap = team_filter(fat.acwr_snapshot(b.load_history, b.players, metric).assign(
        team_id=lambda d: d["player_id"].astype(str).str[:3]), f.team)
    st.dataframe(snap.round(2), hide_index=True, width="stretch")
    state.provenance("algorithmic_estimate", note="Rolling sums (7 / 28 days) and EWMA (spans 7 / 28).")

    st.markdown("#### Second-half change (selected session)")
    h = team_filter(fat.half_comparison(b.gps, f.session_id).assign(
        team_id=lambda d: d["player_id"].astype(str).str[:3]), f.team)
    if h["hs_change_pct"].notna().any():
        st.plotly_chart(pc.half_comparison_chart(h), width="stretch")
    else:
        st.info("The selected session has a single period; select the match for a half comparison.")
    state.provenance("algorithmic_estimate", note="Fatigue indicator: high-speed m/min in 2H relative to 1H.")


state.page("Injury & Fatigue Monitoring", body, "Workload exposure, fatigue indicators and individual-baseline deviations")
