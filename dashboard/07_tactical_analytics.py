"""Tactical Analytics: passing network, centrality, insights, average positions, progression map."""
from __future__ import annotations

import streamlit as st

from analytics import tactical_engine as tac
from core import state
from dashboard.common import download_csv
from visualizations import heatmaps as hv
from visualizations import passing_network as pn
from visualizations import tactical_visualizations as tv


def body(b, f):
    T = state.thresholds()
    ev = b.match_events
    st.caption(f"Match {b.match_session_id}: {len(ev)} simulated events. Tactical analytics use the match only.")
    team = f.team if f.team != "All" else st.radio("Team", ["HOM", "AWY"], horizontal=True, key="ta_team")
    dur = float(b.meta.get("duration_min", 90))
    default_edge = max(1, round(int(T["tactical"]["min_edge_passes"]) * dur / 90))
    min_edge = st.slider("Minimum completed passes per edge", 1, 8, default_edge, key="ta_edge",
                         help=f"Config default {T['tactical']['min_edge_passes']} for 90 minutes, scaled to the "
                              f"{dur:g}-minute match.")
    nodes, edges = tac.passing_network(ev, team, min_edge)
    if nodes.empty:
        st.info("No passes for this team.")
        return
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(pn.network_figure(nodes, edges, team), width="stretch")
    with c2:
        st.markdown("#### Insights")
        tab = state.tactical()
        tab = tab[tab["team_id"] == team]
        metrics = tac.team_metrics(ev, team)
        for ins in tac.insights(tab, edges, metrics, T["tactical"]["low_involvement_percentile"]):
            st.markdown(f"<div class='fi-card'><b>{ins['title']}</b><br>{ins['text']}</div>", unsafe_allow_html=True)
        c = st.columns(3)
        c[0].metric("Passes", metrics["passes"])
        c[1].metric("Completion", f"{metrics['completion'] * 100:.0f}%")
        c[2].metric("Density", f"{metrics['density']:.2f}")
    state.provenance("simulated", "algorithmic_estimate", note="Events from the possession model; centrality via networkx.")

    st.markdown("#### Centrality and involvement")
    c1, c2 = st.columns([2, 3])
    c1.plotly_chart(tv.centrality_chart(tab), width="stretch")
    cols = ["player_id", "made", "attempted", "completion", "received", "involvement", "progressive_passes", "degree",
            "betweenness", "eigenvector"]
    c2.dataframe(tab[cols].round(3), hide_index=True, width="stretch")
    with c2:
        download_csv(tab[cols + ["provenance"]], f"tactical_{team}.csv")

    c1, c2 = st.columns(2)
    c1.plotly_chart(hv.average_positions_chart(nodes.assign(team_id=team), "Average pass positions (size = involvement)",
                                               size_col="involvement"), width="stretch")
    c2.plotly_chart(tv.progression_map(tac.team_passes(ev, team)), width="stretch")
    st.caption(f"Progressive pass: completed pass moving the ball at least {T['tactical']['progressive_min_gain_m']:.0f} m "
               f"closer to the opponent goal and at least {T['tactical']['progressive_rel_gain'] * 100:.0f}% of the remaining distance.")
    state.provenance("algorithmic_estimate")


state.page("Tactical Analytics", body, "Passing networks, centrality and progression")
