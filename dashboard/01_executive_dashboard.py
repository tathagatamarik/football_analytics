"""Executive Dashboard: KPI tiles, player comparison, session trend, availability / flag table."""
from __future__ import annotations

import streamlit as st

from core import state
from dashboard.common import kmh, team_filter
from visualizations import performance_charts as pc
from visualizations.theme import STATUS

METRICS = {"total_dist": ("Total distance", "m"), "hsr_dist": ("High-speed running", "m"),
           "sprint_dist": ("Sprint distance", "m"), "m_per_min": ("Distance per minute", "m/min"),
           "max_speed_kmh": ("Maximum speed", "km/h"), "accel_count": ("Accelerations", "count"),
           "decel_count": ("Decelerations", "count"), "player_load": ("Player-load proxy", "a.u.")}


def body(b, f):
    s = team_filter(state.summary(f.session_id), f.team)
    if f.position != "All":
        s = s[s["position"] == f.position]
    status, _, _ = state.monitoring()
    status = team_filter(status, f.team)
    sess = b.sessions[b.sessions["session_id"] == f.session_id].iloc[0]
    st.subheader(f"Session {f.session_id} | {sess['type']} | {sess['md_label']} | {sess['date']}")

    c = st.columns(5)
    c[0].metric("Players monitored", f"{len(s)}")
    c[1].metric("Total distance", f"{s['total_dist'].sum() / 1000:,.1f} km")
    c[2].metric("Average distance", f"{s['total_dist'].mean():,.0f} m")
    c[3].metric("High-speed running", f"{s['hsr_dist'].sum():,.0f} m")
    c[4].metric("Sprint efforts", f"{int(s['sprint_efforts'].sum())}")
    c = st.columns(5)
    c[0].metric("Max speed", f"{kmh(s['max_speed_ms'].max()):.1f} km/h")
    c[1].metric("Accelerations", f"{int(s['accel_count'].sum())}")
    c[2].metric("Decelerations", f"{int(s['decel_count'].sum())}")
    c[3].metric("Team load (proxy)", f"{s['player_load'].sum():,.0f} a.u.")
    n_rev = int((status["status"] == "Sports-science review recommended").sum())
    n_att = int((status["status"] == "Attention required").sum())
    c[4].metric("Flags: review / attention", f"{n_rev} / {n_att}")
    state.provenance("simulated", "algorithmic_estimate",
                     note=f"GPS metrics from 1 Hz simulated GNSS positions; band preset `{state.preset()}`.")

    left, right = st.columns([3, 2])
    with left:
        key = st.selectbox("Compare players by", list(METRICS), format_func=lambda k: METRICS[k][0], key="exec_metric")
        st.plotly_chart(pc.player_bar(s, key, *METRICS[key]), width="stretch")
    with right:
        st.plotly_chart(pc.status_counts(status), width="stretch")
        st.caption("Status classes: " + " | ".join(
            f"<span style='color:{v}'>{k}</span>" for k, v in STATUS.items()), unsafe_allow_html=True)

    st.markdown("#### Session trend (team mean, 42 days)")
    lh = team_filter(b.load_history.assign(team_id=b.load_history["player_id"].astype(str).str[:3]), f.team)
    lh = lh[lh["session_type"] != "off"]
    trend = lh.groupby(["date", "day_index", "session_type", "md_label"], observed=True)[["player_load", "total_dist", "hsr_dist"]] \
        .mean().reset_index()
    m = st.radio("Trend metric", ["player_load", "total_dist", "hsr_dist"], horizontal=True, key="exec_trend",
                 format_func={"player_load": "Player-load proxy", "total_dist": "Total distance",
                              "hsr_dist": "High-speed running"}.get)
    unit = "a.u." if m == "player_load" else "m"
    st.plotly_chart(pc.workload_trend(trend, m, {"player_load": "Player-load proxy", "total_dist": "Total distance",
                                                  "hsr_dist": "High-speed running"}[m], unit), width="stretch")
    state.provenance("simulated", note="Daily values: measured full-resolution sessions plus simulated history (see METHODOLOGY).")

    st.markdown("#### Availability and monitoring flags")
    t = status.sort_values(["status_rank", "max_directional_z"], ascending=[False, False])
    st.dataframe(t[["player_id", "team_id", "position", "status", "n_flags", "max_directional_z", "rules"]],
                 hide_index=True, width="stretch",
                 column_config={"max_directional_z": st.column_config.NumberColumn("max z", format="%.2f")})
    state.provenance("algorithmic_estimate", note="Individual-baseline deviation rules (config/scoring.yaml). "
                     "Not a medical assessment.")


state.page("Executive Dashboard", body, "Squad overview for the selected session")
