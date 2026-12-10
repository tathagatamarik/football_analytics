"""Team Performance: band distributions, per-player table, 15-min intensity profile, heatmaps, team shape."""
from __future__ import annotations

import streamlit as st

from analytics import heatmap_engine as hm
from analytics import performance_engine as perf
from analytics import positioning_engine as pos
from core import state
from dashboard.common import download_csv, team_filter
from visualizations import heatmaps as hv
from visualizations import performance_charts as pc


def body(b, f):
    T = state.thresholds()
    s = team_filter(state.summary(f.session_id), f.team)
    if f.position != "All":
        s = s[s["position"] == f.position]
    gps = state.session_gps(b, f.session_id)
    st.plotly_chart(pc.band_stack(perf.band_distribution(s)), width="stretch")
    state.provenance("algorithmic_estimate", note=f"Speed bands from preset `{state.preset()}` (config/thresholds.yaml).")

    st.markdown("#### Per-player summary")
    cols = ["player_id", "team_id", "position", "minutes", "total_dist", "m_per_min", "max_speed_kmh", "avg_speed_ms",
            "hsr_dist", "sprint_dist", "hsr_efforts", "sprint_efforts", "accel_count", "decel_count", "player_load"]
    st.dataframe(s[cols].round(2), hide_index=True, width="stretch")
    download_csv(s[cols + ["provenance"]], f"team_summary_{f.session_id}.csv")

    c1, c2 = st.columns(2)
    with c1:
        bin_min = st.select_slider("Interval length (min)", [5, 10, 15], value=15, key="tp_bin")
        it = perf.interval_trends(team_filter(gps, f.team), b.players, T, state.preset(), bin_min)
        it = it.assign(team_id=it["player_id"].astype(str).str[:3])
        metric = st.radio("Interval metric", ["m_per_min", "hsr_sprint"], horizontal=True, key="tp_imetric",
                          format_func={"m_per_min": "m/min", "hsr_sprint": "HSR + sprint distance"}.get)
        st.plotly_chart(pc.intensity_profile(it, metric), width="stretch")
        state.provenance("algorithmic_estimate")
    with c2:
        gn = state.period_filter(pos.normalised_gps(team_filter(gps, f.team)), f.period)
        bins = (T["positioning"]["heatmap_bins_x"], T["positioning"]["heatmap_bins_y"])
        smooth = st.slider("Heatmap smoothing (bins)", 0.0, 2.0, 0.6, 0.2, key="tp_smooth")
        h = hm.heatmap_for(gn, None, bins, smooth)
        st.plotly_chart(hv.heatmap_on_pitch(h, f"Team heatmap ({f.team}, {f.period})", height=400), width="stretch")
        state.provenance("algorithmic_estimate", note="2-D binned positions (21 x 14 default), normalised attacking direction.")

    st.markdown("#### Team shape")
    team = f.team if f.team != "All" else st.radio("Team for shape analysis", ["HOM", "AWY"], horizontal=True, key="tp_team")
    gt = pos.normalised_gps(gps[gps["team_id"].astype(str) == team])
    shape = pos.team_shape(state.period_filter(gt, f.period), b.players, team)
    c1, c2 = st.columns(2)
    c1.plotly_chart(hv.team_shape_chart(shape), width="stretch")
    c2.plotly_chart(hv.centroid_chart(shape), width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(hv.average_positions_chart(pos.average_positions(state.period_filter(gt, f.period)),
                                               f"Average positions {team}", height=380), width="stretch")
    c2.plotly_chart(hv.zone_table_chart(pos.zone_occupancy(state.period_filter(gt, f.period))), width="stretch")
    state.provenance("algorithmic_estimate", note="Width = y-range, depth = x-range of outfield players; compactness = "
                     "mean distance to centroid (m).")


state.page("Team Performance", body, "Physical output and positioning for the selected session")
