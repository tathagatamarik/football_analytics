"""Thermal Intelligence: schematic body-region map, L/R comparison, trends."""
from __future__ import annotations

import streamlit as st

from analytics import thermal_engine as thm
from core import state
from dashboard.common import team_filter
from visualizations import thermal_charts as tc


def body(b, f):
    st.info(thm.THERMAL_CAPTION)
    flag_c = float(state.scoring()["thermal"]["lr_flag_c"])
    sessions = b.sessions[b.sessions["session_id"].isin(b.thermal["session_id"].astype(str).unique())]
    sids = list(sessions.sort_values("day_index", ascending=False)["session_id"])
    default = f.session_id if f.session_id in sids else sids[0]
    sid = st.selectbox("Thermal capture session", sids, index=sids.index(default), key="th_session")
    reg = thm.session_regions(b.thermal, sid, flag_c)
    rp = reg[reg["player_id"] == f.player_id]
    if rp.empty:
        st.info("No thermal capture for this player in this session.")
        return
    c1, c2 = st.columns(2)
    with c1:
        val = st.radio("Map value", ["delta_c", "post_c", "pre_c"], horizontal=True, key="th_val",
                       format_func={"delta_c": "Post - pre change", "post_c": "Post-session", "pre_c": "Pre-session"}.get)
        st.plotly_chart(tc.body_map(rp, val, title=f"{f.player_id}: {val} by region (schematic)"), width="stretch")
    with c2:
        lr = thm.lr_table(b.thermal, sid, f.player_id)
        st.plotly_chart(tc.lr_bars(lr, flag_c), width="stretch")
        obs = lr[lr["lr_diff_c"].abs() >= flag_c]
        if len(obs):
            st.warning("Observation for review: " + ", ".join(f"{r.region} L-R {r.lr_diff_c:+.2f} °C" for r in obs.itertuples())
                       + f" (threshold {flag_c} °C).")
    state.provenance("simulated", note=thm.THERMAL_CAPTION)

    st.plotly_chart(tc.thermal_trend(thm.trend(b.thermal, f.player_id), flag_c), width="stretch")
    st.caption(thm.THERMAL_CAPTION)

    st.markdown(f"#### Squad observations in {sid} (|L-R| >= {flag_c} °C)")
    ob = thm.observations(b.thermal, sid, flag_c)
    ob = team_filter(ob.assign(team_id=ob["player_id"].str[:3]), f.team)
    if ob.empty:
        st.success("No region exceeds the L/R observation threshold.")
    else:
        st.dataframe(ob.round(2), hide_index=True, width="stretch")
    state.provenance("algorithmic_estimate", note="Observation for review only.")


state.page("Thermal Intelligence", body, "Surface-temperature research indicators (simulated)")
