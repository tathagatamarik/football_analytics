"""Player Intelligence: profile, match stats, workload trend, scorecard radar, flags, thermal, tactical,
recommendations, and comparisons with team average, position average and own baseline."""
from __future__ import annotations

import numpy as np
import streamlit as st

from analytics import heatmap_engine as hm
from analytics import positioning_engine as pos
from analytics import thermal_engine as thm
from core import state
from dashboard.common import explanation_card, kmh, recommendation_card, status_badge
from visualizations import biomechanics_charts as bc
from visualizations import heatmaps as hv
from visualizations import performance_charts as pc
from visualizations.biomechanics_charts import DIMENSIONS

LH_METRICS = {"player_load": ("Player-load proxy", "a.u."), "total_dist": ("Total distance", "m"),
              "hsr_dist": ("High-speed running", "m"), "sprint_dist": ("Sprint distance", "m"),
              "decel_count": ("Decelerations", "count"), "max_speed_ms": ("Maximum speed", "m/s")}


def body(b, f):
    pid = f.player_id
    p = b.players[b.players["player_id"].astype(str) == pid].iloc[0]
    status, flags, z = state.monitoring()
    st_row = status[status["player_id"] == pid]
    status_txt = st_row["status"].iloc[0] if len(st_row) else "Normal monitoring"

    h1, h2 = st.columns([3, 2])
    h1.markdown(f"## {p['name']}  \n**{pid}** | {p['team_id']} | {p['position']} ({p['role']}) | age {p['age']} | "
                f"{p['height_cm']} cm | {p['mass_kg']} kg | profile max speed {kmh(p['max_speed_ms']):.1f} km/h")
    h2.markdown(f"Monitoring status<br>{status_badge(status_txt)}", unsafe_allow_html=True)
    state.provenance("simulated", note="Synthetic squad profile.")

    s = state.summary(f.session_id)
    row = s[s["player_id"] == pid]
    st.markdown(f"#### Session stats ({f.session_id})")
    if row.empty:
        st.info("This player has no GPS data in the selected session (unused substitute).")
    else:
        r = row.iloc[0]
        c = st.columns(6)
        c[0].metric("Minutes", f"{r['minutes']:.0f}")
        c[1].metric("Distance", f"{r['total_dist']:,.0f} m")
        c[2].metric("m/min", f"{r['m_per_min']:.1f}")
        c[3].metric("HSR / sprint", f"{r['hsr_dist']:,.0f} / {r['sprint_dist']:,.0f} m")
        c[4].metric("Max speed", f"{r['max_speed_kmh']:.1f} km/h")
        c[5].metric("Acc / Dec", f"{int(r['accel_count'])} / {int(r['decel_count'])}")
        state.provenance("algorithmic_estimate")

        # comparisons
        sess = b.sessions[b.sessions["session_id"] == f.session_id].iloc[0]
        lh = b.load_history
        own = lh[(lh["player_id"].astype(str) == pid) & (lh["md_label"] == sess["md_label"]) & (lh["day_index"] < sess["day_index"])]
        team = s[s["team_id"] == p["team_id"]]
        posg = s[s["position"] == p["position"]]
        comp = {}
        for col, lab in (("total_dist", "Distance"), ("hsr_dist", "HSR"), ("sprint_dist", "Sprint"),
                         ("accel_count", "Accels"), ("decel_count", "Decels"), ("player_load", "Load")):
            comp[lab] = {"Player": r[col], "Team average": team[col].mean(), "Position average": posg[col].mean(),
                         "Own baseline": own[col].mean() if len(own) else np.nan}
        st.plotly_chart(pc.comparison_bars(comp), width="stretch")
        state.provenance("algorithmic_estimate", note=f"Own baseline = mean of this player's previous {sess['md_label']} "
                         "sessions in the 42-day history.")

    st.markdown("#### Workload trend (42 days)")
    m = st.selectbox("Metric", list(LH_METRICS), format_func=lambda k: LH_METRICS[k][0], key="pi_lh")
    lh = b.load_history
    lp = lh[lh["player_id"].astype(str) == pid]
    tm = lh[(lh["player_id"].astype(str).str[:3] == p["team_id"]) & (lh["session_type"] != "off")].groupby("date")[m].mean()
    st.plotly_chart(pc.workload_trend(lp, m, *LH_METRICS[m], team_mean=tm), width="stretch")
    state.provenance("simulated", note="Daily metrics; full-resolution sessions are computed from GPS, others from the history model.")

    c1, c2 = st.columns(2)
    with c1:
        sc = state.scorecards()
        now = sc["now"].set_index("player_id")
        if pid in now.index:
            team_avg = sc["now"][sc["now"]["team_id"] == p["team_id"]][DIMENSIONS].mean().to_dict()
            prior = sc["prior"].set_index("player_id")
            cmp = {"Team average": team_avg}
            if pid in prior.index:
                cmp["Own baseline (days -34 to -15)"] = prior.loc[pid, DIMENSIONS].to_dict()
            st.plotly_chart(bc.radar(now.loc[pid, DIMENSIONS].to_dict(), cmp), width="stretch")
        st.caption(state.scoring()["biomech_label"])
        state.provenance("algorithmic_estimate")
    with c2:
        gn = pos.normalised_gps(state.session_gps(b, f.session_id))
        gn = state.period_filter(gn, f.period)
        h = hm.heatmap_for(gn, [pid], (21, 14), 0.6)
        st.plotly_chart(hv.heatmap_on_pitch(h, f"Heatmap {pid} ({f.period})", height=360), width="stretch")
        state.provenance("algorithmic_estimate")

    st.markdown("#### Monitoring flags")
    fl = flags.get(pid, [])
    if not fl:
        st.success("No variable deviates from this player's own baseline beyond the attention threshold.")
    for e in fl:
        explanation_card(e)
    zp = z[z["player_id"] == pid]
    if len(zp):
        S = state.scoring()["monitoring"]
        st.plotly_chart(pc.zscore_chart(zp, S["attention_z"], S["review_z"], height=260), width="stretch")
    state.provenance("algorithmic_estimate", note="Not a medical assessment.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Thermal summary (selected session)")
        lr = thm.lr_table(b.thermal, f.session_id, pid)
        if lr.empty:
            st.info("No thermal capture for this player and session.")
        else:
            st.dataframe(lr[["region", "pre_c_L", "post_c_L", "pre_c_R", "post_c_R", "lr_diff_c"]].round(2),
                         hide_index=True, width="stretch")
        st.caption("Simulated surface-temperature research indicator. Skin temperature cannot establish injury, "
                   "inflammation or tissue temperature.")
    with c2:
        st.markdown("#### Tactical contribution (match)")
        tt = state.tactical()
        tr = tt[tt["player_id"] == pid]
        if tr.empty:
            st.info("No pass involvement recorded for this player in the match.")
        else:
            t = tr.iloc[0]
            c = st.columns(3)
            c[0].metric("Involvement", int(t["involvement"]))
            c[1].metric("Completion", f"{t['completion'] * 100:.0f}%" if np.isfinite(t["completion"]) else "n/a")
            c[2].metric("Progressive passes", int(t["progressive_passes"]))
            c = st.columns(3)
            c[0].metric("Degree", f"{t['degree']:.0f}")
            c[1].metric("Betweenness", f"{t['betweenness']:.2f}")
            c[2].metric("Eigenvector", f"{t['eigenvector']:.2f}")
        state.provenance("algorithmic_estimate")

    st.markdown("#### Recommendations")
    recs = [r for r in state.recommendations() if r.player_id == pid]
    if not recs:
        st.info("No rule-based recommendation is triggered for this player.")
    for r in recs:
        recommendation_card(r)


state.page("Player Intelligence", body, "Individual profile, workload and movement indicators")
