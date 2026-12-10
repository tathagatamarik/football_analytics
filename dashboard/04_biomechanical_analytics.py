"""Biomechanical Analytics: scorecards, feature distributions, fatigue comparison, IMU event-window viewer."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics import biomechanics_engine as bio
from core import state
from dashboard.common import team_filter
from visualizations import biomechanics_charts as bc

FEATURE_LABELS = {"trunk_pitch_deg": "Trunk pitch excursion (deg)", "trunk_ang_vel_dps": "Trunk angular velocity (deg/s)",
                  "lr_asymmetry_pct": "L/R step-impact asymmetry proxy (%)", "decel_peak_ms2": "Deceleration peak (m/s2)",
                  "landing_impact_g": "Landing impact proxy (g)", "ground_contact_proxy": "Ground-contact proxy (ms)",
                  "cod_yaw_rate_dps": "COD yaw rate (deg/s)", "stride_cv_pct": "Stride variability (CV %)"}


def body(b, f):
    S = state.scoring()
    st.info(S["biomech_label"] + " Single trunk IMU (upper back): trunk metrics, step/impact and symmetry proxies only. "
            "No joint angles, ground reaction forces, muscle forces or tissue loading are derived.")
    sc = team_filter(state.scorecards()["now"], f.team)
    if f.position != "All":
        sc = sc[sc["position"] == f.position]
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(bc.score_heat_table(sc, height=max(320, 26 * len(sc) + 120)), width="stretch")
        state.provenance("algorithmic_estimate", note="7-day window of session aggregates; mapping in config/scoring.yaml.")
    with c2:
        st.markdown(f"#### Score breakdown: {f.player_id}")
        feats = bio.window_aggregate(b.biomech_daily, f.player_id, -6, 0)
        scores = bio.score_all(feats, S) if feats else {}
        for dim, res in scores.items():
            with st.expander(f"{bc.DIM_LABELS[dim]}: {res['score']:.0f} / 100"):
                st.dataframe(pd.DataFrame(res["contributions"]).round(3), hide_index=True, width="stretch")
                st.caption("Piecewise linear: 100 at 'good', 0 at 'poor', clipped; dimension = mean of feature scores. "
                           + S["biomech_label"])
        if scores:
            st.plotly_chart(bc.score_trend_chart(bio.score_trend(b.biomech_daily, f.player_id, S)), width="stretch")

    st.markdown("#### Feature distributions (selected session)")
    ev = b.biomech_features[b.biomech_features["session_id"].astype(str) == f.session_id]
    ev = ev[ev["player_id"].astype(str).isin(f.players(b)["player_id"])]
    feat = st.selectbox("Feature", list(FEATURE_LABELS), format_func=FEATURE_LABELS.get, key="ba_feat")
    st.plotly_chart(bc.feature_distribution(ev, feat, highlight=f.player_id), width="stretch")
    state.provenance("simulated", note="Per-event features from the trunk-IMU simulation.")

    st.markdown("#### Fatigue-related change within the session")
    dur = float(b.sessions.loc[b.sessions["session_id"] == f.session_id, "duration_min"].iloc[0])
    win_min = min(S.get("fatigue_window_min", 15), dur / 3)
    st.caption(f"First {win_min:.1f} min vs last {win_min:.1f} min of the session "
               f"(15 min in a 90-min match; scaled to a third of shorter sessions). Mann-Whitney U, descriptive only.")
    who = st.radio("Scope", ["Selected player", "All filtered players"], horizontal=True, key="ba_scope")
    fc = bio.fatigue_comparison(ev, f.session_id, win_min * 60, f.player_id if who == "Selected player" else None)
    if fc.empty:
        st.info("Not enough events in both windows for a comparison.")
    else:
        c1, c2 = st.columns([3, 2])
        c1.plotly_chart(bc.fatigue_comparison_chart(fc), width="stretch")
        c2.dataframe(fc.round(3), hide_index=True, width="stretch")
    st.markdown("**Current 7 days vs own 28-day baseline**")
    st.dataframe(bio.baseline_comparison(b.biomech_daily, f.player_id).round(3), hide_index=True, width="stretch")
    state.provenance("algorithmic_estimate")

    st.markdown("#### IMU event-window viewer")
    win = b.imu_windows
    ids = b.movement_events[b.movement_events["event_id"].isin(win["event_id"].unique())]
    ids = ids[ids["player_id"].astype(str) == f.player_id]
    if ids.empty:
        st.info("No stored 100 Hz event windows for this player (windows are stored for the match, up to 5 per event type).")
    else:
        lab = {r.event_id: f"{r.type} at t = {r.t:.0f} s (intensity {r.intensity:.1f})" for r in ids.itertuples()}
        eid = st.selectbox("Event", list(lab), format_func=lab.get, key="ba_event")
        w = win[win["event_id"] == eid]
        st.plotly_chart(bc.imu_window_chart(w, f"Trunk IMU window: {lab[eid]}"), width="stretch")
        etype = ids.loc[ids["event_id"] == eid, "type"].iloc[0]
        fw = bio.features_from_window(w, etype)
        stored = b.biomech_features[b.biomech_features["event_id"] == eid]
        c1, c2 = st.columns(2)
        c1.markdown("Features re-derived from this window")
        c1.json({k: round(v, 2) for k, v in fw.items()})
        c2.markdown("Stored event features")
        c2.dataframe(stored.drop(columns=["provenance"]).T.astype(str), width="stretch")
        state.provenance("simulated", note="100 Hz window synthesised from the same event features (consistency check).")

    st.markdown("#### Simulated multi-segment features")
    ms = ev[ev["player_id"].astype(str) == f.player_id][["type", "ms_knee_flexion_landing_deg", "ms_shank_peak_angvel_dps"]]
    st.warning("Simulated multi-segment features: these require additional shank/thigh IMUs with the placement and "
               "calibration described in docs/HARDWARE_INTEGRATION.md. They cannot be derived from the trunk IMU.")
    st.dataframe(ms.dropna().describe().round(2), width="stretch")

    with st.expander("Methodology"):
        st.markdown(
            "- **Trunk stability**: trunk pitch excursion and trunk angular-velocity RMS during acceleration events.\n"
            "- **Deceleration consistency**: coefficient of variation (CV) of deceleration peak and trunk pitch across "
            "deceleration events.\n- **Movement symmetry**: mean L/R step-impact asymmetry proxy.\n"
            "- **COD quality**: speed retention (exit/entry) and yaw rate in change-of-direction events.\n"
            "- **Landing consistency**: CV of landing-impact proxy and ground-contact proxy.\n\n"
            "Each feature maps to 0-100 between a 'good' and a 'poor' reference value (config/scoring.yaml). "
            "Full definitions in docs/METHODOLOGY.md. " + S["biomech_label"])


state.page("Biomechanical Analytics", body, "Trunk-IMU movement indicators (simulated)")
