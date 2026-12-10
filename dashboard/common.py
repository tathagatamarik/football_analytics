"""Small UI helpers shared by pages."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from visualizations.theme import STATUS

DISCLAIMER = ("Injury-related monitoring on simulated data. Flags describe deviations from each player's own baseline "
              "for sports-science review; they are not a medical assessment and do not estimate the chance of injury.")


def status_badge(status: str) -> str:
    return f"<span class='fi-status' style='background:{STATUS.get(status, '#999')}'>{status}</span>"


def kmh(v_ms: float) -> float:
    return float(v_ms) * 3.6


def team_filter(df: pd.DataFrame, team: str, col: str = "team_id") -> pd.DataFrame:
    return df if team == "All" or col not in df.columns else df[df[col].astype(str) == team]


def download_csv(df: pd.DataFrame, name: str, label: str = "Download CSV") -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv",
                       key=f"dl_{name}")


def explanation_card(e: dict) -> None:
    st.markdown(
        f"<div class='fi-card'><b>{e['variable']}</b> &nbsp; z = {e['z']:.2f} &nbsp; "
        f"(current {e['current_value']:,.2f}; baseline {e['baseline_mean']:,.2f} &plusmn; {e['baseline_sd']:,.2f})"
        f"<br><span style='color:#8B949E'>Rule triggered: {e['rule_triggered']}</span><br>{e['plain_language_text']}</div>",
        unsafe_allow_html=True)


def recommendation_card(r, expanded: bool = False) -> None:
    sev = {"high": "#D55E00", "medium": "#E69F00", "info": "#56B4E9"}.get(r.severity, "#999")
    with st.expander(f"[{r.severity.upper()}] {r.player_id} - {r.category} - {r.rule}", expanded=expanded):
        st.markdown(f"<div style='border-left:4px solid {sev};padding-left:10px'><b>Observation.</b> {r.observation}</div>",
                    unsafe_allow_html=True)
        st.markdown("**Triggering metrics**")
        st.dataframe(pd.DataFrame(r.triggering_metrics), hide_index=True, width="stretch")
        st.markdown(f"**Why it matters.** {r.why_it_matters}")
        st.markdown(f"**Suggested intervention.** {r.suggested_intervention}")
        st.markdown(f"**Monitoring plan.** {r.monitoring_plan}")
        st.caption(f"Provenance: {r.provenance} | Rule id: {r.id} | {r.disclaimer}")
