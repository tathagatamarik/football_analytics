"""Recommendations: filterable list grouped by category, each item with full traceability."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.recommendation_engine import DISCLAIMER, RULES
from core import state
from dashboard.common import download_csv, recommendation_card

CATEGORIES = ["workload", "biomechanics", "performance", "tactical", "thermal_observation"]


def body(b, f):
    st.info(DISCLAIMER)
    recs = state.recommendations()
    c = st.columns(4)
    cats = c[0].multiselect("Category", CATEGORIES, default=CATEGORIES, key="rec_cat")
    sev = c[1].multiselect("Severity", ["high", "medium", "info"], default=["high", "medium", "info"], key="rec_sev")
    scope = c[2].radio("Players", ["Filtered", "Selected player"], key="rec_scope")
    c[3].metric("Recommendations", len(recs))
    allowed = set(f.players(b)["player_id"]) if scope == "Filtered" else {f.player_id}
    sel = [r for r in recs if r.category in cats and r.severity in sev and r.player_id in allowed]
    if not sel:
        st.success("No recommendation matches the filters.")
    for cat in CATEGORIES:
        group = [r for r in sel if r.category == cat]
        if not group:
            continue
        st.markdown(f"#### {cat.replace('_', ' ').capitalize()} ({len(group)})")
        for r in group:
            recommendation_card(r)
    if sel:
        flat = pd.DataFrame([{**{k: v for k, v in r.to_dict().items() if k != "triggering_metrics"},
                              "triggering_metrics": str(r.triggering_metrics)} for r in sel])
        download_csv(flat, "recommendations.csv")
    state.provenance("algorithmic_estimate", note="Rule-based engine; every item lists the metrics and thresholds that "
                     "triggered it.")
    with st.expander("Registered rules"):
        st.dataframe(pd.DataFrame([{"rule": r.name, "class": type(r).__name__, "doc": (type(r).__doc__ or "").strip()}
                                   for r in RULES]), hide_index=True, width="stretch")
        st.caption("Rules implement a common `Rule` protocol and are listed in a registry, so a trained recommender "
                   "can be added later behind the same interface.")


state.page("Recommendations", body, "Rule-based, traceable recommendations for performance staff")
