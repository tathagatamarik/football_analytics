"""Football Performance & Biomechanics Intelligence Platform - entry point.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import visualizations.theme  # noqa: E402,F401  (registers the Plotly template)
from core.state import init_state  # noqa: E402

# ?mode=mobile (used by the Android app): only the Video Biomechanics Lab, no sidebar or page list
MOBILE = st.query_params.get("mode") == "mobile"
st.set_page_config(page_title="Football Intelligence (Prototype)", layout="wide", initial_sidebar_state="collapsed" if MOBILE else "expanded")

CSS = """
<style>
.fi-banner {background:#1A2230;border:1px solid #2A313C;border-left:4px solid #E69F00;padding:6px 12px;
            border-radius:4px;font-size:0.85rem;color:#D6DCE4;margin-bottom:0.6rem;}
.fi-prov {font-size:0.75rem;color:#8B949E;margin:-0.3rem 0 0.8rem 0;}
.fi-badge {display:inline-block;padding:1px 7px;border-radius:9px;font-size:0.7rem;margin-right:4px;border:1px solid #2A313C;}
.fi-simulated {background:#1F2A37;color:#56B4E9;}
.fi-algorithmic_estimate {background:#2A2418;color:#E69F00;}
.fi-video_derived {background:#2A1E28;color:#CC79A7;}
.fi-measured {background:#17261F;color:#3FB8AF;}
.fi-card {background:#161B22;border:1px solid #2A313C;border-radius:6px;padding:10px 14px;margin-bottom:8px;}
.fi-status {display:inline-block;padding:2px 8px;border-radius:4px;font-size:0.8rem;font-weight:600;color:#0E1117;}
div[data-testid="stMetricValue"] {font-size:1.45rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
init_state()

D = "dashboard/"
pages = [
    st.Page(D + "01_executive_dashboard.py", title="Executive Dashboard", default=True),
    st.Page(D + "02_team_performance.py", title="Team Performance"),
    st.Page(D + "03_player_intelligence.py", title="Player Intelligence"),
    st.Page(D + "04_biomechanical_analytics.py", title="Biomechanical Analytics"),
    st.Page(D + "05_injury_fatigue_monitoring.py", title="Injury & Fatigue Monitoring"),
    st.Page(D + "06_thermal_intelligence.py", title="Thermal Intelligence"),
    st.Page(D + "07_tactical_analytics.py", title="Tactical Analytics"),
    st.Page(D + "08_computer_vision_lab.py", title="Computer Vision Lab"),
    st.Page(D + "09_recommendations.py", title="Recommendations"),
    st.Page(D + "10_reports.py", title="Reports"),
    st.Page(D + "11_data_simulation_control.py", title="Data & Simulation Control"),
    st.Page(D + "12_video_biomechanics_lab.py", title="Video Biomechanics Lab"),
    st.Page(D + "13_sensor_hub.py", title="Sensor Hub"),
    st.Page(D + "14_team_match_lab.py", title="Team Match Lab"),
]
if MOBILE:
    st.navigation([st.Page(D + "12_video_biomechanics_lab.py", title="Video Biomechanics Lab", default=True)],
                  position="hidden").run()
else:
    st.navigation(pages).run()
