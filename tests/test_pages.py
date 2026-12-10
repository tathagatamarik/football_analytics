"""Page smoke tests with streamlit.testing.v1.AppTest: every page under the default seed and 3 scenarios."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
PAGES = {
    "01_executive_dashboard.py": ("Executive Dashboard", ["Players monitored", "Total distance"]),
    "02_team_performance.py": ("Team Performance", []),
    "03_player_intelligence.py": ("Player Intelligence", ["Minutes", "Distance"]),
    "04_biomechanical_analytics.py": ("Biomechanical Analytics", []),
    "05_injury_fatigue_monitoring.py": ("Injury & Fatigue Monitoring", []),
    "06_thermal_intelligence.py": ("Thermal Intelligence", []),
    "07_tactical_analytics.py": ("Tactical Analytics", ["Passes", "Completion"]),
    "08_computer_vision_lab.py": ("Computer Vision Lab", ["ultralytics", "OpenCV"]),
    "09_recommendations.py": ("Recommendations", ["Recommendations"]),
    "10_reports.py": ("Reports", []),
    "11_data_simulation_control.py": ("Data & Simulation Control", ["Players", "GPS rows"]),
}
SCENARIOS = ["baseline", "high_workload", "asymmetry_increase", "combined_demo"]


def _run(page: str, scenario: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["config"] = {"seed": 42, "scenario": scenario, "duration": 20.0, "targets": (), "source": "simulated"}
    at.switch_page(f"dashboard/{page}")
    at.run()
    return at


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("page", list(PAGES))
def test_page_renders(page, scenario):
    at = _run(page, scenario)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    title, metrics = PAGES[page]
    assert at.title and at.title[0].value == title
    labels = {m.label for m in at.metric}
    for m in metrics:
        assert m in labels, (m, labels)
    banner = " ".join(md.value for md in at.markdown)
    assert "Prototype" in banner and f"scenario <b>{scenario}</b>" in banner


def test_executive_flags_reflect_scenario():
    at = _run("01_executive_dashboard.py", "combined_demo")
    flags = [m.value for m in at.metric if m.label == "Flags: review / attention"][0]
    review = int(flags.split("/")[0])
    assert review >= 4


def test_threshold_preset_propagates():
    at = _run("01_executive_dashboard.py", "baseline")
    hsr_abs = [m.value for m in at.metric if m.label == "High-speed running"][0]
    at.session_state["preset"] = "relative_individual"
    at.run()
    hsr_rel = [m.value for m in at.metric if m.label == "High-speed running"][0]
    assert hsr_abs != hsr_rel
