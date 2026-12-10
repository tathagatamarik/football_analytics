"""The recommendation engine reproduces the five master-prompt examples under their scenarios, with traceability."""
from __future__ import annotations

import pytest

from analytics import pipeline
from analytics.recommendation_engine import RULES, Recommendation, run_rules
from conftest import get_bundle

EXAMPLES = [
    ("high_workload", "R1_hsr_workload_increase", "HOM-08", "workload"),
    ("reduced_consistency", "R2_movement_consistency_reduction", "HOM-06", "biomechanics"),
    ("asymmetry_increase", "R3_movement_asymmetry_increase", "HOM-07", "biomechanics"),
    ("declining_sprint", "R4_declining_sprint_output", "HOM-09", "performance"),
    ("tactical_underperformance", "R5_low_tactical_involvement", "HOM-10", "tactical"),
    ("post_intervention_improvement", "R6_post_intervention_improvement", "HOM-05", "biomechanics"),
]
FIELDS = ("id", "player_id", "category", "severity", "observation", "triggering_metrics", "why_it_matters",
          "suggested_intervention", "monitoring_plan", "provenance", "disclaimer")


@pytest.mark.parametrize("scenario,rule,pid,category", EXAMPLES)
def test_example_recommendation_reproduced(scenario, rule, pid, category, thresholds, scoring):
    recs = pipeline.recommendations(get_bundle(scenario), thresholds, scoring)
    hit = [r for r in recs if r.rule == rule and r.player_id == pid]
    assert hit, f"{rule} for {pid} not produced under {scenario}: {[(r.rule, r.player_id) for r in recs]}"
    r = hit[0]
    assert r.category == category
    for f in FIELDS:
        v = getattr(r, f)
        assert v not in (None, "", []), f"empty field {f}"
    for m in r.triggering_metrics:
        assert "metric" in m and "value" in m


def test_baseline_has_no_example_rules(thresholds, scoring):
    recs = pipeline.recommendations(get_bundle("baseline"), thresholds, scoring)
    examples = {(e[1], e[2]) for e in EXAMPLES}
    assert not [r for r in recs if (r.rule, r.player_id) in examples]
    assert len(recs) <= 3


def test_health_related_items_route_to_staff(thresholds, scoring):
    recs = pipeline.recommendations(get_bundle("combined_demo"), thresholds, scoring)
    for r in recs:
        if r.category in ("biomechanics", "workload", "thermal_observation") and r.severity != "info":
            assert "sports-science" in r.suggested_intervention.lower()
        text = (r.suggested_intervention + r.monitoring_plan).lower()
        assert "rehabilitation" not in text and "treatment" not in text


def test_registry_protocol_extensible():
    class Dummy:
        name = "dummy"

        def evaluate(self, ctx):
            return [Recommendation("d-1", "HOM-01", "performance", "info", "obs", [{"metric": "m", "value": 1}],
                                   "why", "do", "plan", rule="dummy")]

    out = run_rules(ctx=None, rules=[Dummy()])
    assert out[0].rule == "dummy"
    assert all(hasattr(r, "evaluate") and hasattr(r, "name") for r in RULES)
