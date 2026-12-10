"""Modules 3 and 10 - rule-based recommendation engine with full traceability.

Architecture: every rule implements the `Rule` protocol (`evaluate(context) -> list[Recommendation]`)
and is registered in RULES. A trained recommender can be added later by implementing the same
protocol and registering it; callers only depend on `run_rules`.

Interventions stay in the performance-development domain. Anything touching health is routed to
qualified medical / sports-science staff. The engine does not prescribe rehabilitation or treatment.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

DISCLAIMER = ("Simulated prototype data. Rule-based recommendation for discussion with qualified performance, "
              "medical and sports-science staff; it is not a medical assessment.")
REFERRAL = "Refer any concern about the player's physical condition to qualified medical / sports-science staff."


@dataclass
class Recommendation:
    id: str
    player_id: str
    category: str  # performance | biomechanics | workload | tactical | thermal_observation
    severity: str  # high | medium | info
    observation: str
    triggering_metrics: list[dict]
    why_it_matters: str
    suggested_intervention: str
    monitoring_plan: str
    provenance: str = "algorithmic_estimate"
    disclaimer: str = DISCLAIMER
    rule: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RecContext:
    players: pd.DataFrame
    zscores: pd.DataFrame          # long table from injury_analytics.monitoring_board
    scorecard_now: pd.DataFrame    # biomech scores, last 7 days
    scores_recent: pd.DataFrame    # biomech scores, days -13..0
    scores_prior: pd.DataFrame     # biomech scores, days -34..-15
    max_speed_slope: dict          # player_id -> m/s per week over recent sessions
    tactical: pd.DataFrame         # per-player tactical table (both teams)
    thermal_obs: pd.DataFrame      # thermal observations (selected session)
    scoring: dict
    extra: dict = field(default_factory=dict)

    def z(self, pid: str, var: str) -> dict | None:
        r = self.zscores[(self.zscores["player_id"] == pid) & (self.zscores["variable"] == var)]
        return r.iloc[0].to_dict() if len(r) else None


class Rule(Protocol):
    name: str

    def evaluate(self, ctx: RecContext) -> list[Recommendation]: ...


def _sev(z: float, cfg_review: float = 2.0) -> str:
    return "high" if np.isfinite(z) and abs(z) >= cfg_review else "medium"


def _pct(cur: float, base: float) -> float:
    return (cur / base - 1) * 100 if base else float("nan")


class WorkloadRule:
    name = "R1_hsr_workload_increase"

    def evaluate(self, ctx: RecContext) -> list[Recommendation]:
        thr = ctx.scoring["recommendations"]["workload_hsr_z"]
        out = []
        for pid in ctx.players["player_id"]:
            z = ctx.z(pid, "hsr_dist")
            if not z or not np.isfinite(z["z"]) or z["z"] < thr:
                continue
            sp = ctx.z(pid, "sprint_dist") or {}
            out.append(Recommendation(
                id=f"{self.name}-{pid}", player_id=pid, category="workload", severity=_sev(z["z"]), rule=self.name,
                observation=(f"High-speed running over the last 7 days is {z['current']:,.0f} m, "
                             f"{_pct(z['current'], z['baseline_mean']):+.0f}% versus the player's own 28-day baseline "
                             f"({z['baseline_mean']:,.0f} m; z = {z['z']:.1f})."),
                triggering_metrics=[
                    {"metric": "hsr_dist_7d", "value": round(z["current"], 1), "baseline_mean": round(z["baseline_mean"], 1),
                     "baseline_sd": round(z["baseline_sd"], 1), "z": round(z["z"], 2), "threshold_z": thr},
                    {"metric": "sprint_dist_7d", "value": round(sp.get("current", np.nan), 1),
                     "baseline_mean": round(sp.get("baseline_mean", np.nan), 1), "z": round(sp.get("z", np.nan), 2)}],
                why_it_matters=("A rapid rise in high-speed exposure relative to what the player is accustomed to is a "
                                "workload-change factor that performance staff routinely monitor."),
                suggested_intervention=("Discuss the planned high-speed running volume for the next microcycle with the "
                                        "performance staff, for example spreading exposure across sessions rather than "
                                        "adding volume. " + REFERRAL),
                monitoring_plan="Track daily HSR and sprint distance and the 7-day versus 28-day comparison for 7 days."))
        return out


class ConsistencyRule:
    name = "R2_movement_consistency_reduction"

    def evaluate(self, ctx: RecContext) -> list[Recommendation]:
        cfg = ctx.scoring["recommendations"]
        out = []
        sc = ctx.scorecard_now.set_index("player_id") if not ctx.scorecard_now.empty else pd.DataFrame()
        for pid in ctx.players["player_id"]:
            z = ctx.z(pid, "consistency_cv")
            dec = float(sc.loc[pid, "deceleration_consistency"]) if pid in sc.index else np.nan
            land = float(sc.loc[pid, "landing_consistency"]) if pid in sc.index else np.nan
            hit_z = bool(z and np.isfinite(z["z"]) and z["z"] >= cfg["consistency_cv_z"])
            hit_s = bool(np.nanmin([dec, land, 101]) <= cfg["consistency_score_max"])
            if not (hit_z and hit_s):
                continue
            out.append(Recommendation(
                id=f"{self.name}-{pid}", player_id=pid, category="biomechanics", severity=_sev(z["z"]), rule=self.name,
                observation=(f"Deceleration/landing variability (CV) over the last 7 days is {z['current']:.2f} versus a "
                             f"baseline of {z['baseline_mean']:.2f} (z = {z['z']:.1f}); deceleration consistency score "
                             f"{dec:.0f}/100, landing consistency score {land:.0f}/100."),
                triggering_metrics=[
                    {"metric": "consistency_cv_7d", "value": round(z["current"], 3), "baseline_mean": round(z["baseline_mean"], 3),
                     "z": round(z["z"], 2), "threshold_z": cfg["consistency_cv_z"]},
                    {"metric": "deceleration_consistency_score", "value": round(dec, 1), "threshold": cfg["consistency_score_max"]},
                    {"metric": "landing_consistency_score", "value": round(land, 1), "threshold": cfg["consistency_score_max"]}],
                why_it_matters=("Less consistent deceleration and landing patterns are a movement-deviation indicator, for "
                                "example under accumulated fatigue. It describes movement output, not tissue state."),
                suggested_intervention=("Include deceleration-technique and landing-mechanics drills in performance sessions "
                                        "and review movement quality with the sports-science team. " + REFERRAL),
                monitoring_plan="Re-assess deceleration and landing CV after the next 3 sessions."))
        return out


class AsymmetryRule:
    name = "R3_movement_asymmetry_increase"

    def evaluate(self, ctx: RecContext) -> list[Recommendation]:
        thr = ctx.scoring["recommendations"]["asymmetry_z"]
        out = []
        for pid in ctx.players["player_id"]:
            z = ctx.z(pid, "asymmetry_pct")
            if not z or not np.isfinite(z["z"]) or z["z"] < thr:
                continue
            obs = ctx.thermal_obs[ctx.thermal_obs["player_id"] == pid] if not ctx.thermal_obs.empty else pd.DataFrame()
            th = ctx.z(pid, "thermal_lr_c") or {}
            metrics = [{"metric": "asymmetry_pct_7d", "value": round(z["current"], 2), "baseline_mean": round(z["baseline_mean"], 2),
                        "z": round(z["z"], 2), "threshold_z": thr},
                       {"metric": "thermal_lr_c_7d", "value": round(th.get("current", np.nan), 2), "z": round(th.get("z", np.nan), 2)}]
            text = (f"The left/right step-impact asymmetry proxy averaged {z['current']:.1f}% over the last 7 days versus "
                    f"{z['baseline_mean']:.1f}% at baseline (z = {z['z']:.1f}).")
            if len(obs):
                o = obs.iloc[0]
                text += f" A thermal L/R difference of {o['lr_diff_c']:+.2f} degC was observed ({o['region']})."
            out.append(Recommendation(
                id=f"{self.name}-{pid}", player_id=pid, category="biomechanics", severity=_sev(z["z"]), rule=self.name,
                observation=text, triggering_metrics=metrics,
                why_it_matters=("A sustained increase in movement asymmetry is a potential risk factor that merits a "
                                "sports-science review. The trunk IMU provides a proxy only; it does not measure joint loading."),
                suggested_intervention=("Refer to qualified medical / sports-science staff for review before changing training "
                                        "content. Performance staff can add bilateral movement-quality screening."),
                monitoring_plan="Monitor the asymmetry proxy and thermal L/R difference every session for 2 weeks."))
            if len(obs):
                o = obs.iloc[0]
                out.append(Recommendation(
                    id=f"R3b_thermal_observation-{pid}", player_id=pid, category="thermal_observation", severity="medium",
                    rule="R3b_thermal_observation",
                    observation=f"Post-session surface temperature L/R difference {o['lr_diff_c']:+.2f} degC in {o['region']}.",
                    triggering_metrics=[{"metric": "lr_diff_c", "value": round(float(o["lr_diff_c"]), 2),
                                         "threshold": ctx.scoring["thermal"]["lr_flag_c"], "region": o["region"]}],
                    why_it_matters=("Simulated surface-temperature research indicator. Skin temperature cannot establish "
                                    "injury, inflammation or tissue temperature."),
                    suggested_intervention="Observation for review by qualified medical / sports-science staff.",
                    monitoring_plan="Repeat the thermal capture before and after the next session."))
        return out


class SprintDeclineRule:
    name = "R4_declining_sprint_output"

    def evaluate(self, ctx: RecContext) -> list[Recommendation]:
        thr = ctx.scoring["recommendations"]["sprint_decline_z"]
        out = []
        for pid in ctx.players["player_id"]:
            z = ctx.z(pid, "sprint_dist")
            slope = ctx.max_speed_slope.get(pid, np.nan)
            if not z or not np.isfinite(z["z"]) or z["z"] > -thr or not (np.isfinite(slope) and slope < 0):
                continue
            out.append(Recommendation(
                id=f"{self.name}-{pid}", player_id=pid, category="performance", severity=_sev(z["z"]), rule=self.name,
                observation=(f"Sprint distance over the last 7 days is {z['current']:,.0f} m versus a baseline of "
                             f"{z['baseline_mean']:,.0f} m (z = {z['z']:.1f}); maximum speed across recent sessions is "
                             f"trending {slope:+.2f} m/s per week."),
                triggering_metrics=[
                    {"metric": "sprint_dist_7d", "value": round(z["current"], 1), "baseline_mean": round(z["baseline_mean"], 1),
                     "z": round(z["z"], 2), "threshold_z": -thr},
                    {"metric": "max_speed_slope_ms_per_week", "value": round(slope, 3), "threshold": 0.0}],
                why_it_matters=("A sustained drop in maximal-speed exposure can reduce readiness for high-speed match "
                                "demands and can reflect accumulated fatigue."),
                suggested_intervention=("Discuss planned maximal-speed exposure (short, well-recovered sprints) with the "
                                        "performance staff and check recovery status with the sports-science team. " + REFERRAL),
                monitoring_plan="Track maximum speed and sprint count per session; reassess in 7 days."))
        return out


LINES = {"GK": "goalkeeper", "CB": "defence", "FB": "defence", "DM": "midfield", "CM": "midfield", "AM": "midfield",
         "W": "attack", "ST": "attack"}


class TacticalInvolvementRule:
    name = "R5_low_tactical_involvement"

    def evaluate(self, ctx: RecContext) -> list[Recommendation]:
        pct = ctx.scoring["recommendations"]["tactical_low_percentile"]
        out = []
        tab = ctx.tactical
        if tab.empty:
            return out
        pos = dict(zip(ctx.players["player_id"], ctx.players["position"]))
        tab = tab.assign(line=tab["player_id"].map(lambda p: LINES.get(pos.get(p, ""), "other")))
        for team, t in tab.groupby("team_id"):
            t = t[t["line"] != "goalkeeper"]
            if len(t) < 5:
                continue
            thr = np.percentile(t["involvement"], pct)
            med_i = t["involvement"].median()
            med_b = t["betweenness"].median()
            line_med = t.groupby("line")["involvement"].median()
            for r in t.itertuples():
                if (r.involvement < thr and r.involvement < 0.5 * line_med[r.line] and r.betweenness < med_b):
                    out.append(Recommendation(
                        id=f"{self.name}-{r.player_id}", player_id=r.player_id, category="tactical", severity="medium",
                        rule=self.name,
                        observation=(f"{r.player_id} was involved in {int(r.involvement)} completed pass actions in the match "
                                     f"({r.line} line median {line_med[r.line]:.0f}, team 20th percentile {thr:.0f}); betweenness "
                                     f"{r.betweenness:.2f} versus a team median of {med_b:.2f}."),
                        triggering_metrics=[
                            {"metric": "involvement", "value": int(r.involvement), "threshold_pctl": round(thr, 1),
                             "team_median": round(med_i, 1)},
                            {"metric": "betweenness", "value": round(r.betweenness, 3), "team_median": round(med_b, 3)}],
                        why_it_matters="Low involvement in the passing network reduces the team's options through this player's zone.",
                        suggested_intervention=("Video review of positioning and support angles; coaching focus on receiving "
                                                "between the lines."),
                        monitoring_plan="Compare involvement and centrality in the next match."))
        return out


class ImprovementRule:
    name = "R6_post_intervention_improvement"

    def evaluate(self, ctx: RecContext) -> list[Recommendation]:
        d = ctx.scoring["recommendations"]["improvement_min_delta"]
        out = []
        if ctx.scores_recent.empty or ctx.scores_prior.empty:
            return out
        a = ctx.scores_prior.set_index("player_id")
        b = ctx.scores_recent.set_index("player_id")
        for pid in b.index.intersection(a.index):
            gains = {dim: b.loc[pid, dim] - a.loc[pid, dim] for dim in ("trunk_stability", "cod_quality")}
            hit = {k: v for k, v in gains.items() if np.isfinite(v) and v >= d}
            if len(hit) < 2:
                continue
            out.append(Recommendation(
                id=f"{self.name}-{pid}", player_id=pid, category="biomechanics", severity="info", rule=self.name,
                observation=("Movement indicators improved over the last 14 days versus the prior period: " +
                             "; ".join(f"{k.replace('_', ' ')} {a.loc[pid, k]:.0f} to {b.loc[pid, k]:.0f}" for k in hit) + "."),
                triggering_metrics=[{"metric": f"{k}_score_change", "value": round(v, 1), "threshold": d,
                                     "prior": round(a.loc[pid, k], 1), "recent": round(b.loc[pid, k], 1)} for k, v in hit.items()],
                why_it_matters="Confirms that the current movement-quality programme is associated with improving indicators.",
                suggested_intervention="Maintain the current technique programme; review progression with the performance staff.",
                monitoring_plan="Continue weekly scorecard review."))
        return out


RULES: list[Rule] = [WorkloadRule(), ConsistencyRule(), AsymmetryRule(), SprintDeclineRule(), TacticalInvolvementRule(),
                     ImprovementRule()]


def run_rules(ctx: RecContext, rules: list[Rule] | None = None) -> list[Recommendation]:
    recs: list[Recommendation] = []
    for rule in rules or RULES:
        recs.extend(rule.evaluate(ctx))
    order = {"high": 0, "medium": 1, "info": 2}
    return sorted(recs, key=lambda r: (order.get(r.severity, 3), r.player_id, r.rule))


def max_speed_slope(load_history: pd.DataFrame, weeks: int = 4) -> dict:
    """Least-squares slope of weekly peak speed (max over each 7-day block ending at day 0) across the
    last `weeks` blocks, in m/s per week. Weekly peaks remove the microcycle pattern of session types."""
    out = {}
    d = load_history[(load_history["session_type"] != "off") & (load_history["day_index"] > -7 * weeks)].copy()
    d["week"] = -((-d["day_index"]) // 7)
    for pid, g in d.groupby("player_id", observed=True):
        peaks = g.groupby("week")["max_speed_ms"].max()
        if len(peaks) >= 3:
            out[str(pid)] = float(np.polyfit(peaks.index.astype(float), peaks.values.astype(float), 1)[0])
    return out
