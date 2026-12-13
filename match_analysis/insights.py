"""Plain-language coach summary from the match numbers.

Each insight says what was seen (with the numbers), what it means in football terms, and a training idea, with a
confidence level that drops when the ball was hard to see or few events were detected. Thresholds are rules of
thumb for 11-a-side football, scaled to the analysed minutes; they are starting points for a conversation with the
coach, not verdicts. Every insight comes from video estimates: check the linked clips before acting on it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

GLOSSARY = {
    "xG (expected goals)": "How good a chance was, from 0 to 1. A shot worth 0.30 xG is scored about 3 times in 10 "
                           "from that spot and situation. Adding up a team's xG shows how many goals its chances "
                           "were worth on average.",
    "xA (expected assists)": "The xG of the shot that a pass set up. A pass that gives a team-mate a 0.40 chance is worth "
                             "0.40 xA, whether or not the shot goes in.",
    "xT (expected threat)": "How dangerous it is to have the ball in a spot. A pass or dribble that moves the ball to a "
                            "more dangerous spot adds xT. Long sideways passes in your own half add almost nothing.",
    "Progressive pass": "A completed pass that moves the ball at least 10 m forward and gets it at least a quarter "
                        "closer to goal.",
    "PPDA": "Passes the opponent is allowed in its own build-up for each ball you win there. Under 8 is an intense "
            "press, over 15 is a team that drops off.",
    "Counter-press": "Winning the ball back within 5 seconds of losing it.",
    "Field tilt": "Your share of all passes made in the attacking third: who spent more time near the other goal.",
    "Line gap": "The distance between your back line and your front line. A big gap leaves space for the opponent "
                "to receive between the lines.",
}


@dataclass
class Insight:
    team: str
    area: str
    title: str
    saw: str
    means: str
    try_this: str
    confidence: str
    priority: int = 2           # 1 high, 2 medium, 3 low

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _conf(ball_seen: float, n: int, need: int) -> str:
    if ball_seen < 0.35 or n < need:
        return "Low"
    if ball_seen < 0.6 or n < 2 * need:
        return "Medium"
    return "High"


def build(stats: pd.DataFrame, minutes: float, ball_seen: float, shapes: dict | None = None,
          phase_shapes: dict | None = None, players: pd.DataFrame | None = None, onball: pd.DataFrame | None = None,
          halves: dict | None = None, running: dict | None = None, names: dict | None = None) -> list[Insight]:
    """stats: team_stats(); shapes: team -> shape_summary(); phase_shapes: team -> shape_by_phase();
    players: physical player table; onball: player_onball(); running: team -> (first m/min, second m/min)."""
    names = names or {}
    out: list[Insight] = []
    per15 = 15.0 / max(minutes, 1.0)
    label = lambda t: names.get(t, t)
    if ball_seen < 0.5:
        out.append(Insight("Both", "Data quality", "The ball was hard to follow in this video",
                           f"The ball was seen in {ball_seen:.0%} of the analysed moments.",
                           "Passes, shots, xG, xT and possession are rough estimates here. Team shape and running "
                           "come from player tracking and are not affected.",
                           "Film from higher up and closer to the halfway line, in good light, with the whole pitch in view.",
                           "High", 1))
    if stats is None or stats.empty:
        return out
    for team in stats.index:
        s = stats.loc[team]
        other = [t for t in stats.index if t != team][0]
        o = stats.loc[other]
        T = label(team)
        n_ev = int(s["passes"] + s["shots"])
        # possession
        if not np.isnan(s["possession_pct"]):
            if s["possession_pct"] >= 60:
                out.append(Insight(team, "Possession", f"{T} had most of the ball",
                                   f"{T} controlled the ball {s['possession_pct']:.0f} % of the time and completed "
                                   f"{s['pass_completion_pct']:.0f} % of passes.",
                                   "The team was comfortable on the ball. What matters is whether it turned that into "
                                   "chances: compare with the box entries and xG below.",
                                   "Keep the possession work, and add a rule in games: every attack must try to reach the box within 8 passes.",
                                   _conf(ball_seen, n_ev, 20), 3))
            elif s["possession_pct"] <= 40:
                out.append(Insight(team, "Possession", f"{T} spent long spells without the ball",
                                   f"{T} controlled the ball only {s['possession_pct']:.0f} % of the time.",
                                   "This can be a plan (defend deep, then counter) or a sign the team could not keep "
                                   "the ball under pressure. Look at where the ball was lost.",
                                   "Rondos 4 v 2 and 5 v 2 under time pressure; in games, ask for one safe pass after winning the ball.",
                                   _conf(ball_seen, n_ev, 20), 2))
        # shooting
        if s["shots"] >= max(3, 4 / per15) and s["xg_per_shot"] < 0.08:
            out.append(Insight(team, "Chances", f"{T} shot a lot from poor positions",
                               f"{int(s['shots'])} shots worth {s['xg']:.2f} xG in total, {s['xg_per_shot']:.2f} per shot. "
                               "An average shot is worth about 0.10.",
                               "Most shots came from far out or through crowds of defenders. Scoring from them is rare.",
                               "Finishing games where goals from inside the box count double; practise cut-backs "
                               "from the byline to a runner at the penalty spot.",
                               _conf(ball_seen, int(s["shots"]), 4), 1))
        elif s["shots"] >= 2 and s["xg_per_shot"] >= 0.15:
            out.append(Insight(team, "Chances", f"{T} created good chances",
                               f"{int(s['shots'])} shots worth {s['xg']:.2f} xG, {s['xg_per_shot']:.2f} per shot (above the usual 0.10).",
                               "The team got into good positions before shooting.",
                               "Keep the patterns that led to these shots (watch the clips); finishing practice under a defender's pressure.",
                               _conf(ball_seen, int(s["shots"]), 3), 2))
        if s["shots"] >= 2:
            goals = s["goals"] + s["possible_goals"]
            if goals >= s["xg"] + 1.5:
                out.append(Insight(team, "Finishing", f"{T} scored more than the chances were worth",
                                   f"{int(goals)} goal(s) from chances worth {s['xg']:.2f} xG.",
                                   "Good finishing or some luck. Over a few matches this usually evens out, so do not "
                                   "rely on it.", "Keep working on creating better chances, not only finishing.",
                                   _conf(ball_seen, int(s["shots"]), 4), 3))
            elif s["xg"] >= goals + 1.5:
                out.append(Insight(team, "Finishing", f"{T} scored fewer goals than the chances were worth",
                                   f"{int(goals)} goal(s) from chances worth {s['xg']:.2f} xG.",
                                   "The team created enough to score more. In one match this is often bad luck; over "
                                   "several matches it points to finishing.",
                                   "Finishing reps with a time limit and a defender closing in; one-touch finishes from cut-backs.",
                                   _conf(ball_seen, int(s["shots"]), 4), 2))
        # final third to box
        if s["final_third_entries"] >= max(4, 6 / per15) and s["box_entries"] / max(s["final_third_entries"], 1) < 0.25:
            out.append(Insight(team, "Attacking", f"{T} reached the final third but rarely the box",
                               f"{int(s['final_third_entries'])} entries into the final third, only {int(s['box_entries'])} into the penalty box.",
                               "Attacks stalled around the edge of the box: the ball went sideways or back.",
                               "Final-third game: 6 v 4 plus goalkeeper with a bonus goal for a pass or dribble into the box; "
                               "work on third-man runs behind the defence.",
                               _conf(ball_seen, int(s["final_third_entries"]), 6), 1))
        # losses near own goal
        if s["losses_own_third"] >= max(2, 3 / per15):
            out.append(Insight(team, "Build-up", f"{T} lost the ball near its own goal",
                               f"{int(s['losses_own_third'])} ball losses in the defensive third (of {int(s['ball_losses'])} in total).",
                               "Losing the ball close to your own goal gives the opponent its easiest chances.",
                               "Build-up under pressure: 4 + goalkeeper v 3 pressers; agree when to play long instead.",
                               _conf(ball_seen, int(s["ball_losses"]), 5), 1))
        # pressing
        if not np.isnan(s["ppda"]) and o["passes"] >= 10:
            if s["ppda"] > 15:
                out.append(Insight(team, "Pressing", f"{T} let the opponent build up freely",
                                   f"PPDA {s['ppda']:.0f}: the opponent made {s['ppda']:.0f} passes in its own build-up for each ball {T} won there.",
                                   "The team dropped off rather than pressing. Fine as a plan, but the opponent had time on the ball.",
                                   "Pressing triggers: a back pass, a bad touch or a pass to the touchline means the nearest two players jump.",
                                   _conf(ball_seen, int(o["passes"]), 20), 2))
            elif s["ppda"] < 8:
                out.append(Insight(team, "Pressing", f"{T} pressed hard",
                                   f"PPDA {s['ppda']:.1f}: a ball won for every {s['ppda']:.0f} opponent passes in its build-up.",
                                   "An intense press. Check the running data: it costs energy and needs everyone to join in.",
                                   "Keep the press; plan rest moments (for example after 3 pressing actions, drop into the shape).",
                                   _conf(ball_seen, int(o["passes"]), 20), 3))
        if s["ball_losses"] >= 5:
            rate = s["counterpress_regains"] / s["ball_losses"]
            if rate >= 0.3:
                out.append(Insight(team, "Transition", f"{T} won the ball back quickly after losing it",
                                   f"{int(s['counterpress_regains'])} of {int(s['ball_losses'])} losses were won back within 5 seconds.",
                                   "Good reaction after losing the ball: the opponent could rarely counter-attack.",
                                   "Keep the 5-second rule in small-sided games.", _conf(ball_seen, int(s["ball_losses"]), 8), 3))
            elif rate <= 0.1:
                out.append(Insight(team, "Transition", f"{T} was slow to react after losing the ball",
                                   f"Only {int(s['counterpress_regains'])} of {int(s['ball_losses'])} losses were won back within 5 seconds.",
                                   "After losing the ball, players stopped or walked back, giving the opponent time to counter.",
                                   "Small-sided games where the team that loses the ball scores a point if it wins it back within 5 seconds.",
                                   _conf(ball_seen, int(s["ball_losses"]), 8), 2))
        if s["passes"] >= 15 and s["pass_completion_pct"] < 70:
            out.append(Insight(team, "Passing", f"{T} gave the ball away often",
                               f"{s['pass_completion_pct']:.0f} % of {int(s['passes'])} passes reached a team-mate.",
                               "Many passes were cut out. Look at whether they were long, rushed or into crowded areas.",
                               "Passing under pressure: limited touches in tight areas, and scanning before receiving.",
                               _conf(ball_seen, int(s["passes"]), 20), 2))
        if o["progressive_passes"] >= 3 and s["progressive_passes"] <= 0.5 * o["progressive_passes"]:
            out.append(Insight(team, "Passing", f"{T} rarely passed forward through the lines",
                               f"{int(s['progressive_passes'])} progressive passes against {int(o['progressive_passes'])} by {label(other)}.",
                               "The team kept the ball in front of the opponent instead of getting it forward.",
                               "Positional game with zones: a point for every pass that breaks a line into the next zone.",
                               _conf(ball_seen, int(s["passes"]), 20), 2))
        # shape
        ps = (phase_shapes or {}).get(team)
        if ps is not None and len(ps):
            wo = ps[(ps["phase"] == "without the ball") & (ps["seconds"] >= 120)]
            wi = ps[(ps["phase"] == "with the ball") & (ps["seconds"] >= 120)]
            if len(wo) and wo["line_gap"].iloc[0] > 30:
                out.append(Insight(team, "Team shape", f"{T} left a big gap between the lines when defending",
                                   f"Without the ball the front line was {wo['line_gap'].iloc[0]:.0f} m from the back line "
                                   "(about 25-30 m is compact for a full pitch).",
                                   "Opponents could receive between the lines and turn.",
                                   "Shadow play in a 40 m deep zone: the team moves together, front and back lines never more than 30 m apart.",
                                   "Medium", 1))
            if len(wi) and len(wo) and wi["width"].iloc[0] < wo["width"].iloc[0] + 3:
                out.append(Insight(team, "Team shape", f"{T} did not spread out when it had the ball",
                                   f"Width with the ball {wi['width'].iloc[0]:.0f} m, without it {wo['width'].iloc[0]:.0f} m.",
                                   "Attacking narrow makes it easy for the opponent to defend.",
                                   "Width rule in games: a wide player must stay in each wide channel when the team has the ball.",
                                   "Medium", 2))
        sh = (shapes or {}).get(team) or {}
        if sh.get("def_line_height") is not None and sh.get("seconds", 0) >= 300:
            if sh["def_line_height"] < 22:
                out.append(Insight(team, "Team shape", f"{T} defended very deep",
                                   f"The back four were on average {sh['def_line_height']:.0f} m from their own goal line.",
                                   "A deep line protects the space behind, but invites pressure and long shots.",
                                   "If this is not the plan, practise stepping up together on a back pass.", "Medium", 3))
        run = (running or {}).get(team)
        if run and run[0] > 0 and run[1] < 0.9 * run[0]:
            out.append(Insight(team, "Physical", f"{T} ran less in the second part",
                               f"{run[0]:.0f} m per minute in the first part, {run[1]:.0f} m per minute in the second "
                               f"({100 * (1 - run[1] / run[0]):.0f} % less).",
                               "Tiredness or a change of plan. Check whether goals or chances against came late.",
                               "Plan substitutions earlier; build match fitness with repeated high-intensity small-sided games.",
                               "Medium", 2))
        # players who made a difference
        if onball is not None and len(onball):
            ob = onball[onball["team"] == team]
            if len(ob) and ob["xt_added"].max() > 0.05:
                top = ob.sort_values("xt_added", ascending=False).iloc[0]
                kp = ob.sort_values(["xa", "key_passes"], ascending=False).iloc[0]
                txt = f"{top['name']} moved the ball into the most dangerous areas (xT added {top['xt_added']:.2f})."
                if kp["key_passes"] > 0:
                    txt += f" {kp['name']} set up the best chances ({int(kp['key_passes'])} key pass(es), xA {kp['xa']:.2f})."
                out.append(Insight(team, "Players", f"Who drove {T}'s attacks", txt,
                                   "These players are the main route to goal. Opponents may target them next time.",
                                   "Show them the clips; for others, use the same patterns in training to share the load.",
                                   _conf(ball_seen, n_ev, 20), 3))
    return sorted(out, key=lambda i: (i.priority, i.team))


def to_frame(items: list[Insight]) -> pd.DataFrame:
    cols = ["team", "area", "title", "saw", "means", "try_this", "confidence", "priority"]
    return pd.DataFrame([i.as_dict() for i in items], columns=cols)
