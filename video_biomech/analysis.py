"""Football movement analyses from 2D pose: kick / shot, sprint, and drop landing.

Each movement defines: camera advice, a demo generator (simulated pose), event detection, metrics, and rules
(reference band + coaching cue + drill). Bands are approximate coaching ranges for academy and amateur players, chosen
to start a conversation with a coach or physio; adjust them in RULES for your squad.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from video_biomech import demo_motion as dm
from video_biomech.findings import Finding, Rule, evaluate
from video_biomech.kinematics import asymmetry_pct, conf_at, nan_argmax, nan_argmin

SIDE_LABEL = "Kicking leg (used for the kick only)"
CHARTS = {"kick": ["knee_flex_l", "knee_flex_r", "trunk_lean", "shoulder_elev_{f}"],
          "sprint": ["thigh_lift_l", "thigh_lift_r", "trunk_lean"],
          "landing": ["hip_h", "knee_inward_l", "knee_inward_r"]}
SPORT = "football"

RULES: dict[str, Rule] = {
    "kick_support_knee": Rule(
        "kick_support_knee", "Support-leg knee bend at contact", "deg", 20, 55,
        cue_low="Stiff standing leg; land on the plant foot with a soft knee to absorb the approach.",
        cue_high="Very deep support knee; check balance and that the hips stay over the ball.",
        drill_low="Approach-and-freeze: 3-step approach, plant, hold the plant position for 2 s; then strike.",
        drill_high="Single-leg balance holds on the plant leg (3 x 30 s), then short-range passing.",
        why="A flexed support knee gives a stable base, lowers the body over the ball and absorbs approach speed."),
    "kick_trunk": Rule(
        "kick_trunk", "Trunk lean at contact (+ = toward the target)", "deg", -5, 20,
        cue_low="Leaning back at contact sends the ball high; get the chest over the ball.",
        cue_high="Leaning far forward; useful for low drives, but check it is intentional.",
        drill_low="Laces strikes into a low target (under a rope at 1 m); coach cue 'nose over the ball'.",
        drill_high="Lofted-pass practice to feel a more upright trunk at contact.",
        why="Trunk position at contact is the main control of ball height and power transfer from the hips."),
    "kick_arm": Rule(
        "kick_arm", "Opposite arm raised at contact", "deg", 40, None,
        cue_low="The arm opposite the kicking leg stays low; open it out for balance and a fuller hip swing.",
        drill_low="Shadow strikes with the opposite arm reaching out to the side, then live strikes.",
        why="The opposite arm counter-rotates the upper body and helps balance on the support leg."),
    "kick_foot_speed": Rule("kick_foot_speed", "Kicking-foot speed at contact", "m/s", None, None,
                            why="Frame-rate limited estimate (60 fps or more recommended). Track the trend per player."),
    "sprint_cadence": Rule(
        "sprint_cadence", "Step frequency", "steps/s", 3.9, None,
        cue_low="Low step frequency; quick, active foot contacts under the hips.",
        drill_low="Fast-leg drills: A-skips and wicket runs (mini hurdles 1.6-1.8 m apart), 4 x 20 m.",
        why="Top speed is step length times step frequency; low frequency often comes with overstriding."),
    "sprint_knee_lift": Rule(
        "sprint_knee_lift", "Peak thigh lift (thigh angle from vertical)", "deg", 60, None,
        cue_low="Low knee drive; lift the thigh toward horizontal in front of the body.",
        drill_low="A-march to A-skip progression, 3 x 15 m; high-knee runs with tall posture.",
        why="Front-side mechanics (knee drive) set up a powerful downward strike under the hips."),
    "sprint_trunk": Rule(
        "sprint_trunk", "Average trunk lean", "deg", None, 15,
        cue_high="Too much forward lean for top-speed running; run tall, eyes on the horizon.",
        drill_high="Flying 20 m sprints with a 'tall hips' cue; video feedback after each rep.",
        why="Upright posture at top speed lets the hips stay high and the legs cycle in front. (During the first "
            "steps of acceleration a lean of about 25-45 deg is normal; film the top-speed phase for this metric.)"),
    "sprint_asym": Rule(
        "sprint_asym", "Left-right difference in thigh lift", "%", None, 10,
        cue_high="One leg lifts noticeably less; check with the physio and add single-leg work.",
        drill_high="Single-leg step-ups and single-leg bounds on the weaker side; re-film in 2 weeks.",
        why="A persistent side-to-side difference is worth a closer look by staff; it can reflect strength, "
            "mobility or a past niggle."),
    "land_depth": Rule(
        "land_depth", "Landing depth (hip drop after touchdown)", "body heights", 0.06, None,
        cue_low="Stiff landing; land softly, hips back, knees bending to absorb.",
        drill_low="Drop-and-stick from a 30 cm box, 3 x 6, 'land quietly' cue; snap-down drills.",
        why="Absorbing the landing over a longer range lowers peak forces through the knees and hips.",
        view="front"),
    "land_knee_in": Rule(
        "land_knee_in", "Knee moving inward on landing (larger side)", "body heights", None, 0.025,
        cue_high="Knee drifts inward on landing; keep the knees over the toes.",
        drill_high="Mini-band squats and drop landings with a 'knees out' cue; single-leg landings later.",
        why="Inward knee movement on landing is a screening sign that coaches and physios use to choose "
            "landing and hip-strength training. Use a front-facing camera.", view="front"),
    "land_knee_diff": Rule("land_knee_diff", "Left-right difference in knee inward movement", "body heights",
                           None, None, why="Report only; compare with previous screenings of the same player.",
                           view="front"),
}


@dataclass
class Movement:
    key: str
    label: str
    camera: str
    demo: Callable[[str, float], pd.DataFrame]
    analyze: Callable[[pd.DataFrame, pd.DataFrame, str], tuple[list[Finding], dict]]


LEGS = ["l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
TRUNK = ["l_shoulder", "r_shoulder", "l_hip", "r_hip"]


# ---------------------------------------------------------------- kick
def demo_kick(quality: str = "good", fps: float = 30.0) -> pd.DataFrame:
    g = quality == "good"
    P, Lc, A = (35, 8, 75) if g else (8, -22, 15)
    t = np.arange(0, 1.6, 1 / fps)
    r = lambda k: dm.ramp(t, k)  # noqa: E731
    p = {
        "hip_l": r([(0, 10), (0.8, 15), (1.0, 10), (1.6, 5)]),
        "knee_l": r([(0, 20), (0.8, P), (1.0, P), (1.3, P * 0.8), (1.6, 15)]),
        "hip_r": r([(0, 0), (0.7, -35), (0.85, -20), (1.0, 25), (1.25, 70), (1.6, 20)]),
        "knee_r": r([(0, 20), (0.7, 95), (0.85, 105), (1.0, 12), (1.25, 15), (1.6, 20)]),
        "lean": r([(0, 5), (0.8, Lc * 0.5), (1.0, Lc), (1.6, 5)]),
        "sh_l": r([(0, 20), (0.8, A), (1.0, A), (1.6, 20)]), "el_l": np.full(len(t), 15.0),
        "sh_r": r([(0, 20), (0.8, -20), (1.0, 10), (1.6, 20)]), "el_r": np.full(len(t), 25.0),
    }
    return dm.side(t, p, speed=0.25)


def analyze_kick(table: pd.DataFrame, kin: pd.DataFrame, side: str) -> tuple[list[Finding], dict]:
    k = "r" if side == "right" else "l"
    sup = "l" if k == "r" else "r"
    stature = kin.attrs.get("stature_m")
    col = f"{k}_ankle_speed_ms" if stature else f"{k}_ankle_speed_bh"
    contact = nan_argmax(kin[col])
    if contact is None:
        return [], {}
    # direction of the strike in the image: sign of the kicking ankle's horizontal motion around contact
    ax = table[f"{k}_ankle_x"].to_numpy(dtype=float)
    a0, a1 = max(0, contact - 2), min(len(ax) - 1, contact + 2)
    direction = np.sign(ax[a1] - ax[a0]) or 1.0
    lean = float(kin["trunk_lean_signed"].iloc[contact]) * direction
    out = [
        evaluate(RULES["kick_support_knee"], kin[f"knee_flex_{sup}"].iloc[contact],
                 conf_at(table, contact, [f"{sup}_hip", f"{sup}_knee", f"{sup}_ankle"]), contact),
        evaluate(RULES["kick_trunk"], lean, conf_at(table, contact, TRUNK), contact),
        evaluate(RULES["kick_arm"], kin[f"shoulder_elev_{sup}"].iloc[contact],
                 conf_at(table, contact, [f"{sup}_shoulder", f"{sup}_elbow", f"{sup}_hip"]), contact),
    ]
    sp = evaluate(RULES["kick_foot_speed"], kin[col].iloc[contact], conf_at(table, contact, [f"{k}_ankle"]), contact)
    if not stature:
        sp.unit, sp.label = "body heights/s", sp.label + " (enter height for m/s)"
    out.append(sp)
    return out, {"Ball contact (peak foot speed)": contact}


# ---------------------------------------------------------------- sprint
def demo_sprint(quality: str = "good", fps: float = 30.0) -> pd.DataFrame:
    g = quality == "good"
    steps, A, lean, asym = (4.4, 45, 10, 1.0) if g else (3.6, 28, 28, 0.75)
    t = np.arange(0, 2.0, 1 / fps)
    w = 2 * np.pi * steps / 2
    hip_r = 25 + A * np.sin(w * t)
    hip_l = 25 + A * asym * np.sin(w * t + np.pi)
    knee_r = 60 + 45 * np.sin(w * t + np.pi / 2)
    knee_l = 60 + 45 * np.sin(w * t + 3 * np.pi / 2)
    p = {"hip_r": hip_r, "hip_l": hip_l, "knee_r": np.clip(knee_r, 5, None), "knee_l": np.clip(knee_l, 5, None),
         "lean": np.full(len(t), float(lean)),
         "sh_r": 10 + 50 * np.sin(w * t + np.pi), "sh_l": 10 + 50 * np.sin(w * t), "el_r": np.full(len(t), 90.0),
         "el_l": np.full(len(t), 90.0)}
    return dm.side(t, p)


def analyze_sprint(table: pd.DataFrame, kin: pd.DataFrame, side: str) -> tuple[list[Finding], dict]:
    fps = kin.attrs.get("fps", 30.0)
    dx = (table["l_ankle_x"] - table["r_ankle_x"]).interpolate(limit_area="inside").to_numpy(dtype=float)
    ok = np.isfinite(dx)
    dur = (kin["t"].iloc[-1] - kin["t"].iloc[0]) if len(kin) > 1 else 0.0
    crossings = int(np.sum(np.diff(np.sign(dx[ok])) != 0)) if ok.sum() > 2 else 0
    cadence = crossings / dur if dur > 0 else np.nan
    peaks = {s: float(np.nanpercentile(kin[f"thigh_lift_{s}"], 95)) for s in ("l", "r")}
    mid = len(kin) // 2
    out = [
        evaluate(RULES["sprint_cadence"], cadence, float(table[[f"{k}_c" for k in ("l_ankle", "r_ankle")]].mean().mean()),
                 mid),
        evaluate(RULES["sprint_knee_lift"], (peaks["l"] + peaks["r"]) / 2,
                 float(table[[f"{k}_c" for k in LEGS]].mean().mean()), nan_argmax(kin["thigh_lift_r"])),
        evaluate(RULES["sprint_trunk"], float(np.nanmean(kin["trunk_lean"])),
                 float(table[[f"{k}_c" for k in TRUNK]].mean().mean()), mid),
        evaluate(RULES["sprint_asym"], asymmetry_pct(peaks["l"], peaks["r"]),
                 float(table[[f"{k}_c" for k in LEGS]].mean().mean()), mid),
    ]
    out[1].extra = {"left_deg": peaks["l"], "right_deg": peaks["r"]}
    _ = fps
    return out, {"Peak right thigh lift": nan_argmax(kin["thigh_lift_r"]), "Peak left thigh lift":
                 nan_argmax(kin["thigh_lift_l"])}


# ---------------------------------------------------------------- drop landing
def demo_landing(quality: str = "good", fps: float = 30.0) -> pd.DataFrame:
    g = quality == "good"
    K, IN = (75, 0.004) if g else (30, 0.045)
    t = np.arange(0, 1.6, 1 / fps)
    r = lambda k: dm.ramp(t, k)  # noqa: E731
    knee = r([(0, 10), (0.3, 10), (0.55, 8), (0.8, K), (1.1, K * 0.6), (1.6, 8)])
    inward = r([(0, 0), (0.55, 0), (0.8, IN), (1.1, IN * 0.5), (1.6, 0)])
    p = {"knee_l": knee, "knee_r": knee, "inward_l": inward * (1.0 if g else 1.2), "inward_r": inward,
         "lift": r([(0, 0.18), (0.3, 0.18), (0.55, 0.0)]), "abd_l": np.full(len(t), 25.0),
         "abd_r": np.full(len(t), 25.0)}
    return dm.front(t, p)


def analyze_landing(table: pd.DataFrame, kin: pd.DataFrame, side: str) -> tuple[list[Finding], dict]:
    deepest = nan_argmin(kin["hip_h"])
    if deepest is None:
        return [], {}
    n = len(kin)
    standing = float(np.nanmedian(kin["hip_h"].iloc[int(n * 0.8):])) if n >= 5 else np.nan
    depth = standing - float(kin["hip_h"].iloc[deepest])
    lo, hi = max(0, deepest - 3), min(n, deepest + 4)
    kin_l = float(np.nanmax(kin["knee_inward_l"].iloc[lo:hi]))
    kin_r = float(np.nanmax(kin["knee_inward_r"].iloc[lo:hi]))
    c = conf_at(table, deepest, LEGS)
    out = [
        evaluate(RULES["land_depth"], depth, c, deepest),
        evaluate(RULES["land_knee_in"], max(kin_l, kin_r), c, deepest),
        evaluate(RULES["land_knee_diff"], abs(kin_l - kin_r), c, deepest),
    ]
    out[1].extra = {"left": kin_l, "right": kin_r}
    return out, {"Deepest point of landing": deepest}


MOVEMENTS: dict[str, Movement] = {
    "kick": Movement("kick", "Kick / shot", "Side-on camera at hip height, 5-8 m away, square to the run-up. Whole "
                     "body in frame from the last two steps to the follow-through.", demo_kick, analyze_kick),
    "sprint": Movement("sprint", "Sprint (top-speed phase)", "Side-on camera 10-15 m from the lane, panning with the "
                       "player or fixed at the 20-30 m mark. At least 4 steps in the clip.", demo_sprint,
                       analyze_sprint),
    "landing": Movement("landing", "Drop landing (30 cm box)", "Camera directly in front of the player at knee "
                        "height, 3-4 m away. Player drops off the box, lands on both feet and holds.", demo_landing,
                        analyze_landing),
}
