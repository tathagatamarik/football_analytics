"""Bundle all team-analysis outputs, draw the charts, and export a single-file HTML report.

The HTML report includes plotly.js, so it opens offline in any phone or desktop browser (share it over WhatsApp,
email or a drive link).
"""
from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from match_analysis import events as ev
from match_analysis import insights as ins
from match_analysis import match_stats as ms
from match_analysis import metrics as mt
from match_analysis import xmodels as xm
from match_analysis.ball import BallConfig, ball_quality, track_ball
from match_analysis.possession import detect_events, play_directions
from match_analysis.calibration import PitchSpec
from match_analysis.teams import apply_edits
from visualizations.heatmaps import heatmap_on_pitch
from visualizations.pitch import pitch_figure
from visualizations.theme import style

DISCLAIMER = ("Single-camera estimates. The ball is mapped as if it were on the ground, so lofted passes, crosses and "
              "headers are placed wrongly while in the air. Positions come from a pitch calibration (4 or more marked points) and are typically within "
              "0.5-2 m, worse far from the camera and at the frame edges. Distances usually differ from GPS by about "
              "5-15 %, and top speed is a guide only. Players hidden behind others or outside the frame are missing "
              "for those moments. Check the tracking coverage before using team-shape numbers.")
TEAM_DRAW = {"Team A": "#E69F00", "Team B": "#56B4E9", "Other": "#9AA4AF"}


@dataclass
class MatchReport:
    spec: PitchSpec
    tracks: pd.DataFrame            # edited tracks (names, merged fragments, team overrides)
    sm: pd.DataFrame                # smoothed with speed
    rs: pd.DataFrame                # 1 s grid
    players: pd.DataFrame
    shapes: dict[str, pd.DataFrame]
    summaries: dict[str, dict]
    coverage: pd.DataFrame
    runs: pd.DataFrame
    moments: pd.DataFrame
    events: pd.DataFrame = field(default_factory=ev.empty_events)
    team_names: dict[str, str] = field(default_factory=dict)
    ball: pd.DataFrame | None = None             # t, x, y, source
    ball_q: dict = field(default_factory=dict)
    periods: pd.DataFrame | None = None
    owners: pd.DataFrame | None = None
    onball_events: pd.DataFrame | None = None    # detected (or coach-corrected) passes, shots, tackles, carries
    stats: pd.DataFrame | None = None            # team on-ball stats
    onball: pd.DataFrame | None = None           # player on-ball stats
    phase_shapes: dict = field(default_factory=dict)
    insights: pd.DataFrame | None = None
    names: dict = field(default_factory=dict)    # track_id -> player name

    @property
    def has_ball(self) -> bool:
        return self.onball_events is not None and len(self.onball_events) > 0

    def label(self, team: str) -> str:
        return self.team_names.get(team, team)


def analyse(tracks: pd.DataFrame, spec: PitchSpec, edits: pd.DataFrame | None = None,
            events: pd.DataFrame | None = None, team_names: dict[str, str] | None = None,
            ball_candidates: pd.DataFrame | None = None, onball_override: pd.DataFrame | None = None) -> MatchReport:
    """ball_candidates: ball detections (t, x, y, conf); onball_override: coach-corrected on-ball events, used instead
    of the detected ones (xG, xT and xA are recomputed on them)."""
    t = apply_edits(tracks, edits)
    sm = mt.smooth_tracks(t)
    rs = mt.resample(sm, 1.0)
    shapes = {team: mt.team_shape(rs, team, spec) for team in ("Team A", "Team B")}
    names = t.drop_duplicates("track_id").set_index("track_id")["name"].astype(str).to_dict() if "name" in t else {}
    r = MatchReport(spec=spec, tracks=t, sm=sm, rs=rs, players=mt.player_table(sm), shapes=shapes,
                    summaries={k: mt.shape_summary(v) for k, v in shapes.items()},
                    coverage=mt.coverage(rs, int(rs["t"].nunique()) if len(rs) else 0),
                    runs=ev.high_intensity_runs(sm), moments=ev.shape_moments(shapes),
                    events=events if events is not None else ev.empty_events(), team_names=team_names or {}, names=names)
    if len(sm):
        r.periods = play_directions(sm, spec)
    times = np.sort(sm["t"].unique()) if len(sm) else np.array([])
    if ball_candidates is not None and len(times):
        r.ball = track_ball(ball_candidates, times, BallConfig())
        r.ball_q = ball_quality(r.ball)
        detected, _, r.owners = detect_events(sm, r.ball, spec)
        base = onball_override if onball_override is not None and len(onball_override) else detected
        r.onball_events = ms.enrich(base[[c for c in base.columns if c in detected.columns]], sm, spec, r.periods)
        r.stats = ms.team_stats(r.onball_events, r.owners)
        r.onball = ms.player_onball(r.onball_events, names)
        r.phase_shapes = {team: ms.shape_by_phase(shapes[team], r.owners, team) for team in ("Team A", "Team B")}
    minutes = float(times.max() - times.min()) / 60 if len(times) else 0.0
    running = {}
    if len(sm) and minutes >= 4:
        mid = times.min() + (times.max() - times.min()) / 2
        for team in ("Team A", "Team B"):
            g = sm[(sm["team"] == team) & (sm.get("role", "outfield") != "GK")].sort_values(["track_id", "t"])
            if g.empty:
                continue
            step = np.hypot(g.groupby("track_id")["x"].diff(), g.groupby("track_id")["y"].diff())
            step = step.where(g.groupby("track_id")["t"].diff() < 1.0)
            first = step[g["t"] < mid].sum() / max(g.loc[g["t"] < mid, "t"].nunique() * np.median(np.diff(times)) / 60, 1e-6)
            second = step[g["t"] >= mid].sum() / max(g.loc[g["t"] >= mid, "t"].nunique() * np.median(np.diff(times)) / 60, 1e-6)
            players_on = g.groupby("t")["track_id"].nunique().median()
            running[team] = (first / players_on, second / players_on)
    r.insights = ins.to_frame(ins.build(r.stats, minutes, r.ball_q.get("seen", 0.0) if r.ball_q else 0.0, r.summaries,
                                        r.phase_shapes, r.players, r.onball, running=running, names=r.team_names))
    return r


# ---------- charts ----------

def fig_average_positions(r: MatchReport, height: int = 420) -> go.Figure:
    avg = mt.average_positions(r.rs, r.spec)
    fig = pitch_figure(height=height, title="Average positions (camera view: near touchline at the bottom)")
    for team, g in avg.groupby("team"):
        fig.add_scatter(x=g["nx"], y=g["ny"], mode="markers+text", name=r.label(team), text=g["name"].astype(str),
                        textposition="top center", textfont=dict(size=9, color="#D6DCE4"),
                        marker=dict(size=13, color=TEAM_DRAW.get(team, "#888"), line=dict(width=1, color="#0E1117")),
                        hovertemplate="%{text}<br>x %{x:.1f} m, y %{y:.1f} m<extra></extra>")
    return fig


def fig_heatmap(r: MatchReport, team: str | None = None, track_ids=None, title: str = "Heatmap", height: int = 420):
    """Team heatmaps show outfield players only (a goalkeeper standing still would dominate the colour scale)."""
    sm = r.sm
    if team is not None and track_ids is None and "role" in sm:
        sm = sm[sm["role"] != "GK"]
    return heatmap_on_pitch(mt.heatmap(sm, r.spec, track_ids=track_ids, team=team), title=title, height=height)


def fig_shape(r: MatchReport, height: int = 330) -> go.Figure:
    fig = go.Figure()
    dash = {"Team A": "solid", "Team B": "dot"}
    for team, sh in r.shapes.items():
        if sh.empty:
            continue
        roll = sh.set_index("t")[["width", "depth", "compactness"]].rolling(5, center=True, min_periods=1).mean()
        for col, c in (("width", "#56B4E9"), ("depth", "#E69F00"), ("compactness", "#3FB8AF")):
            fig.add_scatter(x=roll.index / 60, y=roll[col], mode="lines", name=f"{r.label(team)}: {col}",
                            line=dict(color=c, width=2, dash=dash.get(team, "solid")))
    fig.update_xaxes(title="Minute of the clip")
    fig.update_yaxes(title="m")
    fig.update_layout(legend=dict(orientation="h", y=-0.25))
    return style(fig, "Team shape (outfield players, 5 s rolling median)", height)


def fig_lines(r: MatchReport, height: int = 300) -> go.Figure:
    fig = go.Figure()
    for team, sh in r.shapes.items():
        if sh.empty:
            continue
        roll = sh.set_index("t")[["def_line_height", "block_height"]].rolling(5, center=True, min_periods=1).mean()
        fig.add_scatter(x=roll.index / 60, y=roll["def_line_height"], mode="lines", name=f"{r.label(team)}: defensive line",
                        line=dict(color=TEAM_DRAW.get(team), width=2))
        fig.add_scatter(x=roll.index / 60, y=roll["block_height"], mode="lines", name=f"{r.label(team)}: block centre",
                        line=dict(color=TEAM_DRAW.get(team), width=1, dash="dot"))
    fig.update_xaxes(title="Minute of the clip")
    fig.update_yaxes(title="m from own goal line")
    fig.update_layout(legend=dict(orientation="h", y=-0.3))
    return style(fig, "Defensive line and block height", height)


def fig_distance(r: MatchReport, height: int = 380) -> go.Figure:
    p = r.players[r.players["team"].isin(["Team A", "Team B"])].sort_values("distance_m")
    fig = go.Figure()
    colours = {"walk_m": "#3A4452", "jog_m": "#56B4E9", "run_m": "#3FB8AF", "hsr_m": "#E69F00", "sprint_m": "#D55E00"}
    for col, c in colours.items():
        fig.add_bar(y=p["name"].astype(str) + " (" + p["team"].map(r.label) + ")", x=p[col], orientation="h",
                    name=col[:-2], marker_color=c)
    fig.update_xaxes(title="Distance (m). Bands in km/h: walk <7.2, jog 7.2-14.4, run 14.4-19.8, hsr 19.8-25.2, "
                           "sprint >25.2")
    style(fig, "Distance by speed band (estimate)", max(height, 22 * len(p) + 120))
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0),
                      margin=dict(t=90))
    return fig


def _std(r: MatchReport, x, y):
    return np.asarray(x, float) * 105.0 / r.spec.length, np.asarray(y, float) * 68.0 / r.spec.width


def fig_shot_map(r: MatchReport, team: str, height: int = 380) -> go.Figure:
    """Shots with the team attacking to the right; marker size is xG."""
    fig = pitch_figure(height=height, title=f"{r.label(team)}: shots, attacking right")
    if not r.has_ball:
        return fig
    s = r.onball_events[(r.onball_events["type"] == "shot") & (r.onball_events["team"] == team)]
    sym = {"goal": "star", "goal?": "star", "saved": "circle", "blocked": "x", "off target": "circle-open"}
    for outcome, g in s.groupby("outcome"):
        fig.add_scatter(x=g["ax"], y=g["ay"], mode="markers", name=outcome,
                        marker=dict(size=8 + 60 * g["xg"], symbol=sym.get(outcome, "circle"), color=TEAM_DRAW.get(team),
                                    line=dict(width=1, color="#D6DCE4")),
                        customdata=np.column_stack([g["xg"], g["t"] / 60, g["track_id"].map(lambda k: r.names.get(k, f"#{k}"))]),
                        hovertemplate="%{customdata[2]}<br>xG %{customdata[0]:.2f}<br>minute %{customdata[1]:.1f}<extra>" + outcome + "</extra>")
    return fig


def fig_pass_network(r: MatchReport, team: str, height: int = 420, min_passes: int = 2) -> go.Figure:
    fig = pitch_figure(height=height, title=f"{r.label(team)}: pass network")
    if not r.has_ball:
        return fig
    avg = mt.average_positions(r.rs, r.spec)
    nodes, edges = ms.pass_network(r.onball_events, avg, team, min_passes)
    if len(edges):
        mx = edges["n"].max()
        for e in edges.itertuples():
            fig.add_scatter(x=[e.x, e.x_b], y=[e.y, e.y_b], mode="lines", showlegend=False, hoverinfo="skip",
                            line=dict(width=1 + 6 * e.n / mx, color=TEAM_DRAW.get(team)), opacity=0.35 + 0.5 * e.n / mx)
    fig.add_scatter(x=nodes["nx"], y=nodes["ny"], mode="markers+text", text=nodes["name"].astype(str), textposition="top center",
                    textfont=dict(size=9, color="#D6DCE4"), showlegend=False,
                    marker=dict(size=8 + 2 * np.sqrt(nodes["passes"]), color=TEAM_DRAW.get(team), line=dict(width=1, color="#0E1117")),
                    customdata=nodes["passes"], hovertemplate="%{text}: %{customdata} passes<extra></extra>")
    return fig


def fig_xg_timeline(r: MatchReport, height: int = 300) -> go.Figure:
    fig = go.Figure()
    if r.has_ball:
        tl = ms.xg_timeline(r.onball_events)
        for team, g in tl.groupby("team"):
            fig.add_scatter(x=g["t"] / 60, y=g["xg"], mode="lines", line_shape="hv", name=r.label(team),
                            line=dict(color=TEAM_DRAW.get(team), width=2))
    fig.update_xaxes(title="Minute of the clip")
    fig.update_yaxes(title="Cumulative xG")
    return style(fig, "Chance quality over time (cumulative xG)", height)


def fig_xt_players(r: MatchReport, height: int = 380) -> go.Figure:
    fig = go.Figure()
    if r.has_ball and len(r.onball):
        p = r.onball[r.onball["team"].isin(["Team A", "Team B"])].sort_values("xt_added").tail(16)
        fig.add_bar(y=p["name"].astype(str) + " (" + p["team"].map(r.label) + ")", x=p["xt_added"], orientation="h",
                    marker_color=p["team"].map(TEAM_DRAW), name="xT added")
    fig.update_xaxes(title="xT added by completed passes and carries")
    return style(fig, "Who moved the ball into dangerous areas", height)


def fig_regains(r: MatchReport, team: str, height: int = 380) -> go.Figure:
    """Where the team won and lost the ball (attacking to the right)."""
    fig = pitch_figure(height=height, title=f"{r.label(team)}: ball won and lost")
    if not r.has_ball:
        return fig
    e = r.onball_events
    won_i = e[(e["to_team"] == team) & (e["type"] == "pass") & (e["outcome"] == "intercepted")]
    won_t = e[(e["team"] == team) & (e["type"] == "tackle")]
    lost_p = e[(e["team"] == team) & (e["type"] == "pass") & (e["outcome"] == "intercepted")]
    lost_t = e[(e["to_team"] == team) & (e["type"] == "tackle")]
    wx = np.r_[105 - won_i["aex"].to_numpy(), won_t["ax"].to_numpy()]
    wy = np.r_[68 - won_i["aey"].to_numpy(), won_t["ay"].to_numpy()]
    lx = np.r_[lost_p["aex"].to_numpy(), 105 - lost_t["ax"].to_numpy()]
    ly = np.r_[lost_p["aey"].to_numpy(), 68 - lost_t["ay"].to_numpy()]
    fig.add_scatter(x=wx, y=wy, mode="markers", name="won", marker=dict(size=9, color=TEAM_DRAW.get(team)))
    fig.add_scatter(x=lx, y=ly, mode="markers", name="lost", marker=dict(size=9, symbol="circle-open", color="#D55E00", line=dict(width=2)))
    return fig


STAT_LABELS = {"possession_pct": "Possession (%)", "passes": "Passes", "pass_completion_pct": "Pass completion (%)",
               "progressive_passes": "Progressive passes", "progressive_carries": "Progressive carries",
               "final_third_entries": "Final-third entries", "box_entries": "Box entries", "shots": "Shots",
               "shots_on_target": "Shots on target", "possible_goals": "Possible goals (confirm)", "goals": "Goals (confirmed)",
               "xg": "xG", "xg_per_shot": "xG per shot", "xt_added": "xT added", "key_passes": "Key passes", "xa": "xA",
               "ball_losses": "Ball losses", "losses_own_third": "Losses in own third", "recoveries": "Ball recoveries",
               "recoveries_opp_half": "Recoveries in opponent half", "ppda": "PPDA (lower = more pressing)",
               "counterpress_regains": "Won back within 5 s", "field_tilt_pct": "Field tilt (%)"}


def stats_table(r: MatchReport) -> pd.DataFrame:
    if r.stats is None:
        return pd.DataFrame()
    t = r.stats.T.loc[[k for k in STAT_LABELS if k in r.stats.columns]]
    t.index = [STAT_LABELS[k] for k in t.index]
    t.columns = [r.label(c) for c in t.columns]
    return t


# ---------- export ----------

def _table(df: pd.DataFrame, cols: dict[str, str], fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    d = df[list(cols)].copy()
    for c, f in fmt.items():
        if c in d:
            d[c] = d[c].map(lambda v: f.format(v) if pd.notna(v) else "-")
    d.columns = list(cols.values())
    return d.to_html(index=False, border=0, classes="t", escape=True)


def insights_html(r: MatchReport) -> str:
    if r.insights is None or r.insights.empty:
        return "<p class='m'>No coach points: too little was detected in this clip.</p>"
    out = []
    for i in r.insights.itertuples():
        team = r.label(i.team) if i.team in ("Team A", "Team B") else i.team
        out.append(f"<div class='c p{i.priority}'><div class='m'>{html.escape(team)} &middot; {html.escape(i.area)} &middot; "
                   f"confidence {html.escape(i.confidence)}</div><b>{html.escape(i.title)}</b>"
                   f"<p><i>What we saw:</i> {html.escape(i.saw)}</p><p><i>What it means:</i> {html.escape(i.means)}</p>"
                   f"<p><i>Try this:</i> {html.escape(i.try_this)}</p></div>")
    return "".join(out)


def glossary_html() -> str:
    return "<dl>" + "".join(f"<dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd>" for k, v in ins.GLOSSARY.items()) + "</dl>"


def build_html(r: MatchReport, title: str = "Match report") -> str:
    figs = [fig_average_positions(r), fig_heatmap(r, "Team A", title=f"{r.label('Team A')} heatmap (outfield)"),
            fig_heatmap(r, "Team B", title=f"{r.label('Team B')} heatmap (outfield)"), fig_shape(r), fig_lines(r), fig_distance(r)]
    if r.has_ball:
        figs += [fig_xg_timeline(r), fig_shot_map(r, "Team A"), fig_shot_map(r, "Team B"), fig_pass_network(r, "Team A"),
                 fig_pass_network(r, "Team B"), fig_xt_players(r), fig_regains(r, "Team A"), fig_regains(r, "Team B")]
    parts = [f.to_html(full_html=False, include_plotlyjs=("inline" if i == 0 else False),
                       config={"displaylogo": False, "responsive": True}) for i, f in enumerate(figs)]
    summ = pd.DataFrame([{"team": r.label(k), **{c: v.get(c, np.nan) for c in
                         ("width", "depth", "compactness", "def_line_height", "line_gap", "seconds")}}
                         for k, v in r.summaries.items()])
    cov = r.coverage.assign(team=r.coverage["team"].map(r.label)) if len(r.coverage) else r.coverage
    players = r.players.assign(team=r.players["team"].map(r.label))
    ev_html = (_table(r.events.assign(time=r.events["t"].map(lambda t: f"{int(t // 60):02d}:{t % 60:04.1f}")),
                      {"time": "Time", "type": "Event", "team": "Team", "note": "Note"})
               if len(r.events) else "<p class='m'>No events tagged.</p>")
    css = ("body{background:#0E1117;color:#D6DCE4;font-family:Arial,Helvetica,sans-serif;margin:0;padding:12px;}"
           "h1{font-size:1.3rem}h2{font-size:1.05rem;margin-top:1.4rem;border-bottom:1px solid #2A313C}"
           ".m{color:#8B949E;font-size:.85rem}.d{background:#1A2230;border-left:4px solid #E69F00;padding:8px;"
           "font-size:.85rem}table.t{border-collapse:collapse;font-size:.8rem;width:100%;display:block;overflow-x:auto}"
           "table.t th,table.t td{padding:4px 6px;border-bottom:1px solid #2A313C;text-align:left;white-space:nowrap}"
           ".c{background:#161B22;border-radius:6px;padding:8px 10px;margin:8px 0;border-left:4px solid #3A4452}"
           ".c p{margin:4px 0;font-size:.9rem}.p1{border-left-color:#D55E00}.p2{border-left-color:#E69F00}"
           "dt{font-weight:bold;margin-top:6px}dd{margin:0 0 4px 0;font-size:.88rem;color:#B8C0CA}")
    ball_part = []
    if r.has_ball:
        st = stats_table(r).reset_index().rename(columns={"index": "Measure"})
        q = r.ball_q
        ball_part = ["<h2>Coach summary</h2>", insights_html(r),
                     f"<p class='m'>Ball seen in {q.get('seen', 0):.0%} of analysed moments, filled in for "
                     f"{q.get('filled', 0):.0%}, unknown for {q.get('unknown', 0):.0%}. Passes, shots and goals are detected "
                     "automatically and may be corrected by the coach; goals marked 'possible' need confirming on video.</p>",
                     "<h2>Team numbers</h2>", st.to_html(index=False, border=0, classes="t", na_rep="-", float_format=lambda v: f"{v:g}"),
                     parts[6], parts[7], parts[8], "<h2>Passing</h2>", parts[9], parts[10], parts[11],
                     "<h2>Winning and losing the ball</h2>", parts[12], parts[13],
                     "<h2>Players on the ball</h2>",
                     _table(r.onball.assign(team=r.onball["team"].map(r.label)),
                            {"name": "Player", "team": "Team", "passes": "Passes", "completion_pct": "Completed %",
                             "progressive": "Progressive", "key_passes": "Key passes", "xa": "xA", "xt_added": "xT added",
                             "shots": "Shots", "xg": "xG", "ball_losses": "Lost", "recoveries": "Won"},
                            {"completion_pct": "{:.0f}", "xa": "{:.2f}", "xt_added": "{:.2f}", "xg": "{:.2f}"}),
                     "<h2>What the terms mean</h2>", glossary_html(),
                     f"<p class='m'>{html.escape(xm.ATTRIBUTION)}</p>"]
    body = [f"<h1>{html.escape(title)}</h1>",
            f"<p class='m'>Generated {datetime.now():%d %b %Y %H:%M}. Provenance: video-derived estimate.</p>",
            f"<p class='d'>{html.escape(DISCLAIMER)}</p>", *ball_part,
            "<h2>Tracking coverage</h2>",
            _table(cov, {"team": "Team", "median_tracked": "Players tracked (median)",
                         "share_of_expected": "Share of 11"}, {"median_tracked": "{:.0f}", "share_of_expected": "{:.0%}"})
            if len(cov) else "", "<h2>Team shape (median over the clip, metres)</h2>",
            _table(summ, {"team": "Team", "width": "Width", "depth": "Depth", "compactness": "Compactness",
                          "def_line_height": "Def. line height", "line_gap": "Line gap", "seconds": "Seconds"},
                   {c: "{:.1f}" for c in ("width", "depth", "compactness", "def_line_height", "line_gap")}),
            parts[0], parts[1], parts[2], parts[3], parts[4],
            "<h2>Players</h2>",
            _table(players, {"name": "Player", "team": "Team", "tracked_min": "Tracked (min)", "distance_m": "Distance (m)",
                             "m_per_min": "m/min", "hsr_plus_m": "Above 19.8 km/h (m)", "top_speed_kmh_guide": "Top speed guide (km/h)"},
                   {"tracked_min": "{:.1f}", "distance_m": "{:.0f}", "m_per_min": "{:.0f}", "hsr_plus_m": "{:.0f}",
                    "top_speed_kmh_guide": "{:.1f}"}),
            parts[5], "<h2>Tagged events</h2>", ev_html]
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>" \
           f"<title>{html.escape(title)}</title><style>{css}</style></head><body>{''.join(body)}</body></html>"
