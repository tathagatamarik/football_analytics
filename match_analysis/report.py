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
from match_analysis import metrics as mt
from match_analysis.calibration import PitchSpec
from match_analysis.teams import apply_edits
from visualizations.heatmaps import heatmap_on_pitch
from visualizations.pitch import pitch_figure
from visualizations.theme import style

DISCLAIMER = ("Single-camera estimates. Positions come from a pitch calibration (4 or more marked points) and are typically within "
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

    def label(self, team: str) -> str:
        return self.team_names.get(team, team)


def analyse(tracks: pd.DataFrame, spec: PitchSpec, edits: pd.DataFrame | None = None,
            events: pd.DataFrame | None = None, team_names: dict[str, str] | None = None) -> MatchReport:
    t = apply_edits(tracks, edits)
    sm = mt.smooth_tracks(t)
    rs = mt.resample(sm, 1.0)
    shapes = {team: mt.team_shape(rs, team, spec) for team in ("Team A", "Team B")}
    return MatchReport(spec=spec, tracks=t, sm=sm, rs=rs, players=mt.player_table(sm), shapes=shapes,
                       summaries={k: mt.shape_summary(v) for k, v in shapes.items()},
                       coverage=mt.coverage(rs, int(rs["t"].nunique()) if len(rs) else 0),
                       runs=ev.high_intensity_runs(sm), moments=ev.shape_moments(shapes),
                       events=events if events is not None else ev.empty_events(), team_names=team_names or {})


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


# ---------- export ----------

def _table(df: pd.DataFrame, cols: dict[str, str], fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    d = df[list(cols)].copy()
    for c, f in fmt.items():
        if c in d:
            d[c] = d[c].map(lambda v: f.format(v) if pd.notna(v) else "-")
    d.columns = list(cols.values())
    return d.to_html(index=False, border=0, classes="t", escape=True)


def build_html(r: MatchReport, title: str = "Match report") -> str:
    figs = [fig_average_positions(r), fig_heatmap(r, "Team A", title=f"{r.label('Team A')} heatmap (outfield)"),
            fig_heatmap(r, "Team B", title=f"{r.label('Team B')} heatmap (outfield)"), fig_shape(r), fig_lines(r), fig_distance(r)]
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
           "table.t th,table.t td{padding:4px 6px;border-bottom:1px solid #2A313C;text-align:left;white-space:nowrap}")
    body = [f"<h1>{html.escape(title)}</h1>",
            f"<p class='m'>Generated {datetime.now():%d %b %Y %H:%M}. Provenance: video-derived estimate.</p>",
            f"<p class='d'>{html.escape(DISCLAIMER)}</p>",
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
