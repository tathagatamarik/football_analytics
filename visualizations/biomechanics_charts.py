"""Biomechanics charts: scorecard radar and heat table, feature distributions, fatigue comparison, IMU windows."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from visualizations.theme import ACCENT, MUTED, SEQUENTIAL, SERIES, style

DIMENSIONS = ["trunk_stability", "deceleration_consistency", "movement_symmetry", "cod_quality", "landing_consistency"]
DIM_LABELS = {d: d.replace("_", " ").replace("cod", "COD").capitalize().replace("Cod", "COD") for d in DIMENSIONS}


def radar(scores: dict[str, float], compare: dict[str, dict[str, float]] | None = None, height: int = 380) -> go.Figure:
    cats = [DIM_LABELS[d] for d in DIMENSIONS]
    fig = go.Figure()
    for i, (name, sc) in enumerate((compare or {}).items()):
        vals = [sc.get(d, np.nan) for d in DIMENSIONS]
        fig.add_scatterpolar(r=vals + vals[:1], theta=cats + cats[:1], name=name, line=dict(color=SERIES[(i + 2) % 8], dash="dot"))
    vals = [scores.get(d, np.nan) for d in DIMENSIONS]
    fig.add_scatterpolar(r=vals + vals[:1], theta=cats + cats[:1], name="Player", fill="toself",
                         line=dict(color=ACCENT, width=2), fillcolor="rgba(63,184,175,0.25)")
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 100], gridcolor="#2A313C", color=MUTED),
                                 angularaxis=dict(gridcolor="#2A313C")), legend=dict(orientation="h", y=-0.1))
    return style(fig, "Movement scorecard (0-100, simulated indicator)", height)


def score_heat_table(sc: pd.DataFrame, height: int = 620) -> go.Figure:
    d = sc.sort_values("overall", ascending=True)
    cols = DIMENSIONS + ["overall"]
    z = d[cols].values
    fig = go.Figure(go.Heatmap(z=z, x=[DIM_LABELS.get(c, "Overall") for c in cols], y=d["player_id"], colorscale=SEQUENTIAL,
                               zmin=0, zmax=100, text=np.round(z, 0), texttemplate="%{text:.0f}",
                               colorbar=dict(title="score", thickness=10)))
    return style(fig, "Scorecards, last 7 days", height)


def feature_distribution(features: pd.DataFrame, feature: str, by: str = "player_id", highlight: str | None = None,
                         height: int = 360) -> go.Figure:
    fig = go.Figure()
    for pid, g in features.groupby(by, observed=True):
        col = ACCENT if str(pid) == highlight else "#4B5563"
        fig.add_box(y=g[feature], name=str(pid), marker_color=col, boxpoints=False, line=dict(width=1))
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title=feature)
    return style(fig, f"Distribution of {feature} per player", height)


def fatigue_comparison_chart(cmp: pd.DataFrame, height: int = 340) -> go.Figure:
    d = cmp.copy()
    d["change_pct"] = (d["last_mean"] / d["first_mean"] - 1) * 100
    fig = go.Figure(go.Bar(x=d["feature"], y=d["change_pct"],
                           marker_color=["#D55E00" if p < 0.05 else "#56B4E9" for p in d["mwu_p"].fillna(1)],
                           customdata=np.stack([d["first_mean"], d["last_mean"], d["mwu_p"]], axis=1),
                           hovertemplate="%{x}<br>first %{customdata[0]:.2f} -> last %{customdata[1]:.2f}"
                                         "<br>Mann-Whitney p = %{customdata[2]:.3f}<extra></extra>"))
    fig.update_yaxes(title="Last vs first window (%)")
    fig.add_hline(y=0, line=dict(color=MUTED))
    return style(fig, "Within-session change (dark orange: p < 0.05)", height)


def imu_window_chart(win: pd.DataFrame, title: str, height: int = 460) -> go.Figure:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Acceleration (m/s²)", "Angular velocity (deg/s)", "Orientation (deg)"))
    for i, (cols, colors) in enumerate(((("ax", "ay", "az"), SERIES[:3]), (("gx", "gy", "gz"), SERIES[3:6]),
                                         (("roll", "pitch", "yaw"), SERIES[:3])), start=1):
        for c, col in zip(cols, colors):
            fig.add_scatter(x=win["t_rel"], y=win[c], name=c, line=dict(width=1.4, color=col), row=i, col=1,
                            showlegend=True)
    fig.update_xaxes(title="Time relative to event (s)", row=3, col=1)
    fig.add_vline(x=0, line=dict(color=MUTED, dash="dot"))
    return style(fig, title, height)


def score_trend_chart(tr: pd.DataFrame, height: int = 320) -> go.Figure:
    fig = go.Figure()
    for i, d in enumerate(DIMENSIONS):
        s = tr[d].rolling(3, min_periods=1).mean()
        fig.add_scatter(x=tr["date"], y=s, mode="lines", name=DIM_LABELS[d], line=dict(color=SERIES[i], width=2))
    fig.update_yaxes(title="Score (3-session rolling mean)", range=[0, 100])
    fig.update_layout(legend=dict(orientation="h", y=-0.2, x=0))
    return style(fig, "Scorecard trend", height)
