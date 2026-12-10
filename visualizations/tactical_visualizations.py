"""Tactical charts: centrality comparison, progression map, fusion demo chart."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from visualizations.pitch import pitch_figure
from visualizations.theme import ACCENT, MUTED, SERIES, style


def centrality_chart(tab: pd.DataFrame, height: int = 340) -> go.Figure:
    d = tab.sort_values("betweenness", ascending=False)
    fig = go.Figure()
    fig.add_bar(x=d["player_id"], y=d["betweenness"], name="Betweenness", marker_color=ACCENT)
    fig.add_scatter(x=d["player_id"], y=d["eigenvector"], name="Eigenvector", mode="markers",
                    marker=dict(color="#E69F00", size=10, symbol="diamond"))
    fig.update_layout(legend=dict(orientation="h", y=1.1))
    fig.update_yaxes(title="Centrality (normalised)")
    return style(fig, "Network centrality", height)


def progression_map(passes: pd.DataFrame, title: str = "Completed progressive passes", height: int = 460) -> go.Figure:
    fig = pitch_figure(height=height, title=title + " (attacking left to right)")
    d = passes[passes["progressive"] & passes["success"]]
    for r in d.itertuples():
        fig.add_annotation(x=r.end_nx, y=r.end_ny, ax=r.nx, ay=r.ny, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.5, arrowcolor=ACCENT, opacity=0.8)
    fig.add_scatter(x=d["nx"], y=d["ny"], mode="markers", marker=dict(size=6, color=ACCENT), name="Pass origin",
                    customdata=d["player_id"], hovertemplate="%{customdata}<extra></extra>")
    return fig


def fusion_chart(res: dict, height: int = 420) -> go.Figure:
    fig = pitch_figure(height=height, title="Fusion demo: positions vs simulated ground truth")
    for key, name, color, mode in (("truth", "Ground truth", "#F0E442", "lines"), ("gnss", "GNSS", SERIES[2], "markers"),
                                   ("video_aligned", "Video-like (aligned)", SERIES[3], "markers"),
                                   ("fused", "Fused (Kalman)", ACCENT, "lines")):
        xy = res[key]
        fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode=mode, name=name,
                        marker=dict(size=3, color=color), line=dict(color=color, width=2))
    return fig


def fusion_error_chart(res: dict, height: int = 300) -> go.Figure:
    t = res["grid"]
    fig = go.Figure()
    for key, name, color in (("gnss", "GNSS", SERIES[2]), ("video_aligned", "Video-like (aligned)", SERIES[3]),
                             ("fused", "Fused", ACCENT)):
        err = np.hypot(*(res[key] - res["truth"]).T)
        fig.add_scatter(x=t, y=err, mode="lines", name=name, line=dict(color=color, width=1.5))
    fig.update_xaxes(title="t (s)")
    fig.update_yaxes(title="Position error (m)", color=MUTED)
    return style(fig, "Position error vs ground truth", height)
