"""Passing network drawn on the pitch: nodes at average pass positions sized by involvement,
edges weighted by completed-pass count and coloured by pair success rate."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.graph_objects as go

from visualizations.pitch import pitch_figure
from visualizations.theme import TEAM

EDGE_SCALE = [[0.0, "#D55E00"], [0.5, "#E69F00"], [1.0, "#56B4E9"]]


def network_figure(nodes: pd.DataFrame, edges: pd.DataFrame, team_id: str, height: int = 480) -> go.Figure:
    fig = pitch_figure(height=height, title=f"Passing network {team_id} (edges >= threshold; attacking left to right)")
    if nodes.empty:
        return fig
    pos = nodes.set_index("player_id")[["nx", "ny"]]
    cmax = max(edges["count"].max(), 1) if len(edges) else 1
    for e in edges.itertuples():
        if e.passer not in pos.index or e.receiver not in pos.index:
            continue
        (x0, y0), (x1, y1) = pos.loc[e.passer], pos.loc[e.receiver]
        # offset parallel edges slightly so A->B and B->A are both visible
        dx, dy = x1 - x0, y1 - y0
        n = np.hypot(dx, dy) or 1
        ox, oy = -dy / n * 0.8, dx / n * 0.8
        color = pc.sample_colorscale(EDGE_SCALE, float(np.clip((e.success_rate - 0.6) / 0.4, 0, 1)))[0]
        fig.add_scatter(x=[x0 + ox, x1 + ox], y=[y0 + oy, y1 + oy], mode="lines", showlegend=False,
                        line=dict(width=1 + 7 * e.count / cmax, color=color), opacity=0.8, hoverinfo="text",
                        text=f"{e.passer} -> {e.receiver}: {int(e.count)} completed ({e.success_rate * 100:.0f}%)")
    size = 12 + 26 * nodes["involvement"] / max(nodes["involvement"].max(), 1)
    fig.add_scatter(x=nodes["nx"], y=nodes["ny"], mode="markers+text", text=nodes["player_id"].str[-2:],
                    textfont=dict(size=10, color="#0E1117"), name=team_id,
                    marker=dict(size=size, color=TEAM.get(team_id, "#3FB8AF"), line=dict(color="#0E1117", width=1.5)),
                    customdata=np.stack([nodes["player_id"], nodes["involvement"], nodes["completion"].fillna(0)], axis=1),
                    hovertemplate="%{customdata[0]}<br>involvement %{customdata[1]:.0f}<br>completion %{customdata[2]:.0%}<extra></extra>")
    # colour legend for edges
    fig.add_scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                    marker=dict(colorscale=EDGE_SCALE, cmin=60, cmax=100, color=[80], showscale=True,
                                colorbar=dict(title="pair success %", thickness=10, x=1.0, len=0.8)))
    fig.update_layout(showlegend=False)
    return fig
