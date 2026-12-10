"""Pitch heatmaps, average positions, trails and team-shape charts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from visualizations.pitch import pitch_figure
from visualizations.theme import ACCENT, SEQUENTIAL, TEAM, style


def heatmap_on_pitch(hm: dict, title: str = "Positional heatmap", height: int = 440, unit: str = "share of time") -> go.Figure:
    fig = pitch_figure(height=height, title=title)
    xe, ye = hm["x_edges"], hm["y_edges"]
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    z = np.where(hm["z"] > 0, hm["z"], np.nan)
    fig.add_heatmap(x=xc, y=yc, z=z * (100 if unit == "share of time" else 1), colorscale=SEQUENTIAL, opacity=0.85,
                    zsmooth="best", hovertemplate="x %{x:.0f} m, y %{y:.0f} m<br>%{z:.2f}" +
                    (" %" if unit == "share of time" else "") + "<extra></extra>",
                    colorbar=dict(title="% time" if unit == "share of time" else unit, thickness=10), showlegend=False)
    return fig


def average_positions_chart(avg: pd.DataFrame, title: str = "Average positions", height: int = 440,
                            size_col: str | None = None) -> go.Figure:
    fig = pitch_figure(height=height, title=title)
    for team, g in avg.groupby("team_id"):
        size = 14 if size_col is None else 8 + 22 * g[size_col] / max(g[size_col].max(), 1)
        fig.add_scatter(x=g["nx"], y=g["ny"], mode="markers+text", name=str(team), text=g["player_id"].str[-2:],
                        textposition="middle center", textfont=dict(size=9, color="#0E1117"),
                        marker=dict(size=size, color=TEAM.get(str(team), ACCENT), line=dict(width=1, color="#0E1117")),
                        hovertemplate="%{customdata}<br>x %{x:.1f} m, y %{y:.1f} m<extra></extra>", customdata=g["player_id"])
    fig.add_annotation(x=100, y=-2, text="Attacking direction → (normalised per team)", showarrow=False,
                       font=dict(size=10, color="#8B949E"))
    return fig


def trail_chart(tr: pd.DataFrame, player_id: str, height: int = 440) -> go.Figure:
    fig = pitch_figure(height=height, title=f"Movement trail: {player_id} (raw match coordinates)")
    fig.add_scatter(x=tr["x"], y=tr["y"], mode="lines+markers", name=player_id,
                    marker=dict(size=4, color=tr["speed_ms"], colorscale=SEQUENTIAL, showscale=True,
                                colorbar=dict(title="m/s", thickness=10)),
                    line=dict(color="rgba(63,184,175,0.35)", width=1),
                    hovertemplate="t %{customdata:.0f} s<br>%{marker.color:.1f} m/s<extra></extra>", customdata=tr["t"])
    if len(tr):
        fig.add_scatter(x=[tr["x"].iloc[-1]], y=[tr["y"].iloc[-1]], mode="markers", name="End",
                        marker=dict(size=12, color="#F0E442", symbol="diamond"))
    return fig


def team_shape_chart(shape: pd.DataFrame, height: int = 320) -> go.Figure:
    fig = go.Figure()
    for col, name, color in (("width", "Width", "#56B4E9"), ("depth", "Depth", "#E69F00"),
                             ("compactness", "Compactness (mean distance to centroid)", ACCENT)):
        fig.add_scatter(x=shape["minute"], y=shape[col], mode="lines", name=name, line=dict(color=color, width=2))
    fig.update_xaxes(title="Match minute")
    fig.update_yaxes(title="m")
    fig.update_layout(legend=dict(orientation="h", y=1.12))
    return style(fig, "Team shape over time (outfield players)", height)


def centroid_chart(shape: pd.DataFrame, height: int = 320) -> go.Figure:
    fig = go.Figure(go.Scatter(x=shape["minute"], y=shape["centroid_x"], mode="lines", line=dict(color=ACCENT, width=2),
                               name="Centroid x"))
    fig.update_xaxes(title="Match minute")
    fig.update_yaxes(title="Centroid x (m from own goal)", range=[0, 105])
    return style(fig, "Team centroid (block height)", height)


def zone_table_chart(zone: pd.DataFrame, height: int = 260) -> go.Figure:
    z = zone.groupby(["third", "channel"], observed=False)["n"].sum().unstack("third")
    z = z[["defensive", "middle", "attacking"]] if set(["defensive", "middle", "attacking"]) <= set(z.columns) else z
    share = z / z.values.sum() * 100
    fig = go.Figure(go.Heatmap(z=share.values, x=list(share.columns), y=list(share.index), colorscale=SEQUENTIAL,
                               text=np.round(share.values, 1), texttemplate="%{text}%", showscale=False))
    return style(fig, "Zone occupancy (% of time)", height)
