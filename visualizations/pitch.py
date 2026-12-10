"""To-scale 105 x 68 m pitch drawn with Plotly shapes (IFAB markings)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from core.schema import PITCH_LENGTH as L
from core.schema import PITCH_WIDTH as W
from visualizations.theme import PITCH_FILL, PITCH_LINE, style


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 40) -> str:
    t = np.linspace(np.deg2rad(a0), np.deg2rad(a1), n)
    pts = [f"{cx + r * np.cos(a):.3f},{cy + r * np.sin(a):.3f}" for a in t]
    return "M " + " L ".join(pts)


def pitch_figure(height: int = 460, title: str | None = None, show_axes: bool = False) -> go.Figure:
    fig = go.Figure()
    line = dict(color=PITCH_LINE, width=1.5)
    shapes = [
        dict(type="rect", x0=0, y0=0, x1=L, y1=W, line=line, fillcolor=PITCH_FILL, layer="below"),
        dict(type="line", x0=L / 2, y0=0, x1=L / 2, y1=W, line=line, layer="below"),
        dict(type="circle", x0=L / 2 - 9.15, y0=W / 2 - 9.15, x1=L / 2 + 9.15, y1=W / 2 + 9.15, line=line, layer="below"),
    ]
    pa_w, ga_w = 40.32, 18.32
    for x0, sgn in ((0, 1), (L, -1)):
        shapes += [
            dict(type="rect", x0=x0, y0=W / 2 - pa_w / 2, x1=x0 + sgn * 16.5, y1=W / 2 + pa_w / 2, line=line, layer="below"),
            dict(type="rect", x0=x0, y0=W / 2 - ga_w / 2, x1=x0 + sgn * 5.5, y1=W / 2 + ga_w / 2, line=line, layer="below"),
            dict(type="rect", x0=x0, y0=W / 2 - 3.66, x1=x0 - sgn * 1.5, y1=W / 2 + 3.66, line=line, layer="below"),
        ]
        spot = x0 + sgn * 11
        shapes.append(dict(type="circle", x0=spot - 0.25, y0=W / 2 - 0.25, x1=spot + 0.25, y1=W / 2 + 0.25,
                           line=line, fillcolor=PITCH_LINE, layer="below"))
        ang = np.rad2deg(np.arccos(5.5 / 9.15))
        a0, a1 = (-ang, ang) if sgn > 0 else (180 - ang, 180 + ang)
        shapes.append(dict(type="path", path=_arc(spot, W / 2, 9.15, a0, a1), line=line, layer="below"))
    shapes.append(dict(type="circle", x0=L / 2 - 0.25, y0=W / 2 - 0.25, x1=L / 2 + 0.25, y1=W / 2 + 0.25,
                       line=line, fillcolor=PITCH_LINE, layer="below"))
    fig.update_layout(shapes=shapes)
    fig.update_xaxes(range=[-3, L + 3], showgrid=False, zeroline=False, visible=show_axes, constrain="domain")
    fig.update_yaxes(range=[-3, W + 3], showgrid=False, zeroline=False, visible=show_axes, scaleanchor="x", scaleratio=1)
    style(fig, title, height)
    fig.update_layout(margin=dict(l=10, r=10, t=40 if title else 10, b=10), showlegend=True)
    return fig
