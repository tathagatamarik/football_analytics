"""Single Plotly template and palette (dark, restrained, colour-blind-safe status colours)."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

BG = "#0E1117"
PANEL = "#161B22"
GRID = "#2A313C"
TEXT = "#D6DCE4"
MUTED = "#8B949E"
ACCENT = "#3FB8AF"
PITCH_LINE = "#5C6773"
PITCH_FILL = "#121A17"

# Okabe-Ito based, colour-blind safe
STATUS = {
    "Normal monitoring": "#56B4E9",
    "Attention required": "#E69F00",
    "Sports-science review recommended": "#D55E00",
}
TEAM = {"HOM": "#3FB8AF", "AWY": "#CC79A7"}
SERIES = ["#3FB8AF", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442", "#009E73", "#D55E00", "#999999"]
BANDS = {"walk": "#2F3B48", "jog": "#3E6A7A", "run": "#4F9AA8", "hsr": "#E69F00", "sprint": "#D55E00"}
SEQUENTIAL = [[0.0, "#0E1117"], [0.25, "#123B45"], [0.5, "#1F7A7A"], [0.75, "#7FC8A9"], [1.0, "#F0E442"]]
DIVERGING = [[0.0, "#56B4E9"], [0.5, "#1A1F27"], [1.0, "#D55E00"]]


def _template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", color=TEXT, size=12),
        colorway=SERIES, margin=dict(l=40, r=20, t=40, b=40),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor=PANEL, font=dict(color=TEXT)),
        title=dict(font=dict(size=14, color=TEXT), x=0.0, xanchor="left"),
    )
    return t


pio.templates["fi_dark"] = _template()
pio.templates.default = "fi_dark"
TEMPLATE = "fi_dark"


def style(fig: go.Figure, title: str | None = None, height: int | None = None) -> go.Figure:
    fig.update_layout(template=TEMPLATE)
    if title:
        fig.update_layout(title=title)
    if height:
        fig.update_layout(height=height)
    return fig
