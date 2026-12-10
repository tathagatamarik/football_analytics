"""Thermal charts: schematic front/back body map built from Plotly shapes, L/R comparison and trends."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from visualizations.theme import DIVERGING, MUTED, PANEL, style

# Schematic body: simple rounded shapes in an abstract 0..100 x 0..100 frame per view (front at x 0..45, back at 55..100).
# Region centres (x, y) for each view and side. Front view: player's left appears on the viewer's right.
REGION_POS = {
    "front": {"quadriceps": 58, "knee": 44, "adductor": 60},
    "back": {"hamstring": 58, "calf": 34},
}
SIDE_DX = {"front": {"L": +6, "R": -6}, "back": {"L": -6, "R": +6}}
VIEW_CX = {"front": 22.5, "back": 77.5}


def _silhouette(cx: float) -> list[dict]:
    line = dict(color="#3A4452", width=1.5)
    fill = PANEL
    s = [
        dict(type="circle", x0=cx - 5, y0=88, x1=cx + 5, y1=98, line=line, fillcolor=fill, layer="below"),  # head
        dict(type="rect", x0=cx - 11, y0=60, x1=cx + 11, y1=87, line=line, fillcolor=fill, layer="below"),  # trunk
        dict(type="rect", x0=cx - 17, y0=62, x1=cx - 12, y1=84, line=line, fillcolor=fill, layer="below"),  # arm
        dict(type="rect", x0=cx + 12, y0=62, x1=cx + 17, y1=84, line=line, fillcolor=fill, layer="below"),
        dict(type="rect", x0=cx - 10, y0=22, x1=cx - 1.5, y1=60, line=line, fillcolor=fill, layer="below"),  # legs
        dict(type="rect", x0=cx + 1.5, y0=22, x1=cx + 10, y1=60, line=line, fillcolor=fill, layer="below"),
        dict(type="rect", x0=cx - 9, y0=14, x1=cx - 2.5, y1=22, line=line, fillcolor=fill, layer="below"),
        dict(type="rect", x0=cx + 2.5, y0=14, x1=cx + 9, y1=22, line=line, fillcolor=fill, layer="below"),
    ]
    return s


def body_map(regions: pd.DataFrame, value: str = "delta_c", height: int = 480, title: str | None = None) -> go.Figure:
    """regions: rows (region, side, value). Colour = value; diverging scale centred on the across-region median."""
    fig = go.Figure()
    shapes = _silhouette(VIEW_CX["front"]) + _silhouette(VIEW_CX["back"])
    xs, ys, vals, labels = [], [], [], []
    for view, regs in REGION_POS.items():
        for reg, y in regs.items():
            for side in ("L", "R"):
                r = regions[(regions["region"] == reg) & (regions["side"] == side)]
                if r.empty:
                    continue
                xs.append(VIEW_CX[view] + SIDE_DX[view][side]); ys.append(y)
                vals.append(float(r[value].iloc[0])); labels.append(f"{reg} {side} ({view})")
    v = np.array(vals)
    mid = float(np.median(v)) if v.size else 0
    span = float(max(np.abs(v - mid).max(), 0.3)) if v.size else 1
    fig.add_scatter(x=xs, y=ys, mode="markers", marker=dict(size=26, color=v, colorscale=DIVERGING, cmin=mid - span,
                    cmax=mid + span, line=dict(color="#0E1117", width=1), colorbar=dict(title="°C", thickness=10)),
                    text=labels, hovertemplate="%{text}<br>%{marker.color:.2f} °C<extra></extra>", showlegend=False)
    for view, cx in VIEW_CX.items():
        fig.add_annotation(x=cx, y=6, text=f"{view.capitalize()} view", showarrow=False, font=dict(color=MUTED, size=11))
        l_dx = SIDE_DX[view]["L"]
        fig.add_annotation(x=cx + l_dx * 2.4, y=102, text="L", showarrow=False, font=dict(color=MUTED, size=10))
        fig.add_annotation(x=cx - l_dx * 2.4, y=102, text="R", showarrow=False, font=dict(color=MUTED, size=10))
    fig.update_layout(shapes=shapes)
    fig.update_xaxes(visible=False, range=[0, 100])
    fig.update_yaxes(visible=False, range=[0, 105], scaleanchor="x", scaleratio=1)
    return style(fig, title or "Schematic body-region map (simulated)", height)


def lr_bars(lr: pd.DataFrame, flag_c: float, height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=lr["region"], y=lr["post_c_L"], name="Left (post)", marker_color="#56B4E9")
    fig.add_bar(x=lr["region"], y=lr["post_c_R"], name="Right (post)", marker_color="#E69F00")
    for r in lr.itertuples():
        if abs(r.lr_diff_c) >= flag_c:
            fig.add_annotation(x=r.region, y=max(r.post_c_L, r.post_c_R) + 0.15, text=f"{r.lr_diff_c:+.2f} °C",
                               showarrow=False, font=dict(color="#D55E00"))
    lo = float(np.nanmin(lr[["post_c_L", "post_c_R"]].values)) - 1
    fig.update_yaxes(title="Post-session surface temperature (°C)", range=[lo, lo + 4])
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.1))
    return style(fig, "Left vs right by region", height)


def thermal_trend(tr: pd.DataFrame, flag_c: float, height: int = 300) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=tr["day_index"], y=tr["max_abs_lr_c"], mode="lines+markers", name="Max |L-R| (°C)",
                    line=dict(color="#E69F00", width=2))
    fig.add_scatter(x=tr["day_index"], y=tr["mean_delta_c"], mode="lines", name="Mean post-pre change (°C)",
                    line=dict(color="#56B4E9", dash="dot"))
    fig.add_hline(y=flag_c, line=dict(color="#D55E00", dash="dot"), annotation_text="observation threshold")
    fig.update_xaxes(title="Day (0 = selected match)")
    fig.update_yaxes(title="°C")
    return style(fig, "Thermal trend across sessions", height)
