"""Performance, workload and monitoring charts (all data passed in; nothing hardcoded)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.schema import SPEED_BANDS
from visualizations.theme import ACCENT, BANDS, MUTED, STATUS, TEAM, style


def player_bar(summary: pd.DataFrame, metric: str, label: str, unit: str, height: int = 320) -> go.Figure:
    d = summary.sort_values(metric, ascending=False)
    fig = go.Figure(go.Bar(x=d["player_id"], y=d[metric], marker_color=[TEAM.get(t, ACCENT) for t in d["team_id"]],
                           hovertemplate="%{x}<br>" + label + ": %{y:,.1f} " + unit + "<extra></extra>"))
    fig.update_yaxes(title=f"{label} ({unit})")
    return style(fig, f"{label} by player", height)


def band_stack(band_df: pd.DataFrame, height: int = 380) -> go.Figure:
    """Stacked distance per speed band (m)."""
    fig = go.Figure()
    order = band_df.groupby("player_id")["dist_m"].sum().sort_values(ascending=False).index
    for band in SPEED_BANDS:
        d = band_df[band_df["band"] == band].set_index("player_id").reindex(order)
        fig.add_bar(x=list(order), y=d["dist_m"], name=band.upper() if band in ("hsr",) else band.capitalize(),
                    marker_color=BANDS[band], hovertemplate="%{x}<br>%{y:,.0f} m<extra>" + band + "</extra>")
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=1.08))
    fig.update_yaxes(title="Distance (m)")
    return style(fig, "Distance by speed band", height)


def intensity_profile(interval: pd.DataFrame, metric: str = "m_per_min", by: str = "team_id", height: int = 320) -> go.Figure:
    d = interval.groupby(["bin", "bin_label", by], observed=True)[metric].mean().reset_index()
    fig = go.Figure()
    for k, g in d.groupby(by):
        fig.add_scatter(x=g["bin_label"], y=g[metric], mode="lines+markers", name=str(k),
                        line=dict(color=TEAM.get(str(k), ACCENT), width=2))
    fig.update_xaxes(title="Match interval (min)")
    fig.update_yaxes(title="m/min" if metric == "m_per_min" else "High-speed distance (m)")
    return style(fig, "Intensity profile", height)


def workload_trend(lh: pd.DataFrame, metric: str, label: str, unit: str, team_mean: pd.Series | None = None,
                   height: int = 320) -> go.Figure:
    d = lh.sort_values("day_index")
    colors = [ACCENT if t == "match" else "#56B4E9" if t == "training" else "#2A313C" for t in d["session_type"]]
    fig = go.Figure(go.Bar(x=d["date"], y=d[metric], marker_color=colors, name=label,
                           customdata=np.stack([d["md_label"], d["session_type"]], axis=1),
                           hovertemplate="%{x}<br>%{customdata[0]} (%{customdata[1]})<br>%{y:,.1f} " + unit + "<extra></extra>"))
    if team_mean is not None:
        fig.add_scatter(x=team_mean.index, y=team_mean.values, mode="lines", name="Team mean",
                        line=dict(color=MUTED, dash="dot"))
    fig.update_yaxes(title=f"{label} ({unit})")
    return style(fig, f"{label}: 42-day history", height)


def acute_chronic_chart(ac: pd.DataFrame, height: int = 340) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=ac["day_index"], y=ac["daily"], name="Daily load", marker_color="#2F3B48")
    fig.add_scatter(x=ac["day_index"], y=ac["acute"] / 7, name="Acute (7-day mean)", line=dict(color="#E69F00", width=2))
    fig.add_scatter(x=ac["day_index"], y=ac["chronic"] / 7, name="Chronic (28-day mean)", line=dict(color=ACCENT, width=2))
    fig.add_scatter(x=ac["day_index"], y=ac["ratio_ewma"], name="EWMA ratio", yaxis="y2", line=dict(color="#CC79A7", dash="dot"))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="Acute:chronic ratio", showgrid=False, range=[0, 2.5]),
                      legend=dict(orientation="h", y=1.1))
    fig.update_xaxes(title="Day (0 = selected match)")
    fig.update_yaxes(title="Player-load proxy (a.u./day)")
    return style(fig, "Acute and chronic load", height)


def zscore_chart(z: pd.DataFrame, attention: float, review: float, height: int = 300) -> go.Figure:
    d = z.copy()
    d["dz"] = d["dz"].fillna(0)
    colors = [STATUS["Sports-science review recommended"] if v >= review else
              STATUS["Attention required"] if v >= attention else STATUS["Normal monitoring"] for v in d["dz"]]
    fig = go.Figure(go.Bar(x=d["z"], y=d["label"], orientation="h", marker_color=colors,
                           customdata=np.stack([d["current"], d["baseline_mean"], d["direction"]], axis=1),
                           hovertemplate="%{y}<br>z = %{x:.2f}<br>current %{customdata[0]:,.2f}<br>baseline %{customdata[1]:,.2f}"
                                         "<br>monitored direction: %{customdata[2]}<extra></extra>"))
    for v in (attention, review, -attention, -review):
        fig.add_vline(x=v, line=dict(color=MUTED, dash="dot", width=1))
    fig.update_xaxes(title="z (current 7 days vs own 28-day baseline)", range=[min(-3, d["z"].min() - .5), max(3, d["z"].max() + .5)])
    return style(fig, "Individual baseline deviation", height)


def status_counts(status: pd.DataFrame, height: int = 220) -> go.Figure:
    order = list(STATUS)
    c = status["status"].value_counts().reindex(order).fillna(0)
    fig = go.Figure(go.Bar(x=c.values, y=c.index, orientation="h", marker_color=[STATUS[s] for s in c.index],
                           text=c.values.astype(int), textposition="outside"))
    fig.update_layout(margin=dict(l=10, r=30, t=30, b=10))
    fig.update_xaxes(range=[0, max(c.max(), 1) * 1.2])
    return style(fig, "Monitoring status", height)


def half_comparison_chart(h: pd.DataFrame, height: int = 320) -> go.Figure:
    d = h.dropna(subset=["hs_change_pct"]).sort_values("hs_change_pct")
    fig = go.Figure(go.Bar(x=d["player_id"], y=d["hs_change_pct"],
                           marker_color=["#D55E00" if v < -20 else "#56B4E9" for v in d["hs_change_pct"]]))
    fig.update_yaxes(title="High-speed m/min, 2H vs 1H (%)")
    return style(fig, "Second-half change in high-speed output", height)


def comparison_bars(values: dict[str, dict[str, float]], height: int = 320) -> go.Figure:
    """values: {metric_label: {'Player': v, 'Team average': v, 'Position average': v, 'Own baseline': v}}"""
    fig = go.Figure()
    groups = ["Player", "Team average", "Position average", "Own baseline"]
    colors = [ACCENT, "#56B4E9", "#CC79A7", "#999999"]
    metrics = list(values)
    for g, col in zip(groups, colors):
        ref = [values[m].get("Player", np.nan) for m in metrics]
        ys = [values[m].get(g, np.nan) for m in metrics]
        rel = [(y / r * 100) if (r and np.isfinite(r) and np.isfinite(y)) else np.nan for y, r in zip(ys, ref)]
        fig.add_bar(x=metrics, y=rel, name=g, marker_color=col, customdata=ys,
                    hovertemplate="%{x}<br>" + g + ": %{customdata:,.1f}<extra></extra>")
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.1))
    fig.update_yaxes(title="Relative to player (= 100)")
    return style(fig, "Player vs team, position and own baseline", height)
