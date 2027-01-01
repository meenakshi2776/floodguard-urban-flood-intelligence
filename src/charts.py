"""Plotly figures with one shared look."""
from __future__ import annotations

import calendar

import numpy as np
import pandas as pd
import plotly.graph_objects as go

INK, MUTED, GRID = "#0B2545", "#55636F", "#E3E9EE"
BLUE, ORANGE, TEAL, VIOLET, GREY = "#1F6FB2", "#E0662A", "#1B9E8F", "#7A4FC0", "#AAB6C1"
SERIES = [BLUE, ORANGE, TEAL, VIOLET]
MONTHS = list(calendar.month_abbr)[1:]
CONFIG = {"displayModeBar": False, "scrollZoom": False}


def style(fig: go.Figure, height: int = 340, y_title: str = "", x_title: str = "", legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=34 if legend else 12, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", size=13, color=INK), showlegend=legend, bargap=0.18,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""), barcornerradius=3,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=GRID, font=dict(family="IBM Plex Sans, sans-serif", color=INK)),
    )
    fig.update_xaxes(title_text=x_title, showgrid=False, linecolor=GRID, tickfont_color=MUTED, title_font=dict(color=MUTED, size=13), automargin=True)
    fig.update_yaxes(title_text=y_title, gridcolor=GRID, zeroline=False, tickfont_color=MUTED, title_font=dict(color=MUTED, size=13), automargin=True)
    return fig


def daily_rain(d: pd.DataFrame, event_days: pd.Series | None = None, hanging: bool = False, height: int = 340) -> go.Figure:
    """Daily rainfall bars. `hanging` draws them from the top, as hydrologists plot rain."""
    marked = np.zeros(len(d), bool) if event_days is None else np.asarray(event_days, bool)
    fig = go.Figure()
    for mask, name, color in ((~marked, "Rainfall", BLUE), (marked, "Day with a recorded flood event", ORANGE)):
        if mask.any():
            fig.add_bar(x=d["date"][mask], y=d["rainfall_mm"][mask], name=name, marker_color=color,
                        hovertemplate="%{x|%d %b %Y}<br>%{y:.1f} mm<extra></extra>")
    fig.update_layout(barmode="overlay")
    style(fig, height, "Rain per day (mm)", legend=bool(marked.any()))
    if hanging:
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(side="bottom")
    return fig


def monthly_rain(m: pd.DataFrame) -> go.Figure:
    x = pd.to_datetime(dict(year=m["year"], month=m["month"], day=1))
    fig = go.Figure(go.Bar(x=x, y=m["total"], marker_color=BLUE, customdata=m["days"],
                           hovertemplate="%{x|%B %Y}<br>%{y:.0f} mm over %{customdata} observed days<extra></extra>"))
    return style(fig, 320, "Rain per month (mm)")


def year_heatmap(m: pd.DataFrame) -> go.Figure:
    p = m.pivot(index="year", columns="month", values="total").reindex(columns=range(1, 13))
    fig = go.Figure(go.Heatmap(
        z=p.to_numpy(), x=MONTHS, y=p.index.astype(str), xgap=2, ygap=2, colorscale=[[0, "#EAF3FB"], [0.25, "#9DC8F0"], [0.6, "#338CDB"], [1, "#0E3D7E"]],
        colorbar=dict(title="mm", thickness=12, outlinewidth=0), hovertemplate="%{x} %{y}<br>%{z:.0f} mm<extra></extra>", hoverongaps=False))
    style(fig, max(220, 24 * len(p) + 70))
    fig.update_yaxes(autorange="reversed", type="category", showgrid=False)
    fig.update_xaxes(side="top")
    return fig


def cumulative_years(d: pd.DataFrame, years: list[int]) -> go.Figure:
    """Running total through the year; chosen years in colour, the rest as grey context."""
    fig = go.Figure()
    for year, g in d.groupby(d["date"].dt.year):
        if year not in years:
            fig.add_scatter(x=g["date"].dt.dayofyear, y=g["rainfall_mm"].fillna(0).cumsum(), mode="lines", line=dict(color="#D3DCE4", width=1), hoverinfo="skip", showlegend=False)
    for i, year in enumerate(years):
        g = d[d["date"].dt.year == year]
        fig.add_scatter(x=g["date"].dt.dayofyear, y=g["rainfall_mm"].fillna(0).cumsum(), mode="lines", name=str(year), line=dict(color=SERIES[i], width=2.5),
                        customdata=g["date"].dt.strftime("%d %b"), hovertemplate=f"{year}, %{{customdata}}<br>%{{y:.0f}} mm so far<extra></extra>")
    style(fig, 360, "Rain since 1 January (mm)", legend=True)
    starts = [pd.Timestamp(2023, k, 1).dayofyear for k in range(1, 13)]
    fig.update_xaxes(tickvals=starts, ticktext=MONTHS)
    return fig


def distribution(d: pd.DataFrame) -> go.Figure:
    """Share of wet days in IMD's intensity classes."""
    edges = [2.5, 15.6, 64.5, 115.6, 204.5, np.inf]
    names = ["Light<br>2.5–15.5 mm", "Moderate<br>15.6–64.4 mm", "Heavy<br>64.5–115.5 mm", "Very heavy<br>115.6–204.4 mm", "Extremely heavy<br>204.5 mm or more"]
    n = pd.cut(d["rainfall_mm"], edges, right=False, labels=names).value_counts().reindex(names)
    fig = go.Figure(go.Bar(x=names, y=n, marker_color=BLUE, text=n, textposition="outside", cliponaxis=False, hovertemplate="%{x}<br>%{y} days<extra></extra>"))
    fig = style(fig, 320, "Days")
    fig.update_yaxes(range=[0, max(1, n.max()) * 1.12])
    return fig


def contributions(e: pd.DataFrame) -> go.Figure:
    e = e.iloc[::-1]
    fig = go.Figure(go.Bar(
        y=e["factor"], x=e["effect"], orientation="h", marker_color=[ORANGE if v > 0 else BLUE for v in e["effect"]],
        hovertemplate="%{y}<br>change in log-odds: %{x:+.2f}<extra></extra>"))
    style(fig, 270, x_title="Below 0 lowers, above 0 raises")
    top = max(0.5, float(e["effect"].abs().max())) * 1.15
    fig.update_xaxes(range=[-top, top], zeroline=True, zerolinecolor=MUTED, showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False, tickfont_color=INK)
    return fig


def forecast(history: pd.Series, table: pd.DataFrame, years: int = 4) -> go.Figure:
    h = history.iloc[-12 * years :]
    fig = go.Figure()
    fig.add_scatter(x=table["month"], y=table["high"], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=table["month"], y=table["low"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(224,102,42,0.18)", name="80% range", hoverinfo="skip")
    fig.add_scatter(x=h.index, y=h, mode="lines", name="Past rainfall", line=dict(color=BLUE, width=2), hovertemplate="%{x|%b %Y}<br>%{y:.0f} mm<extra></extra>")
    fig.add_scatter(x=table["month"], y=table["forecast"], mode="lines+markers", name="Forecast", line=dict(color=ORANGE, width=2), marker_size=7,
                    customdata=table[["low", "high"]], hovertemplate="%{x|%b %Y}<br>%{y:.0f} mm (range %{customdata[0]:.0f} to %{customdata[1]:.0f})<extra></extra>")
    fig = style(fig, 380, "Rain per month (mm)", legend=True)
    fig.update_yaxes(rangemode="tozero")
    return fig


def lines_by_city(table: pd.DataFrame, x, y_title: str, colors: dict[str, str], hover: str) -> go.Figure:
    """One line per column."""
    fig = go.Figure()
    for c in table.columns:
        fig.add_scatter(x=x, y=table[c], name=c, mode="lines+markers", line=dict(color=colors[c], width=2), marker_size=6, hovertemplate=f"{c}, {hover}<extra></extra>")
    return style(fig, 340, y_title, legend=True)


def small_multiples(table: pd.DataFrame, colors: dict[str, str], y_title: str) -> go.Figure:
    """Yearly bars, one panel per row of `table`, on a shared scale."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=len(table), cols=1, shared_xaxes=True, subplot_titles=list(table.index), vertical_spacing=0.28 / len(table))
    for i, (city, row) in enumerate(table.iterrows(), 1):
        fig.add_bar(x=row.index, y=row.to_numpy(), marker_color=colors[city], name=city, row=i, col=1, hovertemplate=f"{city}, %{{x}}<br>%{{y}} recorded events<extra></extra>")
    style(fig, 130 * len(table) + 50)
    fig.update_layout(margin_t=28)
    fig.update_yaxes(range=[0, table.to_numpy().max() * 1.1 or 1], nticks=4)
    fig.update_annotations(x=0, xanchor="left", font=dict(size=13, color=INK))
    fig.add_annotation(text=y_title, xref="paper", yref="paper", x=1, y=1, xanchor="right", yanchor="bottom", showarrow=False, font=dict(color=MUTED, size=12))
    return fig


def ranked_bars(counts: pd.Series, x_title: str, height: int | None = None) -> go.Figure:
    s = counts.sort_values()
    fig = go.Figure(go.Bar(y=s.index, x=s, orientation="h", marker_color=BLUE, text=s, textposition="outside", cliponaxis=False, hovertemplate="%{y}<br>%{x}<extra></extra>"))
    style(fig, height or 34 * len(s) + 60, x_title=x_title)
    fig.update_xaxes(showticklabels=False, range=[0, (s.max() or 1) * 1.18])
    fig.update_yaxes(ticksuffix="  ", showgrid=False, tickfont_color=INK)
    return fig


def columns(x, y, y_title: str, hover: str) -> go.Figure:
    return style(go.Figure(go.Bar(x=x, y=y, marker_color=BLUE, hovertemplate=hover + "<extra></extra>")), 300, y_title)
