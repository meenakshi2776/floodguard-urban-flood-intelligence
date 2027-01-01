"""Distances, route buffers and the Folium risk map."""
from __future__ import annotations

import html

import folium
import geopandas as gpd
import pandas as pd
from folium.template import Template
from pyproj import Geod
from shapely.geometry import LineString

from src.config import CITIES, NO_DATA

WGS84 = "EPSG:4326"
GEOD = Geod(ellps="WGS84")
COVERAGE_KM = 25  # a city's rainfall point is not used beyond this distance

# Colour is always paired with a shape and a label, so it never carries meaning alone.
RISK_STYLE = {
    "Low Risk": {"color": "#0E8C82", "shape": "circle", "symbol": "●"},
    "Moderate Risk": {"color": "#D98E04", "shape": "square", "symbol": "■"},
    "High Risk": {"color": "#B8322A", "shape": "triangle", "symbol": "▲"},
    NO_DATA: {"color": "#7A8794", "shape": "ring", "symbol": "○"},
}
REPORT_COLOR = "#5B3FA8"


def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    return GEOD.inv(a[1], a[0], b[1], b[0])[2] / 1000


def nearest_city(lat: float, lon: float) -> tuple[str, float]:
    """Closest covered city and its distance in km."""
    d = {c.name: distance_km((lat, lon), (c.lat, c.lon)) for c in CITIES.values()}
    name = min(d, key=d.get)
    return name, d[name]


def to_points(df: pd.DataFrame, lat: str = "latitude", lon: str = "longitude") -> gpd.GeoDataFrame:
    """Rows with coordinates as a GeoDataFrame; rows without are left out."""
    d = df.dropna(subset=[lat, lon])
    return gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d[lon], d[lat]), crs=WGS84)


def reports_near_route(coords: list[list[float]], reports: pd.DataFrame, metres: float = 250) -> pd.DataFrame:
    """Reports within `metres` of a route, measured in the local UTM zone."""
    points = to_points(reports)
    if points.empty or len(coords) < 2:
        return reports.iloc[0:0]
    line = gpd.GeoSeries([LineString(coords)], crs=WGS84)
    utm = line.estimate_utm_crs()
    dist = points.to_crs(utm).distance(line.to_crs(utm).iloc[0])
    near = pd.DataFrame(points.drop(columns="geometry")).assign(distance_m=dist.round(0))
    return near[near["distance_m"] <= metres]


class SvgIcon(folium.DivIcon):
    """A DivIcon that attaches itself to its marker.

    Recent Folium versions attach icons in Marker.render, which streamlit-folium does not
    call, so markers would silently fall back to the default pin.
    """

    _template = Template("""
        {% macro script(this, kwargs) %}
            var {{ this.get_name() }} = L.divIcon({{ this.options|tojavascript }});
            {{ this._parent.get_name() }}.setIcon({{ this.get_name() }});
        {% endmacro %}
        """)


def _letter_icon(letter: str) -> SvgIcon:
    svg = (f'<svg width="28" height="28" viewBox="0 0 28 28"><circle cx="14" cy="14" r="12" fill="#0B2545" stroke="#FFFFFF" stroke-width="2.5"/>'
           f'<text x="14" y="19" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="700" fill="#FFFFFF">{letter}</text></svg>')
    return SvgIcon(html=svg, icon_size=(28, 28), icon_anchor=(14, 14), class_name="fg-marker")


def _icon(risk: str, size: int = 30) -> SvgIcon:
    s = RISK_STYLE[risk]
    c, edge = s["color"], 'stroke="#FFFFFF" stroke-width="2.5"'
    shapes = {
        "circle": f'<circle cx="15" cy="15" r="11" fill="{c}" {edge}/>',
        "square": f'<rect x="5" y="5" width="20" height="20" rx="2" fill="{c}" {edge}/>',
        "triangle": f'<path d="M15 3 L28 26 L2 26 Z" fill="{c}" {edge}/>',
        "ring": f'<circle cx="15" cy="15" r="9" fill="#FFFFFF" stroke="{c}" stroke-width="4"/>',
    }
    svg = f'<svg width="{size}" height="{size}" viewBox="0 0 30 30" role="img" aria-label="{risk}">{shapes[s["shape"]]}</svg>'
    return SvgIcon(html=svg, icon_size=(size, size), icon_anchor=(size // 2, size // 2), class_name="fg-marker")


def _popup(title: str, rows: list[tuple[str, str]], note: str = "") -> folium.Popup:
    e = html.escape
    body = "".join(f"<tr><td style='color:#55636F;padding:2px 10px 2px 0'>{e(k)}</td><td>{e(str(v))}</td></tr>" for k, v in rows)
    return folium.Popup(
        f"<div style='font-family:sans-serif;font-size:13px;color:#0B2545'><strong>{e(title)}</strong>"
        f"<table style='margin-top:4px'>{body}</table>"
        f"<div style='color:#55636F;margin-top:4px'>{e(note)}</div></div>",
        max_width=300,
    )


def base_map(center: tuple[float, float] = (21.5, 79.5), zoom: int = 5) -> folium.Map:
    return folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)


def risk_map(cities: pd.DataFrame, events: pd.DataFrame | None, reports: pd.DataFrame | None, date_label: str) -> folium.Map:
    """City risk markers, recorded-event circles and community reports.

    `cities` needs city, latitude, longitude, risk, rain_1d, rain_3d, rain_30d, events.
    """
    m = base_map()
    if events is not None and len(events):
        layer = folium.FeatureGroup(name="Recorded flood events (IMD inventory)")
        for r in events.itertuples():
            folium.CircleMarker(
                (r.latitude, r.longitude), radius=8 + 2.2 * r.events**0.5, color="#1F6FB2", weight=1.5,
                fill=True, fill_opacity=0.16, tooltip=f"{r.city}: {r.events} recorded events, 1967-2023",
            ).add_to(layer)
        layer.add_to(m)
    layer = folium.FeatureGroup(name=f"Estimated risk, {date_label}")
    num = lambda v: "no data" if pd.isna(v) else f"{v:.1f} mm"  # noqa: E731
    for r in cities.itertuples():
        folium.Marker(
            (r.latitude, r.longitude), icon=_icon(r.risk), tooltip=f"{r.city}: {r.risk}",
            popup=_popup(
                r.city,
                [("Risk category", r.risk), ("Date", date_label), ("Rain that day", num(r.rain_1d)),
                 ("3-day rain", num(r.rain_3d)), ("30-day rain", num(r.rain_30d)),
                 ("Recorded events, 1967-2023", r.events)],
                "Model estimate for the whole city, not a warning.",
            ),
        ).add_to(layer)
    layer.add_to(m)
    if reports is not None and len(reports):
        layer = folium.FeatureGroup(name="Community reports (user-submitted)")
        for r in to_points(reports).itertuples():
            folium.CircleMarker(
                (r.latitude, r.longitude), radius=7, color="#FFFFFF", weight=2, fill=True,
                fill_color=REPORT_COLOR, fill_opacity=0.95, tooltip=f"{r.category} ({r.status})",
                popup=_popup(r.report_id, [("Type", r.category), ("City", r.city), ("Status", r.status),
                                           ("Submitted", f"{r.submitted_at:%d %b %Y}")],
                             "Submitted by a member of the public. Not verified by any authority."),
            ).add_to(layer)
        layer.add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    return m


def route_map(routes: list[dict], start: dict, end: dict, near: pd.DataFrame) -> folium.Map:
    """Routes with the reports found beside them."""
    m = base_map((start["lat"], start["lon"]), 12)
    for i, r in reversed(list(enumerate(routes))):
        folium.PolyLine(
            [(y, x) for x, y in r["coords"]], color="#1F6FB2" if i == 0 else "#7A8794", weight=6 if i == 0 else 4,
            dash_array=None if i == 0 else "8 8", opacity=0.9,
            tooltip=f"Route {i + 1}: {r['distance_km']:.1f} km, about {r['minutes']:.0f} min",
        ).add_to(m)
    for p, label in ((start, "Start"), (end, "Destination")):
        folium.Marker((p["lat"], p["lon"]), icon=_letter_icon(label[0]), tooltip=html.escape(f"{label}: {p['label']}")).add_to(m)
    for r in near.itertuples():
        folium.CircleMarker((r.latitude, r.longitude), radius=8, color="#FFFFFF", weight=2, fill=True,
                            fill_color=REPORT_COLOR, fill_opacity=0.95,
                            tooltip=f"{r.category}, {r.submitted_at:%d %b %Y} (user-submitted)").add_to(m)
    xs, ys = zip(*[c for r in routes for c in r["coords"]])
    m.fit_bounds([(min(ys), min(xs)), (max(ys), max(xs))])
    return m
