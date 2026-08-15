#!/usr/bin/env python3
"""Generate four publication-ready figures for the FHABS drone paper.

The figures tell one evidence-based story:
1. California has broad but uneven monitoring coverage.
2. Satellite products agree more strongly with bloom pigments than with toxin.
3. At Clear Lake, the satellite pigment signal can precede high field sampling
   dates, but persistence and the 7-day composite prevent an onset claim.
4. A Crazyflie AI Deck is therefore a fine-scale screening layer, while field
   samples remain necessary for toxin confirmation.

Every derived table used by the figures is saved beside the graphics.
"""

from __future__ import annotations

import json
import math
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "outputs" / "paper_figures"
DATADIR = OUTDIR / "source_data"

FHABS_FILE = ROOT / "outputs" / "cleaned" / "fhabs_events.csv"
MATCH_FILE = (
    ROOT
    / "outputs"
    / "analysis_03_field_satellite_validation"
    / "field_satellite_waterbody_date_matches.csv"
)
SUMMARY_FILE = (
    ROOT
    / "outputs"
    / "analysis_03_field_satellite_validation"
    / "field_satellite_validation_summary.csv"
)
STATION_FILE = (
    ROOT
    / "outputs"
    / "analysis_03_field_satellite_validation"
    / "wqp_station_satellite_crosswalk.csv"
)
CYANO_FILE = ROOT / "satellite-cyanobacteria-7daymax.csv"
CHLOROPHYLL_FILE = ROOT / "satellite-chlorophyll-a-7daymax.csv"
WATERBODY_FILE = ROOT / "satellite-waterbodies.csv"
KML_DIR = ROOT / "data" / "external" / "sfei_satellite_waterbody_kml"
COUNTY_GEOJSON = (
    ROOT / "data" / "external" / "census_boundaries" / "california_counties_tigerweb.geojson"
)

WIDTH = 2700
HEIGHT = 1950
DPI = 300

NAVY = "#172B4D"
BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#D55E00"
GOLD = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
RED = "#B2182B"
GRAY = "#6B7280"
MIDGRAY = "#9CA3AF"
LIGHTGRAY = "#E5E7EB"
PALE = "#F7F8FA"
WHITE = "#FFFFFF"
BLACK = "#111827"

ANALYTE_LABELS = {
    "chlorophyll_a": "Chlorophyll-a",
    "phycocyanin": "Phycocyanin",
    "microcystin": "Microcystin",
}
ANALYTE_COLORS = {
    "chlorophyll_a": BLUE,
    "phycocyanin": GREEN,
    "microcystin": ORANGE,
}


def font(size: int, bold: bool = False, italic: bool = False):
    names = []
    if bold and italic:
        names.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            ]
        )
    elif bold:
        names.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
        )
    elif italic:
        names.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
            ]
        )
    else:
        names.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
        )
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


F_TITLE = font(38, bold=True)
F_PANEL = font(31, bold=True)
F_SUBTITLE = font(26, bold=True)
F_AXIS = font(24)
F_TICK = font(20)
F_SMALL = font(18)
F_NOTE = font(17)
F_BIG = font(32, bold=True)


def new_figure() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), WHITE)
    return image, ImageDraw.Draw(image)


def save_figure(image: Image.Image, stem: str) -> None:
    png = OUTDIR / f"{stem}.png"
    pdf = OUTDIR / f"{stem}.pdf"
    image.save(png, dpi=(DPI, DPI), optimize=True)
    image.save(pdf, "PDF", resolution=DPI)


def panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], label: str, _title: str = "") -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, outline=LIGHTGRAY, width=2)
    draw.text((x0 + 18, y0 + 12), label, fill=BLACK, font=F_PANEL, anchor="la")


def wrapped_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    width_chars: int,
    fill: str = BLACK,
    text_font=F_SMALL,
    spacing: int = 7,
    anchor: str = "la",
) -> None:
    draw.multiline_text(
        xy,
        "\n".join(textwrap.wrap(text, width_chars)),
        fill=fill,
        font=text_font,
        spacing=spacing,
        anchor=anchor,
    )


def vertical_text(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    text: str,
    fill: str = GRAY,
    text_font=F_SMALL,
) -> None:
    """Draw a bottom-to-top axis label centered at the requested position."""
    left, top, right, bottom = text_font.getbbox(text)
    width = right - left
    height = bottom - top
    label = Image.new("RGBA", (width + 12, height + 12), (255, 255, 255, 0))
    label_draw = ImageDraw.Draw(label)
    label_draw.text((6 - left, 6 - top), text, fill=fill, font=text_font)
    rotated = label.rotate(90, expand=True, resample=Image.Resampling.BICUBIC)
    x = int(center[0] - rotated.width / 2)
    y = int(center[1] - rotated.height / 2)
    draw._image.paste(rotated, (x, y), rotated)


def lerp(value: float, domain: tuple[float, float], pixel: tuple[float, float]) -> float:
    low, high = domain
    if high == low:
        return sum(pixel) / 2
    return pixel[0] + (value - low) / (high - low) * (pixel[1] - pixel[0])


def nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    if high <= low:
        return [low]
    raw = (high - low) / max(1, count - 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    residual = raw / magnitude
    step = (1 if residual <= 1 else 2 if residual <= 2 else 5 if residual <= 5 else 10) * magnitude
    first = math.ceil(low / step) * step
    values = []
    value = first
    while value <= high + step * 0.01:
        values.append(value)
        value += step
    return values


def draw_axes(
    draw: ImageDraw.ImageDraw,
    plot: tuple[int, int, int, int],
    x_domain: tuple[float, float],
    y_domain: tuple[float, float],
    x_ticks: list[float] | None = None,
    y_ticks: list[float] | None = None,
    x_formatter=lambda x: f"{x:g}",
    y_formatter=lambda y: f"{y:g}",
    x_label: str = "",
    y_label: str = "",
    y_label_vertical: bool = False,
    grid: bool = True,
) -> None:
    x0, y0, x1, y1 = plot
    if x_ticks is None:
        x_ticks = nice_ticks(*x_domain)
    if y_ticks is None:
        y_ticks = nice_ticks(*y_domain)
    if grid:
        for value in y_ticks:
            py = lerp(value, y_domain, (y1, y0))
            draw.line((x0, py, x1, py), fill=LIGHTGRAY, width=2)
    draw.line((x0, y1, x1, y1), fill=BLACK, width=3)
    draw.line((x0, y0, x0, y1), fill=BLACK, width=3)
    for value in x_ticks:
        px = lerp(value, x_domain, (x0, x1))
        draw.line((px, y1, px, y1 + 8), fill=BLACK, width=2)
        draw.text((px, y1 + 12), x_formatter(value), fill=BLACK, font=F_TICK, anchor="ma")
    for value in y_ticks:
        py = lerp(value, y_domain, (y1, y0))
        draw.line((x0 - 8, py, x0, py), fill=BLACK, width=2)
        draw.text((x0 - 13, py), y_formatter(value), fill=BLACK, font=F_TICK, anchor="rm")
    if x_label:
        draw.text(((x0 + x1) / 2, y1 + 52), x_label, fill=BLACK, font=F_AXIS, anchor="ma")
    if y_label:
        if y_label_vertical:
            vertical_text(
                draw,
                (x0 - 68, (y0 + y1) / 2),
                y_label,
                fill=BLACK,
                text_font=F_AXIS,
            )
        else:
            draw.text((x0 + 8, y0 + 9), y_label, fill=GRAY, font=F_SMALL, anchor="la")


def parse_kml(path: Path) -> list[dict[str, object]]:
    polygons = []
    root = ET.parse(path).getroot()
    for element in root.findall(".//{*}Polygon"):
        outer_node = element.find("./{*}outerBoundaryIs/{*}LinearRing/{*}coordinates")
        if outer_node is None or not outer_node.text:
            continue
        outer = []
        for token in outer_node.text.split():
            parts = token.split(",")
            outer.append((float(parts[0]), float(parts[1])))
        holes = []
        for node in element.findall("./{*}innerBoundaryIs/{*}LinearRing/{*}coordinates"):
            ring = []
            if node.text:
                for token in node.text.split():
                    parts = token.split(",")
                    ring.append((float(parts[0]), float(parts[1])))
            holes.append(ring)
        xs = [point[0] for point in outer]
        ys = [point[1] for point in outer]
        polygons.append(
            {
                "outer": outer,
                "holes": holes,
                "bounds": (min(xs), min(ys), max(xs), max(ys)),
            }
        )
    return polygons


def point_in_ring(longitude: float, latitude: float, ring: list[tuple[float, float]]) -> bool:
    inside = False
    previous = len(ring) - 1
    for current, (x_current, y_current) in enumerate(ring):
        x_previous, y_previous = ring[previous]
        if (y_current > latitude) != (y_previous > latitude):
            boundary_x = (
                (x_previous - x_current)
                * (latitude - y_current)
                / (y_previous - y_current)
                + x_current
            )
            if longitude < boundary_x:
                inside = not inside
        previous = current
    return inside


def point_in_polygon(longitude: float, latitude: float, polygon: dict[str, object]) -> bool:
    west, south, east, north = polygon["bounds"]
    if not (west <= longitude <= east and south <= latitude <= north):
        return False
    if not point_in_ring(longitude, latitude, polygon["outer"]):
        return False
    return not any(point_in_ring(longitude, latitude, hole) for hole in polygon["holes"])


def polygon_centroid(polygons: list[dict[str, object]]) -> tuple[float, float]:
    points = [point for polygon in polygons for point in polygon["outer"]]
    return float(np.mean([p[0] for p in points])), float(np.mean([p[1] for p in points]))


def iter_geojson_rings(geometry: dict[str, object]):
    coordinates = geometry.get("coordinates", [])
    if geometry.get("type") == "Polygon":
        for ring in coordinates:
            yield ring
    elif geometry.get("type") == "MultiPolygon":
        for polygon in coordinates:
            for ring in polygon:
                yield ring


def circular_day_distance(day_a: int, day_b: int) -> int:
    distance = abs(day_a - day_b)
    return min(distance, 366 - distance)


def seasonal_percentile(target_date: pd.Timestamp, value: float, satellite: pd.DataFrame) -> float:
    if pd.isna(value):
        return np.nan
    day = target_date.dayofyear
    candidates = satellite[
        satellite["date"].dt.year.ne(target_date.year)
        & satellite["date"].dt.dayofyear.map(lambda other: circular_day_distance(day, other) <= 21)
        & satellite["mean"].notna()
    ]["mean"]
    if len(candidates) < 20:
        return np.nan
    return float(((candidates < value).sum() + 0.5 * (candidates == value).sum()) / len(candidates))


def auc_score(labels: pd.Series, scores: pd.Series) -> float:
    frame = pd.DataFrame({"label": labels, "score": scores}).dropna()
    positives = int(frame["label"].sum())
    negatives = len(frame) - positives
    if positives == 0 or negatives == 0:
        return np.nan
    ranks = frame["score"].rank(method="average")
    return float(
        (ranks[frame["label"].eq(1)].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def bootstrap_auc_ci(frame: pd.DataFrame, seed: int, repetitions: int = 2000) -> tuple[float, float]:
    if len(frame) < 10:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        sample = frame.iloc[rng.integers(0, len(frame), len(frame))]
        estimate = auc_score(sample["high_field"], sample["satellite_percentile"])
        if not pd.isna(estimate):
            values.append(estimate)
    if not values:
        return np.nan, np.nan
    return tuple(np.quantile(values, [0.025, 0.975]))


def lead_time_analysis(matches: pd.DataFrame, satellite_by_analyte: dict[str, pd.DataFrame]):
    leads = [-28, -21, -14, -7, 0, 7]
    detail_frames = []
    metric_rows = []
    for analyte in ANALYTE_LABELS:
        field = matches[
            matches["analyte"].eq(analyte) & matches["name"].eq("Clear Lake")
        ][["wid", "date", "field_median"]].copy()
        threshold = float(field["field_median"].quantile(0.75))
        field["high_field"] = field["field_median"].ge(threshold).astype(int)
        satellite = satellite_by_analyte[analyte]
        for lead in leads:
            target = field.copy()
            target["lead_days"] = lead
            target["satellite_date"] = target["date"] + pd.Timedelta(days=lead)
            target = target.merge(
                satellite[["date", "mean"]],
                left_on="satellite_date",
                right_on="date",
                how="left",
                suffixes=("_field", "_satellite"),
            )
            target["satellite_percentile"] = target.apply(
                lambda row: seasonal_percentile(
                    row["satellite_date"], row["mean"], satellite
                ),
                axis=1,
            )
            target["analyte"] = analyte
            target["field_threshold_q75"] = threshold
            valid = target.dropna(subset=["satellite_percentile"]).copy()
            estimate = auc_score(valid["high_field"], valid["satellite_percentile"])
            low, high = bootstrap_auc_ci(valid, seed=2026 + lead + len(analyte))
            metric_rows.append(
                {
                    "analyte": analyte,
                    "lead_days": lead,
                    "n": len(valid),
                    "n_high_field": int(valid["high_field"].sum()),
                    "auc": estimate,
                    "bootstrap_ci_low": low,
                    "bootstrap_ci_high": high,
                    "high_median_satellite_percentile": valid.loc[
                        valid["high_field"].eq(1), "satellite_percentile"
                    ].median(),
                    "high_q25_satellite_percentile": valid.loc[
                        valid["high_field"].eq(1), "satellite_percentile"
                    ].quantile(0.25),
                    "high_q75_satellite_percentile": valid.loc[
                        valid["high_field"].eq(1), "satellite_percentile"
                    ].quantile(0.75),
                    "lower_median_satellite_percentile": valid.loc[
                        valid["high_field"].eq(0), "satellite_percentile"
                    ].median(),
                    "lower_q25_satellite_percentile": valid.loc[
                        valid["high_field"].eq(0), "satellite_percentile"
                    ].quantile(0.25),
                    "lower_q75_satellite_percentile": valid.loc[
                        valid["high_field"].eq(0), "satellite_percentile"
                    ].quantile(0.75),
                }
            )
            detail_frames.append(valid)
    return pd.DataFrame(metric_rows), pd.concat(detail_frames, ignore_index=True)


def figure_1(
    fhabs: pd.DataFrame,
    stations: pd.DataFrame,
    summary: pd.DataFrame,
    waterbodies: pd.DataFrame,
    geometry_index: dict[int, list[dict[str, object]]],
) -> None:
    image, draw = new_figure()
    boxes = {
        "A": (15, 15, 1500, 1935),
        "B": (1508, 15, 2685, 971),
        "C": (1508, 979, 2685, 1935),
    }
    panel(draw, boxes["A"], "A", "Statewide monitoring layers")
    panel(draw, boxes["B"], "B", "FHABS event records, 2015--2026")
    panel(draw, boxes["C"], "C", "Events peak from May through August")

    # A: map
    map_plot = (70, 60, 1445, 1840)
    lon_domain = (-124.7, -113.9)
    lat_domain = (32.1, 42.2)
    map_w = map_plot[2] - map_plot[0]
    map_h = map_plot[3] - map_plot[1]
    lon_scale = math.cos(math.radians(37))
    x_span = (lon_domain[1] - lon_domain[0]) * lon_scale
    y_span = lat_domain[1] - lat_domain[0]
    if x_span / y_span > map_w / map_h:
        used_h = map_w * y_span / x_span
        ypad = (map_h - used_h) / 2
        projected = (map_plot[0], map_plot[1] + ypad, map_plot[2], map_plot[3] - ypad)
    else:
        used_w = map_h * x_span / y_span
        xpad = (map_w - used_w) / 2
        projected = (map_plot[0] + xpad, map_plot[1], map_plot[2] - xpad, map_plot[3])

    def project(longitude, latitude):
        return (
            lerp(longitude, lon_domain, (projected[0], projected[2])),
            lerp(latitude, lat_domain, (projected[3], projected[1])),
        )

    county_data = json.loads(COUNTY_GEOJSON.read_text(encoding="utf-8"))
    for feature in county_data["features"]:
        for ring in iter_geojson_rings(feature["geometry"]):
            points = [project(coord[0], coord[1]) for coord in ring]
            if len(points) > 1:
                draw.line(points, fill="#D1D5DB", width=1)
    for wid in waterbodies["wid"].astype(int):
        lon, lat = polygon_centroid(geometry_index[wid])
        px, py = project(lon, lat)
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), outline=GREEN, width=2)
    valid_events = fhabs.dropna(subset=["latitude", "longitude"])
    for row in valid_events.itertuples():
        if lon_domain[0] <= row.longitude <= lon_domain[1] and lat_domain[0] <= row.latitude <= lat_domain[1]:
            px, py = project(row.longitude, row.latitude)
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=ORANGE)
    matched_stations = stations[stations["wid"].notna()]
    for row in matched_stations.itertuples():
        px, py = project(row.LongitudeMeasure, row.LatitudeMeasure)
        draw.polygon([(px, py - 4), (px + 4, py + 4), (px - 4, py + 4)], fill=PURPLE)
    legend_items = [
        (ORANGE, "FHABS event locations", "circle"),
        (GREEN, "SFEI satellite waterbodies", "ring"),
        (PURPLE, "WQP stations inside satellite polygons", "triangle"),
    ]
    lx, ly = 105, 1850
    for color, label, shape in legend_items:
        if shape == "circle":
            draw.ellipse((lx, ly - 6, lx + 12, ly + 6), fill=color)
        elif shape == "ring":
            draw.ellipse((lx, ly - 6, lx + 12, ly + 6), outline=color, width=3)
        else:
            draw.polygon([(lx + 6, ly - 7), (lx + 13, ly + 6), (lx - 1, ly + 6)], fill=color)
        draw.text((lx + 22, ly), label, fill=BLACK, font=F_SMALL, anchor="lm")
        ly += 29

    # B: yearly counts
    annual = (
        fhabs.assign(year=fhabs["environmental_event_date"].dt.year)
        .query("year >= 2015")
        .groupby("year")
        .size()
        .rename("events")
        .reset_index()
    )
    annual.to_csv(DATADIR / "figure_1_annual_fhabs_events.csv", index=False)
    plot = (1590, 65, 2640, 870)
    ymax = math.ceil(annual["events"].max() / 100) * 100
    draw_axes(
        draw,
        plot,
        (annual["year"].min() - 0.5, annual["year"].max() + 0.5),
        (0, ymax),
        x_ticks=list(range(2015, 2027, 2)),
        y_ticks=list(range(0, ymax + 1, 100)),
        x_formatter=lambda x: str(int(x)),
        y_formatter=lambda y: str(int(y)),
        x_label="Environmental event year",
        y_label="Events",
    )
    bar_width = (plot[2] - plot[0]) / len(annual) * 0.68
    for row in annual.itertuples():
        px = lerp(row.year, (annual["year"].min() - 0.5, annual["year"].max() + 0.5), (plot[0], plot[2]))
        py = lerp(row.events, (0, ymax), (plot[3], plot[1]))
        color = MIDGRAY if row.year == 2026 else BLUE
        draw.rectangle((px - bar_width / 2, py, px + bar_width / 2, plot[3]), fill=color)
    draw.text((2625, 77), "2026 is partial", fill=GRAY, font=F_NOTE, anchor="ra")

    # C: monthly counts
    monthly = (
        fhabs.assign(month=fhabs["environmental_event_date"].dt.month)
        .groupby("month")
        .size()
        .rename("events")
        .reset_index()
    )
    monthly.to_csv(DATADIR / "figure_1_monthly_fhabs_events.csv", index=False)
    plot = (1590, 1029, 2640, 1834)
    ymax = 450
    month_labels = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    draw_axes(
        draw,
        plot,
        (0.5, 12.5),
        (0, ymax),
        x_ticks=list(range(1, 13)),
        y_ticks=[0, 100, 200, 300, 400],
        x_formatter=lambda x: month_labels[int(x) - 1],
        y_formatter=lambda y: str(int(y)),
        x_label="Month",
        y_label="Events",
    )
    bar_width = (plot[2] - plot[0]) / 12 * 0.68
    for row in monthly.itertuples():
        px = lerp(row.month, (0.5, 12.5), (plot[0], plot[2]))
        py = lerp(row.events, (0, ymax), (plot[3], plot[1]))
        color = ORANGE if 5 <= row.month <= 8 else MIDGRAY
        draw.rectangle((px - bar_width / 2, py, px + bar_width / 2, plot[3]), fill=color)

    save_figure(image, "figure_1_monitoring_landscape")


def log_transform(value: float) -> float:
    return math.log10(max(0.0, float(value)) + 1.0)


def scatter_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    label: str,
    analyte: str,
    frame: pd.DataFrame,
    summary_row: pd.Series,
) -> None:
    panel(draw, box, label, f"{ANALYTE_LABELS[analyte]}: n={len(frame)}, ρ={summary_row['all_central_spearman_rho']:.2f}")
    x0, y0, x1, y1 = box
    plot = (x0 + 90, y0 + 50, x1 - 20, y1 - 82)
    values = frame[["field_median", "satellite_mean"]].dropna().copy()
    values["x"] = values["field_median"].map(log_transform)
    values["y"] = values["satellite_mean"].map(log_transform)
    x_domain = (max(0, values["x"].min() - 0.08), values["x"].max() + 0.08)
    y_domain = (max(0, values["y"].min() - 0.08), values["y"].max() + 0.08)
    candidate_values = [0, 1, 10, 100, 1000, 10000, 100000, 1000000]
    x_ticks = [log_transform(value) for value in candidate_values if x_domain[0] <= log_transform(value) <= x_domain[1]]
    y_ticks = [log_transform(value) for value in candidate_values if y_domain[0] <= log_transform(value) <= y_domain[1]]
    formatter = lambda v: f"{max(0, 10**v - 1):.0f}"
    y_label = "Satellite chlorophyll (µg/L)" if analyte == "chlorophyll_a" else "Satellite cyanobacteria index"
    draw_axes(
        draw,
        plot,
        x_domain,
        y_domain,
        x_ticks=x_ticks,
        y_ticks=y_ticks,
        x_formatter=formatter,
        y_formatter=formatter,
        x_label=f"Field {ANALYTE_LABELS[analyte].lower()} (µg/L; log scale)",
        y_label=f"{y_label}; log scale",
        y_label_vertical=True,
    )
    for row in frame.itertuples():
        px = lerp(log_transform(row.field_median), x_domain, (plot[0], plot[2]))
        py = lerp(log_transform(row.satellite_mean), y_domain, (plot[3], plot[1]))
        color = BLUE if row.name == "Clear Lake" else ORANGE
        radius = 4 if row.name == "Clear Lake" else 6
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=color)
    # Quantile-bin median trend.
    values = frame[["field_median", "satellite_mean"]].dropna().copy()
    try:
        values["bin"] = pd.qcut(values["field_median"], q=min(8, values["field_median"].nunique()), duplicates="drop")
        trend = values.groupby("bin", observed=True).agg(x=("field_median", "median"), y=("satellite_mean", "median"))
        points = [
            (
                lerp(log_transform(row.x), x_domain, (plot[0], plot[2])),
                lerp(log_transform(row.y), y_domain, (plot[3], plot[1])),
            )
            for row in trend.itertuples()
        ]
        if len(points) > 1:
            draw.line(points, fill=BLACK, width=4)
    except ValueError:
        pass


def figure_2(matches: pd.DataFrame, summary: pd.DataFrame) -> None:
    image, draw = new_figure()
    boxes = [
        (15, 42, 899, 935),
        (907, 42, 1792, 935),
        (1800, 42, 2685, 935),
        (15, 943, 2685, 1935),
    ]
    analytes = ["chlorophyll_a", "phycocyanin", "microcystin"]
    for i, analyte in enumerate(analytes):
        frame = matches[
            matches["analyte"].eq(analyte) & matches["exact_day_satellite_available"]
        ].copy()
        row = summary[summary["analyte"].eq(analyte)].iloc[0]
        scatter_panel(draw, boxes[i], chr(65 + i), analyte, frame, row)
    panel(draw, boxes[3], "D", "Correlation sensitivity to Clear Lake concentration")
    plot = (285, 993, 2560, 1815)
    x_domain = (-0.30, 1.02)
    y_domain = (-0.5, 2.5)
    draw_axes(
        draw,
        plot,
        x_domain,
        y_domain,
        x_ticks=[-0.25, 0, 0.25, 0.5, 0.75, 1.0],
        y_ticks=[0, 1, 2],
        x_formatter=lambda x: f"{x:.2f}",
        y_formatter=lambda y: ANALYTE_LABELS[analytes[int(y)]] if int(y) in range(3) else "",
        x_label="Spearman correlation (bootstrap 95% interval)",
        y_label="",
    )
    draw.line(
        (
            lerp(0, x_domain, (plot[0], plot[2])),
            plot[1],
            lerp(0, x_domain, (plot[0], plot[2])),
            plot[3],
        ),
        fill=MIDGRAY,
        width=3,
    )
    subsets = [
        ("all", "All matched waterbodies", NAVY, "circle"),
        ("clear_lake", "Clear Lake", BLUE, "square"),
        ("excluding_clear_lake", "Other waterbodies", ORANGE, "triangle"),
    ]
    forest_rows = []
    for i, analyte in enumerate(analytes):
        row = summary[summary["analyte"].eq(analyte)].iloc[0]
        for j, (prefix, subset_label, color, shape) in enumerate(subsets):
            estimate = row[f"{prefix}_central_spearman_rho"]
            low = row[f"{prefix}_central_bootstrap_ci_low"]
            high = row[f"{prefix}_central_bootstrap_ci_high"]
            n = int(row[f"{prefix}_central_n"])
            forest_rows.append(
                {"analyte": analyte, "subset": subset_label, "n": n, "rho": estimate, "ci_low": low, "ci_high": high}
            )
            py = lerp(i + (j - 1) * 0.2, y_domain, (plot[3], plot[1]))
            if not pd.isna(low):
                xlow = lerp(low, x_domain, (plot[0], plot[2]))
                xhigh = lerp(high, x_domain, (plot[0], plot[2]))
                draw.line((xlow, py, xhigh, py), fill=color, width=5)
                draw.line((xlow, py - 9, xlow, py + 9), fill=color, width=3)
                draw.line((xhigh, py - 9, xhigh, py + 9), fill=color, width=3)
            if not pd.isna(estimate):
                px = lerp(estimate, x_domain, (plot[0], plot[2]))
                if shape == "circle":
                    draw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=color)
                elif shape == "square":
                    draw.rectangle((px - 9, py - 9, px + 9, py + 9), fill=color)
                else:
                    draw.polygon([(px, py - 11), (px + 11, py + 9), (px - 11, py + 9)], fill=color)
    pd.DataFrame(forest_rows).to_csv(DATADIR / "figure_2_correlation_sensitivity.csv", index=False)
    matches[
        matches["analyte"].isin(analytes) & matches["exact_day_satellite_available"]
    ].to_csv(DATADIR / "figure_2_scatter_points.csv", index=False)
    lx = 625
    for _, label, color, shape in subsets:
        if shape == "circle":
            draw.ellipse((lx, 1890, lx + 18, 1908), fill=color)
        elif shape == "square":
            draw.rectangle((lx, 1890, lx + 18, 1908), fill=color)
        else:
            draw.polygon([(lx + 9, 1888), (lx + 19, 1908), (lx - 1, 1908)], fill=color)
        draw.text((lx + 28, 1899), label, fill=BLACK, font=F_SMALL, anchor="lm")
        lx += 560
    draw.ellipse((1990, 10, 2006, 26), fill=BLUE)
    draw.text((2015, 18), "Clear Lake", fill=BLACK, font=F_SMALL, anchor="lm")
    draw.ellipse((2185, 10, 2201, 26), fill=ORANGE)
    draw.text((2210, 18), "Other waterbodies", fill=BLACK, font=F_SMALL, anchor="lm")
    draw.line((2425, 18, 2470, 18), fill=BLACK, width=4)
    draw.text((2480, 18), "Grouped medians", fill=BLACK, font=F_SMALL, anchor="lm")
    save_figure(image, "figure_2_field_satellite_validation")


def draw_iqr_trajectory(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    label: str,
    analyte: str,
    metrics: pd.DataFrame,
) -> None:
    panel(draw, box, label, ANALYTE_LABELS[analyte])
    x0, y0, x1, y1 = box
    plot = (x0 + 90, y0 + 50, x1 - 20, y1 - 82)
    x_domain = (-28, 7)
    y_domain = (0, 1)
    leads = metrics["lead_days"].tolist()
    draw_axes(
        draw,
        plot,
        x_domain,
        y_domain,
        x_ticks=leads,
        y_ticks=[0, 0.25, 0.5, 0.75, 1.0],
        x_formatter=lambda x: str(int(x)),
        y_formatter=lambda y: f"{y:.2f}",
        x_label="",
        y_label="Satellite seasonal percentile",
    )
    draw.line(
        (
            lerp(0, x_domain, (plot[0], plot[2])),
            plot[1],
            lerp(0, x_domain, (plot[0], plot[2])),
            plot[3],
        ),
        fill=MIDGRAY,
        width=3,
    )
    series = [
        ("high", "Upper-quartile field concentration", ANALYTE_COLORS[analyte]),
        ("lower", "Lower 75% of field concentrations", GRAY),
    ]
    for prefix, _, color in series:
        upper = []
        lower = []
        median = []
        for row in metrics.itertuples():
            px = lerp(row.lead_days, x_domain, (plot[0], plot[2]))
            upper.append((px, lerp(getattr(row, f"{prefix}_q75_satellite_percentile"), y_domain, (plot[3], plot[1]))))
            lower.append((px, lerp(getattr(row, f"{prefix}_q25_satellite_percentile"), y_domain, (plot[3], plot[1]))))
            median.append((px, lerp(getattr(row, f"{prefix}_median_satellite_percentile"), y_domain, (plot[3], plot[1]))))
        shade = Image.new("RGBA", (WIDTH, HEIGHT), (255, 255, 255, 0))
        shade_draw = ImageDraw.Draw(shade)
        fill_color = (0, 114, 178, 38) if color == BLUE else (0, 158, 115, 38) if color == GREEN else (213, 94, 0, 38) if color == ORANGE else (107, 114, 128, 28)
        shade_draw.polygon(upper + list(reversed(lower)), fill=fill_color)
        image = draw._image
        image.paste(shade, (0, 0), shade)
        draw.line(median, fill=color, width=5)
        for px, py in median:
            draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=color)
    draw.line((x0 + 130, y1 - 27, x0 + 185, y1 - 27), fill=ANALYTE_COLORS[analyte], width=5)
    draw.text((x0 + 195, y1 - 27), "Upper quartile", fill=BLACK, font=F_NOTE, anchor="lm")
    draw.line((x0 + 425, y1 - 27, x0 + 480, y1 - 27), fill=GRAY, width=5)
    draw.text((x0 + 490, y1 - 27), "Lower 75%", fill=BLACK, font=F_NOTE, anchor="lm")


def figure_3(lead_metrics: pd.DataFrame) -> None:
    image, draw = new_figure()
    boxes = [
        (15, 15, 2685, 670),
        (15, 678, 899, 1935),
        (907, 678, 1792, 1935),
        (1800, 678, 2685, 1935),
    ]
    panel(draw, boxes[0], "A", "Clear Lake discrimination after seasonal normalization")
    plot = (195, 65, 2560, 555)
    x_domain = (-28, 7)
    y_domain = (0.35, 1.0)
    leads = [-28, -21, -14, -7, 0, 7]
    draw_axes(
        draw,
        plot,
        x_domain,
        y_domain,
        x_ticks=leads,
        y_ticks=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        x_formatter=lambda x: str(int(x)),
        y_formatter=lambda y: f"{y:.1f}",
        x_label="Days relative to field sample",
        y_label="AUC: upper-quartile field concentration vs lower 75%",
    )
    random_y = lerp(0.5, y_domain, (plot[3], plot[1]))
    draw.line((plot[0], random_y, plot[2], random_y), fill=MIDGRAY, width=3)
    draw.text((plot[2] - 5, random_y - 8), "No discrimination", fill=GRAY, font=F_NOTE, anchor="rs")
    for analyte in ANALYTE_LABELS:
        frame = lead_metrics[lead_metrics["analyte"].eq(analyte)].sort_values("lead_days")
        points = []
        for row in frame.itertuples():
            px = lerp(row.lead_days, x_domain, (plot[0], plot[2]))
            py = lerp(row.auc, y_domain, (plot[3], plot[1]))
            ylow = lerp(row.bootstrap_ci_low, y_domain, (plot[3], plot[1]))
            yhigh = lerp(row.bootstrap_ci_high, y_domain, (plot[3], plot[1]))
            draw.line((px, ylow, px, yhigh), fill=ANALYTE_COLORS[analyte], width=3)
            draw.line((px - 7, ylow, px + 7, ylow), fill=ANALYTE_COLORS[analyte], width=2)
            draw.line((px - 7, yhigh, px + 7, yhigh), fill=ANALYTE_COLORS[analyte], width=2)
            points.append((px, py))
        draw.line(points, fill=ANALYTE_COLORS[analyte], width=5)
        for px, py in points:
            draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=ANALYTE_COLORS[analyte])
    lx = 680
    for analyte in ANALYTE_LABELS:
        draw.line((lx, 642, lx + 45, 642), fill=ANALYTE_COLORS[analyte], width=5)
        draw.text((lx + 55, 642), ANALYTE_LABELS[analyte], fill=BLACK, font=F_SMALL, anchor="lm")
        lx += 520
    for i, analyte in enumerate(ANALYTE_LABELS):
        frame = lead_metrics[lead_metrics["analyte"].eq(analyte)].sort_values("lead_days")
        draw_iqr_trajectory(draw, boxes[i + 1], chr(66 + i), analyte, frame)
    lead_metrics.to_csv(DATADIR / "figure_3_clear_lake_lead_time_metrics.csv", index=False)
    save_figure(image, "figure_3_lead_time_signal")


def clear_lake_map(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    polygons: list[dict[str, object]],
    stations: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    panel(draw, box, "A", "Clear Lake monitoring locations")
    x0, y0, x1, y1 = box
    all_points = [point for polygon in polygons for point in polygon["outer"]]
    west, east = min(p[0] for p in all_points), max(p[0] for p in all_points)
    south, north = min(p[1] for p in all_points), max(p[1] for p in all_points)
    lon_pad, lat_pad = (east - west) * 0.08, (north - south) * 0.08
    lon_domain = (west - lon_pad, east + lon_pad)
    lat_domain = (south - lat_pad, north + lat_pad)
    plot = (x0 + 50, y0 + 50, x1 - 20, y1 - 72)

    def project(lon, lat):
        return (
            lerp(lon, lon_domain, (plot[0], plot[2])),
            lerp(lat, lat_domain, (plot[3], plot[1])),
        )

    for polygon in polygons:
        points = [project(lon, lat) for lon, lat in polygon["outer"]]
        draw.polygon(points, fill="#DCEFF7", outline=BLUE)
        draw.line(points, fill=BLUE, width=3)
    clear_stations = stations[stations["satellite_waterbody_name"].eq("Clear Lake")]
    for row in clear_stations.itertuples():
        px, py = project(row.LongitudeMeasure, row.LatitudeMeasure)
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=PURPLE, outline=WHITE, width=1)
    named_events = events[events["canonical_waterbody_name"].eq("Clear Lake")].dropna(subset=["longitude", "latitude"]).copy()
    named_events["inside_satellite_polygon"] = named_events.apply(
        lambda row: any(point_in_polygon(row["longitude"], row["latitude"], p) for p in polygons),
        axis=1,
    )
    for row in named_events[named_events["inside_satellite_polygon"]].itertuples():
        px, py = project(row.longitude, row.latitude)
        draw.polygon([(px, py - 7), (px + 7, py), (px, py + 7), (px - 7, py)], fill=ORANGE)
    draw.ellipse((x0 + 120, y1 - 57, x0 + 136, y1 - 41), fill=PURPLE)
    draw.text((x0 + 146, y1 - 49), f"{len(clear_stations)} WQP stations", fill=BLACK, font=F_SMALL, anchor="lm")
    draw.polygon([(x0 + 440, y1 - 58), (x0 + 449, y1 - 49), (x0 + 440, y1 - 40), (x0 + 431, y1 - 49)], fill=ORANGE)
    draw.text(
        (x0 + 460, y1 - 49),
        f"{named_events['inside_satellite_polygon'].sum()} FHABS events inside polygon",
        fill=BLACK,
        font=F_SMALL,
        anchor="lm",
    )
    return named_events


def clear_lake_time_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    label: str,
    field_label: str,
    satellite_2021: pd.DataFrame,
    field: pd.DataFrame,
    color: str,
) -> None:
    panel(draw, box, label)
    x0, y0, x1, y1 = box
    plot = (x0 + 90, y0 + 50, x1 - 20, y1 - 82)
    start, end = pd.Timestamp("2021-01-01"), pd.Timestamp("2021-12-31")
    x_domain = (0, (end - start).days)
    y_domain = (0, 1)
    month_starts = pd.date_range(start, end, freq="MS")
    month_days = [(date - start).days for date in month_starts]
    month_names = [date.strftime("%b")[0] for date in month_starts]
    formatter = lambda value: month_names[month_days.index(int(value))] if int(value) in month_days else ""
    draw_axes(
        draw,
        plot,
        x_domain,
        y_domain,
        x_ticks=month_days,
        y_ticks=[0, 0.25, 0.5, 0.75, 1.0],
        x_formatter=formatter,
        y_formatter=lambda y: f"{y:.2f}",
        x_label="",
        y_label="Within-season percentile",
    )
    line_points = []
    for row in satellite_2021.dropna(subset=["satellite_percentile"]).itertuples():
        px = lerp((row.date - start).days, x_domain, (plot[0], plot[2]))
        py = lerp(row.satellite_percentile, y_domain, (plot[3], plot[1]))
        line_points.append((px, py))
    if len(line_points) > 1:
        draw.line(line_points, fill=BLUE, width=3)
    for row in field.itertuples():
        px = lerp((row.date - start).days, x_domain, (plot[0], plot[2]))
        py = lerp(row.field_percentile, y_domain, (plot[3], plot[1]))
        draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=color, outline=WHITE, width=2)
    draw.line((x0 + 125, y1 - 27, x0 + 180, y1 - 27), fill=BLUE, width=4)
    draw.text((x0 + 190, y1 - 27), "Satellite cyanobacteria", fill=BLACK, font=F_NOTE, anchor="lm")
    draw.ellipse((x0 + 485, y1 - 35, x0 + 501, y1 - 19), fill=color)
    draw.text((x0 + 511, y1 - 27), field_label, fill=BLACK, font=F_NOTE, anchor="lm")


def workflow_panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    panel(draw, box, "D", "Proof-of-concept test separates screening from safety")
    x0, y0, x1, y1 = box
    top = y0 + 50
    card_h = 210
    cards = [
        (x0 + 95, "1. Satellite", "Broad-area screening", "SFEI composite or Sentinel-2 pixels", BLUE),
        (x0 + 955, "2. Crazyflie AI Deck", "Fine-scale local imaging", "Autonomous image features over the surface", GREEN),
        (x0 + 1815, "3. Field sample", "Ground-truth measurement", "Pigments, organisms, and cyanotoxins", ORANGE),
    ]
    card_w = 680
    for left, heading, role, detail, color in cards:
        draw.rounded_rectangle((left, top, left + card_w, top + card_h), radius=18, outline=color, width=4, fill=PALE)
        draw.text((left + 22, top + 24), heading, fill=color, font=F_BIG, anchor="la")
        draw.text((left + 22, top + 78), role, fill=BLACK, font=F_SUBTITLE, anchor="la")
        wrapped_text(draw, (left + 22, top + 124), detail, 34, fill=GRAY, text_font=F_SMALL)
    for left in [x0 + 810, x0 + 1670]:
        cy = top + card_h / 2
        draw.line((left, cy, left + 65, cy), fill=NAVY, width=5)
        draw.polygon([(left + 65, cy), (left + 48, cy - 11), (left + 48, cy + 11)], fill=NAVY)
    output_top = top + 285
    draw.rounded_rectangle((x0 + 230, output_top, x0 + 1230, output_top + 170), radius=16, outline=GREEN, width=4, fill="#ECF8F3")
    draw.text((x0 + 730, output_top + 40), "Bloom-screening accuracy", fill=GREEN, font=F_BIG, anchor="ma")
    draw.text((x0 + 730, output_top + 105), "Drone and satellite images compared with field pigments", fill=BLACK, font=F_SMALL, anchor="ma")
    draw.rounded_rectangle((x0 + 1410, output_top, x0 + 2410, output_top + 170), radius=16, outline=ORANGE, width=4, fill="#FFF4EC")
    draw.text((x0 + 1910, output_top + 40), "Toxin safety", fill=ORANGE, font=F_BIG, anchor="ma")
    draw.text((x0 + 1910, output_top + 105), "Laboratory toxin measurement remains required", fill=BLACK, font=F_SMALL, anchor="ma")
    draw.line((x0 + 1295, top + card_h, x0 + 730, output_top), fill=GREEN, width=4)
    draw.line((x0 + 2155, top + card_h, x0 + 1910, output_top), fill=ORANGE, width=4)


def figure_4(
    fhabs: pd.DataFrame,
    stations: pd.DataFrame,
    matches: pd.DataFrame,
    clear_lake_polygons: list[dict[str, object]],
    cyano_clear: pd.DataFrame,
) -> None:
    image, draw = new_figure()
    boxes = [
        (15, 15, 1200, 1935),
        (1208, 15, 2685, 971),
        (1208, 979, 2685, 1935),
    ]
    named_events = clear_lake_map(draw, boxes[0], clear_lake_polygons, stations, fhabs)

    # 2021 satellite seasonal percentile.
    cyano_2021 = cyano_clear[cyano_clear["date"].dt.year.eq(2021)].copy()
    cyano_2021["satellite_percentile"] = cyano_2021.apply(
        lambda row: seasonal_percentile(row["date"], row["mean"], cyano_clear), axis=1
    )
    field_frames = {}
    for analyte in ["phycocyanin", "microcystin"]:
        all_field = matches[
            matches["analyte"].eq(analyte) & matches["name"].eq("Clear Lake")
        ][["date", "field_median"]].copy()
        all_field["field_percentile"] = all_field["field_median"].rank(pct=True, method="average")
        field_frames[analyte] = all_field[all_field["date"].dt.year.eq(2021)]
    clear_lake_time_panel(
        draw,
        boxes[1],
        "B",
        "Field phycocyanin",
        cyano_2021,
        field_frames["phycocyanin"],
        GREEN,
    )
    clear_lake_time_panel(
        draw,
        boxes[2],
        "C",
        "Field microcystin",
        cyano_2021,
        field_frames["microcystin"],
        ORANGE,
    )
    named_events.to_csv(DATADIR / "figure_4_clear_lake_fhabs_events.csv", index=False)
    stations[stations["satellite_waterbody_name"].eq("Clear Lake")].to_csv(
        DATADIR / "figure_4_clear_lake_wqp_stations.csv", index=False
    )
    cyano_2021.to_csv(DATADIR / "figure_4_clear_lake_2021_satellite.csv", index=False)
    for analyte, frame in field_frames.items():
        frame.to_csv(DATADIR / f"figure_4_clear_lake_2021_{analyte}.csv", index=False)
    save_figure(image, "figure_4_clear_lake_drone_design")


def write_captions_and_story(
    summary: pd.DataFrame,
    lead_metrics: pd.DataFrame,
    stations: pd.DataFrame,
    clear_events_inside: int,
) -> None:
    summary_rows = summary.set_index("analyte")
    lead_at_minus7 = lead_metrics[lead_metrics["lead_days"].eq(-7)].set_index("analyte")
    captions = r"""\textbf{Figure 1. California algal-bloom records and their timing.}
(A) Locations of reported bloom events, satellite-monitored waterbodies, and field-monitoring stations. (B) Number of reported events by year; 2026 is incomplete. (C) Reports were most common from May through August.

\textbf{Figure 2. Field measurements compared with satellite observations.}
(A--C) Chlorophyll-a, phycocyanin, and microcystin measurements are compared with the satellite value for the same waterbody and sampling date. The satellite value comes from the rolling 7-day maximum ending on that date. The black curve summarizes the overall pattern: field measurements are divided into eight roughly equal-sized groups from low to high concentration, and the curve connects the median field and satellite values in each group. It is not a fitted or predictive model. (D) The satellite data agreed more closely with chlorophyll-a and phycocyanin than with microcystin. Points and intervals show Spearman correlations and 95\% bootstrap intervals.

\textbf{Figure 3. Satellite patterns before the highest 25\% of field measurements at Clear Lake.}
For each water-quality measure, field measurements were divided into the highest 25\% and the remaining 75\%. These groups are based only on the Clear Lake data and are not official safety limits. (A) A value of 0.5 means that the satellite could not distinguish the two groups better than chance. Seven days before field sampling, the satellite distinguished the groups best for phycocyanin (0.82), followed by microcystin (0.66) and chlorophyll-a (0.57). (B--D) Colored lines show satellite values around dates in the highest 25\%; gray lines show values around the remaining dates. Negative days occur before field sampling, and the shaded areas show the middle half of the observations.

\textbf{Figure 4. Satellite and field measurements at Clear Lake.}
(A) Locations of field-monitoring stations and reported bloom events within the Clear Lake satellite boundary. (B) Satellite cyanobacteria and field phycocyanin measurements during 2021. (C) Satellite cyanobacteria and field microcystin measurements during 2021. Values are shown on a scale from 0 to 1. A value near 1 means that the measurement was high compared with other measurements of the same type and season. This scale helps compare timing, but it does not mean that the satellite and field measurements are equivalent.
"""
    (OUTDIR / "paper_figure_captions.tex").write_text(captions, encoding="utf-8")

    story = f"""# Recommended paper story and key results

## Central argument

The paper should not claim that an imaging drone directly detects cyanotoxins. The evidence supports a more defensible and interesting argument: satellite and drone images can screen for bloom-related pigments, but toxicity still requires laboratory measurement. The Crazyflie AI Deck is valuable because it can examine shoreline or localized features at a much finer scale than a whole-waterbody satellite summary.

## Results sequence

1. **Monitoring coverage is broad but uneven.** The FHABS event table contains 2,220 events, while the WQP queries contain thousands of laboratory and field results. Only {int(stations['wid'].notna().sum())} of {len(stations)} unique WQP stations fall strictly inside an SFEI satellite polygon.
2. **Satellite products correspond to bloom pigments.** After aligning field samples with the rolling 7-day satellite maximum ending on the same date, Spearman correlations were {summary_rows.loc['chlorophyll_a', 'all_central_spearman_rho']:.2f} for chlorophyll-a (n={int(summary_rows.loc['chlorophyll_a', 'all_central_n'])}) and {summary_rows.loc['phycocyanin', 'all_central_spearman_rho']:.2f} for phycocyanin (n={int(summary_rows.loc['phycocyanin', 'all_central_n'])}).
3. **The toxin relationship is weaker.** The microcystin correlation was {summary_rows.loc['microcystin', 'all_central_spearman_rho']:.2f} (n={int(summary_rows.loc['microcystin', 'all_central_n'])}). This supports treating image-derived products as bloom screens rather than toxin measurements.
4. **A signal is present before some high field dates.** At Clear Lake, the seasonally normalized satellite AUC seven days before field sampling was {lead_at_minus7.loc['phycocyanin', 'auc']:.2f} for high phycocyanin, {lead_at_minus7.loc['microcystin', 'auc']:.2f} for high microcystin, and {lead_at_minus7.loc['chlorophyll_a', 'auc']:.2f} for high chlorophyll-a. This is a lead-time association, not proof of initial bloom detection.
5. **Clear Lake is the strongest benchmark site.** The available field--satellite comparisons are concentrated there, and {clear_events_inside} named FHABS events fall inside its satellite polygon. A proof-of-concept flight at another lake would need new same-day field sampling.

## Suggested paper claim

> A low-cost autonomous drone could complement satellites by providing fine-scale bloom imagery at locations and times where statewide validation is sparse. Its performance should be evaluated against field pigments for bloom screening, while laboratory toxin measurements remain necessary for public-health decisions.

## Claims to avoid

- Do not call an FHABS advisory laboratory confirmation.
- Do not interpret case status as bloom severity.
- Do not claim that the lead-time analysis identifies the first day of a bloom.
- Do not claim statewide satellite accuracy because most exact-date comparisons come from Clear Lake.
- Do not claim drone accuracy until flight images are scored against matched satellite pixels and field samples.
"""
    (OUTDIR / "paper_story_and_results.md").write_text(story, encoding="utf-8")


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    DATADIR.mkdir(parents=True, exist_ok=True)

    fhabs = pd.read_csv(FHABS_FILE, parse_dates=["environmental_event_date"], low_memory=False)
    matches = pd.read_csv(MATCH_FILE, parse_dates=["date"], low_memory=False)
    summary = pd.read_csv(SUMMARY_FILE, low_memory=False)
    stations = pd.read_csv(STATION_FILE, low_memory=False)
    waterbodies = pd.read_csv(WATERBODY_FILE)

    geometry_index = {
        int(wid): parse_kml(KML_DIR / f"waterbody_{int(wid):03d}.kml")
        for wid in waterbodies["wid"]
    }
    cyano = pd.read_csv(
        CYANO_FILE,
        usecols=["waterbody_id", "date", "mean", "perc90", "pixel_count"],
        parse_dates=["date"],
        low_memory=False,
    ).rename(columns={"waterbody_id": "wid"})
    chlorophyll = pd.read_csv(
        CHLOROPHYLL_FILE,
        usecols=["waterbody_id", "date", "mean", "perc90", "pixel_count"],
        parse_dates=["date"],
        low_memory=False,
    ).rename(columns={"waterbody_id": "wid"})
    cyano_clear = cyano[cyano["wid"].eq(33)].copy()
    chlorophyll_clear = chlorophyll[chlorophyll["wid"].eq(33)].copy()
    satellite_by_analyte = {
        "chlorophyll_a": chlorophyll_clear,
        "phycocyanin": cyano_clear,
        "microcystin": cyano_clear,
    }

    lead_metrics, lead_detail = lead_time_analysis(matches, satellite_by_analyte)
    lead_metrics.to_csv(DATADIR / "lead_time_metrics_full.csv", index=False)
    lead_detail.to_csv(DATADIR / "lead_time_observations_full.csv", index=False)

    figure_1(fhabs, stations, summary, waterbodies, geometry_index)
    figure_2(matches, summary)
    figure_3(lead_metrics)
    figure_4(fhabs, stations, matches, geometry_index[33], cyano_clear)

    clear_named = fhabs[fhabs["canonical_waterbody_name"].eq("Clear Lake")].dropna(
        subset=["longitude", "latitude"]
    )
    clear_events_inside = int(
        clear_named.apply(
            lambda row: any(
                point_in_polygon(row["longitude"], row["latitude"], polygon)
                for polygon in geometry_index[33]
            ),
            axis=1,
        ).sum()
    )
    write_captions_and_story(summary, lead_metrics, stations, clear_events_inside)
    print(f"Wrote four paper figures and supporting files to {OUTDIR}")


if __name__ == "__main__":
    main()
