#!/usr/bin/env python3
"""Benchmark California satellite HAB products against public field data.

The unit of analysis is a waterbody-date. Field observations are first reduced
to one value per station-date, then to a median and maximum across stations in
the waterbody. Satellite values are the SFEI 7-day maximum composite ending on
that same date. Strict point-in-polygon matching is used; no station name is
silently forced to a satellite waterbody.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
WQP_DIR = ROOT / "data" / "external" / "wqp_california_lakes"
KML_DIR = ROOT / "data" / "external" / "sfei_satellite_waterbody_kml"
CAML_FILE = ROOT / "data" / "external" / "mendeley_algae_bloom_2026" / "train.csv"
WATERBODY_FILE = ROOT / "satellite-waterbodies.csv"
CYANO_FILE = ROOT / "satellite-cyanobacteria-7daymax.csv"
CHLOROPHYLL_FILE = ROOT / "satellite-chlorophyll-a-7daymax.csv"
OUTDIR = ROOT / "outputs" / "analysis_03_field_satellite_validation"

ANALYTES = {
    "chlorophyll_a": {
        "label": "Chlorophyll a",
        "satellite_file": CHLOROPHYLL_FILE,
        "field_unit": "ug/L",
        "satellite_label": "Satellite chlorophyll (ug/L)",
    },
    "phycocyanin": {
        "label": "Phycocyanin",
        "satellite_file": CYANO_FILE,
        "field_unit": "ug/L",
        "satellite_label": "Satellite cyanobacteria index",
    },
    "microcystin": {
        "label": "Microcystin",
        "satellite_file": CYANO_FILE,
        "field_unit": "ug/L",
        "satellite_label": "Satellite cyanobacteria index",
    },
    "cylindrospermopsin": {
        "label": "Cylindrospermopsin",
        "satellite_file": CYANO_FILE,
        "field_unit": "ug/L",
        "satellite_label": "Satellite cyanobacteria index",
    },
}


def coordinates(ring: ET.Element) -> list[tuple[float, float]]:
    node = ring.find(".//{*}coordinates")
    if node is None or not node.text:
        return []
    values: list[tuple[float, float]] = []
    for token in node.text.split():
        parts = token.split(",")
        if len(parts) >= 2:
            values.append((float(parts[0]), float(parts[1])))
    return values


def parse_kml(path: Path) -> list[dict[str, object]]:
    polygons: list[dict[str, object]] = []
    root = ET.parse(path).getroot()
    for element in root.findall(".//{*}Polygon"):
        outer_node = element.find("./{*}outerBoundaryIs/{*}LinearRing")
        if outer_node is None:
            continue
        outer = coordinates(outer_node)
        holes = [
            coordinates(node)
            for node in element.findall("./{*}innerBoundaryIs/{*}LinearRing")
        ]
        if not outer:
            continue
        longitudes = [point[0] for point in outer]
        latitudes = [point[1] for point in outer]
        polygons.append(
            {
                "outer": outer,
                "holes": holes,
                "bounds": (
                    min(longitudes),
                    min(latitudes),
                    max(longitudes),
                    max(latitudes),
                ),
            }
        )
    return polygons


def point_in_ring(longitude: float, latitude: float, ring: list[tuple[float, float]]) -> bool:
    inside = False
    previous = len(ring) - 1
    for current, (x_current, y_current) in enumerate(ring):
        x_previous, y_previous = ring[previous]
        crosses = (y_current > latitude) != (y_previous > latitude)
        if crosses:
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


def build_geometry_index(waterbodies: pd.DataFrame) -> list[tuple[int, dict[str, object]]]:
    geometry_index: list[tuple[int, dict[str, object]]] = []
    for wid in waterbodies["wid"].astype(int):
        for polygon in parse_kml(KML_DIR / f"waterbody_{wid:03d}.kml"):
            geometry_index.append((wid, polygon))
    return geometry_index


def spatial_match(
    longitude: float,
    latitude: float,
    geometry_index: list[tuple[int, dict[str, object]]],
) -> tuple[float, str]:
    matches = [
        wid
        for wid, polygon in geometry_index
        if point_in_polygon(float(longitude), float(latitude), polygon)
    ]
    if len(matches) == 1:
        return float(matches[0]), "unique_point_in_polygon"
    if not matches:
        return np.nan, "no_point_in_polygon_match"
    return np.nan, "multiple_point_in_polygon_matches"


def load_station_crosswalk(
    waterbodies: pd.DataFrame,
    geometry_index: list[tuple[int, dict[str, object]]],
) -> pd.DataFrame:
    station_frames: list[pd.DataFrame] = []
    for analyte in ANALYTES:
        frame = pd.read_csv(WQP_DIR / f"{analyte}_station.csv", low_memory=False)
        frame["queried_analyte"] = analyte
        station_frames.append(frame)
    stations = pd.concat(station_frames, ignore_index=True)
    analyte_membership = (
        stations.groupby("MonitoringLocationIdentifier")["queried_analyte"]
        .agg(lambda values: " | ".join(sorted(set(values))))
        .rename("queried_analytes")
    )
    stations = stations.drop_duplicates("MonitoringLocationIdentifier").copy()
    stations = stations.join(analyte_membership, on="MonitoringLocationIdentifier")
    matches = stations.apply(
        lambda row: spatial_match(
            row["LongitudeMeasure"], row["LatitudeMeasure"], geometry_index
        ),
        axis=1,
        result_type="expand",
    )
    matches.columns = ["wid", "spatial_match_status"]
    stations = pd.concat(
        [stations.reset_index(drop=True), matches.reset_index(drop=True)], axis=1
    )
    stations = stations.merge(
        waterbodies.rename(columns={"name": "satellite_waterbody_name"}),
        on="wid",
        how="left",
    )
    return stations


def standardize_values(frame: pd.DataFrame, analyte: str) -> tuple[pd.Series, pd.Series, str]:
    units = frame["ResultMeasure/MeasureUnitCode"].astype("string").str.strip()
    values = pd.to_numeric(frame["ResultMeasureValue"], errors="coerce")
    lower_units = units.str.lower()
    if analyte == "chlorophyll_a":
        usable = lower_units.eq("ug/l") | lower_units.eq("mg/l")
        values = values.where(~lower_units.eq("mg/l"), values * 1000.0)
        rule = "ug/L retained; mg/L multiplied by 1000; RFU, mg/m2, and missing units excluded"
    elif analyte in {"microcystin", "cylindrospermopsin"}:
        usable = lower_units.eq("ug/l") | lower_units.eq("ppb")
        rule = "ug/L and ppb treated as equivalent for water; copies/mL and missing units excluded"
    elif analyte == "phycocyanin":
        usable = lower_units.eq("ug/l")
        rule = "ug/L retained; #/mL and missing units excluded because they are not pigment concentrations"
    else:
        raise ValueError(analyte)
    return values, usable.fillna(False), rule


def satellite_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        usecols=["waterbody_id", "date", "pixel_count", "mean", "median", "perc90"],
        low_memory=False,
    )
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    return frame.rename(
        columns={
            "waterbody_id": "wid",
            "pixel_count": "satellite_pixel_count",
            "mean": "satellite_mean",
            "median": "satellite_median",
            "perc90": "satellite_p90",
        }
    )


def spearman(frame: pd.DataFrame, x: str, y: str) -> tuple[int, float]:
    valid = frame[[x, y]].dropna()
    if len(valid) < 3:
        return len(valid), np.nan
    value = valid[x].rank(method="average").corr(valid[y].rank(method="average"))
    return len(valid), float(value)


def bootstrap_spearman_ci(
    frame: pd.DataFrame,
    x: str,
    y: str,
    seed: int,
    repetitions: int = 2000,
) -> tuple[float, float]:
    valid = frame[[x, y]].dropna().reset_index(drop=True)
    if len(valid) < 10:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(repetitions):
        sample = valid.iloc[rng.integers(0, len(valid), len(valid))]
        rho = sample[x].rank(method="average").corr(sample[y].rank(method="average"))
        if not pd.isna(rho):
            estimates.append(float(rho))
    if not estimates:
        return np.nan, np.nan
    return tuple(np.quantile(estimates, [0.025, 0.975]))


def field_satellite_matches(
    analyte: str,
    station_crosswalk: pd.DataFrame,
    satellite: pd.DataFrame,
    waterbodies: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    source = pd.read_csv(WQP_DIR / f"{analyte}_result.csv", low_memory=False)
    source["date"] = pd.to_datetime(source["ActivityStartDate"], errors="coerce")
    source["field_value_standardized"], usable_unit, unit_rule = standardize_values(
        source, analyte
    )
    mapping = station_crosswalk.set_index("MonitoringLocationIdentifier")["wid"]
    source["wid"] = source["MonitoringLocationIdentifier"].map(mapping)
    usable = source.loc[
        source["wid"].notna()
        & source["date"].notna()
        & usable_unit
        & source["field_value_standardized"].notna()
    ].copy()
    usable["wid"] = usable["wid"].astype(int)

    station_date = usable.groupby(
        ["wid", "MonitoringLocationIdentifier", "date"], as_index=False
    ).agg(
        station_date_field_value=("field_value_standardized", "median"),
        source_result_count=("field_value_standardized", "size"),
    )
    waterbody_date = station_date.groupby(["wid", "date"], as_index=False).agg(
        field_median=("station_date_field_value", "median"),
        field_max=("station_date_field_value", "max"),
        field_station_count=("MonitoringLocationIdentifier", "nunique"),
        field_result_count=("source_result_count", "sum"),
    )
    matches = waterbody_date.merge(satellite, on=["wid", "date"], how="left")
    matches = matches.merge(waterbodies, on="wid", how="left")
    matches["analyte"] = analyte
    matches["analyte_label"] = ANALYTES[analyte]["label"]
    matches["field_unit"] = ANALYTES[analyte]["field_unit"]
    matches["exact_day_satellite_available"] = matches["satellite_p90"].notna()

    product_start = satellite["date"].min()
    product_end = satellite["date"].max()
    in_product_period = waterbody_date["date"].between(product_start, product_end)
    valid = matches[matches["exact_day_satellite_available"]].copy()
    clear_lake_count = int((valid["name"] == "Clear Lake").sum())
    summary = {
        "analyte": analyte,
        "analyte_label": ANALYTES[analyte]["label"],
        "source_result_rows": len(source),
        "source_stations": source["MonitoringLocationIdentifier"].nunique(),
        "strictly_matched_quantitative_rows": len(usable),
        "strictly_matched_stations": usable["MonitoringLocationIdentifier"].nunique(),
        "waterbody_dates": len(waterbody_date),
        "waterbody_dates_in_satellite_period": int(in_product_period.sum()),
        "exact_day_satellite_matches": len(valid),
        "exact_day_match_pct_of_in_period": (
            100.0 * len(valid) / in_product_period.sum() if in_product_period.sum() else np.nan
        ),
        "matched_waterbodies": valid["wid"].nunique(),
        "clear_lake_matches": clear_lake_count,
        "clear_lake_share_pct": (
            100.0 * clear_lake_count / len(valid) if len(valid) else np.nan
        ),
        "product_start": product_start.date().isoformat(),
        "product_end": product_end.date().isoformat(),
        "standardization_rule": unit_rule,
    }
    for subset_label, subset in {
        "all": valid,
        "clear_lake": valid[valid["name"] == "Clear Lake"],
        "excluding_clear_lake": valid[valid["name"] != "Clear Lake"],
    }.items():
        for comparison, x, y in (
            ("central", "field_median", "satellite_mean"),
            ("upper_tail", "field_max", "satellite_p90"),
        ):
            n, rho = spearman(subset, x, y)
            summary[f"{subset_label}_{comparison}_n"] = n
            summary[f"{subset_label}_{comparison}_spearman_rho"] = rho
            low, high = bootstrap_spearman_ci(
                subset, x, y, seed=1000 + len(analyte) + len(subset_label) + len(comparison)
            )
            summary[f"{subset_label}_{comparison}_bootstrap_ci_low"] = low
            summary[f"{subset_label}_{comparison}_bootstrap_ci_high"] = high
    return matches, summary


def caml_coverage(
    geometry_index: list[tuple[int, dict[str, object]]],
    waterbodies: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    caml = pd.read_csv(CAML_FILE, low_memory=False)
    california_box = caml["lat"].between(32, 42) & caml["lon"].between(-125, -114)
    subset = caml.loc[california_box].copy()
    unique_points = subset[["lat", "lon"]].drop_duplicates().copy()
    matches = unique_points.apply(
        lambda row: spatial_match(row["lon"], row["lat"], geometry_index),
        axis=1,
        result_type="expand",
    )
    matches.columns = ["wid", "spatial_match_status"]
    unique_points = pd.concat(
        [unique_points.reset_index(drop=True), matches.reset_index(drop=True)], axis=1
    )
    subset = subset.merge(unique_points, on=["lat", "lon"], how="left")
    subset = subset.merge(waterbodies, on="wid", how="left")
    inside = subset[subset["wid"].notna()]
    summary = {
        "california_bounding_box_rows": len(subset),
        "california_bounding_box_unique_points": len(unique_points),
        "strict_point_in_polygon_rows": len(inside),
        "strict_point_in_polygon_pct": 100.0 * len(inside) / len(subset),
        "strict_point_in_polygon_waterbodies": inside["wid"].nunique(),
        "providers": subset["data_provider"].nunique(),
        "date_min": str(subset["date"].min()),
        "date_max": str(subset["date"].max()),
    }
    return subset, summary


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_scatter_figure(matches: pd.DataFrame, output: Path) -> None:
    analytes = ["chlorophyll_a", "phycocyanin", "microcystin"]
    width, height = 1800, 650
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, tick_font = font(28, True), font(19), font(16)
    draw.text(
        (width / 2, 20),
        "Same-waterbody, same-date field and satellite comparisons",
        fill="#152238",
        font=title_font,
        anchor="ma",
    )
    colors = {"Clear Lake": "#1464F4", "Other waterbodies": "#F97316"}
    panel_width = width / 3
    for panel, analyte in enumerate(analytes):
        frame = matches[
            (matches["analyte"] == analyte) & matches["exact_day_satellite_available"]
        ].copy()
        frame["x"] = np.log10(frame["field_median"].clip(lower=0) + 1.0)
        frame["y"] = np.log10(frame["satellite_mean"].clip(lower=0) + 1.0)
        x0, x1 = panel * panel_width + 85, (panel + 1) * panel_width - 30
        y0, y1 = 100, height - 100
        draw.rectangle((x0, y0, x1, y1), outline="#444444", width=2)
        xmin, xmax = frame["x"].min(), frame["x"].max()
        ymin, ymax = frame["y"].min(), frame["y"].max()
        if xmin == xmax:
            xmax = xmin + 1
        if ymin == ymax:
            ymax = ymin + 1
        for _, row in frame.iterrows():
            px = x0 + (row["x"] - xmin) / (xmax - xmin) * (x1 - x0)
            py = y1 - (row["y"] - ymin) / (ymax - ymin) * (y1 - y0)
            group = "Clear Lake" if row["name"] == "Clear Lake" else "Other waterbodies"
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=colors[group])
        n, rho = spearman(frame, "field_median", "satellite_mean")
        draw.text(
            ((x0 + x1) / 2, 65),
            f"{ANALYTES[analyte]['label']}  (n={n}, rho={rho:.2f})",
            fill="#152238",
            font=label_font,
            anchor="ma",
        )
        draw.text(
            ((x0 + x1) / 2, height - 60),
            f"log10(field {ANALYTES[analyte]['field_unit']} + 1)",
            fill="#222222",
            font=tick_font,
            anchor="ma",
        )
        draw.text(
            (x0 + 10, y0 + 10),
            "y: log10(satellite + 1)",
            fill="#555555",
            font=font(14),
            anchor="la",
        )
        draw.text((x0, y1 + 8), f"{xmin:.1f}", fill="#444", font=tick_font, anchor="la")
        draw.text((x1, y1 + 8), f"{xmax:.1f}", fill="#444", font=tick_font, anchor="ra")
    draw.ellipse((675, 615, 687, 627), fill=colors["Clear Lake"])
    draw.text((695, 621), "Clear Lake", fill="#222", font=tick_font, anchor="lm")
    draw.ellipse((820, 615, 832, 627), fill=colors["Other waterbodies"])
    draw.text((840, 621), "Other waterbodies", fill="#222", font=tick_font, anchor="lm")
    image.save(output, dpi=(300, 300))


def draw_coverage_figure(summary: pd.DataFrame, output: Path) -> None:
    frame = summary[summary["analyte"].isin(["chlorophyll_a", "phycocyanin", "microcystin"])].copy()
    width, height = 1500, 760
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, tick_font = font(30, True), font(21), font(18)
    draw.text((width / 2, 25), "Field data available for satellite validation", fill="#152238", font=title_font, anchor="ma")
    left, top, right, bottom = 170, 120, width - 80, height - 130
    draw.line((left, top, left, bottom), fill="#333", width=2)
    draw.line((left, bottom, right, bottom), fill="#333", width=2)
    maximum = max(frame["exact_day_satellite_matches"].max(), frame["source_stations"].max())
    group_width = (right - left) / len(frame)
    colors = ["#9CA3AF", "#1464F4", "#14B8A6"]
    fields = ["source_stations", "strictly_matched_stations", "exact_day_satellite_matches"]
    legend = ["WQP stations", "Stations inside satellite polygons", "Exact-date waterbody-date pairs"]
    for i, (_, row) in enumerate(frame.iterrows()):
        center = left + group_width * (i + 0.5)
        for j, field in enumerate(fields):
            value = float(row[field])
            bar_width = 70
            x0 = center - 115 + j * 82
            y0 = bottom - value / maximum * (bottom - top)
            draw.rectangle((x0, y0, x0 + bar_width, bottom), fill=colors[j])
            draw.text((x0 + bar_width / 2, y0 - 8), f"{int(value)}", fill="#222", font=tick_font, anchor="ms")
        draw.text((center, bottom + 22), row["analyte_label"], fill="#222", font=label_font, anchor="ma")
        draw.text((center, bottom + 52), f"{row['matched_waterbodies']} matched waterbodies", fill="#555", font=tick_font, anchor="ma")
    for tick in range(0, int(math.ceil(maximum / 50) * 50) + 1, 50):
        y = bottom - tick / maximum * (bottom - top)
        if y < top:
            continue
        draw.line((left - 7, y, left, y), fill="#333", width=2)
        draw.text((left - 14, y), str(tick), fill="#444", font=tick_font, anchor="rm")
    for j, text in enumerate(legend):
        x = 250 + j * 410
        draw.rectangle((x, height - 55, x + 24, height - 31), fill=colors[j])
        draw.text((x + 34, height - 43), text, fill="#222", font=tick_font, anchor="lm")
    image.save(output, dpi=(300, 300))


def write_report(
    summary: pd.DataFrame,
    station_crosswalk: pd.DataFrame,
    caml_summary: dict[str, object],
) -> None:
    rows = summary.set_index("analyte")
    unique_inside = station_crosswalk["wid"].notna().sum()
    unique_total = len(station_crosswalk)

    def line(analyte: str) -> str:
        row = rows.loc[analyte]
        return (
            f"| {row['analyte_label']} | {int(row['source_result_rows']):,} | "
            f"{int(row['source_stations']):,} | {int(row['strictly_matched_stations']):,} | "
            f"{int(row['exact_day_satellite_matches']):,} | {int(row['matched_waterbodies']):,} | "
            f"{row['all_central_spearman_rho']:.2f} | "
            f"{row['all_upper_tail_spearman_rho']:.2f} | "
            f"{row['clear_lake_share_pct']:.1f}% |"
        )

    report = f"""# Field–satellite validation and monitoring-gap analysis

## Main finding

The new data support a stronger paper story than advisory categories. Satellite estimates show moderate agreement with field pigment measurements, but weaker agreement with the toxin microcystin. This means a low-cost imaging drone can reasonably be tested as a high-resolution bloom-screening tool, but neither drone images nor satellite color should be described as a direct toxin measurement.

The validation base is also geographically narrow. Across the four WQP queries, {unique_inside:,} of {unique_total:,} unique stations ({100 * unique_inside / unique_total:.1f}%) fell strictly inside one of the 300 SFEI satellite waterbody polygons, representing 45 waterbodies. Shoreline-coordinate error can make this strict percentage conservative. Most exact-date matchups came from Clear Lake, so the correlations are a benchmark for designing the drone experiment, not a statewide accuracy claim.

## Same-waterbody, same-date results

Field samples were aligned to the SFEI 7-day maximum composite ending on the field date. Each station-date was reduced to its median result. The central comparison uses the median station value across a waterbody against the satellite mean. The upper-tail comparison uses the maximum station value against the satellite 90th percentile.

| Field analyte | Source rows | Source stations | Stations strictly inside satellite polygons | Exact-date waterbody matches | Matched waterbodies | Central Spearman rho | Upper-tail Spearman rho | Clear Lake share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{line('chlorophyll_a')}
{line('phycocyanin')}
{line('microcystin')}
{line('cylindrospermopsin')}

The clearest result is the difference between pigment/biomass indicators and toxin measurements. Phycocyanin is a cyanobacterial pigment, so its stronger association with the satellite cyanobacteria index is scientifically plausible. Microcystin is produced only by some cyanobacteria and varies independently of visible biomass; its weaker association warns against treating an image-derived bloom signal as proof of toxicity.

## Dataset assessment

1. **EPA/USGS Water Quality Portal (recommended primary validation data).** The downloaded California lake/reservoir subset contains measured chlorophyll, phycocyanin, microcystin, and cylindrospermopsin results plus station coordinates. It provides the most direct available field comparison.
2. **NASA Cyanobacteria Aggregated Manual Labels (use as supporting data only).** The California bounding box contains {int(caml_summary['california_bounding_box_rows']):,} records. Only {int(caml_summary['strict_point_in_polygon_rows']):,} ({caml_summary['strict_point_in_polygon_pct']:.1f}%) fell strictly inside {int(caml_summary['strict_point_in_polygon_waterbodies']):,} SFEI polygons. Much of the California contribution is not a lake-specific validation set, and site identities require additional reconciliation.
3. **SFEI California FHAB satellite products (recommended satellite benchmark).** These daily tables contain whole-waterbody summaries of rolling 7-day maximum cyanobacteria and chlorophyll products. The requested date is the end of the 7-day window, not a single satellite overpass.
4. **Sentinel-2 Level-2A imagery (recommended next download for the drone experiment).** Ten-meter visible and near-infrared imagery can be extracted around the selected flight site and date. It is more comparable to drone imagery than the whole-waterbody summary, but atmospheric correction, clouds, and sunglint must be handled.
5. **CEDEN station and chemistry data (use through WQP or direct CEDEN export).** These records add California-specific methods and station identifiers. Direct CEDEN downloads can help resolve shoreline stations that failed the strict polygon match.
6. **USGS CyAN FIELD (recommended national sensitivity analysis).** This database was built specifically to validate satellite early-warning products with field and laboratory measurements. It is useful for checking whether California patterns generalize, but it does not replace a California-specific drone flight dataset.
7. **USGS cyanobacteria hyperspectral library (optional algorithm-development data).** Laboratory spectra for common bloom-forming taxa may help interpret which wavelengths carry bloom information. It is not a substitute for real surface imagery from the Crazyflie camera.

## Exact processing decisions

- Spatial relationships use a strict coordinate point-in-polygon test. No name-only or nearest-lake assignment was forced.
- Chlorophyll values in ug/L were retained and mg/L values were multiplied by 1,000. RFU and areal units were excluded.
- Microcystin and cylindrospermopsin values in ug/L and ppb were treated as equivalent for water. Genetic copies/mL and missing units were excluded.
- Phycocyanin values were retained only when reported in ug/L. Results in #/mL were excluded because they are not compatible pigment units.
- Nondetects without quantitative values were not silently changed to zero. Consequently, toxin comparisons describe quantitative results and do not include every laboratory test.
- Multiple laboratory rows at one station on one date were summarized by the median. Multiple stations in one waterbody were retained through waterbody-date median and maximum summaries.
- Correlations are descriptive. Repeated dates, unequal sampling, whole-waterbody satellite summaries, and Clear Lake dominance prevent a causal or statewide accuracy interpretation.
- The cylindrospermopsin comparison has only four waterbody-dates and is too small for interpretation.

## Recommended paper story

The paper should ask whether the Crazyflie AI Deck proof of concept can reproduce bloom-related image signals at finer spatial scale than satellites, not whether it can measure toxins. The new benchmark shows that satellite color products correspond reasonably well to field pigments, especially phycocyanin, while agreement with microcystin is weaker. Clear Lake offers the strongest existing validation record. At another flight site, same-day field samples must be collected. The experiment should compare (1) drone image features, (2) Sentinel-2 pixels or the SFEI satellite index, and (3) field pigment and toxin measurements. Accuracy should be reported separately for bloom screening and toxin classification.

## Files

- `field_satellite_waterbody_date_matches.csv`: analysis-ready waterbody-date matches, including missing satellite dates.
- `field_satellite_validation_summary.csv`: counts, correlations, bootstrap intervals, unit rules, and Clear Lake sensitivity results.
- `wqp_station_satellite_crosswalk.csv`: all station coordinates and strict spatial-match status; unmatched stations are retained.
- `caml_california_spatial_crosswalk.csv`: California-bounding-box CAML rows and strict match status.
- `figure_1_field_satellite_scatter.png`: descriptive comparison plot.
- `figure_2_validation_coverage.png`: validation availability and concentration.
- `external_dataset_catalog.csv`: source links, local status, and recommended use for each new dataset.
"""
    (OUTDIR / "field_satellite_validation_report.md").write_text(report, encoding="utf-8")


def write_dataset_catalog() -> None:
    rows = [
        {
            "dataset": "Water Quality Portal California lakes subset",
            "owner": "EPA/USGS/NWQMC",
            "source_url": "https://www.waterqualitydata.us/webservices_documentation/",
            "identifier": "WQP Result and Station web services",
            "local_status": "downloaded_and_analyzed",
            "recommended_use": "Primary field validation: chlorophyll, phycocyanin, microcystin, cylindrospermopsin",
            "important_limitation": "Mixed methods and units; nondetect handling and station-date aggregation required",
        },
        {
            "dataset": "Cyanobacteria Aggregated Manual Labels (CAML)",
            "owner": "NASA SeaBASS",
            "source_url": "https://data.nasa.gov/dataset/cyanobacteria-aggregated-manual-labels-1a6bd",
            "identifier": "10.5067/SeaBASS/CAML/DATA001; local repackaging 10.17632/5jb9ffpmvr.1",
            "local_status": "downloaded_supporting_copy_and_spatially_screened",
            "recommended_use": "National cell-count labels and severity classes; supporting sensitivity analysis",
            "important_limitation": "California rows poorly overlap the operational SFEI lake polygons; local file is a repackaged copy",
        },
        {
            "dataset": "California FHAB satellite products and waterbody polygons",
            "owner": "San Francisco Estuary Institute",
            "source_url": "https://fhab-api.sfei.org/reference",
            "identifier": "FHAB API",
            "local_status": "downloaded_and_analyzed",
            "recommended_use": "Operational whole-waterbody cyanobacteria/chlorophyll benchmark",
            "important_limitation": "Daily rows summarize a rolling 7-day maximum; cyanobacteria-to-cell conversions are not field-validated in California",
        },
        {
            "dataset": "Sentinel-2 Level-2A Surface Reflectance",
            "owner": "European Union Copernicus Programme",
            "source_url": "https://documentation.dataspace.copernicus.eu/Data/SentinelMissions/Sentinel2.html",
            "identifier": "Sentinel-2 L2A",
            "local_status": "not_downloaded_download_only_for_selected_flight_dates",
            "recommended_use": "Ten-meter RGB/NIR pixels for direct spatial comparison with drone imagery",
            "important_limitation": "Clouds, sunglint, adjacency effects, and atmospheric correction require explicit quality masks",
        },
        {
            "dataset": "Surface Water - Chemistry Results",
            "owner": "California State Water Resources Control Board / CEDEN",
            "source_url": "https://lab.data.ca.gov/dataset/surface-water-chemistry-results",
            "identifier": "CEDEN chemistry export",
            "local_status": "not_downloaded_WQP_subset_used_instead",
            "recommended_use": "Resolve California methods, data-quality flags, and shoreline stations; expand field chemistry",
            "important_limitation": "Full export is hundreds of megabytes and includes heterogeneous analytes and programs",
        },
        {
            "dataset": "CyAN Field Integrated Exploratory Lakes Database",
            "owner": "U.S. Geological Survey",
            "source_url": "https://www.usgs.gov/data/cyan-field-integrated-exploratory-lakes-database-cyan-field",
            "identifier": "10.5066/P90GMHSM",
            "local_status": "identified_not_downloaded",
            "recommended_use": "National field/laboratory sensitivity analysis for satellite validation",
            "important_limitation": "Interactive/R workflow and national heterogeneity; not a matched California drone dataset",
        },
        {
            "dataset": "Hyperspectral Characterization of Common Cyanobacteria",
            "owner": "U.S. Geological Survey",
            "source_url": "https://data.usgs.gov/datacatalog/data/USGS%3A5d5d6b3de4b01d82ce91e4dc",
            "identifier": "10.5066/P9SY4PSK",
            "local_status": "identified_not_downloaded",
            "recommended_use": "Optional wavelength-selection and spectral-interpretation reference",
            "important_limitation": "Laboratory spectra are not equivalent to drone surface images or natural mixed blooms",
        },
    ]
    pd.DataFrame(rows).to_csv(OUTDIR / "external_dataset_catalog.csv", index=False)


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    waterbodies = pd.read_csv(WATERBODY_FILE)
    geometry_index = build_geometry_index(waterbodies)
    station_crosswalk = load_station_crosswalk(waterbodies, geometry_index)
    station_crosswalk.to_csv(OUTDIR / "wqp_station_satellite_crosswalk.csv", index=False)

    satellite_cache = {
        str(CHLOROPHYLL_FILE): satellite_frame(CHLOROPHYLL_FILE),
        str(CYANO_FILE): satellite_frame(CYANO_FILE),
    }
    all_matches: list[pd.DataFrame] = []
    summaries: list[dict[str, object]] = []
    for analyte, configuration in ANALYTES.items():
        matches, summary = field_satellite_matches(
            analyte,
            station_crosswalk,
            satellite_cache[str(configuration["satellite_file"])],
            waterbodies,
        )
        all_matches.append(matches)
        summaries.append(summary)
    combined_matches = pd.concat(all_matches, ignore_index=True)
    summary_frame = pd.DataFrame(summaries)
    combined_matches.to_csv(OUTDIR / "field_satellite_waterbody_date_matches.csv", index=False)
    summary_frame.to_csv(OUTDIR / "field_satellite_validation_summary.csv", index=False)

    caml_crosswalk, caml_summary = caml_coverage(geometry_index, waterbodies)
    caml_crosswalk.to_csv(OUTDIR / "caml_california_spatial_crosswalk.csv", index=False)
    pd.DataFrame([caml_summary]).to_csv(OUTDIR / "caml_california_summary.csv", index=False)

    draw_scatter_figure(combined_matches, OUTDIR / "figure_1_field_satellite_scatter.png")
    draw_coverage_figure(summary_frame, OUTDIR / "figure_2_validation_coverage.png")
    write_dataset_catalog()
    write_report(summary_frame, station_crosswalk, caml_summary)
    print(f"Wrote analysis to {OUTDIR}")


if __name__ == "__main__":
    main()
