from __future__ import annotations

import json
import math
import sys
import textwrap
import urllib.parse
import urllib.request
from collections import OrderedDict
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT_PARQUET = ROOT / "outputs" / "cleaned" / "fhabs_events.parquet"
INPUT_REPORT = ROOT / "outputs" / "cleaned" / "fhabs_event_construction_report.md"
OUTPUT_DIR = ROOT / "outputs" / "analysis_01_temporal_spatial"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEMP_DEPENDENCIES = [
    Path("/tmp/fhabs-analysis-pydeps-20260731"),
    Path("/tmp/fhabs-pyarrow-20260729"),
]
for dependency_path in reversed(TEMP_DEPENDENCIES):
    if dependency_path.exists():
        sys.path.insert(0, str(dependency_path))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Patch
from scipy.stats import chisquare


FIGURE_PATHS = {
    "figure_1": OUTPUT_DIR / "figure_1_events_by_year.png",
    "figure_2": OUTPUT_DIR / "figure_2_events_by_month.png",
    "figure_3": OUTPUT_DIR / "figure_3_california_event_map.png",
    "figure_4": OUTPUT_DIR / "figure_4_recurrent_waterbodies.png",
    "figure_5": OUTPUT_DIR / "figure_5_events_by_county.png",
    "figure_5b": OUTPUT_DIR / "figure_5b_waterbodies_by_county.png",
    "figure_6": OUTPUT_DIR / "figure_6_recurrence_heatmap.png",
}
HOTSPOT_PATH = OUTPUT_DIR / "hotspot_waterbodies.csv"
COUNTY_PATH = OUTPUT_DIR / "county_summary.csv"
STATISTICAL_PATH = OUTPUT_DIR / "statistical_summary.csv"
RESULTS_PATH = OUTPUT_DIR / "results_summary.md"

STATE_BOUNDARY_URL = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/"
    "TIGERweb/State_County/MapServer/0/query"
)
COUNTY_BOUNDARY_URL = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/"
    "TIGERweb/State_County/MapServer/1/query"
)
BOUNDARY_SOURCE_PAGE = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/"
    "TIGERweb/State_County/MapServer"
)
BOUNDARY_CACHE = Path("/tmp/fhabs-california-boundaries-20260731")

MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASON_ORDER = ["Winter", "Spring", "Summer", "Fall"]
SEASON_BY_MONTH = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Fall",
    10: "Fall",
    11: "Fall",
}
ADVISORY_ORDER = OrderedDict(
    [("None", 0), ("Caution", 1), ("Warning", 2), ("Danger", 3)]
)
ADVISORY_CATEGORIES = [
    "Missing",
    "Other/non-core",
    "None",
    "Caution",
    "Warning",
    "Danger",
]

TEAL = "#087E8B"
BLUE = "#2C7FB8"
ORANGE = "#D95F02"
GOLD = "#E6AB02"
DARK = "#253238"
MID_GREY = "#7A8589"
LIGHT_GREY = "#E8ECEE"
GRID_GREY = "#D7DEE1"


def require_inputs() -> None:
    for path in [INPUT_PARQUET, INPUT_REPORT]:
        if not path.exists():
            raise FileNotFoundError(f"Required validated input is missing: {path}")


def configure_plotting() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": DARK,
            "axes.labelcolor": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "text.color": DARK,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.15,
            "path.simplify": True,
            "path.simplify_threshold": 0.20,
        }
    )


def clean_axes(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_GREY)
    ax.spines["bottom"].set_color(GRID_GREY)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID_GREY, linewidth=0.7, alpha=0.75)
        ax.set_axisbelow(True)


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=300, metadata={"Software": "Matplotlib", "Title": path.stem})
    plt.close(fig)


def classify_coverage_year(year: int) -> tuple[str, bool]:
    if year == 1976:
        return "Retrospective date outlier; reported in 2025", False
    if year == 2015:
        return "Retrospective event; reported in 2016", False
    if year == 2016:
        return "Partial first reporting year", False
    if year == 2026:
        return "Partial through 2026-07-27", False
    return "Complete reporting year", True


def advisory_category(frame: pd.DataFrame) -> pd.Series:
    information_available = (
        frame["advisory_recommended"].fillna("").astype(str).str.strip().ne("")
    )
    core = (
        frame["maximum_advisory_recommended"].fillna("").astype(str).str.strip()
    )
    categories = np.where(
        ~information_available,
        "Missing",
        np.where(core.eq(""), "Other/non-core", core),
    )
    return pd.Series(categories, index=frame.index, dtype="object")


def maximum_advisory_label(frame: pd.DataFrame) -> str:
    core_values = [
        value
        for value in frame["maximum_advisory_recommended"]
        .fillna("")
        .astype(str)
        .str.strip()
        if value in ADVISORY_ORDER
    ]
    if core_values:
        return max(core_values, key=ADVISORY_ORDER.get)
    has_information = (
        frame["advisory_recommended"].fillna("").astype(str).str.strip().ne("").any()
    )
    return "Other/non-core only" if has_information else "Missing"


def pipe_join(values: pd.Series) -> str:
    cleaned = sorted(
        {
            str(value).strip()
            for value in values
            if value is not None and not pd.isna(value) and str(value).strip()
        },
        key=lambda value: (value.casefold(), value),
    )
    return " | ".join(cleaned)


def modal_text(values: pd.Series) -> str:
    cleaned = values.dropna().astype(str).str.strip()
    cleaned = cleaned[cleaned.ne("")]
    if cleaned.empty:
        return ""
    counts = cleaned.value_counts()
    maximum = counts.max()
    return sorted(counts[counts.eq(maximum)].index, key=lambda x: (x.casefold(), x))[0]


def build_hotspot_table(events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (waterbody_id, waterbody_name), group in events.groupby(
        ["canonical_waterbody_id", "canonical_waterbody_name"], sort=False
    ):
        group = group.sort_values("environmental_event_date")
        dates = group["environmental_event_date"].drop_duplicates().sort_values()
        day_gaps = dates.diff().dt.days.dropna()
        advisory_information = (
            group["advisory_recommended"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
        )
        valid_coordinates = group["latitude"].notna() & group["longitude"].notna()
        total_events = group["event_id"].nunique()
        active_years = group["year"].nunique()
        rows.append(
            {
                "canonical_waterbody_id": waterbody_id,
                "canonical_waterbody_name": waterbody_name,
                "primary_county_label": modal_text(group["county"]),
                "county_labels": pipe_join(group["county"]),
                "total_events": total_events,
                "active_years": active_years,
                "first_recorded_event_date": dates.min().date().isoformat(),
                "most_recent_event_date": dates.max().date().isoformat(),
                "median_days_between_events": (
                    round(float(day_gaps.median()), 1) if not day_gaps.empty else np.nan
                ),
                "maximum_advisory_recommendation_observed": maximum_advisory_label(
                    group
                ),
                "events_with_advisory_information": int(advisory_information.sum()),
                "percent_events_with_advisory_information": round(
                    100 * advisory_information.mean(), 2
                ),
                "hotspot_5plus_events": bool(total_events >= 5),
                "hotspot_3plus_years": bool(active_years >= 3),
                "hotspot_both_definitions": bool(
                    total_events >= 5 and active_years >= 3
                ),
                "hotspot_either_definition": bool(
                    total_events >= 5 or active_years >= 3
                ),
                "events_with_valid_coordinates": int(valid_coordinates.sum()),
                "median_latitude": (
                    round(float(group.loc[valid_coordinates, "latitude"].median()), 7)
                    if valid_coordinates.any()
                    else np.nan
                ),
                "median_longitude": (
                    round(float(group.loc[valid_coordinates, "longitude"].median()), 7)
                    if valid_coordinates.any()
                    else np.nan
                ),
                "waterbody_match_confidence_values": pipe_join(
                    group["waterbody_match_confidence"]
                ),
                "events_with_manual_review_flag": int(
                    group["event_quality_flag"].fillna("").astype(str).ne("ok").sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["total_events", "active_years", "canonical_waterbody_name", "canonical_waterbody_id"],
        ascending=[False, False, True, True],
    )


def county_label_type(value: str) -> str:
    if ";" in value:
        return "Multi-county source label"
    if value.endswith(" State"):
        return "Adjacent-state source label"
    return "Single-county source label"


def build_county_table(events_with_coordinates: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for county, group in events_with_coordinates.groupby("county", sort=False):
        advisory_information = (
            group["advisory_recommended"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
        )
        event_count = group["event_id"].nunique()
        rows.append(
            {
                "county_label": county,
                "county_label_type": county_label_type(str(county)),
                "event_count": event_count,
                "percent_of_coordinate_valid_events": round(
                    100 * event_count / len(events_with_coordinates), 2
                ),
                "unique_affected_waterbodies": group[
                    "canonical_waterbody_id"
                ].nunique(),
                "first_event_date": group["environmental_event_date"]
                .min()
                .date()
                .isoformat(),
                "most_recent_event_date": group["environmental_event_date"]
                .max()
                .date()
                .isoformat(),
                "events_with_advisory_information": int(advisory_information.sum()),
                "events_with_conflicting_county_flag": int(
                    group["event_quality_flag"]
                    .fillna("")
                    .str.contains("conflicting_counties")
                    .sum()
                ),
                "events_with_low_waterbody_match_confidence": int(
                    group["waterbody_match_confidence"].eq("Low").sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["event_count", "unique_affected_waterbodies", "county_label"],
        ascending=[False, False, True],
    )


def add_stat(
    rows: list[dict],
    section: str,
    metric: str,
    value: object,
    unit: str = "",
    entity: str = "",
    rank: int | str = "",
    denominator: str = "",
    notes: str = "",
) -> None:
    rows.append(
        {
            "section": section,
            "rank": rank,
            "entity": entity,
            "metric": metric,
            "value": value,
            "unit": unit,
            "denominator_or_population": denominator,
            "notes": notes,
        }
    )


def download_geojson(
    url: str, destination: Path, layer_name: str, out_fields: str
) -> None:
    if destination.exists() and destination.stat().st_size > 1000:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    parameters = urllib.parse.urlencode(
        {
            "where": "STATE='06'",
            "outFields": out_fields,
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "geojson",
        }
    )
    request = urllib.request.Request(
        f"{url}?{parameters}", headers={"User-Agent": "FHABS research analysis"}
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        content = response.read()
    parsed = json.loads(content)
    if parsed.get("type") != "FeatureCollection" or not parsed.get("features"):
        raise ValueError(f"Downloaded {layer_name} geometry is not a feature collection")
    destination.write_bytes(content)


def geometry_rings(geometry: dict) -> list[list[list[float]]]:
    if geometry.get("type") == "Polygon":
        return geometry.get("coordinates", [])
    if geometry.get("type") == "MultiPolygon":
        return [ring for polygon in geometry.get("coordinates", []) for ring in polygon]
    return []


def geometry_exterior_rings(geometry: dict) -> list[list[list[float]]]:
    if geometry.get("type") == "Polygon":
        coordinates = geometry.get("coordinates", [])
        return coordinates[:1]
    if geometry.get("type") == "MultiPolygon":
        return [polygon[0] for polygon in geometry.get("coordinates", []) if polygon]
    return []


def thin_ring(ring: list[list[float]], maximum_points: int) -> list[list[float]]:
    if len(ring) <= maximum_points:
        return ring
    step = max(1, math.ceil(len(ring) / maximum_points))
    thinned = ring[::step]
    if thinned[-1] != ring[-1]:
        thinned.append(ring[-1])
    return thinned


def load_california_boundaries() -> tuple[dict, dict]:
    state_path = BOUNDARY_CACHE / "california_state.geojson"
    county_path = BOUNDARY_CACHE / "california_counties.geojson"
    download_geojson(
        STATE_BOUNDARY_URL, state_path, "California state", "STATE,NAME,GEOID"
    )
    download_geojson(
        COUNTY_BOUNDARY_URL,
        county_path,
        "California counties",
        "STATE,COUNTY,NAME,GEOID",
    )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    counties = json.loads(county_path.read_text(encoding="utf-8"))
    return state, counties


def make_figure_1(annual: pd.DataFrame, total_events: int) -> None:
    display = annual.reset_index().copy()
    labels = []
    colors = []
    hatches = []
    for year, row in display.iterrows():
        year_value = int(row["year"])
        status = row["coverage_status"]
        if status.startswith("Complete"):
            labels.append(str(year_value))
            colors.append(TEAL)
            hatches.append("")
        elif status.startswith("Partial"):
            labels.append(f"{year_value}*")
            colors.append(ORANGE)
            hatches.append("///")
        else:
            labels.append(f"{year_value}†")
            colors.append(MID_GREY)
            hatches.append("...")

    fig, ax = plt.subplots(figsize=(9.2, 5.6), constrained_layout=True)
    x = np.arange(len(display))
    bars = ax.bar(x, display["event_count"], color=colors, width=0.72, edgecolor="white")
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    for bar, value in zip(bars, display["event_count"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 7,
            f"{int(value):,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_title("Distinct FHABS events by environmental event year", loc="left")
    ax.set_xlabel("Environmental event year")
    ax.set_ylabel("Distinct events")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylim(0, display["event_count"].max() * 1.16)
    clean_axes(ax, "y")
    ax.legend(
        handles=[
            Patch(facecolor=TEAL, label="Complete reporting year"),
            Patch(facecolor=ORANGE, hatch="///", label="Partial reporting year"),
            Patch(facecolor=MID_GREY, hatch="...", label="Retrospective/outlier date"),
        ],
        frameon=False,
        loc="upper left",
        ncol=1,
    )
    ax.text(
        1,
        -0.22,
        f"* Partial coverage. † Retrospective/outlier dates. Total n = {total_events:,} events.",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=MID_GREY,
    )
    save_figure(fig, FIGURE_PATHS["figure_1"])


def make_figure_2(monthly_counts: pd.Series, chi_square: float, p_value: float) -> None:
    total_events = int(monthly_counts.sum())
    expected = total_events / 12
    fig, ax = plt.subplots(figsize=(9.2, 5.6), constrained_layout=True)
    x = np.arange(12)
    bars = ax.bar(x, monthly_counts.values, width=0.72, color=TEAL, edgecolor="white")
    for bar, value in zip(bars, monthly_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 7,
            f"{int(value):,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.axhline(
        expected,
        color=ORANGE,
        linestyle=(0, (5, 3)),
        linewidth=1.6,
        label=f"Uniform expectation ({expected:.0f}/month)",
    )
    ax.set_title("FHABS events show a pronounced late-spring and summer peak", loc="left")
    ax.set_xlabel("Calendar month")
    ax.set_ylabel("Distinct events")
    ax.set_xticks(x, MONTH_ABBR)
    ax.set_ylim(0, monthly_counts.max() * 1.18)
    clean_axes(ax, "y")
    ax.legend(frameon=False, loc="upper right")
    ax.text(
        0.01,
        0.95,
        rf"Uniformity test: $\chi^2$(11) = {chi_square:,.1f}, p = {p_value:.2e}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color=DARK,
    )
    save_figure(fig, FIGURE_PATHS["figure_2"])


def make_figure_3(events_with_coordinates: pd.DataFrame) -> None:
    state_geojson, county_geojson = load_california_boundaries()
    state_polygons: list[list[list[float]]] = []
    for feature in state_geojson["features"]:
        for ring in geometry_exterior_rings(feature["geometry"]):
            state_polygons.append(thin_ring(ring, 5000))

    county_lines: list[list[list[float]]] = []
    for feature in county_geojson["features"]:
        for ring in geometry_rings(feature["geometry"]):
            county_lines.append(thin_ring(ring, 550))

    fig, ax = plt.subplots(figsize=(7.4, 8.2), constrained_layout=True)
    ax.add_collection(
        PolyCollection(
            state_polygons,
            facecolors="#F3F5F5",
            edgecolors="#53656B",
            linewidths=1.0,
            zorder=1,
        )
    )
    ax.add_collection(
        LineCollection(
            county_lines,
            colors="#C7D0D3",
            linewidths=0.35,
            alpha=0.9,
            zorder=2,
        )
    )
    ax.scatter(
        events_with_coordinates["longitude"],
        events_with_coordinates["latitude"],
        s=12,
        c=TEAL,
        alpha=0.22,
        linewidths=0,
        zorder=3,
        rasterized=True,
    )
    ax.set_xlim(-124.65, -113.85)
    ax.set_ylim(32.25, 42.15)
    ax.set_aspect(1 / math.cos(math.radians(37.2)))
    ax.set_title("Reported FHABS event locations in California", loc="left")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(color="#E2E7E9", linewidth=0.5, alpha=0.75)
    ax.set_axisbelow(True)
    ax.annotate(
        "N",
        xy=(-114.45, 41.55),
        xytext=(-114.45, 40.80),
        ha="center",
        va="center",
        fontsize=9,
        arrowprops={"arrowstyle": "-|>", "color": DARK, "linewidth": 1.0},
    )
    ax.text(
        0.01,
        0.01,
        f"n = {len(events_with_coordinates):,} coordinate-valid events\n"
        "Transparency shows overlap; point size is constant.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.3,
        color=DARK,
        bbox={"facecolor": "white", "edgecolor": GRID_GREY, "alpha": 0.92, "pad": 5},
    )
    ax.text(
        0.99,
        0.985,
        "Boundary: U.S. Census Bureau TIGERweb, 2025 vintage",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.7,
        color=MID_GREY,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 2},
    )
    save_figure(fig, FIGURE_PATHS["figure_3"])


def make_horizontal_bar(
    data: pd.DataFrame,
    label_column: str,
    value_column: str,
    title: str,
    x_label: str,
    path: Path,
    annotation_column: str | None = None,
    annotation_suffix: str = "",
) -> None:
    display = data.iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(9.2, 7.0), constrained_layout=True)
    y = np.arange(len(display))
    bars = ax.barh(y, display[value_column], color=TEAL, height=0.68)
    ax.set_yticks(y, [textwrap.fill(str(value), 30) for value in display[label_column]])
    maximum = float(display[value_column].max())
    for bar, (_, row) in zip(bars, display.iterrows()):
        annotation = f"{int(row[value_column]):,}"
        if annotation_column:
            annotation += f"  |  {int(row[annotation_column])} {annotation_suffix}"
        ax.text(
            bar.get_width() + maximum * 0.018,
            bar.get_y() + bar.get_height() / 2,
            annotation,
            va="center",
            ha="left",
            fontsize=8.8,
        )
    ax.set_xlim(0, maximum * (1.35 if annotation_column else 1.20))
    ax.set_title(title, loc="left")
    ax.set_xlabel(x_label)
    ax.set_ylabel("")
    clean_axes(ax, "x")
    save_figure(fig, path)


def make_figure_6(events: pd.DataFrame, top_waterbodies: pd.DataFrame) -> None:
    identifiers = top_waterbodies["canonical_waterbody_id"].tolist()
    years = sorted(events["year"].unique())
    matrix = (
        events.loc[events["canonical_waterbody_id"].isin(identifiers)]
        .groupby(["canonical_waterbody_id", "year"])["event_id"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(index=identifiers, columns=years, fill_value=0)
    )
    names = top_waterbodies.set_index("canonical_waterbody_id").loc[
        identifiers, "canonical_waterbody_name"
    ]
    labels = [textwrap.fill(value, 25) for value in names]
    year_labels = [
        f"{year}†" if year in [1976, 2015] else f"{year}*" if year in [2016, 2026] else str(year)
        for year in years
    ]

    fig, ax = plt.subplots(figsize=(10.4, 7.2), constrained_layout=True)
    image = ax.imshow(matrix.values, cmap="YlGnBu", aspect="auto", vmin=0)
    ax.set_title("Recurrence of top FHABS waterbodies across years", loc="left")
    ax.set_xlabel("Environmental event year")
    ax.set_ylabel("")
    ax.set_xticks(np.arange(len(years)), year_labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels)
    maximum = matrix.values.max()
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = int(matrix.iat[row, column])
            if value:
                ax.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value >= maximum * 0.48 else DARK,
                )
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(years), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label("Distinct events")
    ax.text(
        1,
        -0.17,
        "* Partial coverage. † Retrospective/outlier environmental dates.",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        color=MID_GREY,
    )
    save_figure(fig, FIGURE_PATHS["figure_6"])


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    def escape(value: object) -> str:
        if value is None or pd.isna(value):
            return ""
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(escape(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def main() -> None:
    require_inputs()
    configure_plotting()
    events = pd.read_parquet(INPUT_PARQUET)

    required_columns = {
        "event_id",
        "canonical_waterbody_id",
        "canonical_waterbody_name",
        "environmental_event_date",
        "county",
        "latitude",
        "longitude",
        "advisory_recommended",
        "maximum_advisory_recommended",
        "waterbody_match_confidence",
        "event_quality_flag",
    }
    missing_columns = required_columns - set(events.columns)
    if missing_columns:
        raise ValueError(f"Validated event file is missing columns: {sorted(missing_columns)}")
    if events["event_id"].duplicated().any():
        raise ValueError("Validated event file contains duplicate event_id values")
    if events.duplicated(["canonical_waterbody_id", "environmental_event_date"]).any():
        raise ValueError("Validated event grain is not unique")

    events = events.copy()
    events["year"] = events["environmental_event_date"].dt.year.astype(int)
    events["month"] = events["environmental_event_date"].dt.month.astype(int)
    events["season"] = pd.Categorical(
        events["month"].map(SEASON_BY_MONTH), categories=SEASON_ORDER, ordered=True
    )
    events["advisory_category"] = advisory_category(events)
    events["summer_or_fall"] = events["season"].isin(["Summer", "Fall"])

    coordinate_valid = events["latitude"].notna() & events["longitude"].notna()
    coordinate_events = events.loc[coordinate_valid].copy()
    if not (
        coordinate_events["latitude"].between(32.0, 42.1).all()
        and coordinate_events["longitude"].between(-124.5, -114.0).all()
    ):
        raise ValueError("Coordinate-valid subset contains coordinates outside configured bounds")

    annual = (
        events.groupby("year", observed=True)
        .agg(
            event_count=("event_id", "nunique"),
            unique_affected_waterbodies=("canonical_waterbody_id", "nunique"),
            earliest_event_date=("environmental_event_date", "min"),
            latest_event_date=("environmental_event_date", "max"),
        )
        .sort_index()
    )
    annual["events_per_affected_waterbody"] = (
        annual["event_count"] / annual["unique_affected_waterbodies"]
    )
    annual_summer_fall = (
        events.groupby("year", observed=True)["summer_or_fall"].mean() * 100
    )
    annual["percent_events_in_summer_or_fall"] = annual_summer_fall
    coverage = [classify_coverage_year(int(year)) for year in annual.index]
    annual["coverage_status"] = [item[0] for item in coverage]
    annual["comparable_complete_year"] = [item[1] for item in coverage]
    annual.index.name = "year"

    monthly_counts = (
        events.groupby("month", observed=True)["event_id"]
        .nunique()
        .reindex(range(1, 13), fill_value=0)
    )
    seasonal_counts = (
        events.groupby("season", observed=True)["event_id"]
        .nunique()
        .reindex(SEASON_ORDER, fill_value=0)
    )
    monthly_chi_square, monthly_p_value = chisquare(monthly_counts.values)
    complete_events = events.loc[events["year"].between(2017, 2025)]
    complete_monthly_counts = (
        complete_events.groupby("month", observed=True)["event_id"]
        .nunique()
        .reindex(range(1, 13), fill_value=0)
    )
    complete_chi_square, complete_p_value = chisquare(complete_monthly_counts.values)

    hotspots = build_hotspot_table(events)
    counties = build_county_table(coordinate_events)
    hotspots.to_csv(HOTSPOT_PATH, index=False, lineterminator="\n")
    counties.to_csv(COUNTY_PATH, index=False, lineterminator="\n")

    definition_a = hotspots["hotspot_5plus_events"]
    definition_b = hotspots["hotspot_3plus_years"]
    definition_both = definition_a & definition_b
    definition_either = definition_a | definition_b
    overlap_jaccard = definition_both.sum() / definition_either.sum()
    advisory_information_count = int(
        events["advisory_recommended"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .sum()
    )

    statistical_rows: list[dict] = []
    add_stat(statistical_rows, "Dataset", "Total distinct events", len(events), "events")
    add_stat(
        statistical_rows,
        "Dataset",
        "Total canonical waterbodies",
        events["canonical_waterbody_id"].nunique(),
        "waterbodies",
    )
    add_stat(
        statistical_rows,
        "Dataset",
        "Events with valid coordinates",
        len(coordinate_events),
        "events",
        denominator=f"{len(events)} total events",
        notes=f"{100 * len(coordinate_events) / len(events):.2f}%",
    )
    add_stat(
        statistical_rows,
        "Dataset",
        "Events with advisory information",
        advisory_information_count,
        "events",
        denominator=f"{len(events)} total events",
        notes=f"{100 * advisory_information_count / len(events):.2f}%",
    )
    add_stat(
        statistical_rows,
        "Dataset",
        "Earliest environmental event date",
        events["environmental_event_date"].min().date().isoformat(),
        "date",
        notes="1976 Lake Tahoe record is flagged as a pre-2015 date outlier and was reported in 2025.",
    )
    add_stat(
        statistical_rows,
        "Dataset",
        "Latest environmental event date",
        events["environmental_event_date"].max().date().isoformat(),
        "date",
        notes="2026 is partial coverage.",
    )
    add_stat(
        statistical_rows,
        "Recurrence",
        "Median events per waterbody",
        float(hotspots["total_events"].median()),
        "events per waterbody",
    )
    add_stat(
        statistical_rows,
        "Recurrence",
        "Waterbodies with one event",
        int(hotspots["total_events"].eq(1).sum()),
        "waterbodies",
        denominator=f"{len(hotspots)} canonical waterbodies",
    )
    add_stat(
        statistical_rows,
        "Recurrence",
        "Waterbodies with at least 5 events",
        int(definition_a.sum()),
        "waterbodies",
        denominator=f"{len(hotspots)} canonical waterbodies",
    )
    add_stat(
        statistical_rows,
        "Recurrence",
        "Waterbodies active in at least 3 years",
        int(definition_b.sum()),
        "waterbodies",
        denominator=f"{len(hotspots)} canonical waterbodies",
    )
    add_stat(
        statistical_rows,
        "Recurrence",
        "Waterbodies meeting both hotspot definitions",
        int(definition_both.sum()),
        "waterbodies",
    )
    add_stat(
        statistical_rows,
        "Recurrence",
        "Hotspot-definition Jaccard overlap",
        round(100 * overlap_jaccard, 2),
        "percent",
        notes="Intersection divided by union.",
    )
    add_stat(
        statistical_rows,
        "Temporal test",
        "Monthly uniformity chi-square",
        round(float(monthly_chi_square), 6),
        "chi-square",
        denominator=f"n={len(events)}, df=11",
    )
    add_stat(
        statistical_rows,
        "Temporal test",
        "Monthly uniformity p-value",
        f"{monthly_p_value:.12e}",
        "p-value",
        denominator=f"n={len(events)}, df=11",
    )
    add_stat(
        statistical_rows,
        "Temporal test",
        "Complete-year monthly uniformity chi-square",
        round(float(complete_chi_square), 6),
        "chi-square",
        denominator=f"n={len(complete_events)}, 2017-2025, df=11",
    )
    add_stat(
        statistical_rows,
        "Temporal test",
        "Complete-year monthly uniformity p-value",
        f"{complete_p_value:.12e}",
        "p-value",
        denominator=f"n={len(complete_events)}, 2017-2025, df=11",
    )

    for year, row in annual.iterrows():
        add_stat(
            statistical_rows,
            "Annual",
            "Distinct events",
            int(row["event_count"]),
            "events",
            entity=str(year),
            notes=row["coverage_status"],
        )
        add_stat(
            statistical_rows,
            "Annual",
            "Unique affected waterbodies",
            int(row["unique_affected_waterbodies"]),
            "waterbodies",
            entity=str(year),
            notes=row["coverage_status"],
        )
        add_stat(
            statistical_rows,
            "Annual",
            "Events per affected waterbody",
            round(float(row["events_per_affected_waterbody"]), 4),
            "ratio",
            entity=str(year),
            denominator="distinct events / unique affected waterbodies",
            notes=row["coverage_status"],
        )
        add_stat(
            statistical_rows,
            "Annual",
            "Events in summer or fall",
            round(float(row["percent_events_in_summer_or_fall"]), 2),
            "percent",
            entity=str(year),
            notes=row["coverage_status"],
        )

    for month, count in monthly_counts.items():
        add_stat(
            statistical_rows,
            "Monthly",
            "Distinct events",
            int(count),
            "events",
            entity=MONTH_NAMES[int(month) - 1],
        )
    for season, count in seasonal_counts.items():
        add_stat(
            statistical_rows,
            "Seasonal",
            "Distinct events",
            int(count),
            "events",
            entity=str(season),
        )

    advisory_counts = (
        events["advisory_category"]
        .value_counts()
        .reindex(ADVISORY_CATEGORIES, fill_value=0)
    )
    for category, count in advisory_counts.items():
        add_stat(
            statistical_rows,
            "Advisory",
            "Distinct events",
            int(count),
            "events",
            entity=category,
            notes=(
                "Operational advisory category; not laboratory confirmation."
                if category not in ["Missing", "Other/non-core"]
                else "Missing is separate; non-core categories are not forced into the ordered scale."
            ),
        )

    for rank, (_, row) in enumerate(counties.head(10).iterrows(), start=1):
        add_stat(
            statistical_rows,
            "Top counties by event count",
            "Distinct events",
            int(row["event_count"]),
            "events",
            entity=row["county_label"],
            rank=rank,
            denominator=f"{len(coordinate_events)} coordinate-valid events",
            notes=f"{int(row['unique_affected_waterbodies'])} unique affected waterbodies",
        )
    for rank, (_, row) in enumerate(hotspots.head(10).iterrows(), start=1):
        add_stat(
            statistical_rows,
            "Top recurrent waterbodies",
            "Distinct events",
            int(row["total_events"]),
            "events",
            entity=row["canonical_waterbody_name"],
            rank=rank,
            notes=(
                f"{int(row['active_years'])} active years; maximum advisory "
                f"{row['maximum_advisory_recommendation_observed']}"
            ),
        )

    advisory_by_month = pd.crosstab(
        events["month"], events["advisory_category"]
    ).reindex(index=range(1, 13), columns=ADVISORY_CATEGORIES, fill_value=0)
    for month in range(1, 13):
        for category in ADVISORY_CATEGORIES:
            add_stat(
                statistical_rows,
                "Advisory by month",
                category,
                int(advisory_by_month.loc[month, category]),
                "events",
                entity=MONTH_NAMES[month - 1],
                notes="Operational advisory category; not laboratory confirmation.",
            )
    advisory_by_season = pd.crosstab(
        events["season"], events["advisory_category"]
    ).reindex(index=SEASON_ORDER, columns=ADVISORY_CATEGORIES, fill_value=0)
    for season in SEASON_ORDER:
        for category in ADVISORY_CATEGORIES:
            add_stat(
                statistical_rows,
                "Advisory by season",
                category,
                int(advisory_by_season.loc[season, category]),
                "events",
                entity=season,
                notes="Operational advisory category; not laboratory confirmation.",
            )

    statistical_summary = pd.DataFrame(statistical_rows)
    statistical_summary.to_csv(STATISTICAL_PATH, index=False, lineterminator="\n")

    make_figure_1(annual, len(events))
    make_figure_2(monthly_counts, float(monthly_chi_square), float(monthly_p_value))
    make_figure_3(coordinate_events)
    top_15_waterbodies = hotspots.head(15).copy()
    make_horizontal_bar(
        top_15_waterbodies,
        "canonical_waterbody_name",
        "total_events",
        "Top recurrent waterbodies by distinct FHABS events",
        "Distinct events",
        FIGURE_PATHS["figure_4"],
        annotation_column="active_years",
        annotation_suffix="years",
    )
    make_horizontal_bar(
        counties.head(15),
        "county_label",
        "event_count",
        "Top county labels by distinct coordinate-valid FHABS events",
        "Distinct events",
        FIGURE_PATHS["figure_5"],
    )
    county_waterbody_top = counties.sort_values(
        ["unique_affected_waterbodies", "event_count", "county_label"],
        ascending=[False, False, True],
    ).head(15)
    make_horizontal_bar(
        county_waterbody_top,
        "county_label",
        "unique_affected_waterbodies",
        "Top county labels by unique affected waterbodies",
        "Unique canonical waterbodies",
        FIGURE_PATHS["figure_5b"],
    )
    make_figure_6(events, top_15_waterbodies)

    top_15_event_sum = int(top_15_waterbodies["total_events"].sum())
    top_15_county_event_sum = int(counties.head(15)["event_count"].sum())
    top_15_county_waterbody_event_sum = int(county_waterbody_top["event_count"].sum())
    hotspot_union = hotspots.loc[hotspots["hotspot_either_definition"]]
    danger_hotspots = hotspot_union.loc[
        hotspot_union["maximum_advisory_recommendation_observed"].eq("Danger")
    ]
    top_danger_names = ", ".join(danger_hotspots.head(10)["canonical_waterbody_name"])

    annual_report_rows = []
    for year, row in annual.iterrows():
        annual_report_rows.append(
            [
                year,
                f"{int(row['event_count']):,}",
                f"{int(row['unique_affected_waterbodies']):,}",
                f"{row['events_per_affected_waterbody']:.2f}",
                f"{row['percent_events_in_summer_or_fall']:.1f}%",
                row["coverage_status"],
            ]
        )

    monthly_report_rows = [
        [MONTH_NAMES[month - 1], f"{int(monthly_counts.loc[month]):,}"]
        for month in range(1, 13)
    ]
    seasonal_report_rows = [
        [season, f"{int(seasonal_counts.loc[season]):,}", f"{100 * seasonal_counts.loc[season] / len(events):.1f}%"]
        for season in SEASON_ORDER
    ]
    advisory_report_rows = [
        [category, f"{int(advisory_counts.loc[category]):,}", f"{100 * advisory_counts.loc[category] / len(events):.1f}%"]
        for category in ADVISORY_CATEGORIES
    ]
    top_county_report_rows = [
        [
            rank,
            row["county_label"],
            f"{int(row['event_count']):,}",
            f"{int(row['unique_affected_waterbodies']):,}",
        ]
        for rank, (_, row) in enumerate(counties.head(10).iterrows(), start=1)
    ]
    top_hotspot_report_rows = [
        [
            rank,
            row["canonical_waterbody_name"],
            f"{int(row['total_events']):,}",
            f"{int(row['active_years']):,}",
            row["maximum_advisory_recommendation_observed"],
        ]
        for rank, (_, row) in enumerate(hotspots.head(10).iterrows(), start=1)
    ]

    summer_fall_total = int(events["summer_or_fall"].sum())
    analysis_timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    results_lines = [
        "# FHABS temporal, spatial, and recurrence analysis",
        "",
        f"Generated: {analysis_timestamp}",
        "",
        "## Scope and analytic population",
        "",
        f"This analysis uses all **{len(events):,} validated FHABS events** at the "
        "`canonical_waterbody_id × environmental_event_date` grain. It analyzes "
        "reported/recorded FHABS events, not biological incidence, individual reports, "
        "or laboratory-confirmed blooms. Satellite data were not used.",
        "",
        f"The earliest environmental date is **{events['environmental_event_date'].min().date().isoformat()}** "
        f"and the latest is **{events['environmental_event_date'].max().date().isoformat()}**. "
        "The 1976 Lake Tahoe date is a flagged historical outlier reported in 2025, "
        "and the single 2015 event was reported in 2016; neither is treated as a "
        "program-coverage year. The first reporting-era year (2016) is partial, and "
        "2026 is partial through July 27. Direct year-to-year interpretation therefore "
        "focuses on complete reporting years 2017–2025.",
        "",
        "Seasons use the meteorological definition: winter = December–February, "
        "spring = March–May, summer = June–August, and fall = September–November. "
        "A nonblank `advisory_recommended` value indicates advisory information is "
        "available. Ordered comparisons use only the documented core scale "
        "`None < Caution < Warning < Danger`; non-core values remain separate.",
        "",
        "## Temporal patterns",
        "",
        markdown_table(
            [
                "Year",
                "Events",
                "Affected waterbodies",
                "Events per affected waterbody",
                "Summer/fall share",
                "Coverage classification",
            ],
            annual_report_rows,
        ),
        "",
        markdown_table(["Month", "Events"], monthly_report_rows),
        "",
        markdown_table(["Season", "Events", "Share"], seasonal_report_rows),
        "",
        f"Across all years, summer and fall contained **{summer_fall_total:,} events "
        f"({100 * summer_fall_total / len(events):.1f}%)**. May was the highest-count "
        f"month ({int(monthly_counts.loc[5]):,} events), while December had the fewest "
        f"({int(monthly_counts.loc[12]):,}). The monthly distribution differed strongly "
        f"from a uniform distribution (chi-square(11) = {monthly_chi_square:,.1f}, "
        f"p = {monthly_p_value:.2e}; n = {len(events):,}). The same conclusion held "
        f"when restricted to complete reporting years 2017–2025 "
        f"(chi-square(11) = {complete_chi_square:,.1f}, p = {complete_p_value:.2e}; "
        f"n = {len(complete_events):,}). This test establishes temporal non-uniformity "
        "in recorded events, not a causal seasonal mechanism.",
        "",
        "Annual event counts rose through 2022 and then declined in the remaining "
        "complete years. After accounting for the number of affected waterbodies, "
        "complete-year counts ranged from "
        f"{annual.loc[2017:2025, 'events_per_affected_waterbody'].min():.2f} to "
        f"{annual.loc[2017:2025, 'events_per_affected_waterbody'].max():.2f} events per "
        "affected waterbody. Thus, much of the change in annual totals coincided with "
        "changes in the number of waterbodies represented, although reporting effort "
        "cannot be separated from environmental variation in this dataset.",
        "",
        "## Geographic distribution",
        "",
        f"Geographic analyses use **{len(coordinate_events):,} events with valid "
        f"coordinates** and exclude {len(events) - len(coordinate_events):,} events "
        "without usable event coordinates. County summaries use the validated event's "
        "source-assigned `county` label rather than spatially re-geocoding coordinates. "
        "The 63 observed labels include three multi-county labels and two adjacent-state "
        "labels for border waterbodies; these are retained instead of being silently "
        "forced into one California county.",
        "",
        markdown_table(
            ["Rank", "County label", "Events", "Unique waterbodies"],
            top_county_report_rows,
        ),
        "",
        "San Diego had the largest recorded event count and the largest number of "
        "distinct affected waterbodies. San Bernardino, Contra Costa, Riverside, and "
        "Alameda also had high event counts, while Riverside, Los Angeles, and "
        "Sacramento ranked highly by waterbody breadth. These values describe reported "
        "FHABS burden; they should not be interpreted as county-level biological "
        "incidence because reporting access, public use, agency response, and monitoring "
        "intensity may differ geographically.",
        "",
        "## Recurrent hotspot waterbodies",
        "",
        f"Of {len(hotspots):,} canonical waterbodies, **{int(definition_a.sum()):,}** "
        "met definition 1 (at least five distinct events) and "
        f"**{int(definition_b.sum()):,}** met definition 2 (events in at least three "
        f"separate years). **{int(definition_both.sum()):,}** met both definitions; the "
        f"union contained {int(definition_either.sum()):,}, for a Jaccard overlap of "
        f"{100 * overlap_jaccard:.1f}%. Nearly all five-event hotspots "
        f"({100 * definition_both.sum() / definition_a.sum():.1f}%) also recurred in "
        "three or more years.",
        "",
        markdown_table(
            ["Rank", "Waterbody", "Events", "Active years", "Maximum advisory"],
            top_hotspot_report_rows,
        ),
        "",
        f"The at-least-five-event hotspot group accounted for "
        f"{100 * hotspots.loc[definition_a, 'total_events'].sum() / len(events):.1f}% "
        "of all events, and the at-least-three-year group accounted for "
        f"{100 * hotspots.loc[definition_b, 'total_events'].sum() / len(events):.1f}%. "
        f"At the same time, {int(hotspots['total_events'].eq(1).sum()):,} waterbodies "
        f"({100 * hotspots['total_events'].eq(1).mean():.1f}%) had only one event. "
        "The recurrence matrix shows that several leading waterbodies were represented "
        "across most reporting years rather than being driven by a single active year.",
        "",
        "## Advisory patterns",
        "",
        markdown_table(["Advisory category", "Events", "Share"], advisory_report_rows),
        "",
        f"Among the {int(definition_either.sum()):,} waterbodies meeting either hotspot "
        f"definition, {len(danger_hotspots):,} had a highest observed core advisory of "
        f"Danger. The highest-event examples were {top_danger_names}. These are maximum "
        "staff advisory recommendations, not laboratory confirmation and not a direct "
        "measure of toxin concentration or bloom severity. Month-by-category and "
        "season-by-category counts are retained in `statistical_summary.csv`.",
        "",
        "## Figure captions and interpretations",
        "",
        "### Figure 1. HAB events by year",
        "",
        f"**Caption.** Distinct FHABS events by environmental event year (n = "
        f"{len(events):,}). Hatched orange bars mark partial reporting years (2016 and "
        "2026); grey patterned bars mark the 1976 date outlier and the retrospective "
        "2015 record. No events were excluded from the figure.",
        "",
        "**Interpretation.** Recorded event counts increased to a maximum in 2022, "
        "then declined during 2023–2025. The 2026 bar is not directly comparable "
        "because it ends in July, and the historical 1976/2015 records do not represent "
        "continuous surveillance coverage.",
        "",
        "### Figure 2. Seasonal pattern",
        "",
        f"**Caption.** Number of distinct FHABS events by calendar month (n = "
        f"{len(events):,}); the dashed line is the uniform expectation of "
        f"{len(events) / 12:.0f} events per month. All validated events were included; "
        "partial years and two retrospective/outlier dates remain in the aggregate, "
        "with a complete-year sensitivity test reported in the text.",
        "",
        "**Interpretation.** Events were concentrated from May through August, and the "
        "monthly distribution was strongly non-uniform. This pattern describes the "
        "timing of recorded FHABS events and may reflect both environmental seasonality "
        "and seasonal differences in observation, recreation, reporting, and monitoring.",
        "",
        "### Figure 3. California HAB event map",
        "",
        f"**Caption.** Locations of {len(coordinate_events):,} FHABS events with valid "
        f"event coordinates; {len(events) - len(coordinate_events):,} events without "
        "usable coordinates were excluded. Each point is one event and uses transparency "
        "to display overlap; point size does not encode event count. State and county "
        f"geometry is from the [U.S. Census Bureau TIGERweb State/County service]({BOUNDARY_SOURCE_PAGE}) "
        "(2025 vintage) and was display-simplified.",
        "",
        "**Interpretation.** Reported events occur statewide but form visibly denser "
        "clusters around repeatedly represented lakes, reservoirs, river systems, and "
        "population centers. Density should be interpreted as reported event burden, "
        "not as a spatial estimate of true bloom incidence.",
        "",
        "### Figure 4. Top recurrent waterbodies",
        "",
        f"**Caption.** Top 15 canonical waterbodies ranked using all {len(events):,} "
        f"validated events across {len(hotspots):,} waterbodies. The displayed bars "
        f"contain {top_15_event_sum:,} distinct events; labels also show the number of "
        "separate active years. No event was counted more than once within a waterbody-date.",
        "",
        "**Interpretation.** Clear Lake had the largest number of distinct events, "
        "followed by Lake Tahoe, Lake Isabella, Discovery Bay, and Folsom Lake. Many "
        "leading waterbodies were active in numerous years, indicating persistence in "
        "the reported record rather than isolated clusters of duplicate reports.",
        "",
        "### Figure 5. County-level event distribution",
        "",
        f"**Caption.** Top 15 source-assigned county labels by distinct FHABS events, "
        f"ranked among {len(coordinate_events):,} coordinate-valid events. The displayed "
        f"counties contain {top_15_county_event_sum:,} events; "
        f"{len(events) - len(coordinate_events):,} coordinate-missing events were "
        "excluded. County labels were retained from the validated event record and were "
        "not spatially reassigned.",
        "",
        "**Interpretation.** San Diego and San Bernardino had the highest recorded event "
        "counts, with Contra Costa, Riverside, and Alameda also prominent. These ranks "
        "may partly reflect geographic differences in monitoring and reporting effort.",
        "",
        "### Figure 5b. County-level waterbody distribution",
        "",
        f"**Caption.** Top 15 source-assigned county labels by number of unique affected "
        f"canonical waterbodies, using {len(coordinate_events):,} coordinate-valid events. "
        f"The displayed county labels cover {top_15_county_waterbody_event_sum:,} event "
        "records; coordinate-missing events were excluded and source county labels were "
        "not spatially reassigned.",
        "",
        "**Interpretation.** San Diego had the broadest set of affected waterbodies, "
        "followed by Riverside and Los Angeles. The ranking differs from event-count "
        "ranking because repeated events at one waterbody increase event totals without "
        "increasing the number of distinct affected waterbodies.",
        "",
        "### Figure 6. Recurrence matrix",
        "",
        f"**Caption.** Number of distinct events by year for the 15 highest-count "
        f"canonical waterbodies. All {len(events):,} events were used to rank waterbodies; "
        f"the displayed matrix contains {top_15_event_sum:,} events. The 1976 and 2015 "
        "columns are retrospective/outlier environmental dates, and 2016/2026 have "
        "partial reporting coverage.",
        "",
        "**Interpretation.** Several leading waterbodies appear across most complete "
        "reporting years, while others show shorter or more intermittent runs. The "
        "matrix distinguishes persistent representation from a high total produced in "
        "one unusually active year.",
        "",
        "## Research-question interpretation",
        "",
        "FHABS records exhibit a clear seasonal pattern, with the highest counts in "
        "late spring and summer and a statistically non-uniform monthly distribution. "
        "Reported events are geographically widespread but unevenly distributed, with "
        "the greatest recorded burdens in several southern California and Bay/Delta "
        "counties. Recurrence is also uneven: two thirds of canonical waterbodies have "
        "one recorded event, whereas a smaller group accounts for roughly half of all "
        "events and many of those waterbodies recur across multiple years.",
        "",
        "These patterns are descriptive, not causal. FHABS records depend on public "
        "observation, agency follow-up, waterbody use, accessibility, monitoring "
        "intensity, and operational data practices. Consequently, event counts should "
        "not be interpreted as true bloom incidence, and county or waterbody rankings "
        "should not be used to infer biological risk without an explicit denominator "
        "for surveillance and reporting effort.",
        "",
        "## Output-table notes",
        "",
        "- `hotspot_waterbodies.csv` contains all 981 canonical waterbodies, not only "
        "those meeting a hotspot definition; Boolean columns identify both definitions "
        "and their overlap.",
        "- `county_summary.csv` is restricted to coordinate-valid events and preserves "
        "source-assigned county labels, including multi-county and adjacent-state labels.",
        "- `statistical_summary.csv` is a tidy audit table containing the requested "
        "headline statistics, annual normalization, monthly/seasonal counts, goodness-of-fit "
        "tests, advisory cross-tabulations, and top-10 rankings.",
        "- Advisory categories remain operational recommendations. Laboratory metadata "
        "and quantitative laboratory confirmation were not analyzed or inferred.",
    ]
    RESULTS_PATH.write_text("\n".join(results_lines) + "\n", encoding="utf-8")

    print(f"Wrote {len(events):,} event analysis to {OUTPUT_DIR}")
    print(f"Hotspot definitions: >=5 events {definition_a.sum():,}; >=3 years {definition_b.sum():,}; both {definition_both.sum():,}")
    print(f"Monthly chi-square: {monthly_chi_square:.6f}, p={monthly_p_value:.6e}")
    print(f"Coordinate-valid events: {len(coordinate_events):,}")


if __name__ == "__main__":
    main()
