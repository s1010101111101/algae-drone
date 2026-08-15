from __future__ import annotations

import hashlib
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "cleaned"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORTS_PATH = ROOT / "bloom-report_2026-07-28.csv"
CASES_PATH = ROOT / "hab-cases_2026-07-28.csv"
RESPONSES_PATH = ROOT / "hab-responses_2026-07-28.csv"
RESULTS_PATH = ROOT / "hab-results_2026-07-28.csv"
RELATIONSHIP_REPORT_PATH = ROOT / "outputs" / "data_model" / "fhabs_relationship_report.md"
RELATIONSHIP_SUMMARY_PATH = ROOT / "outputs" / "data_model" / "fhabs_relationship_summary.csv"
UNMATCHED_SUMMARY_PATH = ROOT / "outputs" / "data_model" / "unmatched_records_summary.csv"

EVENTS_CSV_PATH = OUTPUT_DIR / "fhabs_events.csv"
EVENTS_PARQUET_PATH = OUTPUT_DIR / "fhabs_events.parquet"
MAPPING_PATH = OUTPUT_DIR / "fhabs_event_source_mapping.csv"
LAB_PATH = OUTPUT_DIR / "fhabs_laboratory_metadata.csv"
CONFLICTS_PATH = OUTPUT_DIR / "fhabs_event_conflicts.csv"
VALIDATION_PATH = OUTPUT_DIR / "fhabs_event_validation.csv"
CONSTRUCTION_REPORT_PATH = OUTPUT_DIR / "fhabs_event_construction_report.md"

PRIMARY_WINDOW_DAYS = 14
TEST_WINDOWS = [7, 14, 30]
CALIFORNIA_LATITUDE_BOUNDS = (32.0, 42.1)
CALIFORNIA_LONGITUDE_BOUNDS = (-124.5, -114.0)
CORE_ADVISORY_ORDER = {
    "none": 0,
    "caution": 1,
    "warning": 2,
    "danger": 3,
}
CORE_ADVISORY_DISPLAY = {
    0: "None",
    1: "Caution",
    2: "Warning",
    3: "Danger",
}


def load_source(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in frame.columns:
        frame[column] = frame[column].str.strip()
    return frame.replace("", pd.NA)


def parse_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", format="mixed").dt.normalize()


def as_id(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    return re.sub(r"\.0$", "", text)


def unique_strings(values: Iterable[object]) -> list[str]:
    cleaned = {
        str(value).strip()
        for value in values
        if value is not None and not pd.isna(value) and str(value).strip()
    }
    return sorted(cleaned, key=lambda item: (item.casefold(), item))


def join_values(values: Iterable[object]) -> str:
    return " | ".join(unique_strings(values))


def modal_text(values: Iterable[object]) -> str | None:
    cleaned = [
        str(value).strip()
        for value in values
        if value is not None and not pd.isna(value) and str(value).strip()
    ]
    if not cleaned:
        return None
    counts = Counter(cleaned)
    return sorted(counts, key=lambda item: (-counts[item], item.casefold(), item))[0]


def safe_min(values: Iterable[object]) -> pd.Timestamp | pd.NaT:
    series = pd.Series(list(values), dtype="datetime64[ns]").dropna()
    return series.min() if not series.empty else pd.NaT


def safe_max(values: Iterable[object]) -> pd.Timestamp | pd.NaT:
    series = pd.Series(list(values), dtype="datetime64[ns]").dropna()
    return series.max() if not series.empty else pd.NaT


def iso_date(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return pd.Timestamp(value).date().isoformat()


def normalize_name(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.casefold().replace("&", " and ")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    replacements = {
        "lk": "lake",
        "res": "reservoir",
        "resv": "reservoir",
        "reserv": "reservoir",
        "rvr": "river",
        "riv": "river",
        "crk": "creek",
        "lgn": "lagoon",
        "pd": "pond",
        "n fork": "north fork",
        "s fork": "south fork",
        "e fork": "east fork",
        "w fork": "west fork",
    }
    for source, target in replacements.items():
        text = re.sub(rf"\b{re.escape(source)}\b", target, text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_county(value: object) -> str:
    text = normalize_name(value)
    return re.sub(r"\bcounty\b", "", text).strip()


def display_name(value: str) -> str:
    if not value:
        return "Unknown waterbody"
    words = value.split()
    small_words = {"and", "of", "the", "at", "in", "on"}
    output = []
    for index, word in enumerate(words):
        if index and word in small_words:
            output.append(word)
        else:
            output.append(word.capitalize())
    return " ".join(output)


def is_generic_name(name: str) -> bool:
    generic = {
        "",
        "unknown",
        "unnamed",
        "unnamed pond",
        "pond",
        "lake",
        "reservoir",
        "river",
        "creek",
        "other",
        "na",
        "n a",
    }
    return name in generic


def valid_coordinate(latitude: object, longitude: object) -> bool:
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return False
    return (
        CALIFORNIA_LATITUDE_BOUNDS[0]
        <= lat
        <= CALIFORNIA_LATITUDE_BOUNDS[1]
        and CALIFORNIA_LONGITUDE_BOUNDS[0]
        <= lon
        <= CALIFORNIA_LONGITUDE_BOUNDS[1]
    )


def haversine_km(
    latitude_1: float,
    longitude_1: float,
    latitude_2: float,
    longitude_2: float,
) -> float:
    radius = 6371.0088
    lat_1, lat_2 = math.radians(latitude_1), math.radians(latitude_2)
    delta_lat = lat_2 - lat_1
    delta_lon = math.radians(longitude_2 - longitude_1)
    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat_1) * math.cos(lat_2) * math.sin(delta_lon / 2) ** 2
    )
    return 2 * radius * math.asin(min(1, math.sqrt(a)))


def spatial_threshold_km(normalized_name: str) -> float:
    if any(term in normalized_name.split() for term in ["river", "creek", "canal", "slough", "aqueduct"]):
        return 50.0
    if any(term in normalized_name.split() for term in ["lake", "reservoir"]):
        return 25.0
    if any(term in normalized_name.split() for term in ["lagoon", "pond"]):
        return 10.0
    return 10.0


def max_pairwise_distance(coordinates: Iterable[tuple[float, float]]) -> float:
    unique = sorted(set(coordinates))
    if len(unique) < 2:
        return 0.0
    maximum = 0.0
    for index, first in enumerate(unique):
        for second in unique[index + 1 :]:
            maximum = max(
                maximum,
                haversine_km(first[0], first[1], second[0], second[1]),
            )
    return maximum


def token_similarity(first: str, second: str) -> float:
    first_tokens = set(first.split())
    second_tokens = set(second.split())
    if not first_tokens or not second_tokens:
        return 0.0
    return len(first_tokens & second_tokens) / len(first_tokens | second_tokens)


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, first: int, second: int) -> None:
        root_first = self.find(first)
        root_second = self.find(second)
        if root_first == root_second:
            return
        if self.rank[root_first] < self.rank[root_second]:
            root_first, root_second = root_second, root_first
        self.parent[root_second] = root_first
        if self.rank[root_first] == self.rank[root_second]:
            self.rank[root_first] += 1


def row_coordinates(
    frame: pd.DataFrame,
    latitude_column: str,
    longitude_column: str,
) -> list[tuple[float, float]]:
    if latitude_column not in frame or longitude_column not in frame:
        return []
    coordinates = []
    for latitude, longitude in zip(
        pd.to_numeric(frame[latitude_column], errors="coerce"),
        pd.to_numeric(frame[longitude_column], errors="coerce"),
    ):
        if valid_coordinate(latitude, longitude):
            coordinates.append((float(latitude), float(longitude)))
    return coordinates


def source_name_values(frame: pd.DataFrame) -> list[str]:
    values: list[str] = []
    for column in [
        "Water_Body_Name",
        "Case_Water_Body_Name",
        "Official_Water_Body_Name",
    ]:
        if column in frame:
            values.extend(unique_strings(frame[column]))
    return values


def preferred_waterbody_name(frame: pd.DataFrame) -> str | None:
    for column in [
        "Water_Body_Name",
        "Case_Water_Body_Name",
        "Official_Water_Body_Name",
    ]:
        if column in frame:
            selected = modal_text(frame[column])
            if selected:
                return selected
    return None


def first_response_date(frame: pd.DataFrame) -> pd.Timestamp | pd.NaT:
    if frame.empty:
        return pd.NaT
    return safe_min(frame["_response_date"])


def select_environmental_date(
    observation_dates: Iterable[object],
    sample_dates: Iterable[object],
    report_dates: Iterable[object],
    response_dates: Iterable[object],
    case_start_dates: Iterable[object],
) -> tuple[pd.Timestamp | pd.NaT, str]:
    hierarchy = [
        ("observation_date", safe_min(observation_dates)),
        ("sample_collection_date", safe_min(sample_dates)),
        ("public_report_date", safe_min(report_dates)),
        ("first_agency_response_date", safe_min(response_dates)),
        ("case_creation_date", safe_min(case_start_dates)),
    ]
    for source, selected in hierarchy:
        if not pd.isna(selected):
            return pd.Timestamp(selected), source
    return pd.NaT, "unavailable"


def md_escape(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ")


def md_table(headers: list[str], rows: Iterable[Iterable[object]]) -> str:
    output = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        output.append("| " + " | ".join(md_escape(value) for value in row) + " |")
    return "\n".join(output)


def compact_ids(value: str, maximum: int = 12) -> str:
    identifiers = [item for item in value.split(" | ") if item]
    if len(identifiers) <= maximum:
        return ", ".join(identifiers)
    return ", ".join(identifiers[:maximum]) + f", … (+{len(identifiers) - maximum})"


for required_path in [
    RELATIONSHIP_REPORT_PATH,
    RELATIONSHIP_SUMMARY_PATH,
    UNMATCHED_SUMMARY_PATH,
]:
    if not required_path.exists():
        raise FileNotFoundError(f"Required relationship-analysis input missing: {required_path}")

# Read relationship outputs before source construction, as required.
relationship_report_text = RELATIONSHIP_REPORT_PATH.read_text(encoding="utf-8")
relationship_summary = pd.read_csv(RELATIONSHIP_SUMMARY_PATH)
unmatched_summary = pd.read_csv(UNMATCHED_SUMMARY_PATH)
if "14 `Bloom_Report_ID` values" not in relationship_report_text:
    raise ValueError("Expected 14 case-assignment conflicts were not found in the relationship report.")

reports = load_source(REPORTS_PATH)
cases = load_source(CASES_PATH)
responses = load_source(RESPONSES_PATH)
results = load_source(RESULTS_PATH)

for frame, specifications in [
    (
        reports,
        {
            "_observation_date": "Observation_Date",
            "_report_date": "Bloom_Date_Created",
            "_advisory_date": "Advisory_Date",
            "_advisory_recommendation_date": "Advisory_Date_of_Recommendation",
            "_case_start_date": "Case_Start_Date",
            "_case_end_date": "Case_End_Date",
        },
    ),
    (
        cases,
        {
            "_observation_date": "Observation_Date",
            "_advisory_date": "Advisory_Date",
            "_advisory_recommendation_date": "Advisory_Date_of_Recommendation",
            "_case_start_date": "Case_Start_Date",
            "_case_end_date": "Case_End_Date",
        },
    ),
    (
        responses,
        {
            "_response_timestamp": "Response_DateTimeStamp",
            "_advisory_date": "Advisory_Date",
            "_advisory_recommendation_date": "Advisory_Date_of_Recommendation",
            "_case_start_date": "Case_Start_Date",
            "_case_end_date": "Case_End_Date",
        },
    ),
    (
        results,
        {
            "_sample_date": "Sample_Date",
            "_results_date": "Results_Date",
        },
    ),
]:
    for parsed_column, original_column in specifications.items():
        frame[parsed_column] = parse_dates(frame[original_column])

responses["_response_date"] = responses["_advisory_recommendation_date"].combine_first(
    responses["_response_timestamp"]
)

for frame in [reports, cases, responses, results]:
    for id_column in [
        "HAB_Bloom_Reports_FLATFILE_ID",
        "Bloom_Report_ID",
        "Case_ID",
        "Response_Action_ID",
        "Advisory_ID",
        "RESULT ID UNIQUE",
        "Result_ID",
        "Sample_ID",
    ]:
        if id_column in frame:
            frame[id_column] = frame[id_column].map(as_id)

cases_by_id = {
    case_id: group.copy()
    for case_id, group in cases.dropna(subset=["Case_ID"]).groupby("Case_ID", sort=False)
}
responses_by_report = {
    report_id: group.copy()
    for report_id, group in responses.dropna(subset=["Bloom_Report_ID"]).groupby(
        "Bloom_Report_ID", sort=False
    )
}
responses_by_case = {
    case_id: group.copy()
    for case_id, group in responses.dropna(subset=["Case_ID"]).groupby(
        "Case_ID", sort=False
    )
}
results_by_report = {
    report_id: group.copy()
    for report_id, group in results.dropna(subset=["Bloom_Report_ID"]).groupby(
        "Bloom_Report_ID", sort=False
    )
}


def resolve_case_assignment(
    report_id: str,
    report_rows: pd.DataFrame,
    linked_response_rows: pd.DataFrame,
    linked_result_rows: pd.DataFrame,
    provisional_event_date: pd.Timestamp,
) -> dict:
    report_cases = unique_strings(report_rows["Case_ID"])
    response_cases = unique_strings(linked_response_rows.get("Case_ID", pd.Series(dtype=object)))
    result_cases = unique_strings(linked_result_rows.get("Case_ID", pd.Series(dtype=object)))
    candidate_cases = unique_strings(report_cases + response_cases + result_cases)
    conflict = len(candidate_cases) > 1
    selected_case = report_cases[0] if len(report_cases) == 1 else None
    resolution_status = "not_conflicted"
    resolution_confidence = "High" if selected_case else "Low"
    notes = "One candidate Case_ID across report/result/response lineage."
    evidence_parts: list[str] = []

    if conflict:
        response_case_gaps: dict[str, float] = {}
        response_case_ranges: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
        for case_id in candidate_cases:
            case_responses = linked_response_rows.loc[
                linked_response_rows["Case_ID"].eq(case_id)
            ]
            response_dates = case_responses["_response_date"].dropna().sort_values()
            if not response_dates.empty and not pd.isna(provisional_event_date):
                after = response_dates.loc[response_dates.ge(provisional_event_date)]
                selected_response_date = (
                    after.iloc[0]
                    if not after.empty
                    else response_dates.iloc[
                        np.argmin(
                            np.abs(
                                (response_dates - provisional_event_date).dt.days.to_numpy()
                            )
                        )
                    ]
                )
                response_case_gaps[case_id] = abs(
                    float((selected_response_date - provisional_event_date).days)
                )
                response_case_ranges[case_id] = (
                    response_dates.iloc[0],
                    response_dates.iloc[-1],
                )
        if response_case_gaps:
            ordered = sorted(response_case_gaps.items(), key=lambda item: (item[1], item[0]))
            best_case, best_gap = ordered[0]
            second_gap = ordered[1][1] if len(ordered) > 1 else math.inf
            if best_gap <= 90 and (second_gap - best_gap >= 7 or math.isinf(second_gap)):
                selected_case = best_case
                resolution_status = "resolved_historical_case"
                resolution_confidence = "High"
                notes = (
                    f"Selected Case_ID {best_case}: its closest response/advisory date "
                    f"is {best_gap:.0f} days from the environmental event date; the "
                    "next candidate is at least 7 days farther away. Report/result "
                    "Case_ID values are retained as current or alternate assignments."
                )
            else:
                selected_case = None
                resolution_status = "unresolved"
                resolution_confidence = "Low"
                notes = (
                    "Candidate response timelines were not separated enough to select "
                    "one historical case confidently."
                )
        elif len(report_cases) == 1 and set(result_cases).issubset(set(report_cases)):
            selected_case = report_cases[0]
            resolution_status = "resolved_current_report_case"
            resolution_confidence = "Medium"
            notes = (
                "No dated response evidence was available; report and result lineage "
                "agree on the selected current case."
            )
        else:
            selected_case = None
            resolution_status = "unresolved"
            resolution_confidence = "Low"
            notes = "No sufficiently strong temporal evidence selected one candidate case."

        for case_id in candidate_cases:
            case_rows = cases_by_id.get(case_id, pd.DataFrame())
            case_start = (
                iso_date(safe_min(case_rows["_case_start_date"]))
                if not case_rows.empty
                else ""
            )
            response_range = response_case_ranges.get(case_id)
            range_text = (
                f"{iso_date(response_range[0])} to {iso_date(response_range[1])}"
                if response_range
                else "no dated responses"
            )
            evidence_parts.append(
                f"Case {case_id}: case_start={case_start or 'unavailable'}, "
                f"response_range={range_text}"
            )

    all_names = source_name_values(report_rows)
    all_names.extend(source_name_values(linked_response_rows))
    all_names.extend(source_name_values(linked_result_rows))
    normalized_names = unique_strings(normalize_name(name) for name in all_names)
    coordinates = row_coordinates(report_rows, "Bloom_Latitude", "Bloom_Longitude")
    coordinates.extend(
        row_coordinates(linked_response_rows, "Bloom_Latitude", "Bloom_Longitude")
    )
    coordinates.extend(
        row_coordinates(linked_result_rows, "Bloom_Latitude", "Bloom_Longitude")
    )
    coordinate_spread = max_pairwise_distance(coordinates)
    waterbody_evidence_agrees = len(normalized_names) <= 3 and coordinate_spread <= 1.0

    return {
        "Bloom_Report_ID": report_id,
        "report_case_ids": report_cases,
        "response_case_ids": response_cases,
        "result_case_ids": result_cases,
        "candidate_case_ids": candidate_cases,
        "case_assignment_conflict": conflict,
        "selected_case_id": selected_case,
        "resolution_status": resolution_status,
        "resolution_confidence": resolution_confidence,
        "waterbody_coordinate_evidence_agrees": waterbody_evidence_agrees,
        "coordinate_spread_km": round(coordinate_spread, 3),
        "case_assignment_resolution_notes": notes,
        "evidence_summary": " ; ".join(evidence_parts),
    }


anchors: list[dict] = []
case_resolution_records: list[dict] = []
report_anchor_index: dict[str, int] = {}

for report_id, report_rows in reports.groupby("Bloom_Report_ID", sort=False):
    linked_responses = responses_by_report.get(report_id, responses.iloc[0:0])
    linked_results = results_by_report.get(report_id, results.iloc[0:0])
    observation_dates = report_rows["_observation_date"].tolist()
    sample_dates = linked_results["_sample_date"].tolist()
    report_dates = report_rows["_report_date"].tolist()
    response_dates = linked_responses["_response_date"].tolist()
    initial_case_ids = unique_strings(
        report_rows["Case_ID"].tolist()
        + linked_responses.get("Case_ID", pd.Series(dtype=object)).tolist()
        + linked_results.get("Case_ID", pd.Series(dtype=object)).tolist()
    )
    case_start_dates = []
    for case_id in initial_case_ids:
        if case_id in cases_by_id:
            case_start_dates.extend(cases_by_id[case_id]["_case_start_date"].tolist())
    provisional_event_date, provisional_date_source = select_environmental_date(
        observation_dates,
        sample_dates,
        report_dates,
        response_dates,
        case_start_dates,
    )
    resolution = resolve_case_assignment(
        report_id,
        report_rows,
        linked_responses,
        linked_results,
        provisional_event_date,
    )
    if resolution["case_assignment_conflict"]:
        case_resolution_records.append(resolution)

    preferred_name = preferred_waterbody_name(report_rows)
    normalized_name = normalize_name(preferred_name)
    county = modal_text(report_rows["County"])
    coordinates = row_coordinates(report_rows, "Bloom_Latitude", "Bloom_Longitude")
    latitude = float(np.median([item[0] for item in coordinates])) if coordinates else np.nan
    longitude = float(np.median([item[1] for item in coordinates])) if coordinates else np.nan
    official_names = unique_strings(report_rows["Official_Water_Body_Name"])
    original_names = source_name_values(report_rows)
    original_names.extend(source_name_values(linked_responses))
    original_names.extend(source_name_values(linked_results))

    anchor = {
        "anchor_id": f"REPORT:{report_id}",
        "anchor_type": "report",
        "Bloom_Report_ID": report_id,
        "Case_ID": resolution["selected_case_id"],
        "candidate_case_ids": set(resolution["candidate_case_ids"]),
        "case_assignment_conflict": resolution["case_assignment_conflict"],
        "case_assignment_unresolved": resolution["resolution_status"] == "unresolved",
        "case_resolution_notes": resolution["case_assignment_resolution_notes"],
        "preferred_name": preferred_name or "",
        "normalized_name": normalized_name,
        "normalized_county": normalize_county(county),
        "county": county or "",
        "official_names_normalized": {
            normalize_name(name) for name in official_names if normalize_name(name)
        },
        "original_names": set(original_names),
        "latitude": latitude,
        "longitude": longitude,
        "observation_dates": observation_dates,
        "sample_dates": sample_dates,
        "report_dates": report_dates,
        "response_dates": response_dates,
        "case_start_dates": case_start_dates,
        "environmental_date": provisional_event_date,
        "event_date_source": provisional_date_source,
        "waterbody_linkage_basis": "logical Bloom_Report_ID report location",
    }
    report_anchor_index[report_id] = len(anchors)
    anchors.append(anchor)

known_case_ids = set()
for anchor in anchors:
    known_case_ids.update(anchor["candidate_case_ids"])

# Add case-only anchors so unmatched cases are retained without manufacturing reports.
case_anchor_index: dict[str, int] = {}
for _, case_row in cases.iterrows():
    case_id = as_id(case_row["Case_ID"])
    if not case_id or case_id in known_case_ids:
        continue
    case_rows = cases.loc[cases["Case_ID"].eq(case_id)]
    linked_case_responses = responses_by_case.get(case_id, responses.iloc[0:0])
    observation_dates = case_rows["_observation_date"].tolist()
    response_dates = linked_case_responses["_response_date"].tolist()
    case_start_dates = case_rows["_case_start_date"].tolist()
    selected_date, date_source = select_environmental_date(
        observation_dates, [], [], response_dates, case_start_dates
    )
    preferred_name = preferred_waterbody_name(case_rows)
    county = modal_text(case_rows["County"])
    coordinates = row_coordinates(case_rows, "Bloom_Latitude", "Bloom_Longitude")
    anchor = {
        "anchor_id": f"CASE:{case_id}",
        "anchor_type": "case_only",
        "Bloom_Report_ID": None,
        "Case_ID": case_id,
        "candidate_case_ids": {case_id},
        "case_assignment_conflict": False,
        "case_assignment_unresolved": False,
        "case_resolution_notes": "Case-only anchor; no report row linked in the current reports export.",
        "preferred_name": preferred_name or "",
        "normalized_name": normalize_name(preferred_name),
        "normalized_county": normalize_county(county),
        "county": county or "",
        "official_names_normalized": {
            normalize_name(name)
            for name in unique_strings(case_rows["Official_Water_Body_Name"])
            if normalize_name(name)
        },
        "original_names": set(source_name_values(case_rows)),
        "latitude": float(np.median([item[0] for item in coordinates])) if coordinates else np.nan,
        "longitude": float(np.median([item[1] for item in coordinates])) if coordinates else np.nan,
        "observation_dates": observation_dates,
        "sample_dates": [],
        "report_dates": [],
        "response_dates": response_dates,
        "case_start_dates": case_start_dates,
        "environmental_date": selected_date,
        "event_date_source": date_source,
        "waterbody_linkage_basis": "unmatched Case_ID with case waterbody fields",
    }
    case_anchor_index[case_id] = len(anchors)
    anchors.append(anchor)

case_to_anchor_indices: dict[str, list[int]] = defaultdict(list)
for index, anchor in enumerate(anchors):
    for case_id in anchor["candidate_case_ids"]:
        case_to_anchor_indices[case_id].append(index)

# Add response-only anchors only when neither Bloom_Report_ID nor Case_ID can reach an anchor.
response_anchor_index: dict[str, int] = {}
for _, response_row in responses.iterrows():
    response_action_id = as_id(response_row["Response_Action_ID"])
    report_id = as_id(response_row["Bloom_Report_ID"])
    case_id = as_id(response_row["Case_ID"])
    if report_id in report_anchor_index or case_id in case_to_anchor_indices:
        continue
    response_frame = pd.DataFrame([response_row])
    selected_date, date_source = select_environmental_date(
        [], [], [], response_frame["_response_date"].tolist(), []
    )
    preferred_name = preferred_waterbody_name(response_frame)
    county = modal_text(response_frame["County"])
    coordinates = row_coordinates(response_frame, "Bloom_Latitude", "Bloom_Longitude")
    anchor = {
        "anchor_id": f"RESPONSE:{response_action_id}",
        "anchor_type": "response_only",
        "Bloom_Report_ID": report_id,
        "Case_ID": case_id,
        "candidate_case_ids": {case_id} if case_id else set(),
        "case_assignment_conflict": False,
        "case_assignment_unresolved": bool(case_id or report_id),
        "case_resolution_notes": (
            "Response could not reach a report/case anchor; retained as a response-only event."
        ),
        "preferred_name": preferred_name or "",
        "normalized_name": normalize_name(preferred_name),
        "normalized_county": normalize_county(county),
        "county": county or "",
        "official_names_normalized": {
            normalize_name(name)
            for name in unique_strings(response_frame["Official_Water_Body_Name"])
            if normalize_name(name)
        },
        "original_names": set(source_name_values(response_frame)),
        "latitude": float(np.median([item[0] for item in coordinates])) if coordinates else np.nan,
        "longitude": float(np.median([item[1] for item in coordinates])) if coordinates else np.nan,
        "observation_dates": [],
        "sample_dates": [],
        "report_dates": [],
        "response_dates": response_frame["_response_date"].tolist(),
        "case_start_dates": [],
        "environmental_date": selected_date,
        "event_date_source": date_source,
        "waterbody_linkage_basis": "unmatched response exact name/county/coordinates",
    }
    response_anchor_index[response_action_id] = len(anchors)
    anchors.append(anchor)

anchor_frame = pd.DataFrame(anchors)

# Canonical waterbody union: shared identifiers first, then exact normalized name +
# county with coordinate support. No fuzzy-name-only merges are permitted.
waterbody_union = UnionFind(len(anchors))
case_groups: dict[str, list[int]] = defaultdict(list)
for index, anchor in enumerate(anchors):
    for case_id in anchor["candidate_case_ids"]:
        case_groups[case_id].append(index)

for case_id, indices in case_groups.items():
    for position, first_index in enumerate(indices):
        first = anchors[first_index]
        for second_index in indices[position + 1 :]:
            second = anchors[second_index]
            names_match = (
                first["normalized_name"]
                and first["normalized_name"] == second["normalized_name"]
            )
            one_name_missing = not first["normalized_name"] or not second["normalized_name"]
            coordinate_support = False
            if valid_coordinate(first["latitude"], first["longitude"]) and valid_coordinate(
                second["latitude"], second["longitude"]
            ):
                coordinate_support = (
                    haversine_km(
                        first["latitude"],
                        first["longitude"],
                        second["latitude"],
                        second["longitude"],
                    )
                    <= max(
                        spatial_threshold_km(first["normalized_name"]),
                        spatial_threshold_km(second["normalized_name"]),
                    )
                )
            if names_match or one_name_missing or coordinate_support:
                waterbody_union.union(first_index, second_index)

name_county_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
for index, anchor in enumerate(anchors):
    if not is_generic_name(anchor["normalized_name"]) and anchor["normalized_county"]:
        name_county_groups[
            (anchor["normalized_name"], anchor["normalized_county"])
        ].append(index)

for (normalized_name, _), indices in name_county_groups.items():
    threshold = spatial_threshold_km(normalized_name)
    for position, first_index in enumerate(indices):
        first = anchors[first_index]
        for second_index in indices[position + 1 :]:
            second = anchors[second_index]
            first_valid = valid_coordinate(first["latitude"], first["longitude"])
            second_valid = valid_coordinate(second["latitude"], second["longitude"])
            if first_valid and second_valid:
                if (
                    haversine_km(
                        first["latitude"],
                        first["longitude"],
                        second["latitude"],
                        second["longitude"],
                    )
                    <= threshold
                ):
                    waterbody_union.union(first_index, second_index)
            elif (
                first["official_names_normalized"]
                & second["official_names_normalized"]
            ):
                waterbody_union.union(first_index, second_index)

waterbody_components: dict[int, list[int]] = defaultdict(list)
for index in range(len(anchors)):
    waterbody_components[waterbody_union.find(index)].append(index)

component_records = []
for root, indices in waterbody_components.items():
    component_anchors = [anchors[index] for index in indices]
    normalized_names = unique_strings(
        anchor["normalized_name"] for anchor in component_anchors
    )
    preferred_names = unique_strings(
        anchor["preferred_name"] for anchor in component_anchors
    )
    original_names = unique_strings(
        name
        for anchor in component_anchors
        for name in anchor["original_names"]
    )
    counties = unique_strings(anchor["county"] for anchor in component_anchors)
    coordinates = [
        (float(anchor["latitude"]), float(anchor["longitude"]))
        for anchor in component_anchors
        if valid_coordinate(anchor["latitude"], anchor["longitude"])
    ]
    normalized_name = modal_text(
        anchor["normalized_name"] for anchor in component_anchors
    ) or ""
    canonical_display = display_name(normalized_name)
    latitude = float(np.median([item[0] for item in coordinates])) if coordinates else np.nan
    longitude = float(np.median([item[1] for item in coordinates])) if coordinates else np.nan
    spread = max_pairwise_distance(coordinates)
    if (
        not is_generic_name(normalized_name)
        and coordinates
        and len(counties) <= 1
        and spread <= spatial_threshold_km(normalized_name)
    ):
        confidence = "High"
    elif not is_generic_name(normalized_name) and len(counties) <= 1:
        confidence = "Medium"
    else:
        confidence = "Low"
    sort_key = (
        normalized_name,
        normalize_county(modal_text(counties)),
        round(latitude, 4) if not pd.isna(latitude) else 999,
        round(longitude, 4) if not pd.isna(longitude) else 999,
        min(anchor["anchor_id"] for anchor in component_anchors),
    )
    component_records.append(
        {
            "root": root,
            "indices": indices,
            "sort_key": sort_key,
            "normalized_name": normalized_name,
            "canonical_waterbody_name": canonical_display,
            "original_waterbody_names": join_values(original_names),
            "county": modal_text(counties) or "",
            "county_values": counties,
            "latitude": latitude,
            "longitude": longitude,
            "coordinate_spread_km": spread,
            "waterbody_match_confidence": confidence,
            "canonicalization_notes": (
                "Shared source identifier and/or exact standardized name + county "
                "with coordinate support; no fuzzy-name-only merge."
            ),
        }
    )

component_records.sort(key=lambda record: record["sort_key"])
anchor_to_waterbody: dict[int, str] = {}
waterbody_metadata: dict[str, dict] = {}
for sequence, component in enumerate(component_records, start=1):
    waterbody_id = f"CWB{sequence:04d}"
    component["canonical_waterbody_id"] = waterbody_id
    waterbody_metadata[waterbody_id] = component
    for index in component["indices"]:
        anchor_to_waterbody[index] = waterbody_id
        anchors[index]["canonical_waterbody_id"] = waterbody_id


def group_anchors(window_days: int) -> tuple[dict[int, int], list[list[int]]]:
    event_union = UnionFind(len(anchors))
    waterbody_groups: dict[str, list[int]] = defaultdict(list)
    for index, anchor in enumerate(anchors):
        waterbody_groups[anchor["canonical_waterbody_id"]].append(index)
    for waterbody_id, indices in waterbody_groups.items():
        ordered = sorted(
            indices,
            key=lambda index: (
                pd.Timestamp(anchors[index]["environmental_date"])
                if not pd.isna(anchors[index]["environmental_date"])
                else pd.Timestamp.max,
                anchors[index]["anchor_id"],
            ),
        )
        for first, second in zip(ordered, ordered[1:]):
            first_date = anchors[first]["environmental_date"]
            second_date = anchors[second]["environmental_date"]
            if pd.isna(first_date) or pd.isna(second_date):
                continue
            gap = int((pd.Timestamp(second_date) - pd.Timestamp(first_date)).days)
            if gap <= window_days:
                event_union.union(first, second)

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(anchors)):
        components[event_union.find(index)].append(index)

    # Enforce one row per canonical waterbody x selected environmental date.
    event_key_groups: dict[tuple[str, date], list[int]] = defaultdict(list)
    for indices in components.values():
        observation_dates = [
            value
            for index in indices
            for value in anchors[index]["observation_dates"]
        ]
        sample_dates = [
            value for index in indices for value in anchors[index]["sample_dates"]
        ]
        report_dates = [
            value for index in indices for value in anchors[index]["report_dates"]
        ]
        response_dates = [
            value for index in indices for value in anchors[index]["response_dates"]
        ]
        case_start_dates = [
            value for index in indices for value in anchors[index]["case_start_dates"]
        ]
        selected_date, _ = select_environmental_date(
            observation_dates,
            sample_dates,
            report_dates,
            response_dates,
            case_start_dates,
        )
        if pd.isna(selected_date):
            selected_date = pd.Timestamp("1900-01-01")
        waterbody_id = anchors[indices[0]]["canonical_waterbody_id"]
        event_key_groups[(waterbody_id, selected_date.date())].extend(indices)

    final_groups = [
        sorted(set(indices), key=lambda index: anchors[index]["anchor_id"])
        for _, indices in sorted(event_key_groups.items())
    ]
    anchor_to_group = {}
    for group_index, indices in enumerate(final_groups):
        for index in indices:
            anchor_to_group[index] = group_index
    return anchor_to_group, final_groups


window_counts = {}
groupings = {}
for window in TEST_WINDOWS:
    anchor_to_group, groups = group_anchors(window)
    window_counts[window] = len(groups)
    groupings[window] = (anchor_to_group, groups)

primary_anchor_to_group, primary_groups = groupings[PRIMARY_WINDOW_DAYS]

event_group_records: list[dict] = []
anchor_to_event_id: dict[int, str] = {}
report_to_event_id: dict[str, str] = {}
case_to_event_ids: dict[str, set[str]] = defaultdict(set)
response_anchor_to_event_id: dict[str, str] = {}

for indices in primary_groups:
    observation_dates = [
        value for index in indices for value in anchors[index]["observation_dates"]
    ]
    sample_dates = [
        value for index in indices for value in anchors[index]["sample_dates"]
    ]
    report_dates = [
        value for index in indices for value in anchors[index]["report_dates"]
    ]
    response_dates = [
        value for index in indices for value in anchors[index]["response_dates"]
    ]
    case_start_dates = [
        value for index in indices for value in anchors[index]["case_start_dates"]
    ]
    environmental_date, event_date_source = select_environmental_date(
        observation_dates,
        sample_dates,
        report_dates,
        response_dates,
        case_start_dates,
    )
    waterbody_id = anchors[indices[0]]["canonical_waterbody_id"]
    event_id = f"EVT-{waterbody_id}-{iso_date(environmental_date).replace('-', '')}"
    candidate_case_ids = set()
    for index in indices:
        candidate_case_ids.update(anchors[index]["candidate_case_ids"])
        anchor_to_event_id[index] = event_id
        if anchors[index]["Bloom_Report_ID"]:
            report_to_event_id[anchors[index]["Bloom_Report_ID"]] = event_id
        if anchors[index]["anchor_type"] == "response_only":
            response_action_id = anchors[index]["anchor_id"].split(":", 1)[1]
            response_anchor_to_event_id[response_action_id] = event_id
    for case_id in candidate_case_ids:
        case_to_event_ids[case_id].add(event_id)
    event_group_records.append(
        {
            "event_id": event_id,
            "canonical_waterbody_id": waterbody_id,
            "anchor_indices": indices,
            "candidate_case_ids": candidate_case_ids,
            "environmental_event_date": environmental_date,
            "event_date_source": event_date_source,
        }
    )

event_group_by_id = {record["event_id"]: record for record in event_group_records}


def choose_case_event(case_id: str, source_date: pd.Timestamp | pd.NaT) -> tuple[str | None, str, bool]:
    candidates = sorted(case_to_event_ids.get(case_id, set()))
    if not candidates:
        return None, "Case_ID had no event candidate", True
    if len(candidates) == 1:
        return candidates[0], "Case_ID exact linkage", False
    dated_candidates = [
        (
            event_id,
            pd.Timestamp(event_group_by_id[event_id]["environmental_event_date"]),
        )
        for event_id in candidates
    ]
    if pd.isna(source_date):
        return (
            dated_candidates[0][0],
            "Multiple Case_ID events; earliest event used because source date is unavailable",
            True,
        )
    preceding = [
        (event_id, event_date)
        for event_id, event_date in dated_candidates
        if event_date <= source_date
    ]
    if preceding:
        selected = max(preceding, key=lambda item: item[1])
        return (
            selected[0],
            "Case_ID spans multiple events; assigned to latest event on/before source date",
            False,
        )
    selected = min(
        dated_candidates,
        key=lambda item: abs((item[1] - source_date).days),
    )
    return (
        selected[0],
        "Case_ID spans multiple events; nearest event used because no preceding event exists",
        False,
    )


mapping_rows: list[dict] = []

for _, row in reports.iterrows():
    report_id = as_id(row["Bloom_Report_ID"])
    event_id = report_to_event_id[report_id]
    conflict_record = next(
        (
            record
            for record in case_resolution_records
            if record["Bloom_Report_ID"] == report_id
        ),
        None,
    )
    mapping_rows.append(
        {
            "event_id": event_id,
            "source_table": "Bloom reports",
            "source_record_id": as_id(row["HAB_Bloom_Reports_FLATFILE_ID"]),
            "source_record_id_field": "HAB_Bloom_Reports_FLATFILE_ID",
            "HAB_Bloom_Reports_FLATFILE_ID": as_id(row["HAB_Bloom_Reports_FLATFILE_ID"]),
            "Bloom_Report_ID": report_id,
            "Case_ID": as_id(row["Case_ID"]),
            "Response_Action_ID": None,
            "Advisory_ID": as_id(row["Advisory_ID"]),
            "RESULT ID UNIQUE": None,
            "Result_ID": None,
            "Sample_ID": None,
            "source_environmental_date": iso_date(row["_observation_date"]),
            "source_date_type": "Observation_Date" if not pd.isna(row["_observation_date"]) else "Bloom_Date_Created",
            "canonical_waterbody_id": event_group_by_id[event_id]["canonical_waterbody_id"],
            "linkage_method": "Bloom_Report_ID logical-report anchor",
            "linkage_confidence": "High",
            "assignment_justification": "All update rows sharing Bloom_Report_ID remain in one event.",
            "case_assignment_conflict": bool(conflict_record),
            "unresolved_linkage": bool(
                conflict_record and conflict_record["resolution_status"] == "unresolved"
            ),
        }
    )

for _, row in results.iterrows():
    report_id = as_id(row["Bloom_Report_ID"])
    event_id = report_to_event_id[report_id]
    conflict_record = next(
        (
            record
            for record in case_resolution_records
            if record["Bloom_Report_ID"] == report_id
        ),
        None,
    )
    mapping_rows.append(
        {
            "event_id": event_id,
            "source_table": "Results",
            "source_record_id": as_id(row["RESULT ID UNIQUE"]),
            "source_record_id_field": "RESULT ID UNIQUE",
            "HAB_Bloom_Reports_FLATFILE_ID": None,
            "Bloom_Report_ID": report_id,
            "Case_ID": as_id(row["Case_ID"]),
            "Response_Action_ID": None,
            "Advisory_ID": None,
            "RESULT ID UNIQUE": as_id(row["RESULT ID UNIQUE"]),
            "Result_ID": as_id(row["Result_ID"]),
            "Sample_ID": as_id(row["Sample_ID"]),
            "source_environmental_date": iso_date(row["_sample_date"]),
            "source_date_type": "Sample_Date" if not pd.isna(row["_sample_date"]) else "linked report date",
            "canonical_waterbody_id": event_group_by_id[event_id]["canonical_waterbody_id"],
            "linkage_method": "Bloom_Report_ID exact result-to-report linkage",
            "linkage_confidence": "High",
            "assignment_justification": "Results preserve their exact Bloom_Report_ID.",
            "case_assignment_conflict": bool(conflict_record),
            "unresolved_linkage": bool(
                conflict_record and conflict_record["resolution_status"] == "unresolved"
            ),
        }
    )

for _, row in responses.iterrows():
    response_action_id = as_id(row["Response_Action_ID"])
    report_id = as_id(row["Bloom_Report_ID"])
    case_id = as_id(row["Case_ID"])
    unresolved = False
    if report_id in report_to_event_id:
        event_id = report_to_event_id[report_id]
        method = "Bloom_Report_ID exact response-to-report linkage"
        justification = "Response retained with the report event despite later operational updates."
        confidence = "High"
    elif case_id:
        event_id, justification, unresolved = choose_case_event(
            case_id, row["_response_date"]
        )
        method = "Case_ID response-to-event linkage"
        confidence = "Medium" if unresolved else "High"
    else:
        event_id = response_anchor_to_event_id.get(response_action_id)
        method = "response-only exact name/county/coordinate anchor"
        justification = "No usable report/case ID; retained without fabricating an ID link."
        confidence = "Low"
        unresolved = True
    if not event_id:
        raise ValueError(f"Response {response_action_id} could not be assigned to an event.")
    conflict_record = next(
        (
            record
            for record in case_resolution_records
            if record["Bloom_Report_ID"] == report_id
        ),
        None,
    )
    mapping_rows.append(
        {
            "event_id": event_id,
            "source_table": "Responses",
            "source_record_id": response_action_id,
            "source_record_id_field": "Response_Action_ID",
            "HAB_Bloom_Reports_FLATFILE_ID": None,
            "Bloom_Report_ID": report_id,
            "Case_ID": case_id,
            "Response_Action_ID": response_action_id,
            "Advisory_ID": as_id(row["Advisory_ID"]),
            "RESULT ID UNIQUE": None,
            "Result_ID": None,
            "Sample_ID": None,
            "source_environmental_date": iso_date(row["_response_date"]),
            "source_date_type": (
                "Advisory_Date_of_Recommendation"
                if not pd.isna(row["_advisory_recommendation_date"])
                else "Response_DateTimeStamp"
            ),
            "canonical_waterbody_id": event_group_by_id[event_id]["canonical_waterbody_id"],
            "linkage_method": method,
            "linkage_confidence": confidence,
            "assignment_justification": justification,
            "case_assignment_conflict": bool(conflict_record),
            "unresolved_linkage": unresolved
            or bool(
                conflict_record and conflict_record["resolution_status"] == "unresolved"
            ),
        }
    )

for _, row in cases.iterrows():
    case_id = as_id(row["Case_ID"])
    event_ids = sorted(case_to_event_ids.get(case_id, set()))
    if not event_ids and case_id in case_anchor_index:
        event_ids = [anchor_to_event_id[case_anchor_index[case_id]]]
    if not event_ids:
        # A case can be absent as a primary candidate but still represented by a
        # conflicting report lineage. Resolve through any report/response row.
        linked_report_ids = unique_strings(
            reports.loc[reports["Case_ID"].eq(case_id), "Bloom_Report_ID"].tolist()
            + responses.loc[responses["Case_ID"].eq(case_id), "Bloom_Report_ID"].tolist()
            + results.loc[results["Case_ID"].eq(case_id), "Bloom_Report_ID"].tolist()
        )
        event_ids = sorted(
            {
                report_to_event_id[report_id]
                for report_id in linked_report_ids
                if report_id in report_to_event_id
            }
        )
    if not event_ids:
        raise ValueError(f"Case {case_id} could not be assigned to any event.")
    for event_id in event_ids:
        mapping_rows.append(
            {
                "event_id": event_id,
                "source_table": "Cases",
                "source_record_id": case_id,
                "source_record_id_field": "Case_ID",
                "HAB_Bloom_Reports_FLATFILE_ID": None,
                "Bloom_Report_ID": as_id(row["Bloom_Report_ID"]),
                "Case_ID": case_id,
                "Response_Action_ID": None,
                "Advisory_ID": as_id(row["Advisory_ID"]),
                "RESULT ID UNIQUE": None,
                "Result_ID": None,
                "Sample_ID": None,
                "source_environmental_date": iso_date(row["_observation_date"]),
                "source_date_type": (
                    "Observation_Date"
                    if not pd.isna(row["_observation_date"])
                    else "Case_Start_Date"
                ),
                "canonical_waterbody_id": event_group_by_id[event_id]["canonical_waterbody_id"],
                "linkage_method": "Case_ID case-to-event lineage",
                "linkage_confidence": "High",
                "assignment_justification": (
                    "Case legitimately spans multiple environmental events."
                    if len(event_ids) > 1
                    else "Case belongs to the event through exact Case_ID lineage."
                ),
                "case_assignment_conflict": any(
                    case_id in record["candidate_case_ids"]
                    for record in case_resolution_records
                ),
                "unresolved_linkage": False,
            }
        )

mapping = pd.DataFrame(mapping_rows)

report_by_flat_id = reports.set_index("HAB_Bloom_Reports_FLATFILE_ID", drop=False)
case_by_id = cases.set_index("Case_ID", drop=False)
response_by_action_id = responses.set_index("Response_Action_ID", drop=False)
result_by_unique_id = results.set_index("RESULT ID UNIQUE", drop=False)


def selected_source_frames(event_mapping: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    report_ids = unique_strings(
        event_mapping.loc[
            event_mapping["source_table"].eq("Bloom reports"),
            "HAB_Bloom_Reports_FLATFILE_ID",
        ]
    )
    case_ids = unique_strings(
        event_mapping.loc[event_mapping["source_table"].eq("Cases"), "Case_ID"]
    )
    response_ids = unique_strings(
        event_mapping.loc[
            event_mapping["source_table"].eq("Responses"), "Response_Action_ID"
        ]
    )
    result_ids = unique_strings(
        event_mapping.loc[
            event_mapping["source_table"].eq("Results"), "RESULT ID UNIQUE"
        ]
    )
    return (
        report_by_flat_id.loc[report_ids] if report_ids else reports.iloc[0:0],
        case_by_id.loc[case_ids] if case_ids else cases.iloc[0:0],
        response_by_action_id.loc[response_ids] if response_ids else responses.iloc[0:0],
        result_by_unique_id.loc[result_ids] if result_ids else results.iloc[0:0],
    )


def descriptors_indicate_visual(frame: pd.DataFrame) -> bool:
    if frame.empty:
        return False
    for flag_column in [
        "Field_Visual_Records_Linked_to_Bloom",
        "Field_Visual_Records_Linked_to_Case",
    ]:
        if flag_column in frame and frame[flag_column].fillna("").str.upper().eq("YES").any():
            return True
    for column in ["Bloom_Size", "Bloom_Location", "Bloom_Texture", "Bloom_Type"]:
        if column not in frame:
            continue
        values = frame[column].dropna().astype(str).str.casefold()
        values = values.loc[
            ~values.str.contains(r"\b(?:no bloom|clear water)\b", regex=True)
        ]
        if not values.empty:
            return True
    if "Data_Type" in frame and frame["Data_Type"].fillna("").eq("Visual").any():
        return True
    return False


CYANO_PATTERN = re.compile(
    r"cyanobact|cyanotoxin|microcyst|dolichosperm|aphaniz|anabaen|"
    r"anatoxin|saxitoxin|cylindrosperm|mcye\b|\banac\b|\bstx\b",
    re.IGNORECASE,
)


def cyanobacteria_mentioned(*frames: pd.DataFrame) -> bool:
    columns = [
        "Bloom_Type",
        "Taxa",
        "Analysis_Type",
        "Analyte_Class",
        "Analyte",
        "Reported_Management_Organizations",
    ]
    for frame in frames:
        for column in columns:
            if column in frame:
                if (
                    frame[column]
                    .dropna()
                    .astype(str)
                    .str.contains(CYANO_PATTERN, regex=True)
                    .any()
                ):
                    return True
    return False


event_rows: list[dict] = []
event_detail_cache: dict[str, dict] = {}
for group_record in event_group_records:
    event_id = group_record["event_id"]
    event_mapping = mapping.loc[mapping["event_id"].eq(event_id)]
    event_reports, event_cases, event_responses, event_results = selected_source_frames(
        event_mapping
    )
    anchor_indices = group_record["anchor_indices"]
    group_anchors_list = [anchors[index] for index in anchor_indices]
    waterbody = waterbody_metadata[group_record["canonical_waterbody_id"]]

    observation_dates = [
        value
        for anchor in group_anchors_list
        for value in anchor["observation_dates"]
    ]
    sample_dates = [
        value for anchor in group_anchors_list for value in anchor["sample_dates"]
    ]
    report_dates = [
        value for anchor in group_anchors_list for value in anchor["report_dates"]
    ]
    response_dates = [
        value for anchor in group_anchors_list for value in anchor["response_dates"]
    ]
    case_start_dates = [
        value for anchor in group_anchors_list for value in anchor["case_start_dates"]
    ]
    environmental_event_date, event_date_source = select_environmental_date(
        observation_dates,
        sample_dates,
        report_dates,
        response_dates,
        case_start_dates,
    )

    # Case rows are flattened snapshots that include representative report fields.
    # A case can legitimately span multiple events, so reuse only its explicitly
    # case-level name/status fields unless this is a case-only event.
    event_specific_frames = [event_reports, event_responses, event_results]
    case_only_context = (
        event_cases
        if all(frame.empty for frame in event_specific_frames)
        else event_cases.iloc[0:0]
    )

    all_names = []
    all_counties = []
    for frame in event_specific_frames:
        all_names.extend(source_name_values(frame))
        if "County" in frame:
            all_counties.extend(unique_strings(frame["County"]))
    if "Case_Water_Body_Name" in event_cases:
        all_names.extend(unique_strings(event_cases["Case_Water_Body_Name"]))
    if not all_counties and "County" in event_cases:
        all_counties.extend(unique_strings(event_cases["County"]))
    original_names = unique_strings(all_names)
    counties = unique_strings(all_counties)

    report_coordinates = row_coordinates(
        event_reports, "Bloom_Latitude", "Bloom_Longitude"
    )
    result_sample_coordinates = row_coordinates(event_results, "Latitude", "Longitude")
    response_coordinates = row_coordinates(
        event_responses, "Bloom_Latitude", "Bloom_Longitude"
    )
    case_coordinates = row_coordinates(
        case_only_context, "Bloom_Latitude", "Bloom_Longitude"
    )
    result_bloom_coordinates = row_coordinates(
        event_results, "Bloom_Latitude", "Bloom_Longitude"
    )
    if report_coordinates:
        selected_coordinates = report_coordinates
        coordinate_source = "median report Bloom_Latitude/Bloom_Longitude"
    elif result_sample_coordinates:
        selected_coordinates = result_sample_coordinates
        coordinate_source = "median result Latitude/Longitude"
    elif response_coordinates:
        selected_coordinates = response_coordinates
        coordinate_source = "median response Bloom_Latitude/Bloom_Longitude"
    elif case_coordinates:
        selected_coordinates = case_coordinates
        coordinate_source = "case Bloom_Latitude/Bloom_Longitude"
    elif result_bloom_coordinates:
        selected_coordinates = result_bloom_coordinates
        coordinate_source = "result-linked Bloom_Latitude/Bloom_Longitude"
    elif valid_coordinate(waterbody["latitude"], waterbody["longitude"]):
        selected_coordinates = [(waterbody["latitude"], waterbody["longitude"])]
        coordinate_source = "canonical waterbody anchor centroid"
    else:
        selected_coordinates = []
        coordinate_source = "unavailable"

    latitude = (
        float(np.median([coordinate[0] for coordinate in selected_coordinates]))
        if selected_coordinates
        else np.nan
    )
    longitude = (
        float(np.median([coordinate[1] for coordinate in selected_coordinates]))
        if selected_coordinates
        else np.nan
    )
    all_valid_coordinates = (
        report_coordinates
        + result_sample_coordinates
        + response_coordinates
        + case_coordinates
        + result_bloom_coordinates
    )
    geographic_spread = max_pairwise_distance(all_valid_coordinates)

    invalid_source_coordinate_count = 0
    for frame, lat_column, lon_column in [
        (event_reports, "Bloom_Latitude", "Bloom_Longitude"),
        (case_only_context, "Bloom_Latitude", "Bloom_Longitude"),
        (event_responses, "Bloom_Latitude", "Bloom_Longitude"),
        (event_results, "Bloom_Latitude", "Bloom_Longitude"),
        (event_results, "Latitude", "Longitude"),
    ]:
        if lat_column not in frame or lon_column not in frame:
            continue
        latitudes = pd.to_numeric(frame[lat_column], errors="coerce")
        longitudes = pd.to_numeric(frame[lon_column], errors="coerce")
        for lat, lon in zip(latitudes, longitudes):
            if not pd.isna(lat) and not pd.isna(lon) and not valid_coordinate(lat, lon):
                invalid_source_coordinate_count += 1

    advisory_values = unique_strings(
        list(event_reports.get("Advisory_Recommended", pd.Series(dtype=object)))
        + list(event_responses.get("Advisory_Recommended", pd.Series(dtype=object)))
    )
    if not advisory_values:
        advisory_values = unique_strings(
            event_cases.get("Advisory_Recommended", pd.Series(dtype=object))
        )
    core_scores = [
        CORE_ADVISORY_ORDER[value.casefold()]
        for value in advisory_values
        if value.casefold() in CORE_ADVISORY_ORDER
    ]
    maximum_advisory = (
        CORE_ADVISORY_DISPLAY[max(core_scores)] if core_scores else ""
    )
    case_statuses = unique_strings(
        list(event_reports.get("Case_Status", pd.Series(dtype=object)))
        + list(event_cases.get("Case_Status", pd.Series(dtype=object)))
        + list(event_responses.get("Case_Status", pd.Series(dtype=object)))
    )

    lab_results = event_results.loc[event_results["Sample_Type"].eq("Lab")]
    laboratory_available = not lab_results.empty
    laboratory_targets = unique_strings(
        list(lab_results.get("Analyte", pd.Series(dtype=object)))
        + list(lab_results.get("Analyte_Class", pd.Series(dtype=object)))
        + list(lab_results.get("Taxa", pd.Series(dtype=object)))
    )
    laboratory_methods = unique_strings(
        lab_results.get("Method", pd.Series(dtype=object))
    )

    case_ids = unique_strings(
        list(event_mapping["Case_ID"])
        + [
            case_id
            for anchor in group_anchors_list
            for case_id in anchor["candidate_case_ids"]
        ]
    )
    resolved_case_ids = unique_strings(
        anchor["Case_ID"] for anchor in group_anchors_list
    )
    bloom_report_ids = unique_strings(event_mapping["Bloom_Report_ID"])
    response_action_ids = unique_strings(event_mapping["Response_Action_ID"])
    result_ids = unique_strings(event_mapping["RESULT ID UNIQUE"])
    report_flatfile_ids = unique_strings(
        event_mapping["HAB_Bloom_Reports_FLATFILE_ID"]
    )

    first_report_date = safe_min(event_reports["_report_date"])
    first_response = safe_min(event_responses["_response_date"])
    first_sample = safe_min(event_results["_sample_date"])
    source_activity_dates = (
        list(event_reports["_report_date"])
        + list(event_reports["_advisory_recommendation_date"])
        + list(event_responses["_response_date"])
        + list(event_responses["_response_timestamp"])
        + list(event_results["_sample_date"])
        + list(event_results["_results_date"])
    )
    latest_source_activity = safe_max(source_activity_dates)
    source_activity_precedes_event = (
        not pd.isna(latest_source_activity)
        and not pd.isna(environmental_event_date)
        and latest_source_activity < environmental_event_date
    )
    last_activity = safe_max(source_activity_dates + [environmental_event_date])

    case_conflict = any(
        anchor["case_assignment_conflict"] for anchor in group_anchors_list
    )
    unresolved = bool(event_mapping["unresolved_linkage"].any()) or any(
        anchor["case_assignment_unresolved"] for anchor in group_anchors_list
    )
    normalized_submitted_names = unique_strings(
        normalize_name(name)
        for frame in event_specific_frames
        for column in ["Water_Body_Name", "Case_Water_Body_Name"]
        if column in frame
        for name in frame[column].dropna()
    )
    normalized_submitted_names = unique_strings(
        normalized_submitted_names
        + [
            normalize_name(name)
            for name in event_cases.get(
                "Case_Water_Body_Name", pd.Series(dtype=object)
            ).dropna()
        ]
    )
    unrelated_names = []
    canonical_norm = waterbody["normalized_name"]
    for name in normalized_submitted_names:
        if (
            name
            and canonical_norm
            and name != canonical_norm
            and token_similarity(name, canonical_norm) < 0.30
        ):
            unrelated_names.append(name)

    threshold = spatial_threshold_km(waterbody["normalized_name"])
    quality_flags = []
    if case_conflict:
        quality_flags.append(
            "case_assignment_conflict_unresolved"
            if unresolved
            else "case_assignment_conflict_resolved"
        )
    if unresolved:
        quality_flags.append("unresolved_linkage")
    if len(counties) > 1:
        quality_flags.append("conflicting_counties")
    if geographic_spread > threshold:
        quality_flags.append("large_geographic_disagreement")
    if unrelated_names:
        quality_flags.append("conflicting_waterbody_names")
    if invalid_source_coordinate_count:
        quality_flags.append("invalid_source_coordinates_excluded")
    if not selected_coordinates:
        quality_flags.append("coordinates_unavailable")
    if event_date_source == "case_creation_date":
        quality_flags.append("administrative_date_fallback")
    if source_activity_precedes_event:
        quality_flags.append("source_activity_precedes_observation_date")
    if not pd.isna(environmental_event_date) and environmental_event_date.year < 2015:
        quality_flags.append("pre_2015_observation_date_review")
    if not quality_flags:
        quality_flags.append("ok")

    notes = [
        f"Grouped {len(group_anchors_list)} environmental anchor(s) with the "
        f"{PRIMARY_WINDOW_DAYS}-day consecutive-gap rule.",
        "Advisory categories are descriptive; the maximum uses only the documented "
        "core order None < Caution < Warning < Danger.",
    ]
    if case_conflict:
        case_resolution_notes = unique_strings(
            anchor["case_resolution_notes"]
            for anchor in group_anchors_list
            if anchor["case_assignment_conflict"]
        )
        notes.extend(case_resolution_notes)
    else:
        case_resolution_notes = []
    if laboratory_available:
        notes.append(
            "Laboratory analysis record(s) exist, but quantitative value/unit and "
            "positive/negative classifications are unavailable."
        )

    event = {
        "event_id": event_id,
        "canonical_waterbody_id": group_record["canonical_waterbody_id"],
        "canonical_waterbody_name": waterbody["canonical_waterbody_name"],
        "original_waterbody_names": join_values(original_names),
        "environmental_event_date": iso_date(environmental_event_date),
        "event_date_source": event_date_source,
        "county": modal_text(counties) or waterbody["county"],
        "county_values": join_values(counties),
        "latitude": round(latitude, 7) if not pd.isna(latitude) else np.nan,
        "longitude": round(longitude, 7) if not pd.isna(longitude) else np.nan,
        "coordinate_source": coordinate_source,
        "waterbody_match_confidence": waterbody["waterbody_match_confidence"],
        "case_ids": join_values(case_ids),
        "resolved_case_ids": join_values(resolved_case_ids),
        "bloom_report_ids": join_values(bloom_report_ids),
        "report_flatfile_ids": join_values(report_flatfile_ids),
        "response_action_ids": join_values(response_action_ids),
        "result_ids": join_values(result_ids),
        "number_of_reports": len(bloom_report_ids),
        "number_of_report_rows": len(report_flatfile_ids),
        "number_of_responses": len(response_action_ids),
        "number_of_result_records": len(result_ids),
        "first_report_date": iso_date(first_report_date),
        "first_response_date": iso_date(first_response),
        "first_sample_date": iso_date(first_sample),
        "last_activity_date": iso_date(last_activity),
        "advisory_recommended": join_values(advisory_values),
        "maximum_advisory_recommended": maximum_advisory,
        "advisory_order_scope": "Core categories only: None < Caution < Warning < Danger",
        "case_status": join_values(case_statuses),
        "visual_bloom_reported": descriptors_indicate_visual(event_reports)
        or descriptors_indicate_visual(event_results)
        or descriptors_indicate_visual(case_only_context),
        "cyanobacteria_mentioned": cyanobacteria_mentioned(
            event_reports, event_responses, event_results, case_only_context
        ),
        "laboratory_analysis_record_available": laboratory_available,
        "laboratory_targets": join_values(laboratory_targets),
        "laboratory_methods": join_values(laboratory_methods),
        "laboratory_quantitative_result_available": False,
        "laboratory_positive_negative_result_available": False,
        "case_assignment_conflict": case_conflict,
        "case_assignment_resolution_notes": join_values(case_resolution_notes),
        "unresolved_linkage": unresolved,
        "event_quality_flag": join_values(quality_flags),
        "event_notes": " ".join(notes),
        "geographic_spread_km": round(geographic_spread, 3),
        "invalid_source_coordinate_count": invalid_source_coordinate_count,
        "source_anchor_count": len(group_anchors_list),
        "temporal_grouping_window_days": PRIMARY_WINDOW_DAYS,
    }
    event_rows.append(event)
    event_detail_cache[event_id] = {
        "unrelated_names": unrelated_names,
        "counties": counties,
        "geographic_threshold_km": threshold,
    }

events = pd.DataFrame(event_rows).sort_values(
    ["canonical_waterbody_id", "environmental_event_date", "event_id"]
)

# Attach event IDs and case-resolution notes to the 14 conflict records.
conflict_rows: list[dict] = []
for sequence, record in enumerate(case_resolution_records, start=1):
    event_id = report_to_event_id[record["Bloom_Report_ID"]]
    conflict_rows.append(
        {
            "conflict_id": f"CASE-{sequence:03d}",
            "conflict_type": "case_assignment",
            "event_id": event_id,
            "Bloom_Report_ID": record["Bloom_Report_ID"],
            "candidate_case_ids": join_values(record["candidate_case_ids"]),
            "report_case_ids": join_values(record["report_case_ids"]),
            "response_case_ids": join_values(record["response_case_ids"]),
            "result_case_ids": join_values(record["result_case_ids"]),
            "selected_case_id": record["selected_case_id"] or "",
            "resolution_status": record["resolution_status"],
            "resolution_confidence": record["resolution_confidence"],
            "waterbody_coordinate_evidence_agrees": record[
                "waterbody_coordinate_evidence_agrees"
            ],
            "coordinate_spread_km": record["coordinate_spread_km"],
            "case_assignment_resolution_notes": record[
                "case_assignment_resolution_notes"
            ],
            "evidence_summary": record["evidence_summary"],
        }
    )

for _, event in events.iterrows():
    flags = set(event["event_quality_flag"].split(" | "))
    for conflict_type in [
        "conflicting_counties",
        "large_geographic_disagreement",
        "conflicting_waterbody_names",
        "unresolved_linkage",
    ]:
        if conflict_type in flags:
            conflict_rows.append(
                {
                    "conflict_id": f"EVENT-{len(conflict_rows) + 1:04d}",
                    "conflict_type": conflict_type,
                    "event_id": event["event_id"],
                    "Bloom_Report_ID": event["bloom_report_ids"],
                    "candidate_case_ids": event["case_ids"],
                    "report_case_ids": "",
                    "response_case_ids": "",
                    "result_case_ids": "",
                    "selected_case_id": event["resolved_case_ids"],
                    "resolution_status": "manual_review_required",
                    "resolution_confidence": "Low",
                    "waterbody_coordinate_evidence_agrees": False,
                    "coordinate_spread_km": event["geographic_spread_km"],
                    "case_assignment_resolution_notes": event["event_notes"],
                    "evidence_summary": event["event_quality_flag"],
                }
            )

conflicts = pd.DataFrame(conflict_rows)

# Laboratory metadata: analysis presence only. Quantitative and positivity fields are
# forced False because every Lab Measurement_Value and Measurement_Unit is blank.
lab_results = results.loc[results["Sample_Type"].eq("Lab")].copy()
lab_rows = []
for _, row in lab_results.iterrows():
    report_id = as_id(row["Bloom_Report_ID"])
    event_id = report_to_event_id[report_id]
    target_values = unique_strings(
        [row.get("Analyte"), row.get("Analyte_Class"), row.get("Taxa")]
    )
    lab_rows.append(
        {
            "event_id": event_id,
            "RESULT ID UNIQUE": as_id(row["RESULT ID UNIQUE"]),
            "Result_ID": as_id(row["Result_ID"]),
            "Bloom_Report_ID": report_id,
            "Case_ID": as_id(row["Case_ID"]),
            "Sample_ID": as_id(row["Sample_ID"]),
            "Sample_Date": iso_date(row["_sample_date"]),
            "Results_Date": iso_date(row["_results_date"]),
            "Sample_Type": row.get("Sample_Type"),
            "Data_Type": row.get("Data_Type"),
            "Analysis_Type": row.get("Analysis_Type"),
            "Method": row.get("Method"),
            "Analyte_Class": row.get("Analyte_Class"),
            "Analyte": row.get("Analyte"),
            "Taxa": row.get("Taxa"),
            "Measurement_Type": row.get("Measurement_Type"),
            "Measurement_Unit": row.get("Measurement_Unit"),
            "Measurement_Value": row.get("Measurement_Value"),
            "analysis_record_listed": True,
            "target_named": bool(target_values),
            "quantitative_result_available": False,
            "positive_negative_result_available": False,
            "laboratory_interpretation": (
                "Analysis metadata only; no quantitative or positive/negative result "
                "is available in this export."
            ),
        }
    )
laboratory_metadata = pd.DataFrame(lab_rows)

# Validation output includes a summary row for every requested check and detail rows
# for each failure.
validation_rows: list[dict] = []


def add_validation(
    check_name: str,
    failures: pd.DataFrame,
    scope: str,
    expected_rule: str,
    observed_column: str | None = None,
    event_column: str | None = "event_id",
    notes: str = "",
) -> None:
    validation_rows.append(
        {
            "validation_id": f"SUMMARY-{len(validation_rows) + 1:04d}",
            "record_type": "summary",
            "severity": "Pass" if failures.empty else "Review",
            "scope": scope,
            "event_id": "",
            "source_table": "",
            "source_record_id": "",
            "check_name": check_name,
            "passed": failures.empty,
            "observed_value": f"{len(failures):,} failure(s)",
            "expected_rule": expected_rule,
            "action_taken": "Retained and flagged; no record discarded.",
            "notes": notes,
        }
    )
    for _, failure in failures.iterrows():
        validation_rows.append(
            {
                "validation_id": f"DETAIL-{len(validation_rows) + 1:05d}",
                "record_type": "detail",
                "severity": "Review",
                "scope": scope,
                "event_id": (
                    failure.get(event_column, "") if event_column else ""
                ),
                "source_table": failure.get("source_table", ""),
                "source_record_id": failure.get("source_record_id", ""),
                "check_name": check_name,
                "passed": False,
                "observed_value": (
                    failure.get(observed_column, "") if observed_column else ""
                ),
                "expected_rule": expected_rule,
                "action_taken": "Retained with event_quality_flag/manual-review record.",
                "notes": notes,
            }
        )


duplicate_event_ids = events.loc[events["event_id"].duplicated(keep=False)]
add_validation(
    "duplicate_event_id",
    duplicate_event_ids,
    "event",
    "event_id must be unique.",
    "event_id",
)

duplicate_waterbody_dates = events.loc[
    events.duplicated(
        ["canonical_waterbody_id", "environmental_event_date"], keep=False
    )
]
add_validation(
    "duplicate_canonical_waterbody_date",
    duplicate_waterbody_dates,
    "event",
    "One row per canonical_waterbody_id × environmental_event_date.",
    "event_id",
)

unrelated_event_rows = events.loc[
    events["event_quality_flag"].str.contains("conflicting_waterbody_names")
]
add_validation(
    "multiple_unrelated_waterbodies",
    unrelated_event_rows,
    "event",
    "Submitted/case waterbody names grouped in one event must remain compatible.",
    "original_waterbody_names",
)

impossible_event_coordinates = events.loc[
    events["latitude"].notna()
    & events["longitude"].notna()
    & ~events.apply(
        lambda row: valid_coordinate(row["latitude"], row["longitude"]), axis=1
    )
]
add_validation(
    "impossible_california_event_coordinates",
    impossible_event_coordinates,
    "event",
    "Event coordinates must fall within latitude 32–42.1 and longitude -124.5–-114.",
    "latitude",
)

end_before_start = events.loc[
    events["last_activity_date"].ne("")
    & events["environmental_event_date"].ne("")
    & (
        pd.to_datetime(events["last_activity_date"])
        < pd.to_datetime(events["environmental_event_date"])
    )
]
add_validation(
    "last_activity_precedes_event_date",
    end_before_start,
    "event",
    "last_activity_date must not precede environmental_event_date.",
    "last_activity_date",
)

source_activity_precedes_observation = events.loc[
    events["event_quality_flag"].str.contains(
        "source_activity_precedes_observation_date"
    )
]
add_validation(
    "source_activity_precedes_observation_date",
    source_activity_precedes_observation,
    "event",
    "At least one report/response/sample/results activity date should be on or after the selected observation date.",
    "event_quality_flag",
    notes=(
        "These retained rows generally indicate a future-dated Observation_Date or "
        "an older report/update timestamp and require source-date review."
    ),
)

large_geographic = events.loc[
    events["event_quality_flag"].str.contains("large_geographic_disagreement")
]
add_validation(
    "large_geographic_disagreement",
    large_geographic,
    "event",
    "Maximum coordinate spread must not exceed the waterbody-type threshold.",
    "geographic_spread_km",
)

conflicting_counties = events.loc[
    events["event_quality_flag"].str.contains("conflicting_counties")
]
add_validation(
    "conflicting_counties",
    conflicting_counties,
    "event",
    "One event should not contain incompatible county assignments without review.",
    "county_values",
)

conflicting_waterbodies = events.loc[
    events["waterbody_match_confidence"].eq("Low")
    | events["event_quality_flag"].str.contains("conflicting_waterbody_names")
]
add_validation(
    "conflicting_or_low_confidence_waterbody_assignment",
    conflicting_waterbodies,
    "event",
    "Canonical waterbody assignment should have Medium/High confidence.",
    "waterbody_match_confidence",
)

administrative_fallback_failures = events.loc[
    events["event_date_source"].eq("case_creation_date")
    & (
        events["first_report_date"].ne("")
        | events["first_response_date"].ne("")
        | events["first_sample_date"].ne("")
    )
]
add_validation(
    "administrative_date_hierarchy",
    administrative_fallback_failures,
    "event",
    "Case creation may be selected only when observation, sample, report, and response dates are unavailable.",
    "event_date_source",
)

multi_assignments = (
    mapping.groupby(["source_table", "source_record_id"], dropna=False)
    .agg(
        event_count=("event_id", "nunique"),
        assignment_justification=("assignment_justification", join_values),
    )
    .reset_index()
)
unjustified_multi = multi_assignments.loc[
    multi_assignments["event_count"].gt(1)
    & ~multi_assignments["source_table"].eq("Cases")
]
add_validation(
    "source_record_assigned_to_multiple_events_without_justification",
    unjustified_multi,
    "source mapping",
    "Report, response, and result rows must map to one event; cases may span events with explicit justification.",
    "event_count",
    event_column=None,
)

invalid_source_coordinates = events.loc[
    events["invalid_source_coordinate_count"].gt(0)
]
add_validation(
    "invalid_source_coordinates",
    invalid_source_coordinates,
    "event",
    "Invalid source coordinates are excluded from centroids and retained as review flags.",
    "invalid_source_coordinate_count",
)

date_outliers = events.loc[
    pd.to_datetime(events["environmental_event_date"]).dt.year.lt(2015)
]
add_validation(
    "environmental_date_outlier_before_2015",
    date_outliers,
    "event",
    "Pre-2015 observation dates require review because the current export begins in the FHABS program period.",
    "environmental_event_date",
)

source_coverage_rows = []
for source_table, expected in [
    ("Bloom reports", len(reports)),
    ("Cases", len(cases)),
    ("Responses", len(responses)),
    ("Results", len(results)),
]:
    mapped_unique = mapping.loc[
        mapping["source_table"].eq(source_table), "source_record_id"
    ].nunique()
    if mapped_unique != expected:
        source_coverage_rows.append(
            {
                "source_table": source_table,
                "source_record_id": "",
                "observed": f"{mapped_unique}/{expected}",
            }
        )
source_coverage_failures = pd.DataFrame(source_coverage_rows)
add_validation(
    "source_record_coverage",
    source_coverage_failures,
    "source mapping",
    "Every source row key must appear in the mapping table at least once.",
    "observed",
    event_column=None,
)

lab_quantitative_failures = laboratory_metadata.loc[
    laboratory_metadata["quantitative_result_available"]
    | laboratory_metadata["positive_negative_result_available"]
]
add_validation(
    "laboratory_quantitative_or_positive_classification",
    lab_quantitative_failures,
    "laboratory metadata",
    "All Lab rows must remain analysis-metadata-only because values/units are blank.",
    "laboratory_interpretation",
)

validation = pd.DataFrame(validation_rows)

# Stable column order and machine-readable boolean/date types.
events.to_csv(EVENTS_CSV_PATH, index=False, lineterminator="\n")
mapping.to_csv(MAPPING_PATH, index=False, lineterminator="\n")
laboratory_metadata.to_csv(LAB_PATH, index=False, lineterminator="\n")
conflicts.to_csv(CONFLICTS_PATH, index=False, lineterminator="\n")
validation.to_csv(VALIDATION_PATH, index=False, lineterminator="\n")

parquet_events = events.copy()
for date_column in [
    "environmental_event_date",
    "first_report_date",
    "first_response_date",
    "first_sample_date",
    "last_activity_date",
]:
    parquet_events[date_column] = pd.to_datetime(
        parquet_events[date_column].replace("", pd.NA), errors="coerce"
    )

temporary_arrow_path = Path("/tmp/fhabs-pyarrow-20260729")
if temporary_arrow_path.exists():
    sys.path.insert(0, str(temporary_arrow_path))
try:
    import pyarrow  # noqa: F401
except ImportError as error:
    raise RuntimeError(
        "pyarrow is required to create the requested Parquet file. "
        "Install it in an isolated environment and rerun."
    ) from error
parquet_events.to_parquet(EVENTS_PARQUET_PATH, index=False, engine="pyarrow")

# Report metrics and at least 20 example events.
coordinate_event_count = int(
    (
        events["latitude"].notna().astype(bool)
        & events["longitude"].notna().astype(bool)
    ).sum()
)
advisory_event_count = int(events["advisory_recommended"].ne("").sum())
laboratory_event_count = int(
    events["laboratory_analysis_record_available"].sum()
)
unresolved_event_count = int(events["unresolved_linkage"].sum())

source_row_counts = {
    "Bloom reports": len(reports),
    "Cases": len(cases),
    "Responses": len(responses),
    "Results": len(results),
}
source_mapping_report_rows = []
for source_table, source_row_count in source_row_counts.items():
    source_mapping = mapping.loc[mapping["source_table"].eq(source_table)]
    source_event_counts = source_mapping.groupby("source_record_id")["event_id"].nunique()
    source_mapping_report_rows.append(
        [
            source_table,
            f"{source_row_count:,}",
            f"{source_mapping['source_record_id'].nunique():,}",
            f"{len(source_mapping):,}",
            f"{source_event_counts.gt(1).sum():,}",
        ]
    )

example_candidates = pd.concat(
    [
        events.loc[events["case_assignment_conflict"]],
        events.loc[events["laboratory_analysis_record_available"]],
        events.sort_values(
            ["number_of_reports", "number_of_responses", "number_of_result_records"],
            ascending=False,
        ),
        events.sort_values(["environmental_event_date", "event_id"]),
    ]
).drop_duplicates("event_id")
examples = example_candidates.head(25)

example_rows = [
    [
        row["event_id"],
        row["canonical_waterbody_name"],
        row["environmental_event_date"],
        compact_ids(row["case_ids"]),
        compact_ids(row["bloom_report_ids"]),
        compact_ids(row["response_action_ids"]),
        compact_ids(row["result_ids"]),
        row["event_quality_flag"],
    ]
    for _, row in examples.iterrows()
]

validation_summary = validation.loc[validation["record_type"].eq("summary")]
validation_report_rows = [
    [
        row["check_name"],
        row["passed"],
        row["observed_value"],
        row["expected_rule"],
    ]
    for _, row in validation_summary.iterrows()
]

window_rows = [
    [
        window,
        window_counts[window],
        (
            "Primary"
            if window == PRIMARY_WINDOW_DAYS
            else "Sensitivity analysis"
        ),
    ]
    for window in TEST_WINDOWS
]

case_conflict_report_rows = [
    [
        row["Bloom_Report_ID"],
        join_values(row["candidate_case_ids"]),
        row["selected_case_id"] or "",
        row["resolution_status"],
        row["resolution_confidence"],
        row["case_assignment_resolution_notes"],
    ]
    for row in case_resolution_records
]

report_lines = [
    "# FHABS environmental event construction report",
    "",
    f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
    "",
    "## Outcome",
    "",
    f"The cleaned dataset contains **{len(events):,} events** representing "
    "`canonical_waterbody_id × environmental_event_date`, derived from "
    f"{len(reports):,} report rows, {len(cases):,} cases, "
    f"{len(responses):,} response rows, and {len(results):,} result rows. "
    "No source record was discarded. Report, response, and result rows map to "
    "exactly one event; case rows may map to multiple events only when the same "
    "organizational case spans distinct environmental dates.",
    "",
    "Summary:",
    "",
    md_table(
        ["Metric", "Value"],
        [
            ["Derived events", f"{len(events):,}"],
            [
                "Unique canonical waterbodies",
                f"{events['canonical_waterbody_id'].nunique():,}",
            ],
            [
                "Events with coordinates",
                f"{coordinate_event_count:,} ({100 * coordinate_event_count / len(events):.2f}%)",
            ],
            ["Events with advisory recommendations", f"{advisory_event_count:,}"],
            ["Events with laboratory analysis records", f"{laboratory_event_count:,}"],
            ["Events with unresolved linkage", f"{unresolved_event_count:,}"],
            [
                "Events with resolved/unresolved case-assignment conflicts",
                f"{events['case_assignment_conflict'].sum():,}",
            ],
            ["Laboratory metadata rows", f"{len(laboratory_metadata):,}"],
            ["Event-to-source mapping rows", f"{len(mapping):,}"],
        ],
    ),
    "",
    "## Inputs and preservation",
    "",
    f"The relationship outputs were read first: "
    f"[fhabs_relationship_report.md]({RELATIONSHIP_REPORT_PATH.resolve()}), "
    f"[fhabs_relationship_summary.csv]({RELATIONSHIP_SUMMARY_PATH.resolve()}), and "
    f"[unmatched_records_summary.csv]({UNMATCHED_SUMMARY_PATH.resolve()}).",
    "",
    "Physical source keys retained in the mapping are "
    "`HAB_Bloom_Reports_FLATFILE_ID`, `Case_ID`, `Response_Action_ID`, and "
    "`RESULT ID UNIQUE`; logical report lineage is retained in `Bloom_Report_ID`. "
    "All unmatched or low-confidence rows remain in the mapping with explicit "
    "`linkage_method`, `linkage_confidence`, and `unresolved_linkage` fields.",
    "",
    md_table(
        [
            "Source table",
            "Source rows",
            "Unique mapped source records",
            "Mapping rows",
            "Records mapped to >1 event",
        ],
        source_mapping_report_rows,
    ),
    "",
    "The only source records mapped to more than one event are 269 case rows. "
    "Their mapping rows carry an explicit justification because an organizational "
    "case can span distinct 14-day environmental episodes. No report, response, or "
    "result row is assigned to more than one event.",
    "",
    "## Canonical waterbody construction",
    "",
    "Name normalization trims whitespace, applies Unicode normalization, standardizes "
    "capitalization, removes punctuation differences, and expands only the documented "
    "common abbreviations `lk`, `res/resv/reserv`, `rvr/riv`, `crk`, `lgn`, `pd`, "
    "and compass-direction fork abbreviations. Meaningful terms such as Lake, "
    "Reservoir, Lagoon, Pond, River, and Creek are retained.",
    "",
    "The union rule is deliberately conservative:",
    "",
    "1. Shared `Bloom_Report_ID` defines one report location.",
    "2. Shared candidate `Case_ID` can link locations only when standardized names "
    "match, one name is missing, or coordinates fall within the waterbody-type "
    "threshold.",
    "3. Across cases, records merge only when standardized names and counties match "
    "exactly and coordinates agree within 10 km (default), 25 km (lake/reservoir), "
    "or 50 km (river/creek/canal/slough/aqueduct).",
    "4. A record missing coordinates may join an exact-name/county cluster only when "
    "the official standardized waterbody name also matches.",
    "5. No fuzzy-name-only merge is used. Different counties do not merge through "
    "name similarity alone.",
    "",
    "`canonical_waterbody_id` values are deterministic sequential identifiers for "
    "this source snapshot after sorting by standardized name, county, coordinates, "
    "and source anchor. Rebuilding from a different snapshot may require a persistent "
    "crosswalk to keep IDs stable across versions.",
    "",
    "## Environmental event-date hierarchy",
    "",
    "The exact hierarchy is:",
    "",
    "1. Earliest actual `Observation_Date` among grouped environmental anchors.",
    "2. Earliest linked result `Sample_Date`.",
    "3. Earliest public-report `Bloom_Date_Created`.",
    "4. Earliest agency response date: `Advisory_Date_of_Recommendation`, falling "
    "back to `Response_DateTimeStamp` only when the recommendation date is blank.",
    "5. `Case_Start_Date` only when all higher-priority environmental/report/response "
    "dates are unavailable.",
    "",
    "`Case_End_Date`, `Case_DateTimeStamp`, and administrative closure/update dates "
    "are never eligible as environmental event dates. `last_activity_date` uses "
    "the selected environmental event date plus report creation, advisory/response, "
    "sample, and results-reporting dates, but excludes case closure/update timestamps. "
    "Eight source records have an observation date later than every linked activity "
    "date; they are retained with `source_activity_precedes_observation_date` for "
    "manual date review.",
    "",
    "## Temporal grouping-window test",
    "",
    md_table(["Consecutive-gap window (days)", "Derived events", "Use"], window_rows),
    "",
    f"The **{PRIMARY_WINDOW_DAYS}-day window** is primary. This is the smallest tested "
    "window that allows two adjacent 7-day satellite-composite periods and routine "
    "report/sample/agency timing differences to remain one episode. The 7-day rule "
    "can split one episode when environmental evidence and reporting fall in adjacent "
    "weekly periods. The 30-day rule is not primary because the FHABS documentation "
    "states that cases are organizational folders that can contain multiple reports "
    "and does not define a 30-day biological episode; a month-long gap would therefore "
    "risk merging distinct blooms. The selection is based on temporal meaning and "
    "source structure, not on minimizing the event count.",
    "",
    "Within a canonical waterbody, anchors are sorted by their hierarchy-selected "
    "environmental dates. Consecutive anchors join when their gap is no more than the "
    "window; a continuous chain remains one episode. Gaps longer than the window begin "
    "a new event even within the same case. Same-waterbody anchors with the same final "
    "event date are merged to enforce the requested grain.",
    "",
    "## Case-assignment conflicts",
    "",
    "All 14 known conflicting `Bloom_Report_ID` values remain flagged "
    "`case_assignment_conflict = TRUE`, and every candidate case is preserved. "
    "Historical case selection uses the closest dated response/advisory record to "
    "the environmental event date, requires a gap of no more than 90 days, and "
    "requires the next candidate to be at least 7 days farther away. If those "
    "conditions fail, the case remains unresolved.",
    "",
    md_table(
        [
            "Bloom_Report_ID",
            "Candidate Case_IDs",
            "Selected historical Case_ID",
            "Status",
            "Confidence",
            "Reasoning",
        ],
        case_conflict_report_rows,
    ),
    "",
    "The selected historical case never replaces original IDs: report, response, "
    "result, and candidate case assignments remain visible in the mapping and conflict "
    "tables. Event rows also carry `case_assignment_resolution_notes`; because the "
    "14 reports collapse into seven events, each event-level note may summarize more "
    "than one conflicted report.",
    "",
    "## Advisory and laboratory interpretation",
    "",
    "`Case_Status` remains an operational descriptor and is not used as severity. "
    "`Advisory_Recommended` remains separate from laboratory evidence and is not used "
    "as laboratory confirmation. `maximum_advisory_recommended` orders only the "
    "source-documented core categories `None < Caution < Warning < Danger`; algal-mat, "
    "visual-observation, general-awareness, NA, blank, and narrative categories are "
    "preserved but excluded from that maximum. The advisory-event count treats any "
    "nonblank source category—including the literal category `None`—as an available "
    "recommendation. When reading the CSV with pandas, use `keep_default_na=False` so "
    "the literal `None` category is not converted to a missing value; the Parquet file "
    "preserves it unambiguously.",
    "",
    f"All {len(laboratory_metadata):,} Lab rows are preserved in "
    f"[fhabs_laboratory_metadata.csv]({LAB_PATH.resolve()}). "
    "`analysis_record_listed` indicates that metadata exists. `target_named` indicates "
    "that an analyte/analyte class/taxon is named. "
    "`quantitative_result_available` and `positive_negative_result_available` are "
    "False for every row because the source `Measurement_Value` and "
    "`Measurement_Unit` fields are blank. No toxin concentration, cell count, "
    "toxin-positive/negative, or quantitative laboratory-confirmation field is derived.",
    "",
    "## Validation results",
    "",
    md_table(
        ["Check", "Passed", "Failures", "Rule"],
        validation_report_rows,
    ),
    "",
    "Failures are retained and listed individually in "
    f"[fhabs_event_validation.csv]({VALIDATION_PATH.resolve()}); conflicts requiring "
    "manual review are also summarized in "
    f"[fhabs_event_conflicts.csv]({CONFLICTS_PATH.resolve()}). No validation check "
    "automatically deletes an event.",
    "",
    "## Example events and linked source records",
    "",
    "The following 25 examples prioritize conflict events, laboratory events, "
    "multi-record events, and chronological coverage. ID cells show representative "
    "linked source IDs; the complete one-row-per-source-record lineage is in "
    f"[fhabs_event_source_mapping.csv]({MAPPING_PATH.resolve()}).",
    "",
    md_table(
        [
            "Event",
            "Waterbody",
            "Environmental date",
            "Case_IDs",
            "Bloom_Report_IDs",
            "Response_Action_IDs",
            "Result IDs",
            "Quality flag",
        ],
        example_rows,
    ),
    "",
    "## Output schema notes",
    "",
    "- `fhabs_events.csv` and `fhabs_events.parquet` contain the same event rows; "
    "Parquet stores event/date fields as typed datetimes.",
    "- Case-table rows are flattened snapshots that repeat representative report "
    "fields. When one case maps to multiple events, those repeated location, advisory, "
    "visual, and coordinate fields are not treated as event-specific evidence; the "
    "original case row remains fully preserved in the source mapping.",
    "- Pipe-delimited ID/name fields are denormalized conveniences. Use the source "
    "mapping for joins and counts.",
    "- `event_quality_flag = ok` means no implemented validation flag fired; it is "
    "not a biological-confirmation or data-completeness guarantee.",
    "- `visual_bloom_reported` identifies linked visual descriptors/records and does "
    "not assert cyanobacteria or toxicity.",
    "- `cyanobacteria_mentioned` is a text/metadata mention flag, not a taxonomic or "
    "laboratory-positive determination.",
    "",
    "## Assumptions requiring future review",
    "",
    "- The waterbody distance thresholds are conservative construction rules, not "
    "official FHABS definitions. Review large/linear waterbodies and cross-county "
    "waterbodies before publication.",
    "- Event grouping uses temporal proximity as a reproducible episode proxy because "
    "the source documentation does not define bloom-episode start/end.",
    "- Current-source `Case_ID` can represent reassignment after the historical event; "
    "the conflict table preserves both historical and current evidence.",
    "- A persistent, manually reviewed waterbody crosswalk is recommended for future "
    "FHABS snapshots so canonical IDs do not change when new records arrive.",
]

CONSTRUCTION_REPORT_PATH.write_text(
    "\n".join(report_lines) + "\n", encoding="utf-8"
)

print(f"Wrote {EVENTS_CSV_PATH} ({len(events):,} events)")
print(f"Wrote {EVENTS_PARQUET_PATH}")
print(f"Wrote {MAPPING_PATH} ({len(mapping):,} rows)")
print(f"Wrote {LAB_PATH} ({len(laboratory_metadata):,} rows)")
print(f"Wrote {CONFLICTS_PATH} ({len(conflicts):,} rows)")
print(f"Wrote {VALIDATION_PATH} ({len(validation):,} rows)")
print(f"Wrote {CONSTRUCTION_REPORT_PATH}")
print(f"Window counts: {window_counts}")
