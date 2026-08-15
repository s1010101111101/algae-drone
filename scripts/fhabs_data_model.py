from __future__ import annotations

import hashlib
import math
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "data_model"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "Bloom reports": ROOT / "bloom-report_2026-07-28.csv",
    "Cases": ROOT / "hab-cases_2026-07-28.csv",
    "Responses": ROOT / "hab-responses_2026-07-28.csv",
    "Results": ROOT / "hab-results_2026-07-28.csv",
}

PDF_FILES = {
    "FHABS interpretive disclaimer": ROOT / "habs-disclaimer-for-data-dictionary.pdf",
    "FHABS master data dictionary": ROOT / "habs-master-data-dictionary.pdf",
}

SATELLITE_FILES = {
    "Satellite waterbodies": ROOT / "satellite-waterbodies.csv",
    "Satellite cyanobacteria 7-day max": ROOT / "satellite-cyanobacteria-7daymax.csv",
    "Satellite chlorophyll-a 7-day max": ROOT / "satellite-chlorophyll-a-7daymax.csv",
}

KEY_SEPARATOR = "\x1f"


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in frame.columns:
        frame[column] = frame[column].str.strip()
    return frame.replace("", pd.NA)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pct(numerator: int, denominator: int) -> float:
    return round(100.0 * numerator / denominator, 4) if denominator else math.nan


def pct_text(numerator: int, denominator: int, digits: int = 2) -> str:
    return f"{100.0 * numerator / denominator:.{digits}f}%" if denominator else "NA"


def key_profile(frame: pd.DataFrame, keys: list[str]) -> dict[str, int | float]:
    complete = frame[keys].notna().all(axis=1)
    values = (
        frame.loc[complete, keys]
        .astype(str)
        .agg(KEY_SEPARATOR.join, axis=1)
    )
    counts = values.value_counts()
    duplicate_key_values = int((counts > 1).sum())
    duplicate_rows_beyond_first = int((counts - 1).clip(lower=0).sum())
    return {
        "total_records": int(len(frame)),
        "complete_key_records": int(complete.sum()),
        "missing_key_records": int((~complete).sum()),
        "distinct_key_values": int(values.nunique()),
        "duplicated_key_values": duplicate_key_values,
        "duplicate_rows_beyond_first": duplicate_rows_beyond_first,
        "max_multiplicity": int(counts.max()) if not counts.empty else 0,
        "complete_pct": pct(int(complete.sum()), len(frame)),
    }


def relationship_profile(
    left_name: str,
    right_name: str,
    keys: list[str],
    frames: dict[str, pd.DataFrame],
    relationship_id: str,
    role: str,
    confidence: str,
    interpretation: str,
    manual_review: str,
) -> tuple[dict, list[dict]]:
    left = frames[left_name]
    right = frames[right_name]

    left_complete = left[keys].notna().all(axis=1)
    right_complete = right[keys].notna().all(axis=1)
    left_values = (
        left.loc[left_complete, keys]
        .astype(str)
        .agg(KEY_SEPARATOR.join, axis=1)
    )
    right_values = (
        right.loc[right_complete, keys]
        .astype(str)
        .agg(KEY_SEPARATOR.join, axis=1)
    )

    left_counts = left_values.value_counts()
    right_counts = right_values.value_counts()
    left_set = set(left_counts.index)
    right_set = set(right_counts.index)
    overlap = left_set & right_set

    left_matched = int(left_values.isin(right_set).sum())
    right_matched = int(right_values.isin(left_set).sum())
    left_nonmissing_unmatched = int((~left_values.isin(right_set)).sum())
    right_nonmissing_unmatched = int((~right_values.isin(left_set)).sum())
    left_missing = int((~left_complete).sum())
    right_missing = int((~right_complete).sum())

    if overlap:
        left_max = int(left_counts.loc[list(overlap)].max())
        right_max = int(right_counts.loc[list(overlap)].max())
        if left_max == 1 and right_max == 1:
            cardinality = "one-to-one"
        elif left_max == 1 and right_max > 1:
            cardinality = "one-to-many"
        elif left_max > 1 and right_max == 1:
            cardinality = "many-to-one"
        else:
            cardinality = "many-to-many"
    else:
        cardinality = "not assessable"

    relationship = {
        "relationship_id": relationship_id,
        "left_table": left_name,
        "right_table": right_name,
        "key_fields": " + ".join(keys),
        "relationship_role": role,
        "confidence": confidence,
        "left_total_records": int(len(left)),
        "left_nonmissing_key_records": int(left_complete.sum()),
        "left_missing_key_records": left_missing,
        "left_matched_records": left_matched,
        "left_matched_pct_total": pct(left_matched, len(left)),
        "left_matched_pct_nonmissing": pct(left_matched, int(left_complete.sum())),
        "left_unmatched_records": int(len(left) - left_matched),
        "left_unmatched_nonmissing_key_records": left_nonmissing_unmatched,
        "right_total_records": int(len(right)),
        "right_nonmissing_key_records": int(right_complete.sum()),
        "right_missing_key_records": right_missing,
        "right_matched_records": right_matched,
        "right_matched_pct_total": pct(right_matched, len(right)),
        "right_matched_pct_nonmissing": pct(right_matched, int(right_complete.sum())),
        "right_unmatched_records": int(len(right) - right_matched),
        "right_unmatched_nonmissing_key_records": right_nonmissing_unmatched,
        "overlapping_distinct_key_values": int(len(overlap)),
        "left_duplicated_key_values": int((left_counts > 1).sum()),
        "left_duplicate_rows_beyond_first": int(
            (left_counts - 1).clip(lower=0).sum()
        ),
        "right_duplicated_key_values": int((right_counts > 1).sum()),
        "right_duplicate_rows_beyond_first": int(
            (right_counts - 1).clip(lower=0).sum()
        ),
        "observed_cardinality_left_to_right": cardinality,
        "interpretation": interpretation,
        "manual_review_flag": manual_review,
    }

    unmatched_rows = []
    for (
        source_name,
        target_name,
        source_total,
        source_complete,
        source_missing,
        source_matched,
        source_nonmissing_unmatched,
        source_values,
        target_set,
        source_side,
    ) in [
        (
            left_name,
            right_name,
            len(left),
            int(left_complete.sum()),
            left_missing,
            left_matched,
            left_nonmissing_unmatched,
            left_values,
            right_set,
            "left",
        ),
        (
            right_name,
            left_name,
            len(right),
            int(right_complete.sum()),
            right_missing,
            right_matched,
            right_nonmissing_unmatched,
            right_values,
            left_set,
            "right",
        ),
    ]:
        unmatched_rows.append(
            {
                "relationship_id": relationship_id,
                "source_table": source_name,
                "target_table": target_name,
                "key_fields": " + ".join(keys),
                "source_side": source_side,
                "total_records": int(source_total),
                "nonmissing_key_records": source_complete,
                "matched_records": source_matched,
                "matched_pct_total": pct(source_matched, source_total),
                "matched_pct_nonmissing": pct(source_matched, source_complete),
                "unmatched_records": int(source_total - source_matched),
                "unmatched_pct_total": pct(
                    int(source_total - source_matched), source_total
                ),
                "unmatched_due_to_missing_key": source_missing,
                "unmatched_with_populated_key": source_nonmissing_unmatched,
                "distinct_unmatched_populated_key_values": int(
                    source_values.loc[~source_values.isin(target_set)].nunique()
                ),
                "retention_rule": (
                    "Retain in source-specific orphan staging; preserve source row ID "
                    "and attach join_quality='unmatched'."
                ),
                "review_priority": (
                    "High"
                    if role == "Core FK candidate" and source_nonmissing_unmatched > 0
                    else "Medium"
                ),
                "note": manual_review
                if manual_review != "No"
                else (
                    "Missing keys are unknown, not 'none'; populated nonmatches "
                    "require source-system review."
                ),
            }
        )
    return relationship, unmatched_rows


def md_escape(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ")


def md_table(headers: list[str], rows: Iterable[Iterable[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(md_escape(value) for value in row) + " |")
    return "\n".join(lines)


def nonmissing_summary(frame: pd.DataFrame, column: str) -> str:
    count = int(frame[column].notna().sum())
    return f"{count:,}/{len(frame):,} nonblank ({pct_text(count, len(frame))})"


def relationship_metadata(
    left_name: str, right_name: str, keys: list[str]
) -> tuple[str, str, str, str]:
    key_label = "+".join(keys)
    pair = (left_name, right_name)
    role = "Diagnostic alternative"
    confidence = "Low"
    interpretation = (
        "Exact shared-ID diagnostic. Use to measure overlap and conflicts; do not "
        "treat as the preferred parent-child path without the core identifier."
    )
    manual_review = "No"

    if pair == ("Bloom reports", "Cases") and keys == ["Case_ID"]:
        role, confidence = "Core FK candidate", "High"
        interpretation = (
            "A report is assigned to a case; the PDF describes a case as a folder "
            "that can contain many reports."
        )
    elif pair == ("Cases", "Responses") and keys == ["Case_ID"]:
        role, confidence = "Core FK candidate", "High"
        interpretation = (
            "Response/advisory actions are operational records under a case."
        )
    elif pair == ("Bloom reports", "Responses") and keys == ["Bloom_Report_ID"]:
        role, confidence = "Core FK candidate", "High"
        interpretation = (
            "Response actions point directly to the report whose advisory history "
            "is being updated."
        )
        manual_review = (
            "14 Bloom_Report_ID values have conflicting Case_ID assignments between "
            "reports and responses."
        )
    elif pair == ("Bloom reports", "Results") and keys == ["Bloom_Report_ID"]:
        role, confidence = "Core FK candidate", "High"
        interpretation = (
            "Every result row points to a report in the reports export; this is the "
            "highest-coverage result linkage."
        )
    elif pair == ("Cases", "Results") and keys == ["Case_ID"]:
        role, confidence = "Core FK candidate", "High (concept), partial export coverage"
        interpretation = (
            "Results carry Case_ID, but the cases export omits many case IDs that "
            "are present in reports/results."
        )
    elif pair == ("Bloom reports", "Cases") and keys == ["Bloom_Report_ID"]:
        role, confidence = "Alternative FK candidate", "Medium"
        interpretation = (
            "The cases export contains at most one Bloom_Report_ID per case, so it "
            "does not enumerate every report assigned to a multi-report case."
        )
    elif pair == ("Cases", "Responses") and keys == ["Bloom_Report_ID"]:
        role, confidence = "Alternative FK candidate", "Medium"
        interpretation = (
            "Matches responses only for the single report represented on the case "
            "row; Case_ID is the preferred case-response path."
        )
    elif pair in [
        ("Bloom reports", "Cases"),
        ("Cases", "Responses"),
        ("Bloom reports", "Responses"),
    ] and keys == ["Advisory_ID"]:
        role, confidence = "Advisory lineage candidate", "High"
        interpretation = (
            "Advisory_ID identifies an issued advisory; repeated response rows are "
            "updates/actions for that advisory, not distinct blooms."
        )
        if pair == ("Bloom reports", "Responses"):
            manual_review = (
                "Advisory joins do not establish laboratory confirmation and must "
                "not replace report/case lineage."
            )
    elif keys == ["Case_ID", "Bloom_Report_ID"]:
        if pair == ("Responses", "Results"):
            role, confidence = "Diagnostic alternative", "Low"
            interpretation = (
                "Shared lineage diagnostic only; neither table contains the other's "
                "row-level action/result identifier."
            )
            manual_review = (
                "Known report-response Case_ID conflicts can propagate into this "
                "diagnostic join."
            )
        else:
            role, confidence = "Consistency-check composite", "High"
            interpretation = (
                "Uses both entity identifiers to prevent a Bloom_Report_ID from being "
                "silently attached to a conflicting case."
            )
        if pair == ("Bloom reports", "Responses"):
            manual_review = (
                "Known Case_ID conflicts mean this composite intentionally leaves "
                "some Bloom_Report_ID matches unmatched."
            )
    elif "Advisory_ID" in keys:
        role, confidence = "Advisory composite diagnostic", "Medium"
        interpretation = (
            "A stricter advisory-lineage diagnostic. Missing advisory IDs reduce "
            "coverage; matching does not imply a laboratory-confirmed bloom."
        )

    relationship_id = (
        left_name.replace(" ", "_").upper()
        + "__"
        + right_name.replace(" ", "_").upper()
        + "__"
        + key_label.upper()
    )
    return relationship_id, role, confidence, interpretation, manual_review


frames = {name: load_csv(path) for name, path in FILES.items()}

satellite_waterbodies = pd.read_csv(
    SATELLITE_FILES["Satellite waterbodies"],
    dtype=str,
    keep_default_na=False,
).replace("", pd.NA)
satellite_summaries = []
for label in [
    "Satellite cyanobacteria 7-day max",
    "Satellite chlorophyll-a 7-day max",
]:
    path = SATELLITE_FILES[label]
    satellite = pd.read_csv(
        path,
        usecols=[
            "waterbody_id",
            "product",
            "composite",
            "date",
            "pixel_count",
        ],
        dtype=str,
        keep_default_na=False,
    ).replace("", pd.NA)
    parsed_dates = pd.to_datetime(satellite["date"], errors="coerce")
    satellite_summaries.append(
        {
            "label": label,
            "path": path,
            "rows": int(len(satellite)),
            "waterbodies": int(satellite["waterbody_id"].nunique()),
            "dates": int(parsed_dates.nunique()),
            "min_date": parsed_dates.min().date().isoformat(),
            "max_date": parsed_dates.max().date().isoformat(),
            "duplicate_waterbody_date": int(
                satellite.duplicated(["waterbody_id", "date"]).sum()
            ),
            "composites": ", ".join(
                f"{key} ({value:,})"
                for key, value in satellite["composite"].value_counts().items()
            ),
            "zero_pixel_rows": int(
                pd.to_numeric(satellite["pixel_count"], errors="coerce")
                .eq(0)
                .sum()
            ),
        }
    )
    del satellite

candidate_specs = [
    (
        "Bloom reports",
        ["HAB_Bloom_Reports_FLATFILE_ID"],
        "Physical export-row key",
        "Accept",
        "Complete and unique in this export; not defined in the PDF.",
    ),
    (
        "Bloom reports",
        ["Bloom_Report_ID"],
        "Logical public-report identifier",
        "Accept as entity ID, not row PK",
        "PDF says updates create additional rows with the same report ID.",
    ),
    (
        "Bloom reports",
        ["Bloom_Report_ID", "Advisory_ID"],
        "Candidate report-advisory version key",
        "Reject as PK",
        "Missing advisory IDs and repeated combinations remain.",
    ),
    (
        "Cases",
        ["Case_ID"],
        "Case entity key",
        "Accept",
        "PDF-defined unique case identifier; complete and unique here.",
    ),
    (
        "Cases",
        ["Bloom_Report_ID"],
        "Representative linked-report field",
        "Reject as PK/FK enumeration",
        "Unique when present but 19 blank and only one report is carried per case row.",
    ),
    (
        "Responses",
        ["Response_Action_ID"],
        "Response action row key",
        "Accept",
        "Complete and unique; dictionary labels it as the response action identifier.",
    ),
    (
        "Responses",
        ["Advisory_ID"],
        "Issued-advisory entity identifier",
        "Reject as row PK",
        "Repeated across response updates/actions.",
    ),
    (
        "Results",
        ["RESULT ID UNIQUE"],
        "Physical result-row key",
        "Accept",
        "Complete and unique; prefixes F/L distinguish field and lab rows.",
    ),
    (
        "Results",
        ["Sample_Type", "Result_ID"],
        "Alternative physical result-row key",
        "Accept as composite alternate",
        "Complete and unique; Result_ID alone is reused once in Field and once in Lab.",
    ),
    (
        "Results",
        ["Result_ID"],
        "Result number within source type",
        "Reject as row PK",
        "170 numeric values occur in both Field and Lab namespaces.",
    ),
    (
        "Results",
        ["Sample_ID"],
        "Laboratory sample-container identifier",
        "Reject as row PK",
        "Mostly blank and repeats across analytes; useful only with waterbody/date/site context.",
    ),
]

candidate_rows = []
for table_name, keys, grain, verdict, note in candidate_specs:
    profile = key_profile(frames[table_name], keys)
    candidate_rows.append(
        {
            "table": table_name,
            "candidate_key": " + ".join(keys),
            "intended_grain": grain,
            **profile,
            "verdict": verdict,
            "note": note,
        }
    )
candidate_frame = pd.DataFrame(candidate_rows)

pair_specs = [
    ("Bloom reports", "Cases", ["Case_ID", "Bloom_Report_ID", "Advisory_ID"]),
    ("Cases", "Responses", ["Case_ID", "Bloom_Report_ID", "Advisory_ID"]),
    ("Bloom reports", "Responses", ["Case_ID", "Bloom_Report_ID", "Advisory_ID"]),
    ("Bloom reports", "Results", ["Case_ID", "Bloom_Report_ID"]),
    ("Cases", "Results", ["Case_ID", "Bloom_Report_ID"]),
    ("Responses", "Results", ["Case_ID", "Bloom_Report_ID"]),
]

relationship_rows: list[dict] = []
unmatched_rows: list[dict] = []
for left_name, right_name, shared_ids in pair_specs:
    key_combinations = [[key] for key in shared_ids]
    if len(shared_ids) == 2:
        key_combinations.append(shared_ids)
    else:
        key_combinations.extend(
            [
                [shared_ids[0], shared_ids[1]],
                [shared_ids[0], shared_ids[2]],
                [shared_ids[1], shared_ids[2]],
                shared_ids,
            ]
        )
    for keys in key_combinations:
        (
            relationship_id,
            role,
            confidence,
            interpretation,
            manual_review,
        ) = relationship_metadata(left_name, right_name, keys)
        relationship, relationship_unmatched = relationship_profile(
            left_name,
            right_name,
            keys,
            frames,
            relationship_id,
            role,
            confidence,
            interpretation,
            manual_review,
        )
        relationship_rows.append(relationship)
        unmatched_rows.extend(relationship_unmatched)

relationships = pd.DataFrame(relationship_rows)
unmatched = pd.DataFrame(unmatched_rows)

relationship_path = OUTPUT_DIR / "fhabs_relationship_summary.csv"
unmatched_path = OUTPUT_DIR / "unmatched_records_summary.csv"
relationships.to_csv(relationship_path, index=False, lineterminator="\n")
unmatched.to_csv(unmatched_path, index=False, lineterminator="\n")


def rel(left: str, right: str, keys: str) -> pd.Series:
    result = relationships.loc[
        relationships["left_table"].eq(left)
        & relationships["right_table"].eq(right)
        & relationships["key_fields"].eq(keys)
    ]
    if len(result) != 1:
        raise ValueError(f"Expected one relationship for {left}, {right}, {keys}")
    return result.iloc[0]


reports_cases_case = rel("Bloom reports", "Cases", "Case_ID")
cases_responses_case = rel("Cases", "Responses", "Case_ID")
reports_responses_bloom = rel(
    "Bloom reports", "Responses", "Bloom_Report_ID"
)
reports_results_bloom = rel("Bloom reports", "Results", "Bloom_Report_ID")
cases_results_case = rel("Cases", "Results", "Case_ID")

# Detect cross-file conflicts where Bloom_Report_ID agrees but Case_ID does not.
report_case_pairs = (
    frames["Bloom reports"][
        ["Bloom_Report_ID", "Case_ID", "Water_Body_Name", "Case_Water_Body_Name"]
    ]
    .dropna(subset=["Bloom_Report_ID", "Case_ID"])
    .drop_duplicates()
)
response_case_pairs = (
    frames["Responses"][
        ["Bloom_Report_ID", "Case_ID", "Water_Body_Name", "Case_Water_Body_Name"]
    ]
    .dropna(subset=["Bloom_Report_ID", "Case_ID"])
    .drop_duplicates()
)
case_conflicts = report_case_pairs.merge(
    response_case_pairs,
    on="Bloom_Report_ID",
    suffixes=("_report", "_response"),
)
case_conflicts = case_conflicts.loc[
    case_conflicts["Case_ID_report"].ne(case_conflicts["Case_ID_response"])
].sort_values("Bloom_Report_ID", key=lambda series: pd.to_numeric(series))

results = frames["Results"]
lab_mask = results["Sample_Type"].eq("Lab")
field_mask = results["Sample_Type"].eq("Field")
cyano_mask = results["Analysis_Type"].eq("Cyanotoxin")
microscopy_mask = results["Analysis_Type"].eq("Microscopy")
visual_mask = results["Data_Type"].eq("Visual")
point_measurement_mask = results["Data_Type"].eq("Point_measurement")

lab_count = int(lab_mask.sum())
field_count = int(field_mask.sum())
cyano_count = int(cyano_mask.sum())
microscopy_count = int(microscopy_mask.sum())
visual_count = int(visual_mask.sum())
point_measurement_count = int(point_measurement_mask.sum())
lab_value_nonmissing = int(
    results.loc[lab_mask, "Measurement_Value"].notna().sum()
)
lab_unit_nonmissing = int(
    results.loc[lab_mask, "Measurement_Unit"].notna().sum()
)


def draw_diagram() -> Path:
    diagram_path = OUTPUT_DIR / "fhabs_relational_diagram.png"
    image = Image.new("RGB", (2400, 1500), "#F7F9FC")
    draw = ImageDraw.Draw(image)
    regular_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    bold_path = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
    title_font = ImageFont.truetype(bold_path, 42)
    box_title_font = ImageFont.truetype(bold_path, 29)
    body_font = ImageFont.truetype(regular_path, 25)
    edge_font = ImageFont.truetype(regular_path, 23)
    note_font = ImageFont.truetype(regular_path, 22)

    boxes = {
        "reports": (70, 385, 720, 830),
        "cases": (900, 405, 1490, 810),
        "responses": (1700, 385, 2330, 830),
        "results": (850, 1040, 1570, 1395),
    }
    colors = {
        "reports": ("#DCEAF7", "#20557E"),
        "cases": ("#E1F1E8", "#226247"),
        "responses": ("#FCE9D7", "#945126"),
        "results": ("#E9E3F5", "#5F4785"),
    }
    contents = {
        "reports": (
            "BLOOM REPORTS  •  3,589 rows",
            [
                "Grain: export row / report update",
                "PK: HAB_Bloom_Reports_FLATFILE_ID",
                "Entity ID: Bloom_Report_ID",
                "FK: Case_ID   •   Advisory_ID",
                "14 duplicated Bloom_Report_ID values",
            ],
        ),
        "cases": (
            "CASES  •  1,419 rows",
            [
                "Grain: FHABS case",
                "PK: Case_ID (complete + unique)",
                "Carries one Bloom_Report_ID at most",
                "Advisory_ID may be blank",
                "Case = organizational folder, not severity",
            ],
        ),
        "responses": (
            "RESPONSES  •  13,549 rows",
            [
                "Grain: advisory response action/update",
                "PK: Response_Action_ID",
                "FK: Case_ID   •   Bloom_Report_ID",
                "Advisory entity: Advisory_ID",
                "Repeated advisory IDs are expected",
            ],
        ),
        "results": (
            "FIELD / LAB RESULTS  •  2,080 rows",
            [
                "Grain: one field or lab result row",
                "PK: RESULT ID UNIQUE",
                "Alt PK: Sample_Type + Result_ID",
                "FK: Bloom_Report_ID   •   Case_ID",
                "Sample_ID repeats across analytes",
            ],
        ),
    }

    for name, coordinates in boxes.items():
        fill, edge = colors[name]
        x1, y1, x2, y2 = coordinates
        draw.rounded_rectangle(
            coordinates,
            radius=24,
            fill=fill,
            outline=edge,
            width=4,
        )
        title, lines = contents[name]
        draw.text((x1 + 28, y1 + 25), title, font=box_title_font, fill=edge)
        for index, line in enumerate(lines):
            draw.text(
                (x1 + 30, y1 + 92 + index * 56),
                line,
                font=body_font,
                fill="#243447",
            )

    def arrow(
        start: tuple[int, int],
        end: tuple[int, int],
        color: str = "#34495E",
        width: int = 5,
        dashed: bool = False,
    ) -> None:
        x1, y1 = start
        x2, y2 = end
        if dashed:
            length = math.dist(start, end)
            dash = 20
            gap = 12
            steps = max(1, int(length // (dash + gap)))
            for index in range(steps + 1):
                t1 = index * (dash + gap) / length
                t2 = min(1.0, (index * (dash + gap) + dash) / length)
                if t1 >= 1:
                    break
                draw.line(
                    (
                        x1 + (x2 - x1) * t1,
                        y1 + (y2 - y1) * t1,
                        x1 + (x2 - x1) * t2,
                        y1 + (y2 - y1) * t2,
                    ),
                    fill=color,
                    width=width,
                )
        else:
            draw.line((x1, y1, x2, y2), fill=color, width=width)
        angle = math.atan2(y2 - y1, x2 - x1)
        head_length = 24
        spread = 0.55
        points = [
            (x2, y2),
            (
                x2 - head_length * math.cos(angle - spread),
                y2 - head_length * math.sin(angle - spread),
            ),
            (
                x2 - head_length * math.cos(angle + spread),
                y2 - head_length * math.sin(angle + spread),
            ),
        ]
        draw.polygon(points, fill=color)

    def centered_multiline(
        center_x: int,
        y: int,
        text_value: str,
        font: ImageFont.FreeTypeFont,
        fill: str,
        spacing: int = 5,
    ) -> None:
        bounds = draw.multiline_textbbox(
            (0, 0), text_value, font=font, spacing=spacing, align="center"
        )
        width = bounds[2] - bounds[0]
        draw.multiline_text(
            (center_x - width / 2, y),
            text_value,
            font=font,
            fill=fill,
            spacing=spacing,
            align="center",
        )

    arrow((720, 610), (900, 610))
    centered_multiline(
        810,
        485,
        "Case_ID\nM:1\n"
        f"reports {reports_cases_case['left_matched_pct_total']:.2f}%\n"
        f"cases {reports_cases_case['right_matched_pct_total']:.2f}%",
        edge_font,
        "#243447",
    )

    arrow((1490, 610), (1700, 610))
    centered_multiline(
        1595,
        485,
        "Case_ID\n1:M\n"
        f"cases {cases_responses_case['left_matched_pct_total']:.2f}%\n"
        f"responses {cases_responses_case['right_matched_pct_total']:.2f}%",
        edge_font,
        "#243447",
    )

    # Routed dashed direct report-to-response lineage.
    draw.line((620, 385, 620, 275), fill="#6B7280", width=4)
    for x in range(620, 1800, 34):
        draw.line((x, 275, min(x + 20, 1800), 275), fill="#6B7280", width=4)
    arrow((1800, 275), (1800, 385), color="#6B7280", width=4, dashed=True)
    centered_multiline(
        1210,
        185,
        "Bloom_Report_ID direct lineage  •  raw M:M because report/response updates repeat IDs\n"
        f"responses matched {reports_responses_bloom['right_matched_pct_total']:.2f}%"
        "  •  14 Case_ID conflicts → manual review",
        edge_font,
        "#4B5563",
    )

    arrow((660, 830), (930, 1040))
    centered_multiline(
        655,
        895,
        "Bloom_Report_ID\n1:M\nresults matched 100.00%",
        edge_font,
        "#243447",
    )

    arrow((1210, 810), (1210, 1040), color="#6B7280", width=4, dashed=True)
    centered_multiline(
        1440,
        875,
        "Case_ID  •  1:M\n"
        f"results matched {cases_results_case['right_matched_pct_total']:.2f}%\n"
        "partial cases-export coverage",
        edge_font,
        "#4B5563",
    )

    title = (
        "California FHABS relational model — observed export grain and candidate keys"
    )
    title_bounds = draw.textbbox((0, 0), title, font=title_font)
    draw.text(
        ((2400 - (title_bounds[2] - title_bounds[0])) / 2, 68),
        title,
        font=title_font,
        fill="#172B4D",
    )
    draw.text(
        (70, 1450),
        "Solid = preferred exact-ID path   •   Dashed = alternate/direct path or "
        "coverage/conflict caution   •   Percentages are row-level exact matches.",
        font=note_font,
        fill="#4B5563",
    )
    image.save(diagram_path, "PNG", optimize=True)
    return diagram_path


diagram_path = draw_diagram()

relationship_display_rows = []
for _, row in relationships.iterrows():
    relationship_display_rows.append(
        [
            f"{row['left_table']} → {row['right_table']}",
            row["key_fields"],
            (
                f"{int(row['left_matched_records']):,}/"
                f"{int(row['left_total_records']):,} "
                f"({row['left_matched_pct_total']:.2f}%)"
            ),
            (
                f"{int(row['right_matched_records']):,}/"
                f"{int(row['right_total_records']):,} "
                f"({row['right_matched_pct_total']:.2f}%)"
            ),
            f"{int(row['left_unmatched_records']):,}",
            f"{int(row['right_unmatched_records']):,}",
            row["observed_cardinality_left_to_right"],
            (
                f"{int(row['left_duplicated_key_values']):,}/"
                f"{int(row['right_duplicated_key_values']):,}"
            ),
            row["confidence"],
        ]
    )

candidate_display_rows = []
for _, row in candidate_frame.iterrows():
    candidate_display_rows.append(
        [
            row["table"],
            f"`{row['candidate_key']}`",
            f"{int(row['complete_key_records']):,}/{int(row['total_records']):,}",
            f"{int(row['distinct_key_values']):,}",
            f"{int(row['duplicated_key_values']):,}",
            f"{int(row['duplicate_rows_beyond_first']):,}",
            row["verdict"],
            row["note"],
        ]
    )

source_rows = []
for label, path in {**FILES, **PDF_FILES}.items():
    if path.suffix.lower() == ".csv":
        frame = frames[label]
        dimensions = f"{len(frame):,} rows × {len(frame.columns):,} columns"
    else:
        dimensions = "PDF"
    source_rows.append(
        [
            label,
            f"[{path.name}]({path.resolve()})",
            dimensions,
            sha256(path),
        ]
    )

satellite_alignment_rows = [
    [
        summary["label"],
        f"[{summary['path'].name}]({summary['path'].resolve()})",
        f"{summary['rows']:,}",
        f"{summary['waterbodies']:,}",
        f"{summary['dates']:,}",
        f"{summary['min_date']} to {summary['max_date']}",
        f"{summary['duplicate_waterbody_date']:,}",
        f"{summary['zero_pixel_rows']:,}",
    ]
    for summary in satellite_summaries
]

field_dictionary_rows = [
    [
        "Report identity / row identity",
        "Bloom reports",
        "`Bloom_Report_ID`; `HAB_Bloom_Reports_FLATFILE_ID`",
        "Logical submitted-report ID; unique physical export-row ID.",
        "`Bloom_Report_ID` repeats for updates; do not deduplicate without an explicit version rule.",
    ],
    [
        "Case identity",
        "All four",
        "`Case_ID`",
        "FHABS organizational case identifier.",
        "A case groups reports and is not a bloom-severity measure.",
    ],
    [
        "Response identity",
        "Responses",
        "`Response_Action_ID`; `Advisory_ID`",
        "Unique response action row; issued-advisory entity ID.",
        "`Advisory_ID` repeats across updates and is not a bloom ID.",
    ],
    [
        "Result identity",
        "Results",
        "`RESULT ID UNIQUE`; `Result_ID`; `Sample_Type`",
        "Unique result row; source-local result number; Field/Lab namespace.",
        "`Result_ID` alone repeats across Field and Lab.",
    ],
    [
        "Laboratory sample identity",
        "Results",
        "`Sample_ID`",
        "Sample-container identifier.",
        f"{nonmissing_summary(results, 'Sample_ID')}; repeats across analytes and is not globally unique.",
    ],
    [
        "Report date",
        "Bloom reports",
        "`Bloom_Date_Created`",
        "System-generated timestamp associated with reporting actions.",
        "Operational entry/update time, not the bloom observation date.",
    ],
    [
        "Observation date",
        "Bloom reports; Cases",
        "`Observation_Date`",
        "Date the bloom was first observed.",
        "Preferred report-level event date when present.",
    ],
    [
        "Response date",
        "Responses",
        "`Response_DateTimeStamp`",
        "System timestamp for the response/advisory action.",
        "Use for action chronology, not as a substitute for observation/sample date.",
    ],
    [
        "Advisory dates",
        "Reports; Cases; Responses",
        "`Advisory_Date`; `Advisory_Date_of_Recommendation`; "
        "`Advisory_Start_Date`/`AdvisoryStartDate`; "
        "`Advisory_End_Date`/`AdvisoryEndDate`",
        "Verification, recommendation/update, start, and end dates.",
        "End date may remain blank; blanks mean unknown.",
    ],
    [
        "Case dates",
        "All except Results",
        "`Case_Start_Date`; `Case_End_Date`; `Case_DateTimeStamp`; `Case_Year`",
        "Manual case open/close dates, update timestamp, and organizational year.",
        "Operational case metadata, not bloom onset/severity.",
    ],
    [
        "Sample/result dates",
        "Results",
        "`Sample_Date`; `Results_Date`",
        "Sample collection date; date results were reported.",
        "Use `Sample_Date` for environmental timing; `Results_Date` for reporting lag.",
    ],
    [
        "Last linked field sample date",
        "Bloom reports",
        "`Last_Field_Result_Sample_Date`",
        "Most recent linked field-result sample date.",
        "Summary/linkage field, not necessarily the original observation date.",
    ],
    [
        "Waterbody name",
        "All four",
        "`Water_Body_Name`; `Official_Water_Body_Name`; `Case_Water_Body_Name`",
        "Submitted name; formal name; case-assigned name.",
        "Names can differ for the same waterbody and a waterbody can span cases.",
    ],
    [
        "County",
        "All four",
        "`County`",
        "County associated with the report/location.",
        "Use with name and coordinates; do not identify waterbodies by county alone.",
    ],
    [
        "Report coordinates",
        "All four",
        "`Bloom_Latitude`; `Bloom_Longitude`",
        "Coordinates of the observation/sample site copied with report context.",
        "Validate ranges and `Bloom_Datum`; reports also contain duplicate alias `Bloom Longitude`.",
    ],
    [
        "Sample coordinates",
        "Results",
        "`Latitude`; `Longitude`; `Datum`",
        "Coordinates of the field/lab sample/observation record.",
        "Use when valid/nonzero; fall back to bloom coordinates with a provenance flag.",
    ],
    [
        "Advisory recommendation",
        "Reports; Cases; Responses",
        "`Advisory_Recommended`",
        "Staff-selected advisory category (None/Caution/Warning/Danger).",
        "Not proof of laboratory confirmation; verification can be visual, field, lab, or citizen evidence.",
    ],
    [
        "Advisory details",
        "Reports; Cases; Responses",
        "`AdvisoryDetail`/`Advisory_Detail`; "
        "`Advisory_Detail_Description`; `Spatial_Extent_of_Advisory`; "
        "`Extent_Unit_of_Measure`; `DisplayAdvisoryToMap`/`Display_Advisory_To_Map`",
        "Narrative, spatial extent, units, and portal-display status.",
        "A recommendation may or may not result in an on-site posting.",
    ],
    [
        "Reported sign status",
        "Reports; Cases",
        "`Reported_Advisory_Types`",
        "Whether warning signs were reported as posted.",
        "Different from staff advisory recommendation.",
    ],
    [
        "Case status",
        "Reports; Cases; Responses",
        "`Case_Status`",
        "Operational status (observed values include Open/Closed/Ongoing/Re-opened).",
        "Do not use as bloom severity.",
    ],
    [
        "Visual report observations",
        "Bloom reports; Cases",
        "`Has_Pictures`; `Weather_Condition`; `Surface_Water_Condition`; "
        "`Bloom_Size`; `Bloom_Location`; `Bloom_Texture`",
        "Reporter/field descriptions of appearance and local conditions.",
        "Visual features are evidence, not automatically cyanobacteria or toxin confirmation.",
    ],
    [
        "Linked evidence flags",
        "Bloom reports; Cases",
        "`Lab_Data_Linked_to_Bloom`/`Lab_Data_Linked_to_Case`; "
        "`Field_Visual_Records_Linked_to_Bloom`/`..._Case`; "
        "`Field_Measurement_Data_Linked_to_Bloom`/`..._Case`",
        "Yes/no indicators that linked evidence exists.",
        "Use to audit expected links; a flag alone is not a measurement.",
    ],
    [
        "Result row category",
        "Results",
        "`Sample_Type`; `Data_Type`",
        "Current export: Field/Lab; within field rows, Visual/Point_measurement.",
        "Actual values differ from the PDF's broader RESULTS DATA TYPE examples; manual confirmation recommended.",
    ],
    [
        "Cyanobacteria observation",
        "Results",
        "`Bloom_Type`; `Taxa`",
        "Observed bloom type and reported algal/cyanobacterial taxonomy.",
        "Only 57/2,080 `Bloom_Type` and 33/2,080 `Taxa` values are populated.",
    ],
    [
        "Visual/field result context",
        "Results",
        "`Bloom_Location`; `Bloom_Size`; `Bloom_Texture`; `Site`; "
        "`Sample_Location`; `Water_Surface_Condition`; `Weather_Condition`",
        "Field observation descriptors and collection-site context.",
        "Sparse; preserve source row and missingness.",
    ],
    [
        "Laboratory analysis",
        "Results",
        "`Analysis_Type`; `Method`; `Analyte_Class`; `Analyte`",
        "Analysis category, method, analyte group, and specific analyte/target.",
        f"{cyano_count} Cyanotoxin rows; {microscopy_count} Microscopy rows.",
    ],
    [
        "Laboratory measurement",
        "Results",
        "`Measurement_Type`; `Measurement_Unit`; `Measurement_Value`",
        "Dictionary-defined measurement kind, units (for example cells/mL), and numeric/categorical result.",
        f"In this export all {lab_count} Lab rows have blank Measurement_Value and Measurement_Unit; no toxin concentrations or cell counts are available.",
    ],
    [
        "Planned lab work",
        "Results",
        "`Proposed_Lab_Analyses`",
        "Staff tracking field for planned analyses.",
        "A plan is not a result.",
    ],
]

unit_rows = [
    [
        "Individual public report",
        "Precise observation/location and public-report provenance.",
        "Voluntary, suspected by default, updated IDs repeat, and multiple reports may describe one bloom.",
        "Retain as source evidence, not final analytic grain.",
    ],
    [
        "FHABS case",
        "Stable organizational ID; links reports and responses.",
        "Case is a staff folder, can span reports/dates, and multiple cases can exist for one waterbody.",
        "Use as lineage/cluster metadata, not outcome/event grain.",
    ],
    [
        "Field response",
        "Captures advisory actions and changes over time.",
        "Operational timing can lag environmental conditions; repeated advisory updates.",
        "Use for intervention/advisory history.",
    ],
    [
        "Laboratory sample",
        "Best timing for lab evidence and analyte-specific records.",
        "Very sparse here; samples repeat across analytes and quantitative lab values/units are absent.",
        "Use as secondary evidence table.",
    ],
    [
        "Waterbody-date event",
        "Aligns spatially and temporally with weekly satellite composites and can combine multiple evidence streams.",
        "Requires a reviewed waterbody crosswalk, deterministic event date, and verified meaning of the satellite `date` anchor.",
        "Recommended primary paper unit; link once to each product's 7-day-max satellite date anchor.",
    ],
]

pdf_definition_rows = [
    [
        "Bloom Report ID",
        "Unique ID assigned to a submitted report; updates can create additional rows with the same ID.",
        "Logical report entity ID, not a guaranteed physical row key.",
    ],
    [
        "Case ID / Case Status",
        "Case ID is unique; a case is an organizational folder. Status supports organization/open/closed tracking.",
        "Case status must not be interpreted as bloom severity.",
    ],
    [
        "Advisory ID / Recommended",
        "Advisory ID identifies an issued advisory; recommendation is staff-selected None/Caution/Warning/Danger.",
        "Advisory is not synonymous with lab confirmation or actual on-site posting.",
    ],
    [
        "Advisory Date",
        "Last verification date; verification can use visual observation, field sampling, lab analysis, or citizen science.",
        "Never infer evidence type from this date alone.",
    ],
    [
        "Response Action identifier",
        "Identifier for a response action; the PDF gives an example but little narrative definition.",
        "Empirically complete and unique in the current responses export.",
    ],
    [
        "Lab fields and units",
        "Analysis Type, Analyte, Analyte Class, Method, Measurement Type/Unit/Value; unit example is cells/mL.",
        "Definitions describe the schema, but quantitative values/units are absent from current Lab rows.",
    ],
    [
        "Sample fields",
        "Sample Date is collection date; Results Date is report date; Sample ID tracks individual containers.",
        "Use sample date for environmental alignment; sample ID is not a result-row key.",
    ],
    [
        "Blank fields",
        "Blank means information was not provided or is unknown.",
        "Do not recode blank as None/No/zero.",
    ],
]

manual_review_rows = [
    [
        "MR-01",
        "14 `Bloom_Report_ID` values have conflicting `Case_ID` between reports and responses.",
        ", ".join(case_conflicts["Bloom_Report_ID"].tolist()),
        "Resolve against source system; preserve both IDs and set `case_id_conflict=1` until resolved.",
    ],
    [
        "MR-02",
        "The cases export represents one row per case but contains at most one linked `Bloom_Report_ID` even when `Number_of_Blooms_Linked_to_Case` exceeds one.",
        "Cases file",
        "Use `Case_ID` for report-case membership; do not treat the case row's Bloom_Report_ID as a complete bridge.",
    ],
    [
        "MR-03",
        "Current `Sample_Type` and `Data_Type` values do not align literally with the PDF's RESULTS DATA TYPE examples.",
        "Results file",
        "Confirm export transformation with FHABS data steward before publishing laboratory/field subgroup counts.",
    ],
    [
        "MR-04",
        f"All {lab_count} Lab rows have blank `Measurement_Value` and `Measurement_Unit`.",
        "Results file",
        "Treat lab rows as evidence that an analysis/target was recorded, not as quantitative toxin/cell-count observations.",
    ],
    [
        "MR-05",
        "Waterbody names vary and one waterbody can be assigned to multiple cases.",
        "All files",
        "Build and manually review a waterbody crosswalk using official/submitted name, county, coordinates, and satellite waterbody ID.",
    ],
    [
        "MR-06",
        "The satellite files have `composite = 7daymax` and many consecutive daily `date` values, but the local files do not state whether `date` is the start, end, or center of the 7-day window.",
        "Satellite alignment",
        "Confirm the date-anchor convention from the satellite data steward/documentation before interpreting lead/lag direction.",
    ],
]

report_lines = [
    "# California FHABS table-relationship and event-grain report",
    "",
    f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
    "",
    "## Scope and bottom line",
    "",
    "This report profiles the four original FHABS CSV exports exactly as supplied. "
    "All joins are exact, trimmed-string matches on the actual shared ID columns; "
    "no fuzzy waterbody-name or coordinate matching was used. Missing key fields "
    "are counted as unmatched and retained.",
    "",
    "**Recommended paper unit:** a **canonical waterbody × environmental event date**. "
    "Attach each event once to the corresponding satellite `waterbody_id × date` "
    "7-day-max record after the satellite date-anchor convention is verified. Reports, "
    "cases, response actions, and result rows should remain as source-lineage tables. "
    "`Case_ID` is the organizing backbone, but direct `Bloom_Report_ID` linkage is "
    "required for results because the cases export has partial report coverage.",
    "",
    "Key findings:",
    "",
    f"- `Case_ID` is the candidate primary key of Cases (1,419/1,419 unique). "
    f"`Response_Action_ID`, `RESULT ID UNIQUE`, and "
    f"`HAB_Bloom_Reports_FLATFILE_ID` are complete and unique physical row keys.",
    f"- `Bloom_Report_ID` is a logical report ID, not a row key: 14 values are "
    f"duplicated, producing 15 extra rows (maximum multiplicity 3), consistent with "
    f"the PDF statement that report updates reuse the same ID.",
    f"- Reports → Cases by `Case_ID`: "
    f"{int(reports_cases_case['left_matched_records']):,}/"
    f"{int(reports_cases_case['left_total_records']):,} report rows "
    f"({reports_cases_case['left_matched_pct_total']:.2f}%) match; "
    f"{int(reports_cases_case['right_matched_records']):,}/"
    f"{int(reports_cases_case['right_total_records']):,} case rows "
    f"({reports_cases_case['right_matched_pct_total']:.2f}%) match. Observed raw "
    f"cardinality is many-to-one.",
    f"- Cases → Responses by `Case_ID`: "
    f"{int(cases_responses_case['left_matched_records']):,}/"
    f"{int(cases_responses_case['left_total_records']):,} case rows "
    f"({cases_responses_case['left_matched_pct_total']:.2f}%) and "
    f"{int(cases_responses_case['right_matched_records']):,}/"
    f"{int(cases_responses_case['right_total_records']):,} response rows "
    f"({cases_responses_case['right_matched_pct_total']:.2f}%) match. Observed "
    f"cardinality is one-to-many.",
    f"- Results → Reports by `Bloom_Report_ID` has 100.00% result-row coverage "
    f"({int(reports_results_bloom['right_matched_records']):,}/"
    f"{int(reports_results_bloom['right_total_records']):,}); Results → Cases by "
    f"`Case_ID` covers only {cases_results_case['right_matched_pct_total']:.2f}% "
    f"of result rows because the cases export omits many case IDs present elsewhere.",
    f"- `Advisory_Recommended` is an operational public-health recommendation. It "
    f"must not be labeled laboratory confirmation. `Case_Status` is operational "
    f"case state and must not be labeled severity.",
    f"- The results file contains {field_count:,} Field rows and {lab_count:,} Lab "
    f"rows. Of the Lab rows, {cyano_count:,} are `Cyanotoxin` and "
    f"{microscopy_count:,} are `Microscopy`, but all Lab `Measurement_Value` and "
    f"`Measurement_Unit` cells are blank. This extract does not provide toxin "
    f"concentrations or organism/cell counts.",
    "",
    "## Inputs inspected",
    "",
    md_table(["Source", "Local file", "Shape/type", "SHA-256"], source_rows),
    "",
    "The two prior inspection artifacts were read first: "
    f"[data_inspection_report.md]({(ROOT / 'outputs/inspection/data_inspection_report.md').resolve()}) "
    "and "
    f"[data_inspection_summary.json]({(ROOT / 'outputs/inspection/data_inspection_summary.json').resolve()}).",
    "",
    "### Satellite alignment target checked",
    "",
    "The satellite files are not part of the four-table FHABS key analysis, but their "
    "actual grain matters for the final event strategy. Each product file has one "
    "row per `waterbody_id × date`, no duplicated waterbody-date keys, and "
    "`composite = 7daymax` on every row. The many consecutive daily date anchors mean "
    "these are not one row per non-overlapping calendar week. The local CSVs do not "
    "define whether `date` labels the start, end, or center of its 7-day window.",
    "",
    md_table(
        [
            "Alignment file",
            "Local file",
            "Rows",
            "Waterbodies",
            "Distinct dates",
            "Date range",
            "Duplicate waterbody-date rows",
            "Zero-pixel rows",
        ],
        satellite_alignment_rows,
    ),
    "",
    f"The waterbody crosswalk target is the actual `wid`/`name` key in "
    f"[satellite-waterbodies.csv]({SATELLITE_FILES['Satellite waterbodies'].resolve()}) "
    f"({len(satellite_waterbodies):,} rows).",
    "",
    "## Method and metric definitions",
    "",
    "- **Complete key:** every field in the tested key is nonblank after trimming.",
    "- **Matched record:** a complete key tuple appears at least once in the other table.",
    "- **Matched percentage (total):** matched rows divided by every row, so blank keys remain unmatched.",
    "- **Matched percentage (nonmissing):** matched rows divided only by complete-key rows; available in the CSV summary.",
    "- **Unmatched record:** either a blank/incomplete key or a populated tuple absent from the other table.",
    "- **Duplicated key values:** number of distinct populated key tuples occurring more than once. The CSV also reports duplicate rows beyond the first.",
    "- **Observed cardinality:** calculated only among overlapping populated keys in the raw exports. Repeated report/advisory updates can therefore make an entity-level one-to-many relationship appear many-to-many at raw row grain.",
    "- The relationship inventory tests every shared entity identifier individually and all multi-ID composites for each pair of tables. Composite joins are diagnostics, not automatically preferred keys.",
    "",
    "## Candidate primary keys",
    "",
    md_table(
        [
            "Table",
            "Candidate",
            "Complete/total",
            "Distinct",
            "Duplicated values",
            "Extra duplicate rows",
            "Verdict",
            "Interpretation",
        ],
        candidate_display_rows,
    ),
    "",
    "## Candidate foreign keys and observed relationships",
    "",
    "The left/right match columns are row counts and percentages using all rows. "
    "`Dup. keys L/R` is the number of duplicated populated key values on each side.",
    "",
    md_table(
        [
            "Relationship",
            "Exact join key",
            "Left matched",
            "Right matched",
            "Left unmatched",
            "Right unmatched",
            "Raw cardinality L→R",
            "Dup. keys L/R",
            "Confidence",
        ],
        relationship_display_rows,
    ),
    "",
    f"Detailed machine-readable metrics, including missing-key counts, nonmissing-key "
    f"match rates, overlapping distinct keys, and duplicate rows beyond first, are in "
    f"[fhabs_relationship_summary.csv]({relationship_path.resolve()}).",
    "",
    "### Preferred relational paths",
    "",
    "1. **Bloom reports → Cases:** use `Case_ID`. This recovers multi-report cases; "
    "joining on the single `Bloom_Report_ID` carried by the case row reaches only a "
    "subset of reports.",
    "2. **Cases → Responses:** use `Case_ID`; retain `Bloom_Report_ID` and "
    "`Advisory_ID` as lower-level lineage and consistency checks.",
    "3. **Bloom reports → Results:** use `Bloom_Report_ID`, optionally require "
    "`Case_ID + Bloom_Report_ID` when conflict-free. This is the only candidate "
    "path with 100% result-row coverage.",
    "4. **Cases → Results:** `Case_ID` is conceptually valid but incomplete against "
    "this cases export. Do not discard results whose case is absent; preserve the "
    "direct report link.",
    "5. **Responses ↔ Results:** shared `Case_ID`/`Bloom_Report_ID` relationships are "
    "diagnostic only. Neither table contains the other's row-level response/result ID.",
    "",
    "### Cross-file ID conflicts requiring manual review",
    "",
    f"Fourteen `Bloom_Report_ID` values agree between reports and responses but carry "
    f"different `Case_ID` values. Names agree in the observed rows, suggesting "
    f"case reassignment or stale flattened data rather than a waterbody mismatch, but "
    f"that explanation is an inference and must be verified.",
    "",
    md_table(
        [
            "Bloom_Report_ID",
            "Case_ID in reports",
            "Case_ID in responses",
            "Waterbody",
        ],
        (
            [
                row["Bloom_Report_ID"],
                row["Case_ID_report"],
                row["Case_ID_response"],
                row["Water_Body_Name_report"],
            ]
            for _, row in case_conflicts.iterrows()
        ),
    ),
    "",
    "## Relational diagram",
    "",
    f"![FHABS relational diagram]({diagram_path.resolve()})",
    "",
    "## Field identification and short data dictionary",
    "",
    md_table(
        ["Concept", "Table(s)", "Actual column(s)", "Appears to represent", "Caveat"],
        field_dictionary_rows,
    ),
    "",
    "### What the laboratory/field results actually contain",
    "",
    f"- **Field visual rows:** {visual_count:,} rows have `Data_Type = Visual`; "
    f"the visual descriptors are `Bloom_Type`, `Bloom_Location`, `Bloom_Size`, "
    f"`Bloom_Texture`, `Taxa`, `Water_Surface_Condition`, and `Weather_Condition`.",
    f"- **Field point measurements:** {point_measurement_count:,} rows have "
    f"`Data_Type = Point_measurement`, using `Measurement_Type`, "
    f"`Measurement_Unit`, and `Measurement_Value` for conductivity, water "
    f"temperature, dissolved oxygen, and pH.",
    f"- **Cyanotoxin laboratory rows:** {cyano_count:,} rows have "
    f"`Analysis_Type = Cyanotoxin`; `Analyte_Class` includes Microcystins, "
    f"Anatoxins, Cylindrospermopsin, and Saxitoxin. `Method` includes ELISA, "
    f"qPCR, and Abraxis_strip. qPCR targets (`anaC`, `cyl`, `mcyE`, `stx`) indicate "
    f"gene targets and must not be reported as toxin mass concentrations.",
    f"- **Organism/microscopy rows:** {microscopy_count:,} rows have "
    f"`Analysis_Type = Microscopy` and `Analyte_Class = Taxa_Dominance`; "
    f"`Analyte` is qualitative dominance (Dominant/Subdominant/Other) and `Taxa` "
    f"identifies organisms. No populated cell-count values or cells/mL units occur.",
    f"- **Quantitative lab limitation:** among {lab_count:,} Lab rows, populated "
    f"`Measurement_Value` = {lab_value_nonmissing:,} and populated "
    f"`Measurement_Unit` = {lab_unit_nonmissing:,}. Therefore this extract supports "
    f"analysis-presence/target/method flags, not quantitative toxin or cell-count analyses.",
    "",
    "## Definitions from supporting PDFs",
    "",
    md_table(["Term", "PDF definition in plain language", "Analytic consequence"], pdf_definition_rows),
    "",
    "Sources: "
    f"[FHABS interpretive disclaimer]({PDF_FILES['FHABS interpretive disclaimer'].resolve()}) "
    "and "
    f"[FHABS master data dictionary]({PDF_FILES['FHABS master data dictionary'].resolve()}). "
    "All seven PDF pages were rendered and visually inspected; extracted text was "
    "used only to support exact wording and field mapping.",
    "",
    "## Unmatched records: retain, flag, and stage",
    "",
    "No unmatched row should be removed. The machine-readable "
    f"[unmatched_records_summary.csv]({unmatched_path.resolve()}) records both sides "
    "of every tested relationship and separates missing-key nonmatches from populated "
    "key values absent in the other table.",
    "",
    "Retention policy:",
    "",
    "- Keep an immutable row-level staging table for each source, keyed by its physical row key where available.",
    "- Add `join_quality` values such as `matched_core`, `matched_alternate`, `missing_key`, `unmatched_populated_key`, and `conflicting_case_assignment`.",
    "- Carry unmatched reports/results into event construction using waterbody/date evidence with `relationship_unresolved = 1`; never coerce a missing case/report ID.",
    "- Keep unmatched responses as operational history. They may form an event only when a valid waterbody and defensible response/advisory date are present, with `event_date_source = response` and a lower evidence tier.",
    "- Review populated nonmatches against later FHABS snapshots before publication; an export-as-of-date mismatch is plausible but not proven.",
    "",
    "## Best unit of analysis for the paper",
    "",
    md_table(
        ["Candidate unit", "Strength", "Limitation", "Decision"],
        unit_rows,
    ),
    "",
    "A case is the best **relational backbone**, but a waterbody-date is the best "
    "**analytic event** for comparison with 7-day-max satellite estimates. One case "
    "can span multiple reports, dates, sites, and response updates; collapsing an "
    "entire case to one row would create temporal misclassification. Because the "
    "satellite products are daily dated, overlapping 7-day composites, the paper "
    "should contribute one satellite record per FHABS event—not treat every adjacent "
    "satellite anchor as an independent weekly observation.",
    "",
    "## Precise event-level construction strategy",
    "",
    "Create one row per `canonical_waterbody_id × event_date` and retain "
    "source-specific evidence as separate aggregates and lineage arrays.",
    "",
    "1. **Stage without deletion.** Preserve all four raw tables and their physical "
    "row IDs. Normalize only whitespace/case for matching copies; retain the original "
    "columns unchanged.",
    "2. **Resolve entity lineage.** Use `Case_ID` for report→case and case→response. "
    "Use `Bloom_Report_ID` for report→result and report→response. When both "
    "`Case_ID` and `Bloom_Report_ID` are present, require consistency; route the 14 "
    "known conflicts to manual review rather than overwriting either value.",
    "3. **Create a reviewed waterbody crosswalk.** Map submitted "
    "`Water_Body_Name`, `Official_Water_Body_Name`, `Case_Water_Body_Name`, county, "
    "landmark, valid coordinates/datum, and the satellite waterbody identifier to "
    "`canonical_waterbody_id`. Names alone are insufficient. Store match method, "
    "distance, confidence, reviewer, and version.",
    "4. **Assign environmental dates with explicit precedence.** For report evidence "
    "use `Observation_Date`, falling back to `Bloom_Date_Created` only with "
    "`event_date_source = report_created_fallback`. For result evidence use "
    "`Sample_Date`; use `Results_Date` only to measure reporting lag. For advisory "
    "actions use `Advisory_Date_of_Recommendation` (or `Response_DateTimeStamp` if "
    "missing) and label it operational rather than environmental. Never substitute "
    "`Case_Start_Date` for bloom onset.",
    "5. **Align to the actual satellite key.** The product files are uniquely keyed "
    "by `waterbody_id + date` and contain `composite = 7daymax` with daily anchors. "
    "After confirming whether `date` labels the window start, end, or center, attach "
    "the FHABS environmental `event_date` to the correct satellite anchor. Until that "
    "definition is confirmed, store `satellite_window_convention = unverified` and "
    "do not interpret lead/lag direction. Never substitute generic calendar weeks.",
    "6. **Aggregate evidence without conflation.** Keep separate event columns for "
    "`n_reports`, `n_cases`, `n_response_actions`, `n_field_rows`, `n_lab_rows`, "
    "`visual_bloom_observed`, `cyanobacteria_visual_or_taxa`, "
    "`lab_cyanotoxin_analysis_recorded`, `lab_microscopy_recorded`, advisory history, "
    "and case-status metadata. Store arrays/link tables of report, case, response, "
    "result, and sample IDs.",
    "7. **Do not manufacture laboratory confirmation.** Set "
    "`lab_quantitative_result_available = 0` for this extract because Lab "
    "`Measurement_Value`/`Measurement_Unit` are blank. An advisory above None may "
    "support a staff-confirmed event under the program definition, but record its "
    "evidence basis as `advisory_staff_confirmation_unknown_basis`, not "
    "`lab_confirmed`.",
    "8. **Handle multiple observations on one date.** Aggregate counts and retain "
    "maximum advisory category only as `max_advisory_recommended`, alongside the "
    "full ordered advisory history. Do not call the maximum a toxin or bloom-severity "
    "measure.",
    "9. **Retain orphan events.** A record with unresolved IDs may still contribute "
    "to a waterbody-date event if its waterbody/date mapping is defensible. Tag "
    "`lineage_complete = 0` and keep it in sensitivity analyses; otherwise retain "
    "it in an unresolved staging table, not the analytic null bin.",
    "10. **Pre-register sensitivity analyses.** Compare satellite associations using "
    "(a) all waterbody-date events with any FHABS evidence, (b) staff-advisory evidence "
    "above None, and (c) lab-analysis-recorded evidence, each using the exact anchor "
    "and pre-specified ±7-day lag checks. These are distinct evidence tiers and should "
    "not be labeled interchangeable confirmation standards. Restrict analyses using "
    "both satellite products to their overlapping date coverage (chlorophyll-a begins "
    "2016-05-01 in the current file) and require `pixel_count > 0`.",
    "",
    "Suggested event key: "
    "`event_id = canonical_waterbody_id || ':' || event_date`.",
    "",
    "Minimum lineage bridge tables:",
    "",
    "- `event_report(event_id, HAB_Bloom_Reports_FLATFILE_ID, Bloom_Report_ID, Case_ID, date_used, date_source, join_quality)`",
    "- `event_response(event_id, Response_Action_ID, Advisory_ID, Bloom_Report_ID, Case_ID, date_used, join_quality)`",
    "- `event_result(event_id, RESULT ID UNIQUE, Result_ID, Sample_ID, Bloom_Report_ID, Case_ID, date_used, date_source, join_quality)`",
    "- `event_satellite(event_id, product, waterbody_id, satellite_date, composite, pixel_count, min, max, mean, median, perc90, alignment_rule, window_convention)`",
    "",
    "## Assumptions and manual-review register",
    "",
    md_table(["ID", "Uncertain mapping / limitation", "Scope", "Required action"], manual_review_rows),
    "",
    "No fuzzy relationship, field meaning, confirmation state, or severity mapping "
    "has been silently imposed. All uncertain interpretations above are explicitly "
    "labeled and should remain review flags in downstream code.",
]

report_path = OUTPUT_DIR / "fhabs_relationship_report.md"
report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

print(f"Wrote {report_path}")
print(f"Wrote {relationship_path} ({len(relationships)} relationships)")
print(f"Wrote {diagram_path}")
print(f"Wrote {unmatched_path} ({len(unmatched)} directional summaries)")
print(f"Case assignment conflicts: {len(case_conflicts)}")
print(
    "Lab rows / toxin / microscopy / populated values / populated units: "
    f"{lab_count} / {cyano_count} / {microscopy_count} / "
    f"{lab_value_nonmissing} / {lab_unit_nonmissing}"
)
