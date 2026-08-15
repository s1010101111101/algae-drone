#!/usr/bin/env python3
"""Compare FHABS event dates with California satellite screening products.

This analysis deliberately uses only unique, exact normalized waterbody-name
matches. Ambiguous and unmatched names remain in the crosswalk for review.
Satellite values are compared with a same-waterbody, same-season background
from other years; this is an association analysis, not a drone accuracy test or
a laboratory-confirmation analysis.
"""

from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EVENT_FILE = ROOT / "outputs" / "cleaned" / "fhabs_events.csv"
WATERBODY_FILE = ROOT / "satellite-waterbodies.csv"
PRODUCT_FILES = {
    "cyanobacteria": ROOT / "satellite-cyanobacteria-7daymax.csv",
    "chlorophyll-a": ROOT / "satellite-chlorophyll-a-7daymax.csv",
}
OUTDIR = ROOT / "outputs" / "analysis_02_satellite_alignment"

LAGS = (0, -7, -14, -21)
SEASONAL_WINDOW_DAYS = 21
EVENT_EXCLUSION_DAYS = 21
MIN_BACKGROUND_OBSERVATIONS = 20
METRIC = "perc90"


def normalize_name(value: object) -> str:
    """Normalize punctuation/case/spacing only; do not infer synonyms."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.casefold().isin({"true", "1", "yes"})


def circular_day_distance(dates: pd.Series, target: pd.Timestamp) -> np.ndarray:
    """Calendar-day distance on a 366-day reference year."""
    ref = pd.to_datetime("2000-" + dates.dt.strftime("%m-%d"), errors="coerce")
    target_ref = pd.Timestamp(f"2000-{target:%m-%d}")
    delta = (ref - target_ref).dt.days.abs().to_numpy()
    return np.minimum(delta, 366 - delta)


def exact_sign_test(positive: int, negative: int) -> float:
    """Two-sided exact binomial sign test; ties are omitted."""
    n = positive + negative
    if n == 0:
        return float("nan")
    k = min(positive, negative)
    lower = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * lower)


def bootstrap_median_ci(values: pd.Series, seed: int, reps: int = 5000) -> tuple[float, float]:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(arr, size=(reps, len(arr)), replace=True), axis=1)
    return tuple(np.quantile(medians, [0.025, 0.975]))


def build_crosswalk(events: pd.DataFrame, sat_wb: pd.DataFrame) -> pd.DataFrame:
    fhabs = (
        events.groupby(["canonical_waterbody_id", "canonical_waterbody_name"], dropna=False)
        .agg(fhabs_event_count=("event_id", "size"))
        .reset_index()
    )
    fhabs["normalized_name"] = fhabs["canonical_waterbody_name"].map(normalize_name)
    sat_wb = sat_wb.copy()
    sat_wb["normalized_name"] = sat_wb["name"].map(normalize_name)

    fhabs_counts = fhabs.groupby("normalized_name")["canonical_waterbody_id"].nunique()
    sat_counts = sat_wb.groupby("normalized_name")["wid"].nunique()
    sat_candidates = sat_wb.groupby("normalized_name").agg(
        satellite_waterbody_ids=("wid", lambda x: "; ".join(map(str, sorted(set(x))))),
        satellite_waterbody_names=("name", lambda x: "; ".join(sorted(set(map(str, x))))),
    )

    crosswalk = fhabs.join(sat_candidates, on="normalized_name")
    crosswalk["fhabs_ids_with_same_normalized_name"] = (
        crosswalk["normalized_name"].map(fhabs_counts).fillna(0).astype(int)
    )
    crosswalk["satellite_ids_with_same_normalized_name"] = (
        crosswalk["normalized_name"].map(sat_counts).fillna(0).astype(int)
    )

    def status(row: pd.Series) -> str:
        f = row["fhabs_ids_with_same_normalized_name"]
        s = row["satellite_ids_with_same_normalized_name"]
        if s == 0:
            return "no_exact_normalized_name_match"
        if f == 1 and s == 1:
            return "high_confidence_unique_exact_match"
        if f > 1 and s > 1:
            return "ambiguous_on_both_sides_manual_review"
        if f > 1:
            return "ambiguous_fhabs_name_manual_review"
        return "ambiguous_satellite_name_manual_review"

    crosswalk["match_status"] = crosswalk.apply(status, axis=1)
    crosswalk["mapping_rule"] = (
        "Case-insensitive exact match after removing accents/punctuation and standardizing whitespace; "
        "no synonym, geographic, or fuzzy-name inference."
    )
    return crosswalk.sort_values(
        ["match_status", "fhabs_event_count", "canonical_waterbody_name"],
        ascending=[True, False, True],
    )


def load_product(path: Path, wanted_ids: set[int]) -> pd.DataFrame:
    usecols = [
        "waterbody_id",
        "waterbody_name",
        "date",
        "pixel_count",
        "min",
        "max",
        "mean",
        "median",
        "perc90",
        "units",
    ]
    pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=250_000, low_memory=False):
        pieces.append(chunk[chunk["waterbody_id"].isin(wanted_ids)].copy())
    data = pd.concat(pieces, ignore_index=True)
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    for col in ["pixel_count", "min", "max", "mean", "median", "perc90"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.sort_values(["waterbody_id", "date"])


def seasonal_background(
    product_group: pd.DataFrame,
    target_date: pd.Timestamp,
    known_event_dates: np.ndarray,
) -> tuple[int, float, float, float]:
    candidates = product_group[
        (product_group["date"].dt.year != target_date.year)
        & (product_group["pixel_count"] > 0)
        & product_group[METRIC].notna()
    ].copy()
    if candidates.empty:
        return (0, float("nan"), float("nan"), float("nan"))
    candidates = candidates[
        circular_day_distance(candidates["date"], target_date) <= SEASONAL_WINDOW_DAYS
    ]
    if candidates.empty:
        return (0, float("nan"), float("nan"), float("nan"))

    # Candidate dates close to any FHABS event at the same waterbody are not
    # used as background. FHABS events themselves remain in the event table.
    if len(known_event_dates):
        cand_days = candidates["date"].values.astype("datetime64[D]").astype("int64")
        event_days = known_event_dates.astype("datetime64[D]").astype("int64")
        near_event = np.min(np.abs(cand_days[:, None] - event_days[None, :]), axis=1) <= EVENT_EXCLUSION_DAYS
        candidates = candidates.loc[~near_event]
    values = candidates[METRIC]
    if values.empty:
        return (0, float("nan"), float("nan"), float("nan"))
    return (len(values), float(values.median()), float(values.quantile(0.25)), float(values.quantile(0.75)))


def create_event_product_rows(
    mapped_events: pd.DataFrame,
    product: str,
    product_data: pd.DataFrame,
) -> pd.DataFrame:
    lookup = product_data.set_index(["waterbody_id", "date"])
    grouped_product = {int(k): g for k, g in product_data.groupby("waterbody_id")}
    event_dates_by_id = {
        int(k): g["environmental_event_date"].dropna().to_numpy(dtype="datetime64[ns]")
        for k, g in mapped_events.groupby("satellite_waterbody_id")
    }
    product_min = product_data["date"].min()
    product_max = product_data["date"].max()
    units = str(product_data["units"].dropna().iloc[0]) if product_data["units"].notna().any() else ""

    records: list[dict[str, object]] = []
    event_columns = [
        "event_id",
        "canonical_waterbody_id",
        "canonical_waterbody_name",
        "environmental_event_date",
        "event_date_source",
        "county",
        "latitude",
        "longitude",
        "number_of_reports",
        "number_of_responses",
        "number_of_result_records",
        "maximum_advisory_recommended",
        "case_status",
        "visual_bloom_reported",
        "cyanobacteria_mentioned",
        "laboratory_analysis_record_available",
        "event_quality_flag",
        "satellite_waterbody_id",
        "satellite_waterbody_name",
    ]
    for event in mapped_events[event_columns].itertuples(index=False):
        event_dict = event._asdict()
        wid = int(event_dict["satellite_waterbody_id"])
        event_date = event_dict["environmental_event_date"]
        for lag in LAGS:
            target_date = event_date + pd.Timedelta(days=lag)
            row: dict[str, object] = dict(event_dict)
            row.update(
                {
                    "product": product,
                    "product_units": units,
                    "satellite_metric": METRIC,
                    "lag_days_from_fhabs_event": lag,
                    "satellite_composite_end_date": target_date,
                    "target_within_product_date_range": product_min <= target_date <= product_max,
                    "product_date_min": product_min,
                    "product_date_max": product_max,
                    "pixel_count": np.nan,
                    "satellite_value": np.nan,
                    "background_observation_count": 0,
                    "seasonal_background_median": np.nan,
                    "seasonal_background_q25": np.nan,
                    "seasonal_background_q75": np.nan,
                }
            )
            key = (wid, target_date)
            if key in lookup.index:
                sat_row = lookup.loc[key]
                if isinstance(sat_row, pd.DataFrame):
                    sat_row = sat_row.iloc[0]
                row["pixel_count"] = sat_row["pixel_count"]
                row["satellite_value"] = sat_row[METRIC]
            n_bg, bg_med, bg_q25, bg_q75 = seasonal_background(
                grouped_product[wid], target_date, event_dates_by_id[wid]
            )
            row["background_observation_count"] = n_bg
            row["seasonal_background_median"] = bg_med
            row["seasonal_background_q25"] = bg_q25
            row["seasonal_background_q75"] = bg_q75
            records.append(row)

    result = pd.DataFrame.from_records(records)
    result["valid_satellite_observation"] = (
        (result["pixel_count"] > 0) & result["satellite_value"].notna()
    )
    result["valid_seasonal_comparison"] = (
        result["valid_satellite_observation"]
        & (result["background_observation_count"] >= MIN_BACKGROUND_OBSERVATIONS)
        & result["seasonal_background_median"].notna()
    )
    result["event_minus_background"] = (
        result["satellite_value"] - result["seasonal_background_median"]
    )
    result["event_to_background_ratio"] = (
        result["satellite_value"] / result["seasonal_background_median"]
    )
    result["event_above_background"] = (
        result["valid_seasonal_comparison"]
        & (result["satellite_value"] > result["seasonal_background_median"])
    )
    return result


def summarize(event_product: pd.DataFrame) -> pd.DataFrame:
    cohorts = {
        "all_high_confidence_matches": pd.Series(True, index=event_product.index),
        "observation_date_events": event_product["event_date_source"].eq("observation_date"),
        "public_report_present": pd.to_numeric(event_product["number_of_reports"], errors="coerce").fillna(0).gt(0),
        "visual_bloom_reported": as_bool(event_product["visual_bloom_reported"]),
        "advisory_caution_or_higher": event_product["maximum_advisory_recommended"].isin(
            ["Caution", "Warning", "Danger"]
        ),
    }
    rows: list[dict[str, object]] = []
    seed = 41
    for product in PRODUCT_FILES:
        for lag in LAGS:
            base = event_product[
                event_product["product"].eq(product)
                & event_product["lag_days_from_fhabs_event"].eq(lag)
            ]
            for cohort_name, mask in cohorts.items():
                group = base.loc[mask.reindex(base.index, fill_value=False)]
                eligible = group[group["target_within_product_date_range"]]
                paired = group[group["valid_seasonal_comparison"]].copy()
                diff = paired["event_minus_background"]
                ratio = paired["event_to_background_ratio"].replace([np.inf, -np.inf], np.nan)
                positive = int((diff > 0).sum())
                negative = int((diff < 0).sum())
                ties = int((diff == 0).sum())
                low, high = bootstrap_median_ci(diff, seed=seed)
                seed += 1
                waterbody_diff = paired.groupby("canonical_waterbody_id")[
                    "event_minus_background"
                ].median()
                wb_positive = int((waterbody_diff > 0).sum())
                wb_negative = int((waterbody_diff < 0).sum())
                wb_ties = int((waterbody_diff == 0).sum())
                wb_low, wb_high = bootstrap_median_ci(waterbody_diff, seed=seed)
                seed += 1
                rows.append(
                    {
                        "product": product,
                        "units": group["product_units"].dropna().iloc[0] if len(group) else "",
                        "satellite_metric": METRIC,
                        "lag_days_from_fhabs_event": lag,
                        "cohort": cohort_name,
                        "total_events_in_cohort": group["event_id"].nunique(),
                        "events_with_target_in_product_period": eligible["event_id"].nunique(),
                        "events_with_valid_satellite_value": int(group["valid_satellite_observation"].sum()),
                        "valid_satellite_coverage_percent_of_product_period": (
                            100 * eligible["valid_satellite_observation"].mean() if len(eligible) else np.nan
                        ),
                        "paired_event_background_comparisons": len(paired),
                        "median_event_value": paired["satellite_value"].median(),
                        "median_seasonal_background": paired["seasonal_background_median"].median(),
                        "median_paired_difference": diff.median(),
                        "median_difference_bootstrap_95ci_low": low,
                        "median_difference_bootstrap_95ci_high": high,
                        "median_event_to_background_ratio": ratio.median(),
                        "events_above_background_count": positive,
                        "events_below_background_count": negative,
                        "ties_count": ties,
                        "events_above_background_percent_excluding_ties": (
                            100 * positive / (positive + negative) if positive + negative else np.nan
                        ),
                        "events_above_background_percent_including_ties": (
                            100 * positive / len(paired) if len(paired) else np.nan
                        ),
                        "two_sided_exact_sign_test_p": exact_sign_test(positive, negative),
                        "waterbodies_with_valid_comparisons": len(waterbody_diff),
                        "median_of_waterbody_median_differences": waterbody_diff.median(),
                        "waterbody_median_difference_bootstrap_95ci_low": wb_low,
                        "waterbody_median_difference_bootstrap_95ci_high": wb_high,
                        "waterbodies_above_background_count": wb_positive,
                        "waterbodies_below_background_count": wb_negative,
                        "waterbody_ties_count": wb_ties,
                        "waterbodies_above_background_percent_excluding_ties": (
                            100 * wb_positive / (wb_positive + wb_negative)
                            if wb_positive + wb_negative
                            else np.nan
                        ),
                        "waterbody_level_two_sided_exact_sign_test_p": exact_sign_test(
                            wb_positive, wb_negative
                        ),
                    }
                )
    return pd.DataFrame(rows)


def build_candidate_sites(event_product: pd.DataFrame) -> pd.DataFrame:
    """Describe recurrent sites; do not treat this ordering as a causal score."""
    data = event_product[
        event_product["product"].eq("cyanobacteria")
        & event_product["lag_days_from_fhabs_event"].eq(0)
    ].copy()
    data["is_advisory"] = data["maximum_advisory_recommended"].isin(
        ["Caution", "Warning", "Danger"]
    )
    data["event_year"] = data["environmental_event_date"].dt.year
    data["event_month"] = data["environmental_event_date"].dt.month
    rows: list[dict[str, object]] = []
    for (wid, name), group in data.groupby(
        ["canonical_waterbody_id", "canonical_waterbody_name"]
    ):
        valid = group[group["valid_seasonal_comparison"]]
        diff = valid["event_minus_background"]
        months = group["event_month"].dropna().astype(int)
        counties = sorted(set(group["county"].dropna().astype(str)))
        rows.append(
            {
                "canonical_waterbody_id": wid,
                "canonical_waterbody_name": name,
                "satellite_waterbody_id": int(group["satellite_waterbody_id"].iloc[0]),
                "county_values": "; ".join(counties),
                "median_latitude": group["latitude"].median(),
                "median_longitude": group["longitude"].median(),
                "fhabs_events": group["event_id"].nunique(),
                "event_years": group["event_year"].nunique(),
                "advisory_caution_or_higher_events": int(group["is_advisory"].sum()),
                "visual_bloom_events": int(as_bool(group["visual_bloom_reported"]).sum()),
                "valid_event_background_pairs": len(valid),
                "event_values_above_background": int((diff > 0).sum()),
                "event_values_below_background": int((diff < 0).sum()),
                "event_values_tied_with_background": int((diff == 0).sum()),
                "median_cyanobacteria_p90_anomaly": diff.median(),
                "most_frequent_event_month": int(months.mode().iloc[0]) if len(months) else np.nan,
                "selection_note": (
                    "Descriptive candidate only; confirm flight access, safety, permissions, "
                    "field-sampling capacity, and non-bloom control dates."
                ),
            }
        )
    sites = pd.DataFrame(rows)
    return sites.sort_values(
        [
            "advisory_caution_or_higher_events",
            "fhabs_events",
            "median_cyanobacteria_p90_anomaly",
        ],
        ascending=[False, False, False],
    )


def write_report(
    events: pd.DataFrame,
    crosswalk: pd.DataFrame,
    event_product: pd.DataFrame,
    summary: pd.DataFrame,
    candidate_sites: pd.DataFrame,
    duplicate_counts: dict[str, int],
) -> None:
    status = crosswalk.groupby("match_status").agg(
        fhabs_waterbody_ids=("canonical_waterbody_id", "nunique"),
        fhabs_events=("fhabs_event_count", "sum"),
    )
    primary = summary[summary["cohort"].eq("observation_date_events")].copy()
    primary = primary.sort_values(["product", "lag_days_from_fhabs_event"], ascending=[True, False])
    evidence = summary[
        summary["cohort"].isin(["visual_bloom_reported", "advisory_caution_or_higher"])
        & summary["lag_days_from_fhabs_event"].eq(0)
    ].copy()

    def fmt(x: object, digits: int = 2) -> str:
        if pd.isna(x):
            return "NA"
        return f"{float(x):.{digits}f}"

    lines = [
        "# FHABS–satellite alignment analysis",
        "",
        "## Scope and interpretation",
        "",
        "This analysis tests whether satellite screening values were elevated on or before FHABS event dates. "
        "It does **not** estimate the Crazyflie drone's accuracy because no drone images, inference output, or "
        "paired field measurements were present in the project files. It also does not treat advisory "
        "recommendations or case status as laboratory confirmation or bloom severity.",
        "",
        "## Deterministic waterbody linkage",
        "",
        f"The cleaned file contains {len(events):,} FHABS events at "
        f"{events['canonical_waterbody_id'].nunique():,} canonical waterbody IDs. "
        "Waterbody names were compared after case, punctuation, accents, and repeated spaces were standardized. "
        "No fuzzy matching, synonym substitution, or geographic inference was used.",
        "",
        "| Match status | FHABS waterbody IDs | FHABS events |",
        "|---|---:|---:|",
    ]
    for idx, row in status.iterrows():
        lines.append(f"| {idx} | {int(row['fhabs_waterbody_ids']):,} | {int(row['fhabs_events']):,} |")
    lines += [
        "",
        "Only `high_confidence_unique_exact_match` records enter the primary comparison. All other records remain "
        "in `fhabs_satellite_waterbody_crosswalk.csv` for manual review.",
        "",
        "## Satellite comparison method",
        "",
        "- The satellite measure is the 90th percentile (`perc90`) of the 7-day maximum composite. The listed "
        "  date is treated as the composite window's end date.",
        "- Values with zero pixels or missing `perc90` are unavailable, not zero-bloom observations.",
        f"- For each event and lag, the background is the median from the same waterbody within ±{SEASONAL_WINDOW_DAYS} "
        "  calendar days in other years.",
        f"- Background dates within ±{EVENT_EXCLUSION_DAYS} days of any known FHABS event at that waterbody are excluded. "
        f"At least {MIN_BACKGROUND_OBSERVATIONS} background observations are required.",
        "- Lags of 0, 7, 14, and 21 days before the FHABS event are reported. These are associations with the FHABS "
        "  timing and cannot establish laboratory truth or independent predictive accuracy.",
        "",
        "## Primary results: observation-date events",
        "",
        "| Product | Days before event | Product-period events | Valid paired comparisons | Median event value | "
        "Median background | Median difference (95% bootstrap CI) | Above background | Exact sign-test p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in primary.itertuples(index=False):
        before = abs(int(row.lag_days_from_fhabs_event))
        above = f"{int(row.events_above_background_count)}/{int(row.events_above_background_count + row.events_below_background_count)} ({fmt(row.events_above_background_percent_excluding_ties, 1)}%)"
        diff_ci = (
            f"{fmt(row.median_paired_difference)} "
            f"({fmt(row.median_difference_bootstrap_95ci_low)} to {fmt(row.median_difference_bootstrap_95ci_high)})"
        )
        lines.append(
            f"| {row.product} | {before} | {int(row.events_with_target_in_product_period)} | "
            f"{int(row.paired_event_background_comparisons)} | {fmt(row.median_event_value)} | "
            f"{fmt(row.median_seasonal_background)} | {diff_ci} | {above} | "
            f"{fmt(row.two_sided_exact_sign_test_p, 4)} |"
        )

    lines += [
        "",
        "The full cohort and evidence-stratified results are in `fhabs_satellite_statistical_summary.csv`. "
        "The advisory and visual-observation cohorts are descriptive sensitivity analyses; neither is labeled "
        "laboratory-confirmed.",
        "",
        "## Evidence-stratified event-day sensitivity analysis",
        "",
        "Because repeated events at one waterbody are not statistically independent, this table also summarizes "
        "the median anomaly separately for each waterbody.",
        "",
        "| Product | FHABS evidence cohort | Event pairs | Above / below / tied | Waterbodies | "
        "Waterbodies above / below / tied | Median waterbody anomaly | Waterbody sign-test p |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in evidence.itertuples(index=False):
        event_counts = (
            f"{int(row.events_above_background_count)} / "
            f"{int(row.events_below_background_count)} / {int(row.ties_count)}"
        )
        wb_counts = (
            f"{int(row.waterbodies_above_background_count)} / "
            f"{int(row.waterbodies_below_background_count)} / {int(row.waterbody_ties_count)}"
        )
        lines.append(
            f"| {row.product} | {row.cohort} | {int(row.paired_event_background_comparisons)} | "
            f"{event_counts} | {int(row.waterbodies_with_valid_comparisons)} | {wb_counts} | "
            f"{fmt(row.median_of_waterbody_median_differences)} | "
            f"{fmt(row.waterbody_level_two_sided_exact_sign_test_p, 4)} |"
        )

    eligible_sites = candidate_sites[
        (candidate_sites["fhabs_events"] >= 5)
        & (candidate_sites["advisory_caution_or_higher_events"] >= 3)
        & (candidate_sites["median_cyanobacteria_p90_anomaly"] > 0)
    ].head(8)
    lines += [
        "",
        "## Descriptive candidates for paired drone flights",
        "",
        "The following sites have at least five linked FHABS events, at least three Caution-or-higher advisory "
        "events, and a positive median event-day cyanobacteria anomaly. This is a transparent screening rule, "
        "not a flight-permission or safety assessment.",
        "",
        "| Waterbody | FHABS events | Advisory events | Event years | Median cyanobacteria anomaly | Common event month |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in eligible_sites.itertuples(index=False):
        lines.append(
            f"| {row.canonical_waterbody_name} | {int(row.fhabs_events)} | "
            f"{int(row.advisory_caution_or_higher_events)} | {int(row.event_years)} | "
            f"{fmt(row.median_cyanobacteria_p90_anomaly)} | {int(row.most_frequent_event_month)} |"
        )

    lines += [
        "",
        "## Data-quality checks and limitations",
        "",
        f"- Duplicate satellite waterbody-date keys after filtering: "
        f"cyanobacteria={duplicate_counts.get('cyanobacteria', 0):,}; "
        f"chlorophyll-a={duplicate_counts.get('chlorophyll-a', 0):,}.",
        "- FHABS records are complaint and response data, not a complete probability sample. Reporting effort, "
        "  access, weather, clouds, shoreline geometry, and satellite pixel availability can affect the comparison.",
        "- `perc90` highlights elevated pixels within a waterbody but is not interchangeable with a field cell count, "
        "  toxin concentration, or drone classification.",
        "- Accuracy, sensitivity, specificity, precision, and agreement with a drone require paired observations "
        "  collected at the same place and time with an independent field reference.",
        "",
        "## Recommended drone validation design",
        "",
        "At several recurrent California waterbodies, collect time-matched Crazyflie AI Deck imagery, satellite "
        "composites, and field samples for chlorophyll-a, phycocyanin/cyanobacteria cell counts, and toxins. Include "
        "both bloom and non-bloom days. Define a field-based outcome before model testing, spatially aggregate drone "
        "predictions to the satellite pixel or sampling footprint, and keep entire waterbodies or dates out of model "
        "training. Then report sensitivity, specificity, balanced accuracy, precision, F1, ROC-AUC, calibration, and "
        "measurement error with confidence intervals.",
        "",
    ]
    (OUTDIR / "fhabs_satellite_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(EVENT_FILE, low_memory=False)
    events["environmental_event_date"] = pd.to_datetime(
        events["environmental_event_date"], errors="coerce"
    )
    sat_wb = pd.read_csv(WATERBODY_FILE)

    crosswalk = build_crosswalk(events, sat_wb)
    crosswalk.to_csv(OUTDIR / "fhabs_satellite_waterbody_crosswalk.csv", index=False)

    high = crosswalk[crosswalk["match_status"].eq("high_confidence_unique_exact_match")].copy()
    high["satellite_waterbody_id"] = high["satellite_waterbody_ids"].astype(int)
    high["satellite_waterbody_name"] = high["satellite_waterbody_names"]
    mapped_events = events.merge(
        high[
            [
                "canonical_waterbody_id",
                "satellite_waterbody_id",
                "satellite_waterbody_name",
            ]
        ],
        on="canonical_waterbody_id",
        how="inner",
        validate="many_to_one",
    )
    wanted_ids = set(mapped_events["satellite_waterbody_id"].astype(int))

    all_rows: list[pd.DataFrame] = []
    duplicate_counts: dict[str, int] = {}
    for product, path in PRODUCT_FILES.items():
        product_data = load_product(path, wanted_ids)
        duplicate_counts[product] = int(
            product_data.duplicated(["waterbody_id", "date"], keep=False).sum()
        )
        if duplicate_counts[product]:
            raise ValueError(f"Duplicate {product} waterbody-date keys found")
        all_rows.append(create_event_product_rows(mapped_events, product, product_data))

    event_product = pd.concat(all_rows, ignore_index=True)
    summary = summarize(event_product)
    candidate_sites = build_candidate_sites(event_product)
    event_product.to_csv(OUTDIR / "fhabs_satellite_event_matches.csv", index=False)
    summary.to_csv(OUTDIR / "fhabs_satellite_statistical_summary.csv", index=False)
    candidate_sites.to_csv(OUTDIR / "candidate_drone_monitoring_sites.csv", index=False)
    write_report(events, crosswalk, event_product, summary, candidate_sites, duplicate_counts)

    print(f"High-confidence waterbodies: {len(high):,}")
    print(f"High-confidence FHABS events: {mapped_events['event_id'].nunique():,}")
    print(f"Event-product-lag rows: {len(event_product):,}")
    print(summary[summary["cohort"].eq("observation_date_events")].to_string(index=False))


if __name__ == "__main__":
    main()
