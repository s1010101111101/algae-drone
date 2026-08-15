#!/usr/bin/env python3
"""Inspect a public field–Sentinel-2 matchup dataset as a methods benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = (
    ROOT
    / "data"
    / "external"
    / "barr_lake_sentinel2"
    / "BarrLake_Sentinel2_HAB_dataset_2019_2025.csv"
)
OUTDIR = ROOT / "outputs" / "external_benchmark_barr_lake"
INDICES = ["NDCI", "FAI", "ABDI"]


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    sensitivity = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    return {
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
    }


def auc_pairwise(y: np.ndarray, score: np.ndarray) -> float:
    pos = score[y == 1]
    neg = score[y == 0]
    comparisons = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((comparisons + 0.5 * ties) / (len(pos) * len(neg)))


def best_threshold(y: np.ndarray, score: np.ndarray) -> tuple[float, dict[str, float]]:
    unique = np.sort(np.unique(score))
    eps = np.finfo(float).eps
    thresholds = np.r_[unique[0] - eps, unique, unique[-1] + eps]
    choices: list[tuple[float, float, float, dict[str, float]]] = []
    for threshold in thresholds:
        metrics = binary_metrics(y, (score >= threshold).astype(int))
        youden = metrics["sensitivity"] + metrics["specificity"] - 1
        choices.append((youden, metrics["balanced_accuracy"], -threshold, metrics))
    best_index = max(range(len(choices)), key=lambda i: choices[i][:3])
    return float(thresholds[best_index]), choices[best_index][3]


def leave_date_out_predictions(data: pd.DataFrame, index: str) -> np.ndarray:
    predictions = pd.Series(index=data.index, dtype=float)
    for date, test in data.groupby("Sample_Date"):
        train = data[data["Sample_Date"] != date]
        threshold, _ = best_threshold(
            train["HAB50"].to_numpy(dtype=int), train[index].to_numpy(dtype=float)
        )
        predictions.loc[test.index] = (test[index] >= threshold).astype(int)
    return predictions.to_numpy(dtype=int)


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT, encoding="utf-8-sig")
    data = data.loc[:, ~data.columns.str.match(r"^Unnamed")]
    data = data.dropna(axis=1, how="all")
    data["Sample_Date"] = pd.to_datetime(data["Sample_Date"], errors="coerce")
    data["acq_date"] = pd.to_datetime(data["acq_date"], errors="coerce")
    for col in ["Chl_a_ugL", "Chl_a_log", "HAB50", "days_offset", *INDICES]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    required = ["Sample_Date", "Chl_a_ugL", "Chl_a_log", "HAB50", *INDICES]
    complete = data.dropna(subset=required).copy()
    label_consistent = bool(
        (complete["HAB50"].astype(int) == (complete["Chl_a_ugL"] > 50).astype(int)).all()
    )

    rows: list[dict[str, object]] = []
    for index in INDICES:
        y = complete["HAB50"].to_numpy(dtype=int)
        score = complete[index].to_numpy(dtype=float)
        threshold, apparent = best_threshold(y, score)
        date_predictions = leave_date_out_predictions(complete, index)
        date_out = binary_metrics(y, date_predictions)
        rows.append(
            {
                "spectral_index": index,
                "complete_matchups": len(complete),
                "hab50_positive": int(y.sum()),
                "hab50_negative": int((y == 0).sum()),
                "spearman_with_log10_chlorophyll_a": complete[
                    [index, "Chl_a_log"]
                ].corr(method="spearman").iloc[0, 1],
                "pearson_with_log10_chlorophyll_a": complete[
                    [index, "Chl_a_log"]
                ].corr(method="pearson").iloc[0, 1],
                "apparent_roc_auc": auc_pairwise(y, score),
                "apparent_youden_threshold": threshold,
                "apparent_sensitivity": apparent["sensitivity"],
                "apparent_specificity": apparent["specificity"],
                "apparent_balanced_accuracy": apparent["balanced_accuracy"],
                "leave_sample_date_out_sensitivity": date_out["sensitivity"],
                "leave_sample_date_out_specificity": date_out["specificity"],
                "leave_sample_date_out_balanced_accuracy": date_out[
                    "balanced_accuracy"
                ],
            }
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTDIR / "barr_lake_satellite_benchmark_metrics.csv", index=False)

    missing = data.isna().sum()
    missing = missing[missing > 0]
    report = [
        "# External field–satellite benchmark: Barr Lake",
        "",
        "## Role in this project",
        "",
        "This Colorado dataset is a methods benchmark for planning paired validation. It is not California "
        "evidence and contains no Crazyflie or AI Deck data, so it cannot measure the student's drone accuracy.",
        "",
        "## Inspection",
        "",
        f"- Rows: {len(data):,}",
        f"- Useful columns: {len(data.columns):,}",
        f"- Field-sampling dates: {data['Sample_Date'].min().date()} to {data['Sample_Date'].max().date()}",
        f"- Unique sampling dates: {data['Sample_Date'].nunique():,}",
        f"- Sampling sites: {data['Site'].nunique():,}",
        f"- HAB50 positives: {int(data['HAB50'].sum()):,}; negatives: {int((data['HAB50'] == 0).sum()):,}",
        f"- Field/satellite date offset: median {data['days_offset'].median():.1f} days, maximum {data['days_offset'].max():.0f} days",
        f"- Supplied HAB50 labels equal field chlorophyll-a > 50 micrograms/L: {label_consistent}",
        f"- Missing values in retained columns: {int(missing.sum()):,}",
        "",
        "## Recalculated screening results",
        "",
        "| Index | Spearman with log chlorophyll-a | ROC-AUC | Apparent balanced accuracy | Leave-date-out balanced accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in metrics.itertuples(index=False):
        report.append(
            f"| {row.spectral_index} | {row.spearman_with_log10_chlorophyll_a:.3f} | "
            f"{row.apparent_roc_auc:.3f} | {row.apparent_balanced_accuracy:.3f} | "
            f"{row.leave_sample_date_out_balanced_accuracy:.3f} |"
        )
    report += [
        "",
        "The apparent metrics select and test a threshold on the same 70 records and are optimistic. The "
        "leave-sample-date-out result is more cautious because every sampling date is tested using a threshold "
        "chosen from the other dates. Both still come from one reservoir and should not be transferred directly "
        "to California or to an RGB Crazyflie camera.",
        "",
        "Source: https://data.mendeley.com/datasets/3v46htp43d/1 (CC BY 4.0; DOI "
        "10.17632/3v46htp43d.1).",
        "",
    ]
    (OUTDIR / "barr_lake_satellite_benchmark_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
