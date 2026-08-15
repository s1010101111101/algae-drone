# California FHABS analysis

This repository contains a reproducible, event-level analysis of California's
Freshwater Harmful Algal Bloom System (FHABS) exports.  Run:

```powershell
python scripts/analyze_fhabs.py
```

Raw source data live under `data/raw/` and are excluded from Git because the
official files are mutable, sizable, and must retain their provenance.  Run
`python scripts/download_data.py` to refresh them; the command records URLs,
UTC retrieval times, byte counts, and SHA-256 checksums in `data/raw/sources.csv`.

## Analytical choices

* A distinct event is one `Bloom_Report_ID`; repeated export rows retain the
  latest source row and receive a duplicate-source-ID audit flag.
* The event date is `Observation_Date`; a missing observation date falls back
  to `Bloom_Date_Created` and is flagged.
* Map eligibility requires a plausible California latitude (32â€“43) and
  longitude (âˆ’125 to âˆ’114); exclusions are counted in the methods report.
* `waterbody_clean` uses the official waterbody name when supplied, otherwise
  the reported name.  It is not a geographic entity reconciliation.
* Satellite matching is intentionally a separate step: only a documented
  waterbody-name/geometry crosswalk and an observation window may be used.
  Satellite products are screening-level, provisional estimates, not advisory
  or toxin measurements.

## Sources and limitations

FHABS is voluntary reporting. Counts show reporting activity, not biological
incidence.  The source registry documents every download URL and timestamp.
The California/SFEI satellite API describes cyano-index and chlorophyll-a
zonal statistics for roughly 255 waterbodies; its 2002â€“2012 MERIS period has
known possible false positives. See `reports/inspection_and_methods.md`.

## Extended field--satellite paper pipeline

The repository also includes the scripts used to build the event-level FHABS
dataset, validate satellite products against field measurements, and produce
the four multi-panel paper figures. Install the Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

The main execution order is:

```bash
python scripts/fhabs_data_model.py
python scripts/build_fhabs_events.py
python scripts/analyze_fhabs_temporal_spatial.py
python scripts/analyze_fhabs_satellite_alignment.py
python scripts/download_field_validation_datasets.py
python scripts/analyze_field_satellite_validation.py
python scripts/generate_paper_figures.py
```

`scripts/analyze_external_barr_lake.py` provides the separate external-site
benchmark. Raw downloads and generated intermediate tables are intentionally
excluded from Git. The final figure snapshots are under `figures/paper/`, and
their LaTeX captions and results narrative are under `reports/`.

