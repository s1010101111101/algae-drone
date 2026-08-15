#!/usr/bin/env python3
"""Download public field-validation data and satellite waterbody geometries.

Sources
-------
* EPA/USGS Water Quality Portal (WQP): California lake/reservoir results and
  station metadata for HAB-relevant characteristics.
* San Francisco Estuary Institute FHAB API: KML boundaries for every
  waterbody in the local satellite-waterbodies.csv inventory.

The script preserves source files verbatim and writes a manifest containing
URLs, retrieval times, sizes, row counts, and SHA-256 hashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WQP_DIR = ROOT / "data" / "external" / "wqp_california_lakes"
KML_DIR = ROOT / "data" / "external" / "sfei_satellite_waterbody_kml"
WATERBODY_FILE = ROOT / "satellite-waterbodies.csv"

CHARACTERISTICS = (
    "Chlorophyll a",
    "Microcystin",
    "Phycocyanin",
    "Cylindrospermopsin",
)


def slug(text: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in text).strip("_")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_shape(path: Path) -> tuple[int, int]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        rows = sum(1 for _ in reader)
    return rows, len(header)


def download(url: str, destination: Path, attempts: int = 4) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    command = [
        "curl",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--retry",
        str(attempts),
        "--max-time",
        "180",
        "--user-agent",
        "FHABS-field-satellite-research/1.0",
        "--output",
        str(temporary),
        url,
    ]
    try:
        subprocess.run(command, check=True)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def wqp_url(profile: str, characteristic: str) -> str:
    params = {
        "statecode": "US:06",
        "siteType": "Lake, Reservoir, Impoundment",
        "characteristicName": characteristic,
        "mimeType": "csv",
        "zip": "no",
    }
    return (
        f"https://www.waterqualitydata.us/data/{profile}/search?"
        + urllib.parse.urlencode(params)
    )


def main() -> None:
    retrieved_at = datetime.now(timezone.utc).isoformat()
    manifest: list[dict[str, object]] = []

    for characteristic in CHARACTERISTICS:
        for profile in ("Result", "Station"):
            url = wqp_url(profile, characteristic)
            destination = WQP_DIR / f"{slug(characteristic)}_{profile.lower()}.csv"
            download(url, destination)
            rows, columns = csv_shape(destination)
            manifest.append(
                {
                    "dataset": "Water Quality Portal",
                    "subset": characteristic,
                    "profile": profile,
                    "source_url": url,
                    "local_file": str(destination.relative_to(ROOT)),
                    "retrieved_utc": retrieved_at,
                    "bytes": destination.stat().st_size,
                    "rows": rows,
                    "columns": columns,
                    "sha256": sha256(destination),
                }
            )

    with WATERBODY_FILE.open("r", encoding="utf-8-sig", newline="") as handle:
        waterbodies = list(csv.DictReader(handle))

    failures: list[dict[str, object]] = []
    for index, waterbody in enumerate(waterbodies, start=1):
        wid = int(waterbody["wid"])
        url = f"https://fhab-api.sfei.org/waterbody/{wid}/kml"
        destination = KML_DIR / f"waterbody_{wid:03d}.kml"
        try:
            download(url, destination)
            manifest.append(
                {
                    "dataset": "SFEI FHAB satellite waterbody geometry",
                    "subset": waterbody["name"],
                    "profile": "KML",
                    "source_url": url,
                    "local_file": str(destination.relative_to(ROOT)),
                    "retrieved_utc": retrieved_at,
                    "bytes": destination.stat().st_size,
                    "rows": None,
                    "columns": None,
                    "sha256": sha256(destination),
                }
            )
        except Exception as exc:
            failures.append({"wid": wid, "name": waterbody["name"], "error": str(exc)})
        if index % 50 == 0:
            print(f"Downloaded geometries for {index}/{len(waterbodies)} waterbodies")

    manifest_path = ROOT / "data" / "external" / "field_validation_download_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "retrieved_utc": retrieved_at,
                "records": manifest,
                "geometry_failures": failures,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {manifest_path}")
    print(f"Downloaded {len(manifest)} files; {len(failures)} geometry failures")


if __name__ == "__main__":
    main()
