"""Idempotent ingestion script for NYC Yellow Taxi Parquet data & Zone lookup."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyarrow.parquet as pq
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

TRIP_URL_TEMPLATE = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_{year}-{month:02d}.parquet"
)
ZONE_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"

def download_file(url: str, dest: Path, force: bool = False) -> None:
    """Stream-download a file with atomic rename and idempotent skip."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[SKIP] {dest.name} already exists ({size_mb:.1f} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")

    print(f"[DOWN] Downloading {dest.name} ...")
    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        tmp_path.replace(dest)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"[OK] Saved {dest.name} ({size_mb:.1f} MB)")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

def inspect_parquet(path: Path) -> tuple[int, int]:
    """Read Parquet metadata only (no full load into memory)."""
    pf = pq.ParquetFile(path)
    return pf.metadata.num_rows, pf.metadata.num_columns

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download NYC Yellow Taxi raw files.")
    parser.add_argument("--year", type=int, default=2024, help="Data year (default: 2024)")
    parser.add_argument(
        "--months",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Month to download, e.g. --months 1 2 3 (default: 1 2 3)",
    )   
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if local file exists",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    for m in args.months:
        if not 1 <= m <= 12:
            raise ValueError(f"Invalid month: {m}. Must be between 1 and 12.")
    print("=== Step 1: Downloading raw files ===")
    zone_dest = RAW_DIR / "taxi_zone_lookup.csv"
    download_file(ZONE_URL, zone_dest, force=args.force)

    parquet_files: list[Path] = []
    for month in sorted(set(args.months)):
        url = TRIP_URL_TEMPLATE.format(year=args.year, month=month)
        dest = RAW_DIR / f"yellow_tripdata_{args.year}-{month:02d}.parquet"
        download_file(url, dest, force=args.force)
        parquet_files.append(dest)

    print("\n=== Step 2: Parquet metadata summary ===")
    total_rows = 0
    for path in parquet_files:
        rows, cols = inspect_parquet(path)
        total_rows += rows
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f" {path.name}: {rows:,} rows x {cols} cols ({size_mb:.1f} MB)")
    print(f"Total rows across {len(parquet_files)} files: {total_rows:,}")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc: # noqa: BLE001
        print(f"[ERROR] Ingestion failed: {exc}", file=sys.stderr)
        sys.exit(1)