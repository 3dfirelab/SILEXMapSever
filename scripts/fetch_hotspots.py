#!/usr/bin/env python3
"""
Fetch and save hotspot detections for the current domain/time window.

This script expects the hsFCI utilities to be available (https://github.com/3dfirelab/hsFCI).
Install them in your environment before running.

By default, the script reads domain_XX.txt to get:
- lon_min, lon_max, lat_min, lat_max
- start / end (UTC, format: YYYY-MM-DD HHMM)

It then invokes the hsFCI hotspot downloader (assumed to provide
`download_hotspots(bbox, start, end, output_dir)`) to pull data into the local
`hotspots/` directory so that the web API can serve them.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT / "FCI"
DEFAULT_DOMAIN = next((p for p in BASE_DIR.glob("domain_*.txt") if p.is_file()), None)
DEFAULT_OUTPUT = BASE_DIR / "hotspots"
PATH_FILE = next((p for p in BASE_DIR.glob("path_*.txt") if p.is_file()), None)


def parse_domain_time(value: str) -> dt.datetime:
    return dt.datetime.strptime(value.strip(), "%Y-%m-%d %H%M").replace(tzinfo=dt.timezone.utc)


def load_domain(path: Path) -> Tuple[dt.datetime, dt.datetime, Tuple[float, float, float, float]]:
    data = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        key, raw_value = [part.strip() for part in line.split(":", 1)]
        key = key.lower()
        if key in {"lon_min", "lon_max", "lat_min", "lat_max"}:
            data[key] = float(raw_value)
        elif key in {"start", "end"}:
            data[key] = parse_domain_time(raw_value)
    required = {"lon_min", "lon_max", "lat_min", "lat_max", "start", "end"}
    if not required.issubset(data):
        missing = ", ".join(sorted(required - set(data)))
        raise RuntimeError(f"Domain file missing fields: {missing}")
    bbox = (data["lon_min"], data["lat_min"], data["lon_max"], data["lat_max"])
    return data["start"], data["end"], bbox


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download hotspot data for the current domain.")
    parser.add_argument("--domain", type=Path, default=DEFAULT_DOMAIN, help="Path to domain_XX.txt (auto-detected).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output directory for hotspot files.")
    parser.add_argument("--paths", type=Path, default=PATH_FILE, help="Path to path_XX.txt (auto-detected).")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.domain is None or not args.domain.is_file():
        raise RuntimeError("Domain file not found; supply one with --domain.")
    start, end, bbox = load_domain(args.domain)
    print(f"Time window: {start.isoformat()} to {end.isoformat()}")
    print(f"BBox: lon [{bbox[0]}, {bbox[2]}], lat [{bbox[1]}, {bbox[3]}]")

    if args.paths and args.paths.is_file():
        src_root = None
        for line in args.paths.read_text().splitlines():
            if ":" not in line:
                continue
            key, raw = [part.strip() for part in line.split(":", 1)]
            if key.lower() in {"srcdir", "srddir"}:
                src_root = Path(raw)
                break
        if src_root:
            sys.path.insert(0, str(src_root))
            # Also try common nested locations
            candidate_pkg = src_root / "hsFCI"
            if candidate_pkg.exists():
                sys.path.insert(0, str(candidate_pkg))
            candidate_pkg_lower = src_root / "hsfci"
            if candidate_pkg_lower.exists():
                sys.path.insert(0, str(candidate_pkg_lower))

    try:
        from hsfci import hotspots  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "hsFCI is not installed or not found on PYTHONPATH. "
            "Install from https://github.com/3dfirelab/hsFCI or adjust srcDir in path_XX.txt."
        ) from exc

    args.output.mkdir(parents=True, exist_ok=True)
    try:
        # Adjust the call below to the actual hsFCI API for hotspots.
        # Expected signature: download_hotspots(bbox=(min_lon, min_lat, max_lon, max_lat), start_dt, end_dt, output_dir)
        hotspots.download_hotspots(bbox=bbox, start=start, end=end, output_dir=args.output)  # type: ignore[attr-defined]
    except AttributeError as exc:
        raise RuntimeError(
            "hsFCI.hotspots.download_hotspots is not available. "
            "Please update this script to match the hsFCI API."
        ) from exc
    print(f"Hotspot data saved to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
