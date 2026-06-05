#!/usr/bin/env python3
"""
Download hotspot detections for the current domain/time window using the hsFCI utilities.

Requirements:
- hsFCI repo available (path defined in path_XX.txt as srcDir or srdDir).
- LSA login credentials exported as env vars: LSA_LOGIN, LSA_PASSWD (used by hsFCI/copy_hs.py).
- lftp installed (used by hsFCI/copy_hs.py).

Flow:
1) Read domain_XX.txt for bbox and start/end (UTC, format YYYY-MM-DD HHMM).
2) Read path_XX.txt to locate hsFCI sources and import copy_hs utilities.
3) For each day overlapping the domain window, list remote files and download only those whose
   timestamp lies within the requested window. Files are saved to hotspots/ (or --output).
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
from pathlib import Path
from typing import Iterator, Tuple
import pdb 

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT / "FCI"
DEFAULT_DOMAIN = next((p for p in BASE_DIR.glob("domain_*.txt") if p.is_file()), None)
DEFAULT_PATHS = next((p for p in BASE_DIR.glob("path_*.txt") if p.is_file()), None)
DEFAULT_OUTPUT = BASE_DIR / "hotspots"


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


def parse_path_file(path_file: Path) -> Path:
    src_root = None
    for line in path_file.read_text().splitlines():
        if ":" not in line:
            continue
        key, raw = [part.strip() for part in line.split(":", 1)]
        if key.lower() in {"srcdir", "srddir"}:
            src_root = Path(raw)
            break
    if src_root is None:
        raise RuntimeError("No srcDir/srdDir found in path file.")
    return src_root


def parse_hs_timestamp(name: str) -> dt.datetime | None:
    m = re.search(r"(\d{12})(?=\.csv(?:\.gz)?$)", name)
    if not m:
        return None
    return dt.datetime.strptime(m.group(1), "%Y%m%d%H%M").replace(tzinfo=dt.timezone.utc)


def iter_days(start: dt.date, end: dt.date) -> Iterator[dt.date]:
    cur = start
    while cur <= end:
        yield cur
        cur += dt.timedelta(days=1)


def ensure_decompressed(csv_path: Path, gz_path: Path, copy_hs_module) -> None:
    """
    Make sure we have an uncompressed CSV. Prefer hsFCI's gunzip_and_cleanup.
    """
    if csv_path.exists():
        return
    candidates = [gz_path, Path(gz_path.name)]
    for cand in candidates:
        if not cand.exists():
            continue
        try:
            copy_hs_module.gunzip_and_cleanup(str(cand))  # type: ignore[attr-defined]
        except Exception as exc:
            print(f"Warning: gunzip_and_cleanup failed for {cand}: {exc}")
        if csv_path.exists():
            return
    print(f"Warning: could not find compressed file to extract for {csv_path.name}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download hotspot data via hsFCI for the current domain.")
    parser.add_argument("--domain", type=Path, default=DEFAULT_DOMAIN, help="Path to domain_XX.txt")
    parser.add_argument("--paths", type=Path, default=DEFAULT_PATHS, help="Path to path_XX.txt")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output directory for hotspot files")
    return parser


def ensure_credentials() -> None:
    if "LSA_LOGIN" not in os.environ or "LSA_PASSWD" not in os.environ:
        raise RuntimeError("LSA_LOGIN and LSA_PASSWD environment variables must be set for hsFCI downloads.")


def clip_hotspot_csv_to_bbox(csv_path: Path, min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> None:
    """
    Retain only rows whose lon/lat fall inside the bbox; overwrite the CSV in place.
    Assumes header contains LONGITUDE and LATITUDE columns (as provided by hsFCI MTFRPPIXEL).
    """
    import csv

    with csv_path.open() as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        return
    header = rows[0]
    header_map = {name.strip().upper(): idx for idx, name in enumerate(header)}
    lon_idx = header_map.get("LONGITUDE")
    lat_idx = header_map.get("LATITUDE")
    if lon_idx is None or lat_idx is None:
        return

    clipped = [header]
    for row in rows[1:]:
        if not row:
            continue
        try:
            lon = float(row[lon_idx])
            lat = float(row[lat_idx])
        except Exception:
            continue
        if min_lon <= lon <= max_lon and min_lat <= lat <= max_lat:
            clipped.append(row)

    # Always keep header even if no rows match; avoid empty files
    if len(clipped) == 1:
        clipped = [header]

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(clipped)


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.domain is None or not args.domain.is_file():
        raise RuntimeError("Domain file not found; supply one with --domain.")
    if args.paths is None or not args.paths.is_file():
        raise RuntimeError("path_XX.txt not found; supply one with --paths.")

    start_dt, end_dt, bbox = load_domain(args.domain)
    print(f"Time window: {start_dt.isoformat()} to {end_dt.isoformat()}")
    print(f"BBox: lon [{bbox[0]}, {bbox[2]}], lat [{bbox[1]}, {bbox[3]}]")

    src_root = parse_path_file(args.paths)
    sys.path.insert(0, str(src_root))
    nested = src_root / "hsFCI"
    if nested.exists():
        sys.path.insert(0, str(nested))
    else:
        # If srcDir already points to hsFCI itself, still keep it on sys.path
        if src_root.name.lower() == "hsfci":
            sys.path.insert(0, str(src_root))

    ensure_credentials()
    try:
        import copy_hs  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            f"Unable to import copy_hs from {src_root} (nested hsFCI={nested.exists()}). "
            f"Ensure the hsFCI repo is present. Original error: {exc}"
        ) from exc

    # Override destination directory used by copy_hs
    copy_hs.LOCAL_DIR = str(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    min_lon, min_lat, max_lon, max_lat = bbox

    # Iterate over days in the window; download/decompress within output dir
    orig_cwd = Path.cwd()
    os.chdir(args.output)
    try:
        for day in iter_days(start_dt.date(), end_dt.date()):
            remote_url, remote_dir = copy_hs.build_remote_paths(day)  # type: ignore[attr-defined]
            remote_files = copy_hs.list_remote_files(remote_url)  # type: ignore[attr-defined]
            if not remote_files:
                continue
            for fname in remote_files:
                ts = parse_hs_timestamp(fname)
                if ts is None:
                    continue
                if ts < start_dt or ts > end_dt:
                    continue
                target_csv = args.output / fname.replace(".gz", "")
                target_gz = args.output / fname
                already = target_csv.exists()
                if not already:
                    copy_hs.upload_file_lftp(os.path.basename(str(target_gz)), remote_dir)  # type: ignore[attr-defined]
                    for cand in (target_gz, Path(target_gz.name)):
                        if cand.exists():
                            try:
                                copy_hs.gunzip_and_cleanup(str(cand))  # type: ignore[attr-defined]
                            except Exception as exc:  # pragma: no cover
                                print(f"Warning: gunzip failed for {cand}: {exc}")
                            break
                    if not target_csv.exists() and target_gz.exists():
                        print(f"Warning: extraction failed for {target_gz}")
                
                clip_hotspot_csv_to_bbox(Path(os.path.basename(target_csv)), min_lon, min_lat, max_lon, max_lat)
    finally:
        os.chdir(orig_cwd)

    print(f"Hotspot data saved to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
