#!/usr/bin/env python3
"""
Download GeoJSON files for the current domain timeframe and crop them to the domain extent.

Source files are discovered from the remote HTTP directory and filtered by the start/end
range defined in domain_XX.txt. Cropping uses GeoPandas with the domain bbox (lon/lat).
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import sys
from urllib.parse import urljoin, urlparse
import urllib.request
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import geopandas as gpd
from shapely.geometry import box

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT / "FCI"
DEFAULT_DOMAIN = next((p for p in BASE_DIR.glob("domain_*.txt") if p.is_file()), None)
REMOTE_BASE = "http://estrella.eebe.upc.edu:8008/GeoJson/"
DEFAULT_OUTPUT = BASE_DIR / "web" / "media" / "geojson"
VIDEO_META = BASE_DIR / "web" / "media" / "video_metadata.json"


class DownloadError(RuntimeError):
    pass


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


def load_video_time_window(path: Path) -> Optional[Tuple[dt.datetime, dt.datetime]]:
    if not path.is_file():
        return None
    import json

    meta = json.loads(path.read_text())
    bands = meta.get("bands", {})
    for _, band_data in bands.items():
        frames = band_data.get("frames") or []
        if not frames:
            continue
        timestamps: List[dt.datetime] = []
        for frame in frames:
            iso = frame.get("iso")
            if not iso:
                continue
            try:
                timestamps.append(dt.datetime.fromisoformat(iso))
            except ValueError:
                continue
        if timestamps:
            timestamps = sorted(timestamps)
            return timestamps[0], timestamps[-1]
    return None


def fetch_listing(url: str) -> str:
    with urllib.request.urlopen(url) as resp:
        if resp.status != 200:
            raise DownloadError(f"Failed to fetch listing ({resp.status})")
        charset = resp.headers.get_content_charset() or "utf-8"
        return resp.read().decode(charset, errors="replace")


def extract_geojson_links(html_text: str) -> List[str]:
    pattern = re.compile(r'href=["\']([^"\']+\.geojson)["\']', re.IGNORECASE)
    links = []
    for match in pattern.finditer(html_text):
        href = html.unescape(match.group(1))
        if href.startswith("http://") or href.startswith("https://"):
            links.append(href)
        else:
            links.append(urljoin(REMOTE_BASE, href))
    return links


def parse_timestamp_from_name(name: str) -> Optional[dt.datetime]:
    # Accept patterns like YYYYMMDD.HHMM, YYYYMMDDHHMMSS, YYYYMMDDTHHMMSSZ,
    # YYYY-MM-DD_HH-MM-SS, or YYYYDDD.HHMM (Julian day)
    patterns = [
        (re.compile(r"(\d{8})[._-](\d{4})"), "%Y%m%d%H%M"),
        (re.compile(r"(\d{8})[._-](\d{6})"), "%Y%m%d%H%M%S"),
        (re.compile(r"(\d{14})"), "%Y%m%d%H%M%S"),
        (re.compile(r"(\d{8}T\d{6})Z?"), "%Y%m%dT%H%M%S"),
        (re.compile(r"(\d{4}-\d{2}-\d{2})[T_](\d{2}-\d{2}-\d{2})"), "%Y-%m-%d%H-%M-%S"),
        (re.compile(r"(\d{7})[._-](\d{4})"), "%Y%j%H%M"),
        (re.compile(r"(\d{7})[._-](\d{6})"), "%Y%j%H%M%S"),
    ]
    for regex, fmt in patterns:
        m = regex.search(name)
        if not m:
            continue
        if len(m.groups()) == 2:
            stamp = "".join(m.groups())
        else:
            stamp = m.group(1)
        try:
            return dt.datetime.strptime(stamp, fmt).replace(tzinfo=dt.timezone.utc)
        except ValueError:
            continue
    return None


def parse_manifest_time(raw: str) -> Optional[dt.datetime]:
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(raw.strip(), fmt).replace(tzinfo=dt.timezone.utc)
        except ValueError:
            continue
    try:
        return dt.datetime.fromisoformat(raw.strip())
    except Exception:
        return None


def load_manifest_map(remote_base: str) -> dict:
    """
    Try to load a manifest mapping filenames -> timestamps.
    Supports manifest.json or manifest.txt at the remote root.
    """
    manifest_map: dict = {}
    for name in ("manifest.json", "manifest.txt"):
        url = urljoin(remote_base, name)
        try:
            with urllib.request.urlopen(url) as resp:
                if resp.status != 200:
                    continue
                data = resp.read().decode(resp.headers.get_content_charset() or "utf-8")
        except Exception:
            continue

        if name.endswith(".json"):
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if isinstance(obj, dict):
                for k, v in obj.items():
                    ts = parse_manifest_time(str(v))
                    if ts:
                        manifest_map[str(k)] = ts
            elif isinstance(obj, list):
                for entry in obj:
                    if not isinstance(entry, dict):
                        continue
                    fname = entry.get("file") or entry.get("filename") or entry.get("name")
                    ts_raw = entry.get("ts") or entry.get("time") or entry.get("timestamp")
                    if not fname or not ts_raw:
                        continue
                    ts = parse_manifest_time(str(ts_raw))
                    if ts:
                        manifest_map[str(fname)] = ts
        else:
            # Plain text lines: "<filename> <timestamp>"
            for line in data.splitlines():
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                fname, ts_raw = parts[0], " ".join(parts[1:])
                ts = parse_manifest_time(ts_raw)
                if ts:
                    manifest_map[fname] = ts
        if manifest_map:
            break
    return manifest_map


def filter_by_time(
    urls: Iterable[str],
    start: dt.datetime,
    end: dt.datetime,
) -> List[Tuple[str, dt.datetime]]:
    kept: List[Tuple[str, dt.datetime]] = []
    skipped = 0
    for url in urls:
        ts = parse_timestamp_from_name(url)
        if ts is None:
            skipped += 1
            continue
        if start <= ts <= end:
            kept.append((url, ts))
    if skipped:
        print(f"Skipped {skipped} GeoJSON files with no timestamp in name.")
    return kept


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as resp:
        if resp.status != 200:
            raise DownloadError(f"Failed to download {url} ({resp.status})")
        dest.write_bytes(resp.read())


def clip_geojson(src: Path, dst: Path, bbox: Tuple[float, float, float, float]) -> None:
    min_lon, min_lat, max_lon, max_lat = bbox
    gdf = gpd.read_file(src)
    mask_geom = box(min_lon, min_lat, max_lon, max_lat)
    clipped = gpd.clip(gdf, mask_geom)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if clipped.empty:
        # write empty GeoJSON with same schema
        clipped = gdf.head(0)
    clipped.to_file(dst, driver="GeoJSON")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and clip GeoJSON files for the current domain.")
    parser.add_argument("--domain", type=Path, default=DEFAULT_DOMAIN, help="Path to domain_XX.txt (auto-detected by default).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output directory for clipped GeoJSON files.")
    parser.add_argument("--list-only", action="store_true", help="List matching files without downloading.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing clipped files.")
    parser.add_argument("--remote", default=REMOTE_BASE, help="Remote base URL hosting GeoJSON files.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    start: Optional[dt.datetime] = None
    end: Optional[dt.datetime] = None
    bbox: Optional[Tuple[float, float, float, float]] = None

    if args.domain and args.domain.is_file():
        start, end, bbox = load_domain(args.domain)
    else:
        video_window = load_video_time_window(VIDEO_META)
        if video_window:
            start, end = video_window
            # Use metadata bounds only if clip config exists; otherwise keep None to skip clipping
            if (BASE_DIR / "config" / "raster_bounds.json").is_file():
                import json

                bounds = json.loads((BASE_DIR / "config" / "raster_bounds.json").read_text())
                bbox = (bounds["minLon"], bounds["minLat"], bounds["maxLon"], bounds["maxLat"])
        else:
            raise RuntimeError("No domain file or usable video metadata found.")

    if start is None or end is None:
        raise RuntimeError("Unable to determine time window.")
    if bbox is None:
        raise RuntimeError("Unable to determine spatial bounds (domain file missing?).")

    print(f"Time window: {start.isoformat()} to {end.isoformat()}")
    print(f"BBox: lon [{bbox[0]}, {bbox[2]}], lat [{bbox[1]}, {bbox[3]}]")

    manifest_map = load_manifest_map(args.remote)
    if manifest_map:
        print(f"Loaded {len(manifest_map)} manifest entries.")
        candidates = []
        for fname, ts in manifest_map.items():
            if start <= ts <= end:
                candidates.append((urljoin(args.remote, fname), ts))
        print(f"Found {len(candidates)} matching files via manifest.")
    else:
        print("No manifest found at remote source; falling back to filename timestamps.")
        listing = fetch_listing(args.remote)
        links = extract_geojson_links(listing)
        if not links:
            raise RuntimeError("No GeoJSON links found at remote source.")
        candidates = filter_by_time(links, start, end)
        if not candidates:
            print("No GeoJSON files match the domain timeframe with detectable timestamps.")
            return
    if not candidates and manifest_map is not None:
        # Fallback to filenames even if manifest exists but has no matches
        listing = fetch_listing(args.remote)
        links = extract_geojson_links(listing)
        candidates = filter_by_time(links, start, end)
        print(f"Fallback to filenames produced {len(candidates)} matches.")

    print(f"Found {len(candidates)} matching files.")
    if args.list_only:
        for url, ts in sorted(candidates, key=lambda x: x[1]):
            print(f"{ts.isoformat()} -> {url}")
        return

    for url, ts in sorted(candidates, key=lambda x: x[1]):
        name = Path(url).name
        raw_path = args.output / "raw" / name
        clipped_path = args.output / name
        if clipped_path.exists() and not args.overwrite:
            print(f"Skipping existing {clipped_path}")
            continue
        print(f"Downloading {url}")
        download_file(url, raw_path)
        print(f"Clipping to {clipped_path}")
        clip_geojson(raw_path, clipped_path, bbox)

    print(f"Done. Clipped files in {args.output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
