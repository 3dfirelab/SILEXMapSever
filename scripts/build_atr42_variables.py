#!/usr/bin/env python3
"""Export one-dimensional ATR42 NetCDF variables for browser track coloring."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from netCDF4 import Dataset, num2date


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "ATR42"
OUTPUT_DIR = PROJECT_ROOT / "FCI" / "web" / "media" / "atr42_variables"
CATALOG_PATH = PROJECT_ROOT / "FCI" / "web" / "media" / "atr42_variables.json"

EXCLUDED_NAMES = {
    "time", "year", "month", "day", "hour", "minute", "second", "top",
    "latitude", "longitude", "altitude", "height_wgs84",
}


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def find_coordinate(dataset: Dataset, standard_name: str) -> str | None:
    for name, variable in dataset.variables.items():
        if variable.dimensions != ("time",):
            continue
        if str(getattr(variable, "standard_name", "")).lower() == standard_name:
            return name
    candidates = {
        "latitude": ("LATITUDE", "latitude"),
        "longitude": ("LONGITUDE", "longitude"),
    }
    return next((name for name in candidates[standard_name] if name in dataset.variables), None)


def epoch_seconds(dataset: Dataset) -> np.ndarray:
    variable = dataset.variables["time"]
    units = str(variable.units)
    try:
        dates = num2date(
            variable[:],
            units=units,
            calendar=getattr(variable, "calendar", "standard"),
            only_use_cftime_datetimes=False,
            only_use_python_datetimes=True,
        )
    except (TypeError, ValueError):
        match = re.search(r"seconds since\s+(\d{8})\s+(\d{2}:\d{2}:\d{2})", units)
        if not match:
            raise
        origin = datetime.strptime(
            match.group(1) + match.group(2), "%Y%m%d%H:%M:%S"
        ).replace(tzinfo=timezone.utc)
        return origin.timestamp() + np.asarray(variable[:], dtype=float)
    return np.asarray([
        datetime(
            value.year, value.month, value.day,
            value.hour, value.minute, value.second, value.microsecond,
            tzinfo=timezone.utc,
        ).timestamp()
        for value in dates
    ])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = []

    for path in sorted(INPUT_DIR.glob("*.nc")):
        with Dataset(path) as dataset:
            if "time" not in dataset.variables:
                continue
            latitude_name = find_coordinate(dataset, "latitude")
            longitude_name = find_coordinate(dataset, "longitude")
            if not latitude_name or not longitude_name:
                continue

            time = epoch_seconds(dataset)
            latitude = np.asarray(dataset.variables[latitude_name][:], dtype=float)
            longitude = np.asarray(dataset.variables[longitude_name][:], dtype=float)
            dataset_title = str(getattr(dataset, "title", path.stem))

            for name, variable in dataset.variables.items():
                lowered = name.lower()
                if (
                    variable.dimensions != ("time",)
                    or lowered in EXCLUDED_NAMES
                    or "flag" in lowered
                    or "quality" in lowered
                    or not np.issubdtype(variable.dtype, np.number)
                ):
                    continue

                values = np.asarray(variable[:], dtype=float)
                valid = (
                    np.isfinite(time)
                    & np.isfinite(latitude)
                    & np.isfinite(longitude)
                    & np.isfinite(values)
                )
                if np.count_nonzero(valid) < 2:
                    continue

                valid_values = values[valid]
                valid_time = time[valid]
                time_differences = np.diff(valid_time)
                positive_differences = time_differences[time_differences > 0]
                sample_interval = (
                    float(np.median(positive_differences))
                    if positive_differences.size
                    else 0.0
                )
                color_min, color_max = np.nanpercentile(valid_values, [2, 98])
                if not np.isfinite(color_min) or not np.isfinite(color_max):
                    continue
                if color_min == color_max:
                    color_min = float(np.nanmin(valid_values))
                    color_max = float(np.nanmax(valid_values))
                if color_min == color_max:
                    color_max = color_min + 1

                identifier = f"{slug(path.stem)}--{slug(name)}"
                points = [
                    [int(round(t)), round(float(lat), 6), round(float(lon), 6), round(float(value), 6)]
                    for t, lat, lon, value in zip(
                        time[valid], latitude[valid], longitude[valid], valid_values
                    )
                ]
                payload = {
                    "id": identifier,
                    "name": name,
                    "label": str(getattr(variable, "long_name", name)),
                    "units": str(getattr(variable, "units", "")),
                    "min": float(color_min),
                    "max": float(color_max),
                    "sampleIntervalSeconds": sample_interval,
                    "points": points,
                }
                output_name = f"{identifier}.json"
                (OUTPUT_DIR / output_name).write_text(
                    json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
                    encoding="utf-8",
                )
                catalog.append({
                    "id": identifier,
                    "name": name,
                    "label": payload["label"],
                    "units": payload["units"],
                    "dataset": dataset_title,
                    "file": f"media/atr42_variables/{output_name}",
                    "min": payload["min"],
                    "max": payload["max"],
                    "sampleIntervalSeconds": sample_interval,
                    "count": len(points),
                })

    CATALOG_PATH.write_text(
        json.dumps({"variables": catalog}, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote {len(catalog)} variables to {CATALOG_PATH}")


if __name__ == "__main__":
    main()
