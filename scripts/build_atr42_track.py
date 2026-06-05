#!/usr/bin/env python3
"""Export a browser-friendly ATR42 flight track from the 200 Hz IMU file."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


def parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--interval", type=float, default=1.0, help="Output interval in seconds")
    args = parser.parse_args()

    with Dataset(args.input) as dataset:
        origin = datetime(2025, 7, 26, tzinfo=timezone.utc)
        start = parse_utc(dataset.getncattr("time_take_off"))
        end = parse_utc(dataset.getncattr("time_landing"))
        start_seconds = (start - origin).total_seconds()
        end_seconds = (end - origin).total_seconds()

        time = np.asarray(dataset["time"][:])
        first = int(np.searchsorted(time, start_seconds, side="left"))
        last = int(np.searchsorted(time, end_seconds, side="right"))
        sample_step = max(1, int(round(args.interval / float(dataset.getncattr("time_coverage_resolution")[2:-1]))))
        indices = np.arange(first, last, sample_step)

        latitude = np.asarray(dataset["LATITUDE"][indices])
        longitude = np.asarray(dataset["LONGITUDE"][indices])
        altitude = np.asarray(dataset["ALTITUDE"][indices])
        heading = np.asarray(dataset["THEAD"][indices])
        sampled_time = time[indices]
        valid = (
            np.isfinite(sampled_time)
            & np.isfinite(latitude)
            & np.isfinite(longitude)
            & np.isfinite(altitude)
            & np.isfinite(heading)
        )

        points = []
        for seconds, lat, lon, alt, head in zip(
            sampled_time[valid],
            latitude[valid],
            longitude[valid],
            altitude[valid],
            heading[valid],
        ):
            timestamp = origin + timedelta(seconds=float(seconds))
            points.append([
                timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
                round(float(lat), 6),
                round(float(lon), 6),
                round(float(alt), 1),
                round(float(head), 1),
            ])

        payload = {
            "aircraft": "SAFIRE ATR42",
            "flightId": dataset.getncattr("flight_id"),
            "source": args.input.name,
            "start": start.isoformat().replace("+00:00", "Z"),
            "end": end.isoformat().replace("+00:00", "Z"),
            "sampleIntervalSeconds": args.interval,
            "columns": ["iso", "latitude", "longitude", "altitude_m", "heading_deg"],
            "points": points,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(points)} points to {args.output}")


if __name__ == "__main__":
    main()
