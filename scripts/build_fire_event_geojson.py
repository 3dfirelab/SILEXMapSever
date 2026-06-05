#!/usr/bin/env python3
"""Convert the project's fireEvent pickle into browser-ready GeoJSON."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import pickletools
import struct
import subprocess
from pathlib import Path


def extract_event(pickle_path: Path) -> tuple[list[int], list[bytes]]:
    timestamps: list[int] = []
    polygons: list[bytes] = []
    section = None

    with pickle_path.open("rb") as handle:
        for opcode, argument, _position in pickletools.genops(handle):
            if opcode.name in {"SHORT_BINUNICODE", "BINUNICODE"}:
                if argument == "times":
                    section = "times"
                elif argument == "time_ranges":
                    section = None
                elif argument == "GeometryArray":
                    section = "geometry"
            elif section == "times" and opcode.name in {"LONG1", "LONG4"}:
                if isinstance(argument, int) and argument > 1_000_000_000_000_000_000:
                    timestamps.append(argument)
            elif section == "geometry" and opcode.name in {"SHORT_BINBYTES", "BINBYTES"}:
                if argument[:5] in {b"\x01\x03\x00\x00\x00", b"\x01\x06\x00\x00\x00"}:
                    polygons.append(argument)

    if not timestamps or len(timestamps) != len(polygons):
        raise RuntimeError(
            f"Expected matching timestamps and polygons, got {len(timestamps)} and {len(polygons)}."
        )
    return timestamps, polygons


def read_uint(data: bytes, offset: int, endian: str) -> tuple[int, int]:
    return struct.unpack_from(endian + "I", data, offset)[0], offset + 4


def read_polygon(data: bytes, offset: int = 0) -> tuple[list[list[list[float]]], int]:
    endian = "<" if data[offset] == 1 else ">"
    geometry_type = struct.unpack_from(endian + "I", data, offset + 1)[0]
    offset += 5
    if geometry_type != 3:
        raise ValueError(f"Expected WKB Polygon, got type {geometry_type}.")
    ring_count, offset = read_uint(data, offset, endian)
    rings = []
    for _ in range(ring_count):
        point_count, offset = read_uint(data, offset, endian)
        ring = []
        for _ in range(point_count):
            x, y = struct.unpack_from(endian + "dd", data, offset)
            offset += 16
            ring.append([x, y])
        rings.append(ring)
    return rings, offset


def read_geometry(data: bytes) -> tuple[str, list]:
    endian = "<" if data[0] == 1 else ">"
    geometry_type = struct.unpack_from(endian + "I", data, 1)[0]
    if geometry_type == 3:
        coordinates, _ = read_polygon(data)
        return "Polygon", coordinates
    if geometry_type == 6:
        count, offset = read_uint(data, 5, endian)
        polygons = []
        for _ in range(count):
            polygon, offset = read_polygon(data, offset)
            polygons.append(polygon)
        return "MultiPolygon", polygons
    raise ValueError(f"Unsupported WKB geometry type {geometry_type}.")


def transform_coordinates(geometries: list[tuple[str, list]]) -> list[tuple[str, list]]:
    points: list[list[float]] = []

    def collect(value: list) -> None:
        if value and isinstance(value[0], (int, float)):
            points.append(value)
            return
        for child in value:
            collect(child)

    for _geometry_type, coordinates in geometries:
        collect(coordinates)

    payload = "".join(f"{point[0]} {point[1]}\n" for point in points)
    result = subprocess.run(
        ["cs2cs", "+init=epsg:3035", "+to", "+init=epsg:4326", "-f", "%.10f"],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    transformed = []
    for line in result.stdout.splitlines():
        lon, lat, *_rest = line.split()
        transformed.append([float(lon), float(lat)])
    if len(transformed) != len(points):
        raise RuntimeError("Coordinate transformation returned an unexpected point count.")
    for point, replacement in zip(points, transformed):
        point[:] = replacement
    return geometries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pickle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    timestamps, wkb_polygons = extract_event(args.pickle)
    geometries = transform_coordinates([read_geometry(value) for value in wkb_polygons])
    features = []
    for index, (timestamp, (geometry_type, coordinates)) in enumerate(zip(timestamps, geometries)):
        iso = datetime.fromtimestamp(timestamp / 1_000_000_000, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": geometry_type, "coordinates": coordinates},
                "properties": {"event_id": args.pickle.stem, "frame": index, "timestamp": iso},
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":")),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
