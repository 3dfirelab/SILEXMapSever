#!/usr/bin/env python3
"""Build inferno PNG overlays and metadata from ATR42 Telops GeoTIFFs."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "ATR42" / "Telops"
OUTPUT_DIR = PROJECT_ROOT / "FCI" / "web" / "media" / "telops"
PALETTE = PROJECT_ROOT / "FCI" / "web" / "assets" / "telops_inferno_palette.txt"


def run(*args: str) -> None:
    subprocess.run(args, check=True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    images = []
    for source in sorted(SOURCE_DIR.glob("*.tif")):
        info = json.loads(subprocess.check_output(["gdalinfo", "-json", str(source)], text=True))
        metadata = info.get("metadata", {}).get("", {})
        corners = info["cornerCoordinates"]
        west = min(corners["upperLeft"][0], corners["lowerLeft"][0])
        east = max(corners["upperRight"][0], corners["lowerRight"][0])
        south = min(corners["lowerLeft"][1], corners["lowerRight"][1])
        north = max(corners["upperLeft"][1], corners["upperRight"][1])
        output = OUTPUT_DIR / f"{source.stem}.png"

        width, height = info["size"]
        scale = min(1.0, 1800 / max(width, height))
        with tempfile.TemporaryDirectory() as tmp:
            reduced = Path(tmp) / "reduced.tif"
            sanitized = Path(tmp) / "sanitized.tif"
            run(
                "gdal_translate",
                "-q",
                "-outsize",
                str(max(1, round(width * scale))),
                str(max(1, round(height * scale))),
                "-r",
                "average",
                str(source),
                str(reduced),
            )
            run(
                "gdal_calc.py",
                "-A",
                str(reduced),
                "--outfile",
                str(sanitized),
                "--calc",
                "where(isfinite(A),A,0)",
                "--NoDataValue",
                "0",
                "--type",
                "Float32",
                "--quiet",
            )
            run(
                "gdaldem",
                "color-relief",
                "-q",
                "-alpha",
                str(sanitized),
                str(PALETTE),
                str(output),
            )
        auxiliary = output.with_name(output.name + ".aux.xml")
        if auxiliary.exists():
            auxiliary.unlink()

        images.append(
            {
                "id": source.stem,
                "label": source.stem.replace("f5_merged_", "Telops "),
                "image": f"media/telops/{output.name}",
                "source": source.name,
                "start": metadata.get("start_time", "").replace(" ", "T") + "Z",
                "end": metadata.get("end_time", "").replace(" ", "T") + "Z",
                "bounds": [[south, west], [north, east]],
                "min": 40,
                "max": 450,
                "units": "K",
            }
        )

    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps({"images": images}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Built {len(images)} Telops overlays in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
