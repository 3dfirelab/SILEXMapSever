#!/usr/bin/env python3
"""Build web-sized ATR42 onboard photos and capture-time metadata."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "ATR42" / "OnboardPhoto"
OUTPUT_DIR = PROJECT_ROOT / "FCI" / "web" / "media" / "onboard_photos"


def exif_value(path: Path, tag: str) -> str:
    return subprocess.check_output(
        ["exiftool", "-s3", f"-{tag}", str(path)],
        text=True,
    ).strip()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    photos = []
    for source in sorted(SOURCE_DIR.glob("*.jpeg")):
        captured = exif_value(source, "SubSecDateTimeOriginal")
        if not captured:
            captured = exif_value(source, "DateTimeOriginal")
        captured_at = datetime.strptime(captured, "%Y:%m:%d %H:%M:%S.%f%z")

        output = OUTPUT_DIR / f"{source.stem}.jpg"
        subprocess.run(
            [
                "convert",
                str(source),
                "-auto-orient",
                "-resize",
                "1400x1400>",
                "-strip",
                "-quality",
                "86",
                str(output),
            ],
            check=True,
        )
        photos.append(
            {
                "id": source.stem,
                "label": source.stem.replace("_", " "),
                "image": f"media/onboard_photos/{output.name}",
                "captured": captured_at.isoformat(),
            }
        )

    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps({"photos": photos}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Built {len(photos)} onboard photos in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
