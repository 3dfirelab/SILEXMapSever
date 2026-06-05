#!/usr/bin/env python3
"""
Update web/index.php <title> using the name from domain_XX.txt.
Defaults to "FET view" if no domain file is found.
"""
from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = PROJECT_ROOT / "FCI"
INDEX_PATH = BASE_DIR / "web" / "index.php"
INDEX_TEMPLATE = BASE_DIR / "web" / "index_template.php"
DEFAULT_TITLE = "FET view"


def load_domain_name() -> str:
    domain_file = next((p for p in BASE_DIR.glob("domain_*.txt") if p.is_file()), None)
    if not domain_file:
        return DEFAULT_TITLE
    domain_name = None
    for line in domain_file.read_text().splitlines():
        if ":" not in line:
            continue
        key, raw = [part.strip() for part in line.split(":", 1)]
        if key.lower() == "name":
            domain_name = raw
            break
    if domain_name:
        return f'{DEFAULT_TITLE} for "{domain_name}"'
    return DEFAULT_TITLE


def main() -> None:
    title = load_domain_name()
    for path in (INDEX_PATH, INDEX_TEMPLATE):
        if not path.is_file():
            continue
        html = path.read_text()
        new_html, count = re.subn(r"<title>.*?</title>", f"<title>{title}</title>", html, count=1, flags=re.IGNORECASE | re.DOTALL)
        if count == 0:
            raise RuntimeError(f"Failed to locate <title> tag in {path}")
        path.write_text(new_html)
    print(f"Updated title to: {title}")


if __name__ == "__main__":
    main()
