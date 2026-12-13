"""Write a SHA256SUMS.txt for the delivery package."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "SHA256SUMS.txt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for path in sorted(args.root.rglob("*")):
        if not path.is_file() or path == args.output:
            continue
        relative = path.relative_to(args.root)
        if any(part in {"__pycache__", ".pytest_cache", ".venv"} for part in relative.parts):
            continue
        if path.suffix in {".pyc", ".tmp"}:
            continue
        rows.append((relative.as_posix(), digest(path)))
    args.output.write_text(
        "".join(f"{checksum}  {name}\n" for name, checksum in rows),
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {len(rows)} checksums to {args.output}")


if __name__ == "__main__":
    main()

