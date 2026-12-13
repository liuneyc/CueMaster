"""Verify the delivery package against SHA256SUMS.txt."""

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
    parser.add_argument(
        "--checksums",
        type=Path,
        default=ROOT / "SHA256SUMS.txt",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    failures = []
    checked = 0
    for line in args.checksums.read_text("utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = args.root / relative
        checked += 1
        if not path.is_file():
            failures.append(f"missing: {relative}")
        elif digest(path) != expected:
            failures.append(f"hash mismatch: {relative}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"verified {checked} files")


if __name__ == "__main__":
    main()

