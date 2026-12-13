"""Rewrite worktree-absolute artifact paths as package-relative paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def relativize(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: relativize(child) for key, child in value.items()}
    if isinstance(value, list):
        return [relativize(child) for child in value]
    if isinstance(value, str):
        try:
            path = Path(value)
            if path.is_absolute():
                return path.resolve().relative_to(ROOT).as_posix()
        except (OSError, ValueError):
            return value
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for path in args.paths:
        value = json.loads(path.read_text("utf-8"))
        portable = relativize(value)
        path.write_text(
            json.dumps(portable, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"portable: {path}")


if __name__ == "__main__":
    main()

