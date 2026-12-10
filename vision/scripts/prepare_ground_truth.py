#!/usr/bin/env python3
"""Convert original-photo annotations into evaluator ground-truth JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cuemaster_vision.annotations import convert_annotation_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=640)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        files = sorted(args.annotations.glob("*.json"))
        if not files:
            raise ValueError(f"no annotation JSON files found in {args.annotations}")
        args.output.mkdir(parents=True, exist_ok=True)
        for input_path in files:
            payload = json.loads(input_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError(f"annotation root must be an object: {input_path}")
            converted = convert_annotation_payload(
                payload, output_size=(args.width, args.height)
            )
            (args.output / input_path.name).write_text(
                json.dumps(converted, ensure_ascii=False, indent=2, allow_nan=False)
                + "\n",
                encoding="utf-8",
            )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"error: {error}") from error
    suffix = "" if len(files) == 1 else "s"
    print(f"Converted {len(files)} annotation{suffix} to {args.output}")


if __name__ == "__main__":
    main()
