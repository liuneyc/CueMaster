"""Publish a complete reviewed model set locally. The server reads this flag lazily."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/v3"


def publish(detector):
    report = ART / ("demo" if detector == "ball" else "dense-demo") / "report.json"
    tested = json.loads(report.read_text(encoding="utf8"))
    if tested["metrics"]["tables"] < 1:
        raise ValueError("No complete validation photos")
    checksums = {}
    for name in [
        "pose-all/weights/best.pt",
        f"{detector}-all/weights/best.pt",
        "class-all/best.pt",
    ]:
        digest = hashlib.sha256((ART / name).read_bytes()).hexdigest()
        if tested["weights"].get(str(Path(name))) != digest:
            raise ValueError(f"Untested weights: {name}")
        checksums[name] = digest
    tmp = ART / "ready.tmp"
    tmp.write_text(
        json.dumps(dict(detector=detector, sha256=checksums), indent=2), encoding="utf8"
    )
    tmp.replace(ART / "ready.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("detector", choices=["ball", "dense"])
    publish(p.parse_args().detector)
