"""One local vision interpreter per API process, serialized by inference_slot."""

import atexit
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess


def model_folder(root: Path) -> Path:
    local = root / "vision/artifacts/v3"
    return local if (local / "ready.json").is_file() else root / "vision/models/v3"


def verify_weights(folder: Path) -> str:
    manifest = json.loads((folder / "ready.json").read_text(encoding="utf8"))
    if not isinstance(manifest, dict) or manifest.get("detector") not in ("ball", "dense"):
        raise ValueError("Invalid V3 detector")
    detector = manifest["detector"]
    names = {"pose-all/weights/best.pt", f"{detector}-all/weights/best.pt", "class-all/best.pt"}
    checksums = manifest.get("sha256")
    if not isinstance(checksums, dict) or checksums.keys() != names:
        raise ValueError("Invalid V3 manifest")
    for name in names:
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksums[name]:
                raise ValueError(f"V3 checksum mismatch: {name}")
    return detector


class Worker:
    def __init__(self):
        self.process = None

    def close(self):
        child, self.process = self.process, None
        if child is None:
            return
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=10)
        child.stdin.close()
        child.stdout.close()

    def request(self, root: Path, payload: dict) -> dict:
        if self.process is None or self.process.poll() is not None:
            self.close()
            folder = root / "vision"
            models = model_folder(root)
            detector = verify_weights(models)
            python = (
                folder
                / ".venv"
                / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            )
            self.process = subprocess.Popen(
                [
                    str(python),
                    "-I",
                    "-X",
                    "utf8",
                    "-u",
                    str(folder / "scripts/v3_worker.py"),
                    str(models),
                    detector,
                ],
                cwd=folder,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        child = self.process

        def exchange():
            child.stdin.write(json.dumps(payload).encode() + bytes([10]))
            child.stdin.flush()
            return json.loads(child.stdout.readline())

        with ThreadPoolExecutor(1) as pool:
            try:
                return pool.submit(exchange).result(timeout=90)
            except Exception:
                self.close()
                raise


worker = Worker()
atexit.register(worker.close)
