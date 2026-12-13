"""Write the actual Python, package, CUDA, and model-cache environment."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
from pathlib import Path
from typing import Any


def package_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def collect_environment() -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "python_executable": os.sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": {
            name: package_version(name)
            for name in (
                "torch",
                "transformers",
                "trl",
                "peft",
                "accelerate",
                "datasets",
                "safetensors",
                "bitsandbytes",
            )
        },
    }
    try:
        import torch

        result["torch_threads"] = torch.get_num_threads()
        result["torch_cuda_build"] = torch.version.cuda
        result["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            result["gpu"] = {
                "name": properties.name,
                "total_memory_gb": round(properties.total_memory / 1024**3, 2),
                "bf16_supported": torch.cuda.is_bf16_supported(),
            }
        else:
            result["gpu"] = None
    except Exception as error:
        result["torch_error"] = repr(error)
    nvidia_smi = shutil.which("nvidia-smi")
    result["nvidia_smi"] = nvidia_smi
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "artifacts"
        / "environment.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = collect_environment()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

