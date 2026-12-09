"""Give Pooltool 0.5 its own project-local physics settings.

This version creates ~/.config/pooltool during import and has no path option.
Redirect only its paths module. Other packages keep their normal home directory.
"""

import importlib
from importlib.util import spec_from_loader
from pathlib import Path
import sys


class ProjectPaths:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pooltool.config.paths":
            return spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return None  # Use Python's standard module object.

    def exec_module(self, module):
        root = Path(__file__).resolve().parents[1] / ".cache" / "pooltool"
        module.HOME = Path.home()
        module.CONFIG_DIR = root
        module.GENERAL_CONFIG = root / "general.yaml"
        module.PHYSICS_DIR = root / "physics"
        module.PHYSICS_DIR.mkdir(parents=True, exist_ok=True)


def load_pooltool():
    paths = ProjectPaths()
    sys.meta_path.insert(0, paths)
    try:
        return importlib.import_module("pooltool")
    finally:
        sys.meta_path.remove(paths)
