"""Repository-relative locations shared across the package.

The package is used from a source checkout (``pip install -e .``): the YAML
catalog, run folders and web app live beside ``src/``, not inside the wheel.
Everything that needs one of those directories imports it from here, so moving
a module between subpackages never changes where data is read or written.
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
CATALOG_DIR = REPO_ROOT / "catalog"
RUNS_DIR = REPO_ROOT / "runs"
WEB_DIR = REPO_ROOT / "web"

__all__ = ["CATALOG_DIR", "PACKAGE_DIR", "REPO_ROOT", "RUNS_DIR", "WEB_DIR"]
