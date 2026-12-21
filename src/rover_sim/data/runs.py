"""Versioned run folders: runs/<timestamp>-<config hash>/.

Every simulation/search run writes its config, the catalog version, the model
version (when one exists), the git commit and its results into one folder.
Same seed + same versions = same result.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rover_sim.paths import PACKAGE_DIR, RUNS_DIR


def _git_commit() -> str:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                cwd=PACKAGE_DIR,
            ).stdout.strip()
            or "unknown"
        )
    except Exception:
        return "unknown"


def _default(o: Any):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json")
    if hasattr(o, "value"):
        return o.value
    raise TypeError(f"not JSON serialisable: {type(o)}")


def dumps(obj: Any) -> str:
    """JSON-encode with numpy scalars and arrays converted, indented for run folders."""
    return json.dumps(obj, indent=2, default=_default)


@dataclass
class Run:
    """Handle to one run folder; ``write_json`` writes files inside it."""

    path: Path
    config_hash: str

    def write_json(self, name: str, obj: Any) -> Path:
        """Write ``obj`` as JSON to ``<run>/<name>`` and return the path."""
        p = self.path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(dumps(obj), encoding="utf-8")
        return p

    def sub(self, name: str) -> Path:
        """Create and return a subfolder of the run."""
        p = self.path / name
        p.mkdir(parents=True, exist_ok=True)
        return p


def new_run(
    kind: str,
    config: dict,
    root: Path | None = None,
    catalog_version: str = "",
    model_version: str = "",
) -> Run:
    """Create ``runs/<timestamp>-<kind>-<config hash>/`` and write its manifest (config, versions, git commit)."""
    blob = json.dumps(
        {"kind": kind, "config": config, "catalog": catalog_version, "model": model_version},
        sort_keys=True,
        default=_default,
    )
    h = hashlib.sha256(blob.encode()).hexdigest()[:8]
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = (root or RUNS_DIR) / f"{stamp}-{kind}-{h}"
    path.mkdir(parents=True, exist_ok=True)
    run = Run(path, h)
    run.write_json(
        "config.json",
        {
            "kind": kind,
            "config": config,
            "catalog_version": catalog_version,
            "model_version": model_version,
            "git_commit": _git_commit(),
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
        },
    )
    return run
