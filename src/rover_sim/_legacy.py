"""Import aliases for the pre-subpackage module paths (``rover_sim.parts`` etc.).

Until the package was split into subpackages every module lived at the top
level. Pickles written then (``runs/corpus/<version>/catalog.pkl``) store class
paths such as ``rover_sim.parts.Catalog``, and notebooks or scripts outside the
repo may still ``import rover_sim.simulator``. A meta-path finder maps each old
name to its new module, so ``rover_sim.parts is rover_sim.catalog.parts`` and
unpickling resolves to the same classes. New code should use the new paths;
importing an old one emits a ``DeprecationWarning``.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
import warnings
from types import ModuleType

LEGACY_MODULES: dict[str, str] = {
    "parts": "catalog.parts",
    "design": "catalog.design",
    "compat": "catalog.compat",
    "bodies": "catalog.bodies",
    "synthetic": "catalog.synthetic",
    "mission": "catalog.mission",
    "experiment": "catalog.experiment",
    "terrain": "sim.terrain",
    "terramechanics": "sim.terramechanics",
    "environment": "sim.environment",
    "physics": "sim.physics",
    "simulator": "sim.simulator",
    "jax_physics": "sim.jax_physics",
    "geometry": "geometry.layout",
    "schematic": "geometry.schematic",
    "cad": "geometry.cad",
    "mujoco_check": "fidelity.mujoco_check",
    "mujoco_rover": "fidelity.mujoco_rover",
    "fidelity": "fidelity.verify",
    "multifidelity": "fidelity.multifidelity",
    "dataset": "ml.dataset",
    "surrogate": "ml.surrogate",
    "gnn": "ml.gnn",
    "calibration": "ml.calibration",
    "generative": "ml.generative",
    "device": "ml.device",
    "search": "search.genetic",
    "bo": "search.bo",
    "experiments": "search.experiments",
    "learning": "search.learning",
    "fixing": "search.fixing",
    "llm": "search.llm",
    "datagen": "data.datagen",
    "experience": "data.experience",
    "external_data": "data.external_data",
    "runs": "data.runs",
    "plots": "viz.plots",
    "gallery": "viz.gallery",
    "webexport": "viz.webexport",
}
"""Old top-level module name -> new path relative to ``rover_sim``."""

_PREFIX = "rover_sim."
# These old module names are now subpackage names, so ``rover_sim.geometry`` is the
# subpackage, not an alias of ``geometry.layout``. Pickles never referenced them.
_SUBPACKAGES = frozenset({"geometry", "fidelity", "search"})


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str) -> None:
        self.target = target

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
        return None  # default placeholder; replaced in exec_module

    def exec_module(self, module: ModuleType) -> None:
        warnings.warn(
            f"{module.__name__} moved to {self.target}; update the import",
            DeprecationWarning,
            stacklevel=2,
        )
        # The import system re-reads sys.modules after exec_module, so the
        # caller receives the real module and class identity is preserved.
        sys.modules[module.__name__] = importlib.import_module(self.target)


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):  # noqa: ANN001, ANN201
        if not fullname.startswith(_PREFIX):
            return None
        old = fullname[len(_PREFIX) :]
        new = LEGACY_MODULES.get(old)
        if new is None or old in _SUBPACKAGES:
            return None
        return importlib.machinery.ModuleSpec(fullname, _AliasLoader(_PREFIX + new))


def install() -> None:
    """Register the alias finder once (idempotent)."""
    if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())
