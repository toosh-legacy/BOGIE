"""BOGIE rover schematic planning simulator.

Subpackages (see ``docs/architecture.md`` for the data flow between them):

* ``catalog``   parts, designs, compatibility rules, missions, planetary bodies
* ``sim``       terrain, terramechanics, environment, vectorized physics, mission simulator
* ``geometry``  part layout and CoM, SVG schematics, OpenCascade CAD
* ``fidelity``  MuJoCo cross-checks, CAD-built route drives, multi-fidelity loop
* ``ml``        datasets, MLP/graph surrogates, conformal calibration, generative CVAE
* ``search``    genetic search, BoTorch knobs, closed loop, warm start, repair, LLM critic
* ``data``      corpus builder, experience log, real-data importers, run folders
* ``viz``       figures, galleries, web-app export

``cli`` is the ``rover-sim`` command and ``paths`` holds repository locations.
Old flat module paths (``rover_sim.parts`` ...) still import, with a
``DeprecationWarning``, through ``rover_sim._legacy``.
"""

from rover_sim import _legacy

__version__ = "0.1.0"
__all__ = ["__version__", "catalog", "data", "fidelity", "geometry", "ml", "search", "sim", "viz"]

_legacy.install()
