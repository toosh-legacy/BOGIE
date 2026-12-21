# Contributing to BOGIE

Thanks for looking. BOGIE is a small research codebase: correctness and honesty matter more than features.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[ml,bo,physics,cad,jax,dev]"           # dev includes pytest and ruff
pytest                                               # ~2 min on a laptop CPU
```

The web viewer lives in `web/` (Vite + React): `python scripts/web/export_web.py && cd web && npm install && npm run dev`.

Read [`docs/architecture.md`](docs/architecture.md) first. It explains what each subpackage owns and how to
add a mission, a part slot or a simulator tier.

## Conventions

- **Layout.** Library code goes in the subpackage that owns it (`catalog`, `sim`, `geometry`,
  `fidelity`, `ml`, `search`, `data`, `viz`). Scripts in `scripts/<group>/` only wire library calls
  together; add each new one to `scripts/README.md`. Use absolute imports
  (`from rover_sim.sim.simulator import simulate_batch`). In library code, get repository locations from
  `rover_sim.paths`, never `Path(__file__).parents[...]`.
- **Lint and format.** `ruff check .` and `ruff format .` must be clean (configured in
  `pyproject.toml`: line length 120, isort, pyupgrade, bugbear, docstring rules).
- **Docstrings.** Every module explains its purpose, the key equations and their sources, and where
  the model stops being true. Every public class, function and method gets a one-line docstring.
  Comments explain *why*; don't narrate the code.
- **Types.** Public functions carry type hints. Physics kernels that broadcast over scalars and arrays
  may leave array arguments unannotated, but state the shapes in the docstring.
- **Optional dependencies.** Import heavy, optional packages (MuJoCo, build123d, BoTorch, JAX) inside the
  module or function that needs them, so the core installs with NumPy, Pydantic and PyYAML alone.

## Ground rules

- **Test first.** Every feature lands with tests; physics changes need a sanity test (monotonicity, limits, a flown-rover check).
- **Cite physical numbers.** Part specs, soil constants and environment rates carry a source in the YAML or the `SOURCES`/`citation` fields. If a value is estimated or calibrated, say so and say why (`estimated: true` plus `notes`).
- **Seeded and reproducible.** Anything random takes a seed. Runs write to `runs/<timestamp>-<kind>-<hash>/` with config, catalog version and git commit (`rover_sim.data.runs.new_run`). Results quoted in docs must come from a file in `runs/summaries/`.
- **Physics is opt-in.** New physics is switched on per mission (`drive_model`, `physics: v2`, `environment_preset`, hazard fields), so old missions stay bit-identical; `tests/test_phase10.py` holds a byte-identical snapshot. Changing an existing mission or the score needs a version bump (`SCORE_VERSION`, mission `_vN`).
- **Negative results are results.** If an experiment does not show what you hoped, log it in `BLOCKERS.md` with the numbers.
- **The simulator decides.** Surrogates, heuristics and LLM suggestions may propose; nothing is accepted without simulation.

## Good first contributions

- A new mission YAML in `catalog/missions/` (lunar polar, Titan-like, Earth analog site).
- A new flown part with a cited spec in `catalog/v2/parts.yaml`.
- Better soil data for `rover_sim.sim.terramechanics.SOILS` from published simulant tests.
- Multipass effects or flexible wheels in `src/rover_sim/sim/terramechanics.py`.
- Making the MuJoCo rocker-bogie match real step-climbing data (see `runs/summaries/physics_validation.json`).

## Commit style

`feat(area): ...`, `fix(area): ...`, `test(area): ...`, `docs: ...`, `refactor: ...`. One logical change per commit.
