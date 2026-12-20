# Contributing to BOGIE

Thanks for looking. BOGIE is a small research codebase: correctness and honesty matter more than features.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[ml,bo,physics,dev]"
pytest                                               # ~1 min on a laptop CPU
```

The web viewer lives in `web/` (Vite + React): `python scripts/export_web.py && cd web && npm install && npm run dev`.

## Ground rules

- **Test first.** Every feature lands with tests; physics changes need a sanity test (monotonicity, limits, a flown-rover check).
- **Cite physical numbers.** Part specs, soil constants and environment rates carry a source in the YAML or the `SOURCES`/`citation` fields. If a value is estimated or calibrated, say so and say why.
- **Seeded and reproducible.** Anything random takes a seed; runs write to `runs/<timestamp>-<kind>-<hash>/` with config and git commit.
- **Old missions stay bit-identical.** New physics is opt-in per mission (`drive_model`, `environment_preset`). Changing an existing mission or the score needs a version bump (`SCORE_VERSION`, mission `_vN`).
- **Negative results are results.** If an experiment does not show what you hoped, log it in `BLOCKERS.md` with the numbers.
- **The simulator decides.** Surrogates, heuristics and LLM suggestions may propose; nothing is accepted without simulation.

## Good first contributions

- A new mission YAML in `catalog/missions/` (lunar polar, Titan-like, Earth analog site).
- A new flown part with a cited spec in `catalog/v1/parts.yaml`.
- Better soil data for `terramechanics.SOILS` from published simulant tests.
- Slip-sinkage coupling or multipass effects in `terramechanics.py`.
- Making the MuJoCo rocker-bogie match real step-climbing data (see `runs/summaries/physics_validation.json`).

## Commit style

`feat(area): ...`, `fix(area): ...`, `test(area): ...`, `docs: ...`. One logical change per commit.
