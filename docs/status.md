# Status report, 2026-12-21

This page records where the project stands. The original overnight build report (phases 1–8) is in
git history as `OVERNIGHT_REPORT.md`. Every number here comes from a file in `runs/summaries/`
or from the corpus card `runs/corpus/c2/card.json`.

## Built

| Area | State |
|---|---|
| Catalog | Catalog v2: 96 parts in 13 slots (v2 added avionics, navigation and steering). 7 flown rovers rebuilt to their published masses; every number is sourced in `docs/data_provenance.md` (verified, corrected or estimated) |
| Simulator | Vectorized NumPy; Bekker–Wong terramechanics; physics v2 (grousers, suspension load sharing, rock routing, autonomy speed); weather, dust and ageing; 12 outcome modes; 14 missions on 5 bodies, 2 of them on real HiRISE-derived rover routes |
| Accelerated physics | JAX port (jit, vmap, grad): 19–43× faster than NumPy on CPU, matching it to 1e-15 (`bench_accel.json`) |
| Surrogates | PyTorch MLP ensemble and a graph network over the parts-assembly graph; split, normalized and Mondrian conformal intervals; temperature scaling |
| Generative | Conditional VAE over designs, guided by the surrogate; latent-space search and few-shot adaptation to new missions |
| Search and loop | GA with repair, BoTorch knob tuning, active-learning closed loop, experience log, warm start, verified repair, optional LLM critic |
| Fidelity tiers | MuJoCo checks of the closed-form limits; OpenCascade CAD rovers built into articulated MuJoCo models that drive real route sections; a multi-fidelity loop; a generate → CAD → MuJoCo pipeline with CAD feasibility checks and STEP/GLB export for generated designs |
| Data | Corpus c2: 659,988 simulations, 14 missions × 3 terrain seeds, 7 sampling strategies (`runs/corpus/c2`, gitignored, rebuildable); real-terrain importers |
| Web app | Vite + React + three.js, three views: Home (overview, results, parts catalog), Mission (run a simulation: random start, then surrogate vs critic part swaps on 3 terrain seeds, up to 10 iterations, every design's MuJoCo drive animated; design gallery and repair cases as subsections) and Logs (saved runs filtered by mission, terrain "suspect" and part used / not used, with the surrogate-vs-critic win rate; A/B experiment runs as a subsection). Runs are stored in SQLite (`runs/studio.sqlite`) by `rover-sim serve`; a 3.6 MB static snapshot of 8 seeded runs makes the site work without the server (`docs/learning/mission_runs.md`) |
| CI and demo | GitHub Actions: `ci.yml` runs ruff (lint + format) and the full pytest suite with every optional extra (CPU PyTorch, BoTorch, MuJoCo, build123d, JAX), then builds the web app and runs the 70-test Playwright offline suite; `pages.yml` deploys the read-only web app (~32 MB, saved runs included) to https://toosh-legacy.github.io/BOGIE/ |
| Code | `src/rover_sim/` split into 8 subpackages (`docs/architecture.md`); ruff lint and format clean; docstrings on every public module, class and function |

## Tests

475 tests pass and 1 is skipped, across 45 test files (`pytest`, about 2 minutes on CPU).

## Headline results

Catalog v1 results (phases 4–8, kept as published):

- **200 matched A/B runs** (`full_run_report.json`): the closed loop was better calibrated in 168. In 6 runs the naive winners collapsed (worst: 0 of 16 finished) while the closed loop's winners all finished.
- **Graph network** (`gnn_vs_mlp.json`): score error on unseen parts 0.073, against 0.184 for the MLP.
- **Repair** (`repair.json`): 101 of 114 failed designs repaired, averaging 2.7 simulations each.

Catalog v2 / corpus c2 results:

- **Corpus value** (`corpus_value_c2.json`): training the MLP on the full corpus (175,851 rows) instead of 5k uniform designs cuts score error from 0.121 to 0.067 on typical designs and from 0.175 to 0.114 near the success/failure boundary. Boundary success AUC rises from 0.61 to 0.82.
- **Calibration** (`calibration_c2.json`): the ensemble's ±2σ band covers 55.8% of true scores (target 95%). Split conformal covers 94.9%, and normalized conformal 95.4% with intervals 16% narrower (width 0.565 vs 0.671). On missions held out of training, coverage falls to 62–80%.
- **Generative** (`generative_eval_c2.json`): cVAE + surrogate ranking gives robust success (finishing on all 3 terrain seeds) of 0.88 / 1.00 / 0.97 / 0.63 on Jezero delta, global storm, Europa and lunar south pole, against 0.13 / 0.30 / 0.14 / 0.02 for random designs. On held-out Titan the GA still wins (0.59 vs 0.43).
- **Multi-fidelity** (`multifidelity.json`): over 6 runs, 3 of 18 fast-simulator winners failed in MuJoCo. Multi-fidelity picks passed 100% of held-out MuJoCo drives, against 94.4% for the baseline, at about 26 s of MuJoCo per run.
- **Generate → CAD → MuJoCo** (`generative_cad.json`): over 3 missions × 40 designs, 99.2% of guided cVAE proposals pass the CAD checks (84.2% of random valid designs). Of the guided designs that pass the fast simulator and CAD, 34 of 45 driven also pass MuJoCo on the hardest window; end-to-end survival is 61% against 4% for random designs.
- **CAD rovers in MuJoCo** (`physics_validation.json`): over 63 route-section drives, the fast simulator and MuJoCo agree on pass/fail 78% of the time. MuJoCo's tractive energy is a median 0.68× the fast simulator's, because it has no sinkage.

## Waiting on a decision

- **License:** none, by decision: all rights reserved, code public to read.
- **GPU run:** the Colab notebook is untested, because the dev machine has no NVIDIA GPU. The AMD iGPU path (DirectML) is benchmarked in `bench_gpu.json`.

Open problems and negative results are in `BLOCKERS.md`.
