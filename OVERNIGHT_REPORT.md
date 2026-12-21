# Status report — 2026-12-20

The original build report (phases 1–8) is in git history. This page records where the project stands now.

## Built

| Area | State |
|---|---|
| Catalog | 69 parts, 7 flown rovers rebuilt to published masses; every number sourced in `docs/data_provenance.md` (verified / corrected / estimated) |
| Simulator | Vectorized NumPy; Bekker–Wong terramechanics; weather, dust, ageing; 12 failure modes; 11 missions on 5 bodies |
| Accelerated physics | JAX port (jit/vmap/grad), 19–43× faster than NumPy on CPU, 1e-15 parity |
| Surrogates | PyTorch MLP ensemble; graph network over the parts-assembly graph; device-agnostic (CUDA/ROCm/MPS/DirectML/CPU) |
| Search and loop | GA with repair, BoTorch knobs, active-learning closed loop, experience log, warm start, verified repair |
| Fidelity tiers | MuJoCo rigid-body re-check of winners; OpenCascade CAD fit checks and STEP/STL/GLB export |
| Data | 660k-simulation smart-sampled corpus (`runs/corpus/c1`, gitignored, rebuildable); real-terrain importers |
| Viewer | Vite + React + three.js: 11 missions, conditions, route strips, 3D drive-along, CAD models |

## Tests

351 tests across 36 files pass on CPU (`pytest`).

## Headline results

- **200 matched A/B runs:** the closed loop was better calibrated in 168. In 6 runs, naive winners mostly failed in simulation (worst: 0/16) and the closed loop's winners all finished.
- **Graph network:** score error on unseen parts 0.073 vs MLP 0.184.
- **Corpus:** full data cuts MLP error 0.114 → 0.072 and raises boundary AUC 0.63 → 0.80.
- **Repair:** 101 of 114 failed designs repaired, averaging 2.7 simulations each.

## Waiting on a decision

- **License:** none chosen yet.
- **Real terrain downloads:** about 1.33 GB of HiRISE/MOLA data, listed in `catalog/external/manifest.yaml`. Nothing large is downloaded without approval.
- **GPU run:** the Colab notebook is untested, because the dev machine has no NVIDIA GPU.

Open problems and negative results are in `BLOCKERS.md`.
