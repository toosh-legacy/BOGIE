# Scripts

Entry points that run experiments and write results. Library code lives in `src/rover_sim/`;
a script only wires library calls together, sets seeds and writes outputs. Run every script from
the repository root with the project venv (`pip install -e .` first). Tracked results go to
`runs/summaries/`, and everything else goes to gitignored run folders under `runs/`.

| Script | What it does | Writes | Extras |
|---|---|---|---|
| `demo.py` | End-to-end demo: flown-rover gallery, small-budget Run A vs Run B, repair demo (~1 min) | `runs/<ts>-*/` | `ml` |
| **experiments/** | *The headline experiment and the self-learning and repair studies* | | |
| `experiments/headline.py` | Run A vs Run B at full budget on one seed | `summaries/headline_seed<N>.json` | `ml` |
| `experiments/sweep.py` | Budget x seed sweep of Run A vs Run B for one mission | `summaries/sweep[_<mission>].json` | `ml` |
| `experiments/headline_figure.py` | Pools the sweep winners into the A-vs-B collapse figures | `summaries/headline_pooled.json`, PNGs | `ml` |
| `experiments/full_run.py` | 5 missions x 4 budgets x 10 seeds, parallel and resumable, MuJoCo re-check of winners | `summaries/full_run.jsonl` | `ml`, `physics` |
| `experiments/full_run_report.py` | Aggregates `full_run.jsonl`: mean and 95% CI, win counts, gap-vs-budget plot | `summaries/full_run_report.json`, PNG | |
| `experiments/multichange.py` | Mission runs with single vs multi-change proposals (4 missions x 5 seeds, no drives) and the two stuck seeds | `summaries/multichange.{json,png}` | `ml` |
| `experiments/transfer.py` | Warm start from rocky-terrain experience vs cold start on held-out sandy terrain | `summaries/transfer.json` | |
| `experiments/repair_demo.py` | Repairs crippled Perseverance and a batch of random failed designs | `summaries/repair.json` | |
| **ml/** | *Learned-model evaluations on the corpus* | | |
| `ml/gnn_vs_mlp.py` | Graph network vs MLP on designs built from unseen parts | `summaries/gnn_vs_mlp.{json,png}` | `ml` |
| `ml/calibration_3seed.py` | Conformal calibration on three-seed means (the mission-run score), 14 missions x 300 designs; coverage/width before and after; caches the calibrator the server uses | `summaries/calibration_3seed.{json,png}`, `models/studio/calibration3-*.json` | `ml` |
| `ml/calibration_eval.py` | Conformal intervals and temperature scaling: coverage, width, ECE (`--corpus c2`) | `summaries/calibration[_c2].{json,png}` | `ml` |
| `ml/generative_eval.py` | CVAE generator vs random, GA and surrogate baselines at equal simulator budget; `--upgrades` adds latent search and few-shot adaptation | `summaries/generative_eval[_c2].{json,png}`, `runs/models/generative/` | `ml` |
| `ml/generative_cad_eval.py` | Generated designs through every tier: fast sim, OpenCascade CAD feasibility, MuJoCo drive on the hardest window; random vs guided cVAE vs guided cVAE with the CAD filter; leave-one-mission-out CAD classifier | `summaries/generative_cad.{json,png}`, STEP/GLB in `runs/<ts>-generative_cad-*/` | `ml`, `physics`, `cad` |
| **data/** | *Training data and real-world inputs* | | |
| `data/build_corpus.py` | `build`: the sharded, resumable training corpus; `value`: what the corpus is worth to the MLP and GNN | `runs/corpus/<version>/`, `summaries/corpus_value[_<version>].{json,png}` | `ml` |
| `data/fetch_external.py` | Lists, checks or downloads the datasets in `catalog/external/manifest.yaml` (needs `--yes`); builds `catalog/routes/` | `runs/external/`, `catalog/routes/*.json` | |
| **physics/** | *Higher-fidelity tiers and their cross-checks* | | |
| `physics/validate_physics.py` | Fast simulator vs MuJoCo: static step/tip/ramp limits (`--static`) and CAD-rover route drives (`--drives`) | `summaries/physics_validation.{json,png}` | `physics`, `cad` |
| `physics/multifidelity_run.py` | Fast-sim-only loop vs the multi-fidelity loop (fast sim, surrogate, MuJoCo) | `summaries/multifidelity.{json,png}` | `ml`, `physics`, `cad` |
| `physics/mujoco_drive_demo.py` | Drives one rover over a route section in MuJoCo; `--gif` renders `docs/img/mujoco_drive.gif` | stdout, GIF, web bundle | `physics`, `cad` |
| `physics/export_cad.py` | STEP/STL/GLB of the seven flown rovers plus CAD fit checks | `runs/cad/`, `web/public/data/cad/`, `summaries/cad_checks.json` | `cad` |
| **bench/** | *Performance measurements* | | |
| `bench/bench_accel.py` | JAX vs NumPy physics, surrogate on the available device, JAX gradients vs finite differences | `summaries/bench_accel.json` | `ml`, `jax` |
| `bench/bench_gpu.py` | Surrogate training on CPU vs the local GPU (CUDA, ROCm, MPS, DirectML) | `summaries/bench_gpu.json` | `ml` + GPU backend |
| **web/** | | | |
| `web/seed_runs.py` | Mission runs (random start, surrogate vs critic proposals of one to three changes, up to 10 iterations, MuJoCo drive per design) for all 14 missions x seeds 0-2 into `runs/studio.sqlite` (replacing earlier runs of the same mission and seed), then the static read-only snapshot for the web app; `--export-only` re-exports | `runs/studio.sqlite`, `web/public/data/runs_snapshot/` (~12.3 MB) | `ml`, `physics`, `cad` (drives skipped with `--no-drives`) |
| `web/export_studio.py` | Design Studio replays (older loop, `search.iterate`): per mission x scenario, the iteration sequence (`search.iterate`) and a recorded MuJoCo drive of every step over the route's hardest 40 m window; plus the past-missions summary used by the mission picker | `web/public/data/studio/` | `ml`, `physics`, `cad` (drives skipped with `--no-drives`) |
| `web/export_web.py` | Exports catalog, missions, terrains, galleries, runs and repairs for the viewer; with `cad`/`physics` extras, generated designs also get CAD checks, compact GLBs and up to 3 MuJoCo drives per mission | `web/public/data/` (GLBs in `cad/`) | `ml` (`cad`, `physics` optional) |

`summaries/` means `runs/summaries/`. Each script's docstring gives its usage and, for long runs, a
rough duration. No script was removed in the reorganisation, because each one produces a tracked
result.

`tools/shoot.py` is a development helper outside this table. It screenshots a page with Playwright at
desktop and mobile sizes, in light and dark mode, for reviewing the web viewer.
