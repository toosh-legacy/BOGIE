# Architecture

BOGIE is one Python package, `rover_sim` (in `src/`), plus YAML data in `catalog/`, run output
in `runs/`, and a web viewer in `web/` that reads exported JSON. The viewer is static; the one
optional server, `rover-sim serve` (`server.py`, loopback only), runs and streams mission runs and
saves them to SQLite (`runs/studio.sqlite`).

## The loop and its data flow

```
 catalog/*.yaml ──► catalog.parts.load_catalog ──► Catalog ──► catalog.design.Design (13 slots + 2 knobs)
   (parts, rovers,          (+ catalog.synthetic variants)            │
    missions, bodies,                                                 ▼
    routes)                                        catalog.compat.check_compatibility   (reject before simulating)
                                                                      │
                     geometry.layout ◄────────────────────────────────┤
                      │        │                                      ▼
     geometry.schematic   geometry.cad ──► fidelity.mujoco_rover   sim.simulator.simulate_batch
        (SVG views)       (B-rep, STEP)       (CAD rover drives       │  sim.terrain · sim.terramechanics
                                               a route section)       │  sim.environment · sim.physics
                                                     ▲                ▼
                                                     │          Result (mode, progress, margins, score)
                                                     │                │
            fidelity.multifidelity ──────────────────┘     ┌──────────┼───────────────────────────┐
            (screen fast, verify in MuJoCo,                ▼          ▼                           ▼
             learn a fidelity correction)          data.experience  data.datagen (corpus)   ml.dataset
                                                   (SQLite log)          │                      │
                                                        │                ▼                      ▼
                                              search.learning      ml.surrogate · ml.gnn ◄── ml.calibration
                                              (warm start,          (ensembles + uncertainty)  (conformal)
                                               active learning)          │
                                                                         ▼
                              search.genetic ◄── search.experiments (Run A vs Run B) ── search.bo (knobs)
                                    │                    ml.generative (CVAE proposals)
                                    │                         │
                                    │                         ▼
                                    │         fidelity.design_pipeline: fast sim ──► geometry.cad (B-rep +
                                    │         feasibility) ──► fidelity.mujoco_rover drive ──► STEP/GLB
                                    │         (CadFeasibilityFilter feeds back into generate: reject + resample)
                                    ▼
                         winners re-simulated ──► failed? search.fixing (diagnose, repair, re-simulate)
                                                          └── search.llm (optional critic, checked)
                                    │
                                    ▼
                     data.runs (runs/<ts>-<kind>-<hash>/) ──► viz.plots · viz.gallery · viz.webexport ──► web/
```

Three rules hold everywhere:

1. **The simulator decides.** Surrogates, the CVAE, the GA's fitness and LLM suggestions only rank or
   propose. Anything reported as a result was simulated (`sim.simulator`), and MuJoCo verdicts come
   from `fidelity`.
2. **One geometry.** `geometry.layout` is the only source of part positions and centre of mass. The
   schematics, the stability model and the CAD solids all read it.
3. **Opt-in physics.** New physics is switched on per mission (`drive_model`, `physics: v2`,
   `environment_preset`, hazard flags), so existing missions stay bit-identical
   (`tests/test_phase10.py` checks a byte-identical snapshot).

## Subpackages

| Package | Responsibility | Key entry points | Needs |
|---|---|---|---|
| `catalog` | Typed part schemas and catalog loading; designs and their encoding; compatibility rules; missions and planetary bodies; synthetic part variants; the fixed experiment catalog | `load_catalog`, `Design`, `DesignEncoder`, `check_compatibility`, `load_mission`, `experiment_catalog` | core |
| `sim` | Seeded terrain (procedural or real DTM routes); Bekker–Wong terramechanics; per-sol weather and ageing; vectorized drive, energy, thermal and stability physics; the mission runner; a JAX port of the physics | `generate_terrain`, `simulate_batch`, `simulate`, `drive_segments`, `jax_physics.drive_segments` | core (`jax` extra for `jax_physics`) |
| `geometry` | Part layout and CoM; SVG side/top schematics; OpenCascade B-rep solids, fit checks, the go/no-go `feasibility` check (interference, ground contact, suspension swing, mass properties) and STEP/STL/GLB export | `layout`, `render_side`, `render_top`, `build_rover_solid`, `run_checks`, `feasibility` | core (`cad` extra for `cad`) |
| `fidelity` | MuJoCo cross-checks of the closed-form limits; CAD-built articulated rovers driving route sections; re-checking winners; the multi-fidelity design loop; the generate → CAD → MuJoCo pipeline and CAD-feasibility filters for generated designs | `mujoco_check.max_step_height`, `mujoco_rover.drive_route`, `verify.mujoco_verify`, `multifidelity.run_loop`, `design_pipeline.run_pipeline`, `design_pipeline.CadFeasibilityFilter` | `physics` and `cad` extras |
| `ml` | Datasets; MLP ensemble and graph-network surrogates; conformal intervals and temperature scaling (and `ml.seed_calibration`: calibration on three-seed means for mission runs); the conditional VAE generator; accelerator selection | `generate_dataset`, `Ensemble`, `GraphEnsemble`, `Calibrator`, `seed_calibration.sample_rows`, `DesignGenerator`, `torch_device` | `ml` extra |
| `search` | Genetic search with repair; BoTorch knob tuning; the Run A / Run B experiment; warm start and active learning; diagnose-and-repair; LLM proposer/critic | `GeneticSearch`, `optimize_knobs`, `run_a`, `run_b`, `repair_loop`, `critic_suggestions` | core (`ml`, `bo` extras for some) |
| `data` | Training-corpus builder (sampling strategies, sharded, resumable); experience log; real-world data importers (PDS DTMs, traverses); versioned run folders | `build_corpus`, `corpus_catalog`, `ExperienceLog`, `dtm_to_terrain`, `new_run` | core |
| `viz` | Matplotlib figures; schematic galleries; web-app JSON export | `export_gallery`, `export_all` | core (`png` extra for PNG sheets) |
| `search.iterate` | Design Studio loop: diagnose, collect single changes from the repair / surrogate / generative proposers, verify by simulation, keep the best | `iter_steps`, `iterate_design`, `load_models`, `start_design` | core (`ml` for the learned proposers) |
| `search.run_loop` | Mission runs: a seeded random design, then up to 10 rounds of surrogate vs critic proposals of one to three changes (surrogate beam search over combinations; critic bundled repairs when coupled or stalled), each simulated on 3 terrain seeds; keep the better if it improves; stop when converged | `run_iterations`, `beam_candidates`, `surrogate_pick`, `bundle_pick`, `critic_pick` | core (`ml` for the surrogate) |
| `sim.terrain_classes` | Terrain "suspects" per route segment (soft sand, ripples, rock field, steep slope, cross-slope, crater rim, shadow, ice) and the classes at a failure point | `suspects`, `classes_at` | core |
| `data.run_store` | SQLite store of mission runs (runs, iterations with every change of a proposal, part usage, mission suspects; schema 2) with mission / suspect / part / mode / winner / single-or-multi-change filters; static snapshot export | `RunStore`, `export_snapshot` | core |
| `fidelity.trajectory` | Records a MuJoCo route drive frame by frame (chassis pose, linkage and wheel angles) plus the terrain patch, for animated replay | `record_drive` | `physics`, `cad` |
| `viz.studio` | Web JSON for runs: route profile, entries with geometry, recorded drives; mission-run events (`stream_run`) and the older Studio sequences (`stream_scenario`) | `stream_run`, `stream_scenario` | core |
| `server` | `rover-sim serve`: stdlib HTTP + Server-Sent Events; starts runs (`POST /api/runs`), streams them, serves the filtered run log; 127.0.0.1 only | `make_server`, `serve`, `execute_run` | core |
| `cli` | The `rover-sim` command | `main` | core |
| `paths` | Repository locations (`CATALOG_DIR`, `RUNS_DIR`, ...) | | core |
| `_legacy` | Import aliases for the old flat module paths (`rover_sim.parts` → `rover_sim.catalog.parts`) so old pickles and scripts keep working | `install` | core |

The base layers are strict: `catalog` imports only `paths`, `geometry` imports `catalog`, and `sim`
imports both (the physics reads `geometry.layout`). The one upward call, `Mission.env_config`
reaching into `sim.environment`, imports inside the method. Above the base the graph is shared
rather than layered: `ml.generative` reuses `search.genetic.repair`, `search` writes figures and
galleries through `viz`, `data.datagen` uses `ml` for uncertainty sampling, and `fidelity` imports
`ml` and `search` inside `multifidelity.run_loop` and `design_pipeline.run_pipeline`. `ml.generative`
does not import `fidelity`: CAD feedback enters `generate()` as an `accept` callable.

## Generate → CAD → physics

`fidelity.design_pipeline.run_pipeline` carries any list of designs (usually `ml.generative.generate`
output) through every tier and returns a `PipelineReport` with one `DesignReport` per design:

1. fast simulator on several terrain seeds (`ml.generative.verify`);
2. `geometry.cad.build_rover_solid` and `geometry.cad.feasibility` (wheel and moving-part
   interference, ground contact at rest, rocker/bogie swing, CAD vs layout mass properties);
3. `fidelity.mujoco_rover.drive_route` on the route's hardest window, only for designs that passed
   1 and 2 (optionally capped);
4. STEP and GLB files for survivors.

`CadFeasibilityFilter` wraps step 2 as `generate(..., accept=...)`, which rejects infeasible
proposals and samples more; `LearnedCadFilter` is a logistic screen on layout features fitted to
CAD verdicts. Entry points: `rover-sim generate --cad [--cad-filter] [--mujoco] --out DIR`,
`scripts/ml/generative_cad_eval.py`, and `viz.webexport.generated_fidelity` (CAD verdict, GLB and a
few MuJoCo drives for the generated designs in the web gallery).

## Where things live outside the package

| Path | Contents |
|---|---|
| `catalog/v1/`, `catalog/v2/` | Parts and flown-rover reconstructions. v2 adds the avionics, navigation and steering slots |
| `catalog/missions/` | One YAML per mission |
| `catalog/bodies/` | Mars, Moon, Europa, Titan, Earth: gravity, sunlight, atmosphere, temperatures, radiation, each cited |
| `catalog/routes/` | Cached DTM profiles of real rover traverses (Jezero, Gale) |
| `catalog/external/manifest.yaml` | Real-world datasets: URLs, sizes, checksums, licences |
| `runs/` | Run folders, corpus shards, trained models (gitignored); `runs/summaries/` holds the tracked result files |
| `scripts/` | Experiments, evaluations, benchmarks and exports; see [`scripts/README.md`](../scripts/README.md) |
| `web/` | Vite + React + three.js app with three hash-routed views: Home (`components/Home.tsx`; subsections Results, Parts catalog), Mission (`MissionView.tsx`, `RunPlayer.tsx`, `StudioDrive3D.tsx`; subsections Design gallery, Repair cases) and Logs (`Logs.tsx`; subsection Experiment runs). Data access in `src/runs.ts`: the server when running, else `public/data/runs_snapshot/`. See [`learning/mission_runs.md`](learning/mission_runs.md) |

## Extension points

### Add a mission

1. Copy a mission in `catalog/missions/` to `<id>_v1.yaml` and edit it. `Mission` (in `catalog/mission.py`)
   validates every field and rejects unknown keys.
2. Set `body_ref: <body>` to inherit gravity, sunlight, atmosphere, temperatures and radiation from
   `catalog/bodies/`. Opt into physics with `drive_model: terramechanics`, `physics: v2`, an
   `environment_preset` and hazard fields. Use `terrain.route: <id>` to drive a cached real route.
3. Nothing else needs registering. Scripts that take `--missions all` and the web export
   (`viz.webexport`) find missions by globbing the folder. Add a test that the flown rovers behave
   as expected on it.

Never edit a mission that has published results; add `_v2` instead, so old numbers stay reproducible.

### Add a part slot

Follow how catalog v2 added `avionics`, `navigation` and `steering` (`catalog/parts.py`):

1. Define the part model (a `PartBase` subclass with SI fields; `source` cites the spec, `estimated`
   and `notes` flag guesses), and add it to the
   `Part` union.
2. Append the slot to `SLOTS` and `NEW_SLOTS`. Appending keeps existing encodings in order, and
   `NEW_SLOTS` gives catalogs without the slot a neutral `<slot>_none` part, so old designs keep
   their hash.
3. Add cited parts and the flown-rover choices to a new catalog version (`catalog/v3/`).
4. Use the new attributes in `geometry.layout` (mass and position), `catalog.compat` (rules) and
   `sim.physics` (effects), behind a mission opt-in.
5. Everything keyed on `SLOTS` picks the slot up automatically: `DesignEncoder`, the GNN graph
   (`N_NODES = len(SLOTS)`), the CVAE's per-slot heads, the GA and `datagen`. Rebuild the corpus and
   retrain: the surrogate's input width changes, and `DesignGenerator.load` refuses a model trained
   on another catalog version.

### Add a simulator tier

A tier is a function that takes a design, the catalog, the mission and a terrain, and returns a
verdict that can be compared with the fast simulator's. `fidelity.verify.mujoco_verify` (worst-feature
checks) and `fidelity.mujoco_rover.drive_route` (a CAD rover driving a route section) are the two
existing ones.

1. Put the tier in `fidelity/<name>.py`, importing its heavy dependency inside functions so the rest
   of the package does not need it.
2. Return a dataclass with a boolean pass and a `to_json()`, like `FidelityCheck` or `DriveResult`.
3. To use it inside search, call it from `fidelity.multifidelity._drive` (or a sibling). The loop's
   `FidelityCorrection` learns P(pass | features) from its verdicts, and `select_robust` uses that
   to re-rank fast-simulator winners.
4. Validate it against the fast tier on shared sections, as `scripts/physics/validate_physics.py --drives`
   does, and report agreement and where they differ.
