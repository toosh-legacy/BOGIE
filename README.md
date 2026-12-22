# BOGIE

[![CI](https://github.com/toosh-legacy/BOGIE/actions/workflows/ci.yml/badge.svg)](https://github.com/toosh-legacy/BOGIE/actions/workflows/ci.yml)
[![Pages](https://github.com/toosh-legacy/BOGIE/actions/workflows/pages.yml/badge.svg)](https://github.com/toosh-legacy/BOGIE/actions/workflows/pages.yml)

**An open rover-design loop that checks its own optimism.**

**Live demo: [toosh-legacy.github.io/BOGIE](https://toosh-legacy.github.io/BOGIE/)**, the web app in read-only mode: browse missions, results and the parts catalog, and replay saved surrogate-vs-critic runs with their MuJoCo drives in 3D. Starting new runs needs a local clone (see [Web app](#web-app)).

<!-- TODO(demo video): add the recorded walkthrough here, e.g. a linked thumbnail:
[![BOGIE demo video](docs/img/demo_thumb.png)](https://VIDEO_URL) -->

BOGIE builds planetary rovers from a catalog of real flown parts and drives them across 14 missions on Mars, the Moon, Europa, Titan and Earth. Two of the Mars missions follow Perseverance's and Curiosity's real routes over HiRISE elevation models. The physics covers soil, weather and wear. On top of that it trains neural surrogates of the simulator, generates and searches thousands of designs, and re-checks winners with CAD-built rovers in MuJoCo. It also answers the question most surrogate pipelines skip: *is the search finding better rovers, or just fooling its own model?*

![Seven flown rovers reconstructed from catalog parts](docs/img/flown_rovers.png)

- **Real parts.** Catalog v2 has 96 parts in 13 slots, including avionics, navigation and steering. Seven flown rovers are rebuilt from cited specs to their published masses: Perseverance, Curiosity, MER, Sojourner, Lunokhod 1, Yutu-2 and Pragyan. Synthetic variants interpolate between them.
- **Physics with stated limits:**
  - Bekker–Wong terramechanics (wheel–soil model) with six soils.
  - Physics v2 (opt-in per mission): suspension load sharing, grouser thrust, slip–sinkage, steering costs, stop-and-look autonomy with rock avoidance, one-wheel rock strikes and dynamic tipping.
  - Dust storms and dust on solar panels; RTG decay, battery fade, and wheel and motor wear.
  - Thermal survival, radiation dose, comms loss and motor failure; 12 outcome modes.
- **Higher-fidelity tiers:**
  - OpenCascade CAD of every design (build123d), with fit checks and STEP/STL/GLB export.
  - The CAD becomes an articulated MuJoCo rover that drives the hardest section of its own route.
  - A multi-fidelity loop: screen in the fast simulator, rank with the surrogate, verify in MuJoCo, and learn where the fast physics is too generous.
- **Learned models:**
  - A PyTorch MLP ensemble and a graph network over the parts-assembly graph, which handles parts it never saw.
  - Conformal prediction turns the ensembles' spread into intervals with a coverage guarantee.
  - A mission-conditioned VAE proposes designs; latent-space search and few-shot fine-tuning extend it to new missions. The simulator verifies every design before it is returned (`rover-sim generate`).
- **Search and repair:** a genetic algorithm over part combinations, BoTorch for the continuous settings, an experience log with warm starts and active learning, and diagnose-and-repair of failed designs.
- **Training corpus:** 659,988 simulations across 14 missions (corpus c2), chosen by space-filling, uncertainty, boundary and failure-targeted sampling.
- **JAX physics:** the same physics as the NumPy simulator, compiled with jit/vmap and differentiable with autodiff; 19–43× faster on CPU. PyTorch runs on CUDA/ROCm, Apple MPS or DirectML (any DirectX 12 GPU, including AMD integrated graphics).
- **Viewer:** SVG engineering schematics and a Vite + React + three.js app with route strips, a 3D drive-along over rocks, CAD models, a MuJoCo drive and a results page.

## The loop

```
 parts catalog ──► design (13 slots + 2 knobs) ──► compatibility rules ──► schematic (SVG) · CAD (B-rep)
                                                       │                                      │
                                                       ▼                                      ▼
                     mission simulator  ◄── terramechanics · weather · ageing · stability   MuJoCo drive
                            │                                                              (verify tier)
           ┌──── experience log (SQLite) ◄──┤                                                  ▲
           ▼                                ▼                                                  │
   credit stats / warm start      surrogates (MLP ensemble, graph network) + conformal ────────┤
                                            │              generative CVAE proposals           │
                          genetic search ◄──┴──► top designs re-simulated ─────────────────────┘
                                            │
                     failed? ── diagnose ──► minimal repair ──► re-simulate
```

The module map and data flow are in [docs/architecture.md](docs/architecture.md).

## Quickstart

Needs Python 3.11+ (tested on 3.11 and 3.13) and, for the web app, Node 20.19+ or 22.12+.

```bash
git clone https://github.com/toosh-legacy/BOGIE.git && cd BOGIE
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[ml,dev]"                              # extras: [bo] BoTorch, [physics] MuJoCo, [cad] OpenCascade, [jax] JAX
pytest                                                  # ~2 min on a laptop CPU; tests for extras you skipped are skipped
python scripts/demo.py                                  # gallery + repair + A-vs-B, ~30 s
```

On Linux, plain `pip` pulls the CUDA build of PyTorch (several GB). Add
`--extra-index-url https://download.pytorch.org/whl/cpu` for the CPU build, as CI does. Everything
CI runs: `pip install -e ".[ml,bo,physics,cad,jax,dev]"`, then `ruff check .`, `ruff format --check .`
and `pytest` ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

```bash
rover-sim catalog                                       # parts and flown-rover reconstructions
rover-sim simulate --mission mars_global_storm_v1       # every flown rover through a global dust storm
rover-sim search --mission mars_jezero_delta_v1 --seed 0
rover-sim repair --crippled                             # diagnose + repair demo, writes an HTML gallery
rover-sim generate --mission europa_ice_v1 --guided     # CVAE proposals, simulator-verified (needs a trained model)
rover-sim generate --mission mars_jezero_real_v1 --guided --cad --mujoco --out runs/gen   # + CAD checks, MuJoCo drive, STEP/GLB
rover-sim simulate --log runs/experience.sqlite && rover-sim report
```

### Web app

Three views: **Home** (what BOGIE does, headline results, the parts catalog) → **Mission** (opens on
the mission's best saved run, playing its best design; pick another mission or run a new
simulation) → **Logs** (every saved run, filterable).

A run starts from a seeded random design. Each iteration, two proposers suggest one to three
changes each: the **surrogate** (a trained network; a beam search over combinations of part swaps
ranked by the 90% conformal lower bound, calibrated on three-seed scores) and the **critic**
(diagnoses where and why the rover fails and swaps a suspect part, or a coupled pair such as battery
+ power when the run stalls). Both
rovers are simulated on three terrain seeds; the better one is kept if it improves the score. Up
to 10 iterations, or until neither proposer improves a rover that finishes every seed. Any
simulated design plays start to end on a mission strip (elevation, terrain classes, rocks, battery)
for each of the three seeds, with its MuJoCo drive of the route's hardest 20 m playing in 3D when
the rover reaches that window. A failure pauses on a callout that says what failed, where and
when, why (the numbers against their limits), which parts are responsible and what the next
iteration changed; "compare" overlays the previous design. Runs are
saved to SQLite (`runs/studio.sqlite`). Logs filter by mission, by the terrain the rover failed on
(soft sand, rock field, steep slope, cross-slope, crater rim, shadow, ice...) and by part used or
not used, and show the surrogate-vs-critic win rate. The mission's design gallery and the repair
cases sit under the Mission view; the A/B experiment runs under Logs.

```bash
cd web && npm ci && npm run dev     # read-only: the static data and saved runs are committed
rover-sim serve                     # optional, from the repo root: 127.0.0.1:8765 only; enables "Run simulation" and saves runs
```

Without the server the site is read-only: it plays the runs in `web/public/data/runs_snapshot/`
(this is what the [live demo](https://toosh-legacy.github.io/BOGIE/) serves). The server answers
only pages served from localhost, so live runs need a local clone. To regenerate the static data
and the saved runs: `python scripts/web/export_web.py && python scripts/web/seed_runs.py` (the seeded
runs need `[ml,physics,cad]`). See [`docs/learning/mission_runs.md`](docs/learning/mission_runs.md).

End-to-end tests (Playwright, against the production build):

```bash
cd web && npm run build && npx playwright install chromium
npm run e2e:offline                 # read-only site, no Python needed (CI runs this)
npm run e2e                         # also the live project: starts rover-sim serve on a copy of runs/studio.sqlite
```

## Missions

Missions are YAML files in `catalog/missions/`. New physics is opt-in per mission, so older missions stay bit-identical. A mission names a body (`catalog/bodies/*.yaml`) and inherits its gravity, sunlight, atmosphere, temperatures and radiation unless it overrides them.

| Mission | What makes it hard | Flown rovers that finish (terrain seed 0) |
|---|---|---|
| `mars_rocky_v1` | 2 km of rocks and slopes; simple traction model | Perseverance, Curiosity, Yutu-2 |
| `mars_sandy_v1` | 3 km of sandy plains; held out in the self-learning tests | Perseverance, Curiosity, Yutu-2 |
| `mars_jezero_delta_v1` | 5 km; Bekker–Wong soil with drift-sand patches; nominal weather and wear | Perseverance, Curiosity, MER, Yutu-2 |
| `mars_jezero_real_v1` | Perseverance's real route over a HiRISE elevation model, 3 km; physics v2 | Perseverance, Curiosity, Yutu-2 |
| `mars_gale_real_v1` | Curiosity's real route up lower Mount Sharp, 3 km; physics v2 | Perseverance, Curiosity |
| `mars_steep_traverse_v1` | 1.5 km contour drive on a crater wall, where tip-over happens; physics v2 | Perseverance, Curiosity, MER, Yutu-2 |
| `mars_dust_season_v1` | 4 km of sandy plains during storm season; arrays gather dust | Perseverance, Curiosity |
| `mars_global_storm_v1` | 4 km through a 2018-style global storm (optical depth up to 10.8, as Opportunity measured) | Perseverance, Curiosity (RTG); every solar rover dies |
| `mars_long_haul_v1` | 15 km over sharp rock; wheel wear, aging RTG, battery fade | Curiosity |
| `lunar_daylight_v1` | 1.5 km lunar daytime traverse | all seven |
| `lunar_south_pole_v1` | 5 km; grazing sun, shadowed crossings, crater-saturated highlands, motor failures; physics v2 | Perseverance, Curiosity |
| `europa_ice_v1` | 500 m on cryogenic ice; no usable sunlight, ice blocks, high radiation dose; physics v2 | Perseverance |
| `titan_dunes_v1` | 1.35 m/s² gravity, thick cold atmosphere, organic sand dunes, minimum radio rate | none |
| `earth_atacama_analog_v1` | Earth-analog field test: hot afternoons, rock fields, overheating | none |

Finishers are read from the web export (`web/public/data/missions/<id>/gallery.json`, catalog v2). On the tough missions, 2–30% of random designs survive all three terrain seeds (`generative_eval_c2.json`). A design has to get soil, power, thermal and wear right at the same time.

## Results

Every number below comes from a file in `runs/summaries/`. Sections 1–4 were measured on catalog v1 (10 slots) before phase 10 and are kept as published. Sections 6, 7, 10 and 11 use catalog v2 and corpus c2. Sections 5 and 8 are benchmarks.

### 1. Trusting the surrogate is a mirage, and sometimes a collapse (catalog v1)

**Full-extent run:** 5 missions × 4 budgets × 10 seeds = 200 matched A/B pairs, with every winner re-checked in MuJoCo (`scripts/experiments/full_run.py`, `full_run_report.json`).

Both runs get the same simulator budget:
- **Run A** trains the surrogate once and lets the search exploit it.
- **Run B** validates candidates in the simulator every round, retrains, and penalises ensemble disagreement.

| Budget (sims) | B better calibrated | Optimism gap A → B | Winner success A / B | Runs where A's winners collapsed |
|---|---|---|---|---|
| 104 | 48 / 50 | 0.098 → 0.018 | 95.3% / 99.5% | 4 |
| 166 | 45 / 50 | 0.072 → 0.022 | 98.0% / 99.0% | 1 |
| 286 | 38 / 50 | 0.058 → 0.039 | 100% / 99.0% | 0 |
| 566 | 37 / 50 | 0.069 → 0.044 | 98.4% / 99.9% | 1 |

Overall, the closed loop was better calibrated in 168 of 200 runs. In 6 runs the naive search's "winners" collapsed in the simulator: in one Jezero run 0 of 16 finished, and in one rocky run 1 of 16 did. In every one of those 6 runs, the closed loop's winners all finished. MuJoCo passed 98–100% of the winners from both runs, so the failures come from the surrogate, not from the fast physics being too generous.

![Optimism gap vs budget, all missions](docs/img/full_run_gap_vs_budget.png)

The first 3-seed sweep (`sweep.json`) showed the same pattern at 166 sims (gap 0.093 for A against 0.013 for B on the rocky mission) and no consistent winner at 566 sims, where 550 random training designs make the surrogate good enough ([BLOCKERS.md](BLOCKERS.md)).

### 2. Experience transfers, modestly (catalog v1)

On a held-out sandy terrain, a search seeded with part statistics learned on rocky terrain started from a mean score of 0.67, versus 0.53 from random designs, on all 5 seeds. The final best was the same (`transfer.json`).

![Warm vs cold start](docs/img/transfer_curve.png)

### 3. Failures get diagnosed and repaired, and every repair is verified (catalog v1)

A Perseverance fitted with Sojourner's battery dies of `ENERGY_DEATH`. The repair loop identifies storage as the problem and reaches mission success in 2 simulations. Across 114 random failed designs, 101 were repaired, using 2.7 simulations on average (`repair.json`).

![Before and after repairs](docs/img/repairs.png)

### 4. A graph network generalizes to parts it has never seen (catalog v1)

The one-hot MLP cannot represent a new part. The graph network reads each part's attributes and passes messages along mechanical and electrical connections. Mean absolute error on the predicted score (`gnn_vs_mlp.json`):

| | MLP | Graph network |
|---|---|---|
| Rocky, designs with unseen parts | 0.184 | **0.073** |
| Jezero, designs with unseen parts | 0.162 | **0.072** |
| Random split (both missions) | 0.12–0.13 | **0.07–0.08** |

![GNN vs MLP](docs/img/gnn_vs_mlp.png)

Caveats: single seed, and the held-out parts interpolate between known parts. See `docs/learning/gnn.md`.

### 5. JAX: fast and differentiable physics

On CPU, 10,000 designs × 1,000 segments took 0.08 s in JAX against 1.6 s in NumPy on the simple drive model (19×). On the soil model it was 2.8 s against 119 s (43×), matching NumPy to 1e-15 (`bench_accel.json`).

`jax.grad` gives design sensitivities directly. On Jezero, Perseverance's drive energy is most sensitive to wheel diameter (elasticity −0.53). Gradients are checked against finite differences (`scripts/bench/bench_accel.py`). `notebooks/bogie_gpu_colab.ipynb` runs the NVIDIA GPU path.

### 6. A generative model proposes designs that survive (corpus c2)

A conditional VAE trained on 204,282 corpus rows proposes designs for a named mission. The table gives robust success: the share of 200 simulated designs that finish on all 3 terrain seeds, mean of 3 repeats (`generative_eval_c2.json`).

| Mission | Random | Random + surrogate ranking | cVAE | cVAE + surrogate ranking | GA |
|---|---|---|---|---|---|
| Mars Jezero delta | 0.13 | 0.61 | 0.53 | **0.88** | 0.22 |
| Mars global storm | 0.30 | 0.95 | 0.73 | **1.00** | 0.64 |
| Europa ice | 0.14 | 0.72 | 0.59 | **0.97** | 0.39 |
| Lunar south pole | 0.02 | 0.22 | 0.30 | **0.63** | 0.14 |
| Titan dunes (held out of training) | 0.24 | 0.45 | 0.35 | 0.43 | **0.59** |

![Generative design evaluation](runs/summaries/generative_eval_c2.png)

- **Validity:** 79–92% of raw cVAE samples pass every compatibility rule, against 5–7% of random designs.
- **Conditioning works:** asked for failures, the model's robust success drops to 0.01–0.17.
- **The cVAE adds over ranking alone:** cVAE + ranking beats random + ranking on all 4 trained missions, most clearly on the lunar south pole (0.22 → 0.63).
- **Where it fails:** on a mission it never trained on, the simulator-driven GA still wins.

The upgrades were measured on corpus c1 (`generative_eval.json`, `upgrades`). Latent-space search raised Jezero robust success from 0.85 to 0.95. On held-out Titan it reached 0.77 against the GA's 0.58. Fine-tuning on 50 simulated designs reached 0.74 on Titan and 0.53 on the held-out Atacama analog, where the GA got 0.09. Latent search alone found nothing on Atacama (0.00). See `docs/learning/generative.md`.

### 7. More data beats cleverer data, but cleverer data finds the boundary (corpus c2)

Corpus c2 (`scripts/data/build_corpus.py`, `docs/data_corpus.md`) holds 659,988 simulations: 14 missions, 3 terrain seeds per design, all 12 outcome modes. MLP tested on 42,000 fresh designs and on 5,769 near the success/failure boundary (`corpus_value_c2.json`):

| MLP trained on | Error, typical designs | Error, near the boundary | Boundary AUC |
|---|---|---|---|
| 5k uniform designs | 0.121 | 0.175 | 0.61 |
| 5k smart-sampled designs | 0.147 | 0.158 | 0.62 |
| full corpus (175,851 rows) | **0.067** | **0.114** | **0.82** |

![Corpus value](runs/summaries/corpus_value_c2.png)

At equal size, smart sampling trades typical-case accuracy for boundary accuracy; volume is the bigger lever. The graph network on Jezero reaches 0.041 typical and 0.044 boundary error with the full corpus.

### 8. Training on a laptop's integrated GPU

DirectML runs the PyTorch models on an AMD Radeon 860M (integrated). Surrogate training on 20k rows, against 16 CPU cores (`bench_gpu.json`):

| Model | CPU | Radeon 860M |
|---|---|---|
| Default (128 wide, batch 128) | 37 s | 327 s |
| Wide (512 × 4, batch 1024) | 59 s | 56 s |
| Large (1024 × 4, batch 4096) | 185 s | **67 s** |

Per-step overhead swamps small models, so DirectML is opt-in (`BOGIE_DEVICE=dml`, in a separate venv because `torch-directml` pins torch 2.4.1). It pays off only for large models. JAX has no AMD-on-Windows backend and stays on CPU.

### 9. The fast physics, checked against MuJoCo

![Analytic vs MuJoCo](docs/img/physics_validation.png)

- **Static limits** (`physics_validation.json`, `rovers`): the tip-over angle agrees with MuJoCo within 4%, and MuJoCo's steepest climbable ramp sits 2–14% below the analytic limit (it has no rolling resistance and its contacts creep). The classic "a rocker-bogie climbs one wheel diameter" rule was 44–67% optimistic. MuJoCo has no grousers, so its figure is a lower bound; the realistic missions use 0.75× wheel diameter.
- **Route drives** (`route_drives`): CAD-built articulated rovers drove 63 route sections. The fast simulator and MuJoCo agree on pass/fail 78% of the time. Where both pass, MuJoCo's tractive energy is a median 0.68× the fast simulator's (IQR 0.54–0.86), because MuJoCo has no sinkage.

![A CAD-built rover driving a route section in MuJoCo](docs/img/mujoco_drive.gif)

### 10. Calibrated uncertainty (corpus c2)

The ensemble's spread is a heuristic. Split conformal prediction turns it into intervals with a finite-sample coverage guarantee (`calibration_c2.json`, 24,000 test rows over 12 training missions, target 95%):

| Interval | Coverage | Mean width |
|---|---|---|
| Ensemble mean ± 2σ | 55.8% | 0.252 |
| Split conformal | 94.9% | 0.671 |
| Normalized conformal (scaled by σ) | 95.4% | 0.565 |
| Mondrian (one quantile per mission) | 95.3% | 0.556 |

![Calibration](runs/summaries/calibration_c2.png)

Split conformal ranges from 88% to 98% across missions; Mondrian holds 93–97% in every one. The guarantee needs exchangeable data: on the two missions held out of training (Titan, Atacama), coverage drops to 62–80%. Temperature scaling left the MLP's failure-mode probabilities unchanged (T = 1.00, ECE 0.012), because they were already calibrated. See `docs/learning/calibration.md`.

### 11. Multi-fidelity search: MuJoCo inside the loop

Both arms share the same fast-simulator screen; the multi-fidelity arm also drives candidates in MuJoCo and learns a correction (`multifidelity.json`, 2 missions × 3 seeds, 3 picks per run):

| | Fast-sim-only loop | Multi-fidelity loop |
|---|---|---|
| Picks passing held-out MuJoCo drives | 94.4% | **100%** |
| Mean fast-sim score of the picks | 0.959 | 0.956 |
| Mean fast-sim score on held-out seeds | 0.744 | 0.764 |
| Extra cost per run | — | 3.3 MuJoCo drives, 26 s |

![Multi-fidelity](runs/summaries/multifidelity.png)

3 of the baseline's 18 picks failed in MuJoCo; the multi-fidelity loop swapped them for designs with almost the same fast-sim score. See `docs/learning/cad_physics.md`.

### 12. Generated designs, built in CAD and driven in MuJoCo

Each generated design now goes through every tier: the fast simulator on 3 seeds, an OpenCascade B-rep with go/no-go checks (wheel and moving-part collisions, ground contact, suspension swing, mass properties), a MuJoCo drive over the route's hardest 12 m window, then STEP/GLB export (`generative_cad.json`; Jezero real route, steep traverse, lunar south pole; 40 designs per arm and mission; at most 15 drives per arm and mission):

| | Random valid designs | cVAE + surrogate ranking | + CAD filter |
|---|---|---|---|
| Fast sim: robust success | 7.5% | 85.0% | 85.0% |
| CAD feasible | 84.2% | 99.2% | 100% |
| Fast-sim successes failing CAD | 2 / 9 | 1 / 102 | 0 / 102 |
| MuJoCo pass, hardest window | 5 / 7 | 34 / 45 | 34 / 45 |
| End-to-end survival | 4.2% | 61.0% | 61.4% |

![Generate, CAD, MuJoCo](runs/summaries/generative_cad.png)

The cVAE almost always proposes buildable layouts, so the CAD filter costs about one check per design and changes little. MuJoCo is the tier that removes designs: 11 of 45 guided designs that passed the fast simulator and CAD high-centred or tipped. The web gallery's generated designs now carry their CAD verdict, a 3D CAD model and, for three per mission, a MuJoCo drive. See `docs/learning/cad_physics.md`.

## Physics models and where they stop

| Model | Implementation | Not modelled |
|---|---|---|
| Wheel–soil | Bekker pressure–sinkage, compaction and bulldozing resistance, Mohr–Coulomb + Janosi–Hanamoto thrust, slip solved for the required pull; v2 adds slip–sinkage and grouser thrust (`sim/terramechanics.py`) | Multipass, flexible wheels |
| Soils | Mars regolith, drift sand, duricrust, lunar regolith, dry sand, bedrock, each cited; temperature-dependent ice friction | Drift sand is calibrated to flown-rover behaviour (see its citation) |
| Terrain | Seeded AR(1) slopes, Golombek–Rapp rock fields, ripples, crater rims, heading changes; real routes from HiRISE DTMs (`sim/terrain.py`) | Rock shapes; terrain beyond the route corridor |
| Weather | Seasonal optical depth, regional and global storms, array dust deposition and cleaning, storm temperature effects (`sim/environment.py`) | Wind loads, storm-driven sand transport |
| Ageing | Pu-238 decay + thermocouple loss, Li-ion fade per cycle, pressure-scaled wheel wear, motor wear and seeded hard motor failure | Thermal-cycling fatigue |
| Radiation | Body dose rate × shielding from chassis areal density; avionics dose tolerance | Cosmic-ray secondaries; the Europa rate is order-of-magnitude |
| Energy and thermal | Closed-form solar over the sol, exact battery ledger, single-node thermal balance, terrain shadow, convection multiplier, avionics temperature limits | Multi-node thermal, crater shadow geometry |
| Stability | Static roll/pitch tip margins; v2 adds one-side rock lift and dynamic tipping from speed over bumps | Full multibody dynamics (the MuJoCo tier covers route sections) |
| Navigation | Pre-planned route; v2 adds stop-and-look autonomy with rock avoidance, switchbacks and steering costs | Global path planning, localization error |

A design that wins here can still lose on Mars. The point of BOGIE is the *loop*, which works with any simulator you trust more.

## Repo map

| Path | What |
|---|---|
| `src/rover_sim/catalog/` | Parts, designs, compatibility rules, missions, bodies, synthetic variants |
| `src/rover_sim/sim/` | Terrain, terramechanics, environment, vectorized physics, mission simulator, JAX port |
| `src/rover_sim/geometry/` | Layout and centre of mass, SVG schematics, OpenCascade CAD |
| `src/rover_sim/fidelity/` | MuJoCo cross-checks, CAD-built route drives, multi-fidelity loop |
| `src/rover_sim/ml/` | Datasets, MLP and graph surrogates, conformal calibration, generative CVAE, device selection |
| `src/rover_sim/search/` | Genetic search, BoTorch knobs, Run A / Run B, warm start, repair, LLM critic |
| `src/rover_sim/data/` | Corpus builder, experience log, real-data importers, run folders |
| `src/rover_sim/viz/` | Figures, galleries, web export |
| `src/rover_sim/cli.py` | The `rover-sim` command |
| `catalog/` | Parts (cited, estimates flagged), flown-rover reconstructions, missions, bodies, real routes, external-data manifest |
| `scripts/` | Experiments, evaluations, benchmarks and exports, grouped by purpose ([scripts/README.md](scripts/README.md)) |
| `docs/` | Architecture, status, learning guides, provenance, hazards ([docs/README.md](docs/README.md)) |
| `runs/summaries/` | Every tracked result file quoted in this README |
| `notebooks/` | GPU (Colab) notebook |
| `web/` | Vite + React + three.js viewer |
| `BLOCKERS.md` | Negative results and open problems |

Old flat imports such as `rover_sim.parts` still work, with a deprecation warning, so older pickles and notebooks load.

## Reproducing the numbers

Every run writes `runs/<timestamp>-<kind>-<hash>/` with its config, git commit, catalog version and seed. Summaries are in `runs/summaries/`.

```bash
python scripts/experiments/full_run.py && python scripts/experiments/full_run_report.py   # result 1
python scripts/experiments/transfer.py                    # result 2
python scripts/experiments/repair_demo.py                 # result 3
python scripts/ml/gnn_vs_mlp.py                           # result 4
python scripts/bench/bench_accel.py                       # result 5
python scripts/data/build_corpus.py build --size 220000 --missions all --seeds 3 --workers 12 --version c2 && \
python scripts/data/build_corpus.py value --version c2    # result 7 (corpus is ~45 min on 12 cores)
python scripts/ml/generative_eval.py --corpus c2          # result 6
python scripts/physics/validate_physics.py --static --drives   # result 9 (needs [physics,cad])
python scripts/ml/calibration_eval.py --corpus c2         # result 10
python scripts/physics/multifidelity_run.py               # result 11 (needs [physics,cad])
python scripts/ml/generative_cad_eval.py                  # result 12 (needs [ml,physics,cad], ~12 min)
```

## Roadmap

- Calibrated uncertainty on unseen missions: coverage falls to 62–80% there; few-shot re-calibration is the next step.
- Validate terramechanics against published single-wheel test data (slip–sinkage and grousers are modelled but not yet fitted).
- Legged, tracked and hopping locomotion; Titan weather; localization failures.
- A GPU-scale corpus via `notebooks/bogie_gpu_colab.ipynb`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The rules are: test first, cite physical numbers, keep runs seeded, keep new physics opt-in, and log negative results.

## License

No license is granted: all rights are reserved by the author. The code is public to read.
