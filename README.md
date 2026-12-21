# BOGIE

**An open rover-design loop that checks its own optimism.**

BOGIE builds planetary rovers from a catalog of real flown parts and drives them across procedurally generated terrain on Mars, the Moon, Europa, Titan and Earth. The physics covers soil, weather and wear. On top of that it trains a neural surrogate of the simulator and searches thousands of designs. It also answers the question most surrogate pipelines skip: *is the search finding better rovers, or just fooling its own model?*

![Seven flown rovers reconstructed from catalog parts](docs/img/flown_rovers.png)

- **Real parts.** Seven flown rovers are rebuilt from cited specs: Perseverance, Curiosity, MER, Sojourner, Lunokhod 1, Yutu-2 and Pragyan. Synthetic variants interpolate between them.
- **Physics with stated limits:**
  - Bekker–Wong terramechanics (wheel–soil model) with six soils.
  - Dust storms and dust settling on solar panels.
  - RTG decay, battery fade, and wear on wheels and motors.
  - Tip-over and thermal survival.
  - Cross-checked against MuJoCo, an independent rigid-body physics engine.
- **Surrogate + search:**
  - A PyTorch ensemble predicts the score, the margins and the failure mode, with uncertainty.
  - A genetic algorithm searches part combinations; BoTorch tunes the continuous settings.
- **Closed loop:** an experience log, warm starts, active learning, and automatic diagnose-and-repair of failed designs.
- **Generative design:** a mission-conditioned VAE proposes new rover designs (optionally with invented wheels); the simulator verifies every one before it is returned (`rover-sim generate`).
- **Graph network surrogate:** message passing over the parts-assembly graph, so it scores designs containing parts it never saw in training.
- **JAX physics:** the same physics as the NumPy simulator, compiled with jit/vmap and differentiable with autodiff. It is 19–43× faster on CPU. PyTorch models run on NVIDIA/AMD (CUDA/ROCm), Apple (MPS) or any DirectX 12 GPU via DirectML; a Colab notebook covers the NVIDIA path.
- **OpenCascade CAD:** B-rep solids of every design via build123d, exported as STEP, STL and GLB. Interference, clearance and mass-property checks catch parts that don't physically fit.
- **Beyond Mars:** a cited body catalog (gravity, sunlight, atmosphere, temperature, radiation) and opt-in hazards: overheating, radiation dose, comms loss and blackouts, motor failure, terrain shadow, thick-atmosphere cooling, ice and Titan soils.
- **Training corpus:** 660,000 simulations across 11 missions, chosen by space-filling, uncertainty, boundary and failure-targeted sampling. Importers turn real HiRISE/MOLA elevation and rover drive paths into routes.
- **Engineering drawings and three.js:** SVG side and top schematics, plus a web viewer with route strips and a 3D view. The 3D view can drive the rover along its route or show the CAD model.

## The loop

```
 parts catalog ──► design (10 slots + 2 knobs) ──► compatibility rules ──► schematic (SVG)
                                                       │
                                                       ▼
                     mission simulator  ◄── terramechanics · weather · ageing · stability
                            │                (cross-checked against MuJoCo)
           ┌──── experience log (SQLite) ◄──┤
           ▼                                ▼
   credit stats / warm start      surrogate ensemble (5 MLPs + uncertainty)
                                            │
                          genetic search ◄──┴──► top designs re-simulated
                                            │
                     failed? ── diagnose ──► minimal repair ──► re-simulate
```

## Quickstart

```bash
git clone https://github.com/toosh-legacy/BOGIE.git && cd BOGIE
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[ml,dev]"                              # extras: [bo] BoTorch, [physics] MuJoCo, [cad] OpenCascade, [jax] JAX
pytest                                                  # ~1 min on a laptop CPU
python scripts/demo.py                                  # gallery + repair + A-vs-B, ~30 s
```

```bash
rover-sim catalog                                       # parts and flown-rover reconstructions
rover-sim simulate --mission mars_global_storm_v1       # every flown rover through a global dust storm
rover-sim search --mission mars_jezero_delta_v1 --seed 0
rover-sim repair --crippled                             # diagnose + repair demo, writes an HTML gallery
rover-sim simulate --log runs/experience.sqlite && rover-sim report
```

Web viewer (gallery, traverse strips, runs, repairs, catalog):

```bash
python scripts/export_web.py && cd web && npm install && npm run dev
```

## Missions

Missions are YAML files in `catalog/missions/`. New physics is opt-in per mission, so older missions stay bit-identical.

| Mission | What makes it hard | Flown rovers that finish (seed 0) |
|---|---|---|
| `mars_rocky_v1` | 2 km of rocks and slopes; simple traction model | Perseverance, Curiosity, Yutu-2 |
| `mars_jezero_delta_v1` | 5 km; Bekker–Wong soil with drift-sand patches; nominal weather and wear | Perseverance, Curiosity, MER, Yutu-2 |
| `mars_dust_season_v1` | 4 km of sandy plains during storm season; arrays dust over | Perseverance, Curiosity |
| `mars_global_storm_v1` | 4 km through a 2018-style global storm (optical depth up to 10.8, as Opportunity measured) | Perseverance, Curiosity (RTG); every solar rover dies |
| `mars_long_haul_v1` | 15 km over sharp rock; wheel wear, aging RTG, battery fade | Perseverance, Curiosity |
| `lunar_south_pole_v1` | Low sun, shadowed route sections, polar regolith, motor failures | Curiosity |
| `europa_ice_v1` | No usable sunlight, water ice, high radiation dose | Perseverance, Curiosity |
| `titan_dunes_v1` | 1.35 m/s² gravity, thick cold atmosphere, organic sand dunes, minimum radio rate | none |
| `earth_atacama_analog_v1` | Earth-analog test site: hot days, rock fields; overheating is possible | none |
| `lunar_daylight_v1`, `mars_sandy_v1` | Lunar daytime and held-out sandy terrain (self-learning tests) | — |

Missions name a body (`catalog/bodies/*.yaml`) and inherit its gravity, sunlight, atmosphere, temperatures and radiation unless they override them.

On the tough missions, 11–51% of random valid designs succeed, and the failure modes vary. A design has to get soil, power, thermal and wear right at the same time.

## Results

### 1. Trusting the surrogate is a mirage, and sometimes a collapse

**Full-extent run:** 5 missions × 4 budgets × 10 seeds = 200 matched A/B pairs, with every winner re-checked in MuJoCo (`scripts/full_run.py`, `runs/summaries/full_run_report.json`).

| Budget (sims) | B better calibrated | Optimism gap A → B | Winner success A / B | Runs where A's winners collapsed |
|---|---|---|---|---|
| 104 | 48 / 50 | 0.098 → 0.018 | 95.3% / 99.5% | 4 |
| 166 | 45 / 50 | 0.072 → 0.022 | 98.0% / 99.0% | 1 |
| 286 | 38 / 50 | 0.058 → 0.039 | 100% / 99.0% | 0 |
| 566 | 37 / 50 | 0.069 → 0.044 | 98.4% / 99.9% | 1 |

Overall, the closed loop was better calibrated in 168 of 200 runs. In 6 runs the naive search's "winners" collapsed in the simulator:
- In one Jezero run, 0 of 16 winners finished.
- In one rocky run, 1 of 16 did.

In every one of those 6 runs, the closed loop's winners all finished. MuJoCo passed 98–100% of the winners from both runs, so the failures come from the surrogate, not from the fast physics being too generous.

![Optimism gap vs budget, all missions](docs/img/full_run_gap_vs_budget.png)

**First sweep (3 seeds):**

Both runs get the same simulator budget:
- **Run A** trains the surrogate once and lets the search exploit it.
- **Run B** validates candidates in the simulator every round, retrains, and penalises ensemble disagreement.

The table gives each run's search winners as surrogate-predicted score → simulated score, averaged over 3 seeds.

| Mission | Budget | Run A (naive) | Run B (closed loop) | B better calibrated |
|---|---|---|---|---|
| Rocky | 166 sims | 0.998 → **0.905** | 0.973 → **0.960** | 3 / 3 seeds |
| Jezero delta | 166 sims | 0.998 → **0.940** | 0.975 → **0.956** | 3 / 3 |
| Global storm | 166 sims | 0.997 → **0.901** | 0.968 → **0.961** | 3 / 3 |
| Rocky / Jezero / Storm | 566 sims | gap 0.05–0.06 | gap 0.05–0.06 | 4 / 9 |

![Predicted vs simulated score of search winners, 166 sims](docs/img/collapse_small_budget.png)

When simulations are scarce, the naive search lands where the model is overconfident, and the closed loop corrects it. With 566 random training designs the advantage disappears ([BLOCKERS.md](BLOCKERS.md)). At this 3-seed scale the naive winners always finished; the 200-pair run above found the collapses.

### 2. Experience transfers, modestly

On a held-out sandy terrain, a search seeded with part statistics learned on rocky terrain started from a mean score of 0.67, versus 0.53 from random designs, on all 5 seeds. The final best was the same.

![Warm vs cold start](docs/img/transfer_curve.png)

### 3. Failures get diagnosed and repaired, and every repair is verified

A Perseverance fitted with Sojourner's battery dies of `ENERGY_DEATH`. The repair loop identifies storage as the problem and reaches mission success in 2 simulations. Across 114 random failed designs, 101 were repaired, using 2.7 simulations on average.

![Before and after repairs](docs/img/repairs.png)

### 4. A graph network generalizes to parts it has never seen

The one-hot MLP cannot represent a new part. The graph network reads each part's attributes and passes messages along mechanical and electrical connections. The table gives mean absolute error on the predicted score.

| | MLP | Graph network |
|---|---|---|
| Rocky, designs with unseen parts | 0.184 | **0.073** |
| Jezero, designs with unseen parts | 0.162 | **0.072** |
| Random split (both missions) | 0.12–0.13 | **0.07–0.08** |

![GNN vs MLP](docs/img/gnn_vs_mlp.png)

Caveats: single seed, and the held-out parts interpolate between known parts. Neither ensemble's uncertainty is calibrated yet: 2σ coverage is 0.54–0.75 for the MLP and 0.71–0.81 for the graph network (target 0.95). See `docs/learning/gnn.md`.

### 5. JAX: fast and differentiable physics

On CPU, 10,000 designs × 1,000 segments took 0.08 s in JAX against 1.6 s in NumPy on the simple drive model (19×). On the soil model it was 2.8 s against 119 s (43×), with results matching NumPy to 1e-15.

`jax.grad` gives design sensitivities directly. On Jezero, Perseverance's drive energy is about twice as sensitive to wheel diameter (elasticity −0.53) as to drive speed (−0.34). Gradients are checked against finite differences (`scripts/bench_accel.py`). There is no NVIDIA GPU on the dev machine; `notebooks/bogie_gpu_colab.ipynb` runs the GPU path.

### 6. A generative model proposes designs that survive

A conditional VAE trained on 200k corpus designs proposes designs for a named mission. The table gives robust success: the share of 200 simulated designs that finish on all 3 terrain seeds, mean over 3 seeds.

| Mission | Random | cVAE | cVAE + surrogate ranking | GA |
|---|---|---|---|---|
| Mars Jezero delta | 0.11 | 0.56 | **0.88** | 0.10 |
| Mars global storm | 0.33 | 0.74 | **1.00** | 0.67 |
| Europa ice | 0.50 | 0.92 | **1.00** | 0.80 |
| Lunar south pole | 0.25 | 0.48 | **0.62** | 0.41 |
| Titan dunes (held out of training) | 0.23 | 0.31 | 0.25 | **0.56** |

![Generative design evaluation](docs/img/generative_eval.png)

- **Validity:** 77–89% of raw samples pass every compatibility rule, against 3–6% of random designs.
- **Conditioning works:** asked for failures, the model's robust success drops to 0.07–0.29.
- **Where it fails:** on a mission it never trained on, it barely beats random, and the simulator-driven GA wins.
- **Credit where due:** surrogate ranking of *random* designs matches cVAE + ranking on 3 of 4 trained missions; the cVAE's own gain is clearest on Jezero (0.51 → 0.88).

See `docs/learning/generative.md`.

### 7. More data beats cleverer data, but cleverer data finds the boundary

The corpus (`scripts/build_corpus.py`, `docs/data_corpus.md`) has 660,000 simulations: 11 missions, 3 terrain seeds per design, all 12 outcome modes except tip-over. Tested on fresh designs:

| MLP trained on | Error, typical designs | Error, near the success/failure boundary | Boundary AUC |
|---|---|---|---|
| 5k uniform designs | 0.114 | 0.159 | 0.63 |
| 5k smart-sampled designs | 0.136 | 0.155 | 0.66 |
| full corpus | **0.072** | **0.111** | **0.80** |

![Corpus value](docs/img/corpus_value.png)

At equal size, smart sampling trades typical-case accuracy for boundary accuracy. Volume is the bigger lever.

### 8. Training on a laptop's integrated GPU

DirectML runs the PyTorch models on an AMD Radeon 860M (integrated). Surrogate training on 20k rows, against 16 CPU cores (`scripts/bench_gpu.py`):

| Model | CPU | Radeon 860M |
|---|---|---|
| Default (128 wide, batch 128) | 37 s | 327 s |
| Wide (512 × 4, batch 1024) | 59 s | 56 s |
| Large (1024 × 4, batch 4096) | 185 s | **67 s** |

Per-step overhead swamps small models, so DirectML is opt-in (`BOGIE_DEVICE=dml`, in a separate venv because `torch-directml` pins torch 2.4.1). It pays off only for large models. JAX has no AMD-on-Windows backend and stays on CPU.

### 9. The fast physics, checked against MuJoCo

![Analytic vs MuJoCo](docs/img/physics_validation.png)

- **Tip-over angle:** within 4% of MuJoCo.
- **Ramp climbing:** within 10%.
- **Step climbing:** the classic "a rocker-bogie climbs one wheel diameter" rule was 44–67% optimistic. MuJoCo has no grousers, so it is a lower bound. The realistic missions use 0.75× wheel diameter.

## Physics models and where they stop

| Model | Implementation | Not modelled |
|---|---|---|
| Wheel–soil | Bekker pressure–sinkage, compaction and bulldozing resistance, Mohr–Coulomb + Janosi–Hanamoto thrust, slip solved for required pull (`terramechanics.py`) | Slip–sinkage coupling, multipass, flexible wheels |
| Soils | Mars regolith, drift sand, duricrust, lunar regolith, dry sand, bedrock, each with a citation | Drift sand calibrated to flown-rover behaviour (see its citation) |
| Weather | Seasonal optical depth, regional and global storms, array dust deposition and cleaning events, storm temperature effects (`environment.py`) | Wind loads, storm-driven sand transport |
| Ageing | Pu-238 decay + thermocouple loss, Li-ion fade per cycle, pressure-scaled wheel wear, motor wear and seeded hard motor failure | Thermal cycling fatigue |
| Radiation | Body dose rate × shielding from chassis areal density (fit to trapped electrons) | Cosmic-ray secondaries; Europa rate is order-of-magnitude |
| Energy and thermal | Closed-form solar over the sol, exact battery ledger, single-node thermal balance, terrain-shadow fraction, convection multiplier, hot-case overheat | Multi-node thermal, crater shadow geometry |
| Stability | Static roll/pitch tip margins, rock-induced roll | Dynamic tipping |
| Path | Pre-planned route, slope capped at 16–20° (8° in sand) | Path planning, autonomy |

A design that wins here can still lose on Mars. The point of BOGIE is the *loop*, which works with any simulator you trust more.

## Repo map

| Path | What |
|---|---|
| `catalog/` | Parts (cited, estimates flagged), flown-rover reconstructions, missions |
| `src/rover_sim/` | parts · compat · geometry · schematic · cad · bodies · terrain · terramechanics · environment · physics · jax_physics · simulator · fidelity · mujoco_check · surrogate · gnn · device · datagen · external_data · search · experiments · bo · experience · learning · fixing · llm · cli |
| `catalog/bodies/`, `catalog/external/` | Planetary bodies; manifest of real-world datasets (downloads need `--yes`) |
| `notebooks/` | GPU (Colab) notebook |
| `docs/exploration_hazards.md` | Everything that can stop a rover, what BOGIE models, how the simulation works |
| `docs/data_provenance.md` | Every physical number: source, verified / corrected / estimated |
| `scripts/` | demo, sweeps, full run, corpus build, benchmarks, CAD export, external data fetch, transfer, repair, physics validation, web export |
| `docs/learning/` | Per-phase guides: concepts, decisions, where each part breaks |
| `web/` | Vite + React viewer |
| `BLOCKERS.md` | Negative results and open problems |

## Reproducing the numbers

Every run writes `runs/<timestamp>-<kind>-<hash>/` with its config, git commit, catalog version and seed. Summaries are in `runs/summaries/`.

```bash
python scripts/sweep.py [mission_id]     # A vs B, 2 budgets x 3 seeds
python scripts/headline_figure.py        # pooled collapse plots
python scripts/transfer.py               # warm vs cold start on held-out terrain
python scripts/repair_demo.py            # repair statistics
python scripts/validate_physics.py       # MuJoCo cross-check (needs [physics])
```

## Roadmap

- Real routes: download the HiRISE elevation models and drive Perseverance's and Curiosity's actual paths (importers and parsers are done; `scripts/fetch_external.py`).
- Generative model: latent-space optimisation with the surrogate, and generalisation to unseen missions (currently weak).
- Calibrated uncertainty (conformal prediction); both ensembles currently under-cover.
- Use the MuJoCo tier inside search (multi-fidelity), not only as a re-check of winners.
- Legged, tracked and hopping locomotion; Titan weather; localization failures.
- Slip–sinkage coupling and grouser geometry, validated against published single-wheel test data.
- A GPU-scale corpus via `notebooks/bogie_gpu_colab.ipynb`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The rules are: test first, cite physical numbers, keep runs seeded, and log negative results.

## License

Not yet chosen. Until a license is added, all rights are reserved by the author.
