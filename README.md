# BOGIE

**An open rover-design loop that checks its own optimism.**

BOGIE builds planetary rovers from a catalog of real flown parts and drives them across procedurally generated Mars terrain. The physics covers soil, weather and wear. On top of that it trains a neural surrogate of the simulator and searches thousands of designs. It also answers the question most surrogate pipelines skip: *is the search finding better rovers, or just fooling its own model?*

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
- **Engineering drawings:** SVG side and top schematics, plus a web viewer that draws each rover's traverse up to where it stopped.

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
pip install -e ".[ml,dev]"                              # add [bo] for BoTorch, [physics] for MuJoCo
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
| `mars_global_storm_v1` | 4 km through a 2018-style global storm (optical depth tau ≈ 8 for ~45 sols) | Perseverance, Curiosity (RTG); every solar rover dies |
| `mars_long_haul_v1` | 15 km over sharp rock; wheel wear, aging RTG, battery fade | Perseverance, Curiosity |
| `lunar_daylight_v1`, `mars_sandy_v1` | Lunar daytime and held-out sandy terrain (self-learning tests) | — |

On the four tough missions, 11–51% of random valid designs succeed, and the failure modes vary. A design has to get soil, power, thermal and wear right at the same time.

## Results

### 1. Trusting the surrogate is a mirage when simulations are scarce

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

When simulations are scarce, the naive search lands where the model is overconfident, and the closed loop corrects it. With 566 random training designs the advantage disappears ([BLOCKERS.md](BLOCKERS.md)). In every run the winners still finished the mission; the cost of trusting the surrogate is score, not survival.

### 2. Experience transfers, modestly

On a held-out sandy terrain, a search seeded with part statistics learned on rocky terrain started from a mean score of 0.67, versus 0.53 from random designs, on all 5 seeds. The final best was the same.

![Warm vs cold start](docs/img/transfer_curve.png)

### 3. Failures get diagnosed and repaired, and every repair is verified

A Perseverance fitted with Sojourner's battery dies of `ENERGY_DEATH`. The repair loop identifies storage as the problem and reaches mission success in 2 simulations. Across 114 random failed designs, 101 were repaired, using 2.7 simulations on average.

![Before and after repairs](docs/img/repairs.png)

### 4. The fast physics, checked against MuJoCo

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
| Ageing | Pu-238 decay + thermocouple loss, Li-ion fade per cycle, pressure-scaled wheel wear, motor wear | Thermal cycling fatigue, radiation |
| Energy and thermal | Closed-form solar over the sol, exact battery ledger, single-node thermal balance | Multi-node thermal, shadowing |
| Stability | Static roll/pitch tip margins, rock-induced roll | Dynamic tipping |
| Path | Pre-planned route, slope capped at 16–20° (8° in sand) | Path planning, autonomy |

A design that wins here can still lose on Mars. The point of BOGIE is the *loop*, which works with any simulator you trust more.

## Repo map

| Path | What |
|---|---|
| `catalog/` | Parts (cited, estimates flagged), flown-rover reconstructions, missions |
| `src/rover_sim/` | parts · compat · geometry · schematic · terrain · terramechanics · environment · physics · simulator · surrogate · search · experiments · bo · experience · learning · fixing · llm · mujoco_check · cli |
| `scripts/` | demo, sweeps, transfer, repair, physics validation, web export |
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

- Slip–sinkage coupling and grouser geometry in terramechanics, and validation against published single-wheel test data.
- A MuJoCo rocker-bogie tuned to real step-climbing tests, then used as a high-fidelity tier in the loop.
- Multi-fidelity search that sends promising designs from the fast simulator to MuJoCo.
- Lunar polar and Earth-analog missions.
- A three.js 3D viewer driven by the same design vector.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The rules are: test first, cite physical numbers, keep runs seeded, and log negative results.

## License

Not yet chosen. Until a license is added, all rights are reserved by the author.
