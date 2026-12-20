# BOGIE

**A rover design loop that checks its own optimism.** BOGIE assembles planetary rovers from a catalog of real flown parts, simulates each one driving a Mars traverse, learns a fast neural surrogate of that simulator, and searches thousands of designs. It also asks the question most surrogate pipelines skip: *is the search winning, or is it fooling its own model?*

![Seven flown rovers reconstructed from catalog parts](docs/img/flown_rovers.png)

## The loop

```
 parts catalog ──► design (10 slots + 2 knobs) ──► compatibility rules ──► schematic (SVG)
  (7 flown rovers,                                       │
   + synthetic variants)                                 ▼
                                          physics mission simulator  ◄── ground truth
                                          (terrain, drive, energy, thermal, tip-over)
                                                         │
             ┌─────────── experience log (SQLite) ◄──────┤
             ▼                                           ▼
     credit stats / warm start          surrogate ensemble (5 MLPs, uncertainty)
                                                         │
                                       genetic search ◄──┘──► top designs re-simulated
                                                         │
                                  failed? ── diagnose ──► minimal repair ──► re-simulate
```

## What it shows

**1. Trusting the surrogate is a mirage when simulations are scarce.** Both runs get the same 166 simulator calls. Run A trains once and lets the search exploit the model. Run B validates candidates in the simulator every round, retrains, and penalises ensemble disagreement. Pooled over 3 seeds, Run A's winners were predicted at 0.998 and scored 0.905 in the simulator. Run B's were predicted at 0.973 and scored 0.960.

![Predicted vs simulated score of search winners, 166 sims](docs/img/collapse_small_budget.png)

The effect disappears at 566 sims, where random training data covers enough of the space ([plot](docs/img/collapse_default_budget.png), [BLOCKERS.md](BLOCKERS.md)). Closed loops pay off when simulations are expensive.

**2. Experience transfers, modestly.** On a held-out sandy terrain, starting the search from part statistics learned on rocky terrain raised the initial population's mean score from 0.53 to 0.67 on all 5 seeds. The final best design was the same. Fewer simulations are wasted, but the search does not converge faster.

![Warm vs cold start on held-out terrain](docs/img/transfer_curve.png)

**3. Failures get diagnosed and repaired, verified by simulation.** A Perseverance fitted with Sojourner's battery dies of `ENERGY_DEATH`. The repair loop diagnoses storage, proposes single-part swaps, and reaches mission success in 2 simulations. Across 114 random failed designs, 101 were repaired, using 2.7 simulations on average.

![Before and after repairs](docs/img/repairs.png)

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[ml,dev]"                          # torch for the surrogate; add [bo] for BoTorch
pytest                                              # full test suite
python scripts/demo.py                              # gallery + repair + A-vs-B, ~30 s on CPU

rover-sim catalog                                   # parts and flown-rover reconstructions
rover-sim simulate --seed 1                         # all flown rovers on the Mars traverse
rover-sim search --generations 20 --seed 0          # GA with the simulator as fitness
rover-sim repair --crippled                         # the repair demo, with an HTML gallery
rover-sim simulate --log runs/experience.sqlite && rover-sim report   # part credit report
```

Web viewer (gallery, traverse strips, runs, repairs, catalog):

```bash
python scripts/export_web.py && cd web && npm install && npm run dev
```

Every run writes to `runs/<timestamp>-<kind>-<hash>/` with its config, git commit, catalog version and seed. Headline numbers come from `scripts/sweep.py`, `scripts/headline_figure.py`, `scripts/transfer.py` and `scripts/repair_demo.py`. Summaries are in `runs/summaries/`.

## Where the physics stops

The simulator is *our* ground truth, not Mars's. These are its limits:

- No real terramechanics. Wheel-soil traction is μ = grip·(1 − slip) with pressure-dependent rolling resistance.
- Rigid bodies only.
- Single-node thermal model.
- No dust storms or wheel wear.
- Pre-planned paths with slope capped at 20°.
- Part specs come from published sources. Estimates are flagged in `catalog/v1/parts.yaml`.

A design that wins here can still lose on Mars. The point of BOGIE is the *loop*, which works with any simulator you trust more.

## Repo map

| Path | What |
|---|---|
| `catalog/` | Parts (cited, estimates flagged), flown-rover reconstructions, missions |
| `src/rover_sim/` | Parts, compatibility, schematics, terrain, physics, simulator, surrogate, search, experiments, experience, learning, fixing, LLM proposer, CLI |
| `docs/learning/phase-N.md` | Per-phase guide: concepts, decisions, where it breaks |
| `web/` | Vite + React map-sheet viewer |
| `BLOCKERS.md` | Negative results and open problems, kept honest |
