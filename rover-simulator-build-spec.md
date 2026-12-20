# BOGIE — Build Spec

**BOGIE: Bayesian Optimization of Ground-vehicle Integrated Equipment** — rover schematic planning simulator. Named Dec 20, 2026, after the rocker-bogie suspension.

**Audience:** a coding agent executing this autonomously, ideally overnight.
**Owner:** Tushaar. **Drafted:** Dec 20, 2026.
**Companion doc:** `rover-schematic-planning-simulator-draft.md` (idea + rationale).

---

## 1. What we are building

A miniature of Nostia's design loop, translated from spacecraft to terrain:
a **parts database** seeded from real flown rovers, candidate rovers
assembled by swapping parts, each rendered as a **2D schematic** and scored
by a **physics mission simulator** (one rover navigating a terrain traverse
for a specific mission), a **PyTorch surrogate** that learns to score designs
instantly, and a **search loop** (propose → evaluate → select → retrain)
wrapped in a **self-learning framework** (experience log, part credit stats,
active learning) and a **self-fixing framework** (failure diagnosis → minimal
part-swap repair → re-simulation to verify).

Headline experiment: naive surrogate-guided search exploits surrogate error —
winning rovers collapse under the real simulator. Closed-loop validation
fixes it. The README tells that story with schematic galleries.

Nostia alignment (checked nostia.io/careers Dec 20, 2026): generative models
over parametric geometry; surrogates predicting performance; search loop
that proposes/evaluates/selects/retrains; "a model is trusted only where the
simulation backs it up"; Python + PyTorch/JAX; Bayesian optimization or RL
for design; fast, reproducible, parallel simulation with versioned
models/inputs/outputs; three.js inspection tools; physics first, say where
models stop. Self-learning and self-fixing are our additions, not Nostia
requirements — build them anyway.

## 2. Operating rules for the coding agent (strict)

1. **Phases in order. Features one at a time.** Do not start a feature until
   the previous feature's tests pass. Do not start a phase until the
   previous phase's exit criteria pass.
2. **Test-first per feature:** write the feature's tests, watch them fail,
   implement, watch them pass. Every feature lists its required tests.
3. **Commit discipline:**
   - One commit per completed feature: `feat(phase-N): <feature>`.
   - One commit per test batch added/fixed: `test(phase-N): <what>`.
   - One commit per phase completion: `chore: phase N complete — <exit criteria>`.
   - Push to GitHub after every phase commit (and after any feature commit
     if the phase is long). Never force-push. Never commit secrets, API
     keys, or `.env` files.
4. **Reproducibility:** every simulation/search run is seeded; run outputs
   land in `runs/<timestamp>-<hash>/` with config, catalog version, model
   version, and results. Same seed + same versions = same result.
5. **Local-first.** Everything must run on a laptop with no API keys.
   Optional LLM features (Phase 7) sit behind an interface with a local
   Ollama backend and an API backend; if neither is available, skip
   gracefully — never block the pipeline.
6. **Approval-gated items are quarantined** in §9 at the end. Do not do
   them, do not block on them; build everything else so the product is
   almost finished when Tushaar wakes up.
7. **If stuck >30 min on one feature:** commit what works behind a flag,
   log the blocker in `BLOCKERS.md`, move to the next feature. Never leave
   the repo broken overnight — `main` must always pass tests.
8. **Learning guides:** each phase ends with `docs/learning/phase-N.md`
   written for Tushaar (see template in §8) so he is at par with what was
   built. Commit it with the phase commit.

## 3. Tech stack (locked)

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Nostia baseline |
| Schemas | Pydantic v2 | typed parts/missions/designs, reproducible configs |
| Physics | NumPy (vectorized); JAX optional later | thousands of candidates in parallel |
| Surrogate | PyTorch MLP ensemble | uncertainty from disagreement |
| Search | Genetic algorithm (custom) + BoTorch comparison | both named by Nostia |
| Parts catalog | Versioned JSON/YAML files in git | no heavy DB for v1 |
| Experience log | SQLite | self-learning memory |
| Schematic | SVG generation (pure Python) | no heavy deps; exportable |
| 3D viewer (stretch) | three.js | Nostia visualization ask |
| Tests | pytest | numerical correctness |
| LLM (optional) | Ollama local / API behind interface | advisory only, simulator is ground truth |

Repo layout:

```
rover-sim/
  catalog/            # parts JSON, versioned
  src/rover_sim/
    parts.py          # schemas + catalog loading + compatibility
    design.py         # design vector <-> part selection
    schematic.py      # SVG renderer
    terrain.py        # procedural traverse generation
    simulator.py      # physics mission simulation
    surrogate.py      # PyTorch ensemble
    search.py         # GA + BoTorch
    experience.py     # SQLite log + credit stats
    repair.py         # self-fixing: diagnose + repair operators
    llm.py            # optional proposer/critic interface
    cli.py
  tests/
  docs/learning/
  runs/               # gitignored except summaries
  README.md
```

---

## 4. Phase 1 — Parts catalog + design representation

**Goal:** real rover parts as data; a design is one part per slot; invalid
combinations rejected before simulation.

- **F1.1 Part schemas.** Pydantic models per slot: `Wheel`, `Chassis`,
  `RockerBogie`, `Motor`, `Battery`, `SolarArray`, `Mast`, `Arm`, `Heater`,
  `Comms`. Common fields: id, name, source rover, mass_kg, plus slot specs
  (wheel diameter/width/grip; battery Wh; array area/efficiency; motor
  torque/power; mast height; arm reach).
  Tests: schema validation, unit sanity (positive masses), round-trip JSON.
- **F1.2 Seed catalog from real rovers.** Published specs for Sojourner,
  Spirit/Opportunity, Curiosity, Perseverance, Lunokhod-1, Yutu-2, Pragyan.
  Cite source per part in a `source` field. Where a spec is unpublished,
  mark `estimated: true` with reasoning in a comment field — never invent
  silently.
  Tests: catalog loads; every slot has ≥3 real parts; mass totals of
  reconstructed real rovers within 20% of published rover mass.
- **F1.3 Synthetic variants.** Generator producing scaled/interpolated
  variants around real anchors (e.g. wheel diameters between Sojourner and
  Perseverance), tagged `synthetic: true` with parent part id. Seeded.
  Tests: determinism under seed; variants stay within physical bounds.
- **F1.4 Compatibility rules.** Mount/budget/geometry checks: total mass ≤
  mission cap, array area vs chassis footprint, wheel diameter vs ground
  clearance, motor torque vs total mass, power budget (array + battery vs
  loads). Returns list of violations, not just bool.
  Tests: known-good real rover passes; hand-built invalid combos fail with
  the right violation codes.
- **F1.5 Design object.** `Design = {slot: part_id} + continuous knobs`
  (array tilt, drive speed target). Encode/decode to vector for ML
  (one-hot slots + normalized knobs). Hash for dedupe.
  Tests: encode/decode round-trip; hash stable; duplicate detection.

**Exit criteria:** catalog loads, real rovers reconstruct and pass
compatibility, designs encode/decode losslessly. Learning guide written.
Phase commit + push.

**Learning guide topics:** how real rovers differ (mass/power/mobility
trades), why combinatorial part selection ≠ continuous optimization,
compatibility as constraint satisfaction.

## 5. Phase 2 — Schematic renderer

**Goal:** every design renders as a clean engineering-style 2D schematic.

- **F2.1 Side view SVG.** Wheels at correct diameter/position, rocker-bogie
  links, chassis box, mast + camera head, solar array (tilt), arm envelope,
  ground line, clearance dimension.
  Tests: SVG parses as XML; wheel count/diameter in drawing matches design;
  snapshot test on a reconstructed Perseverance-like design.
- **F2.2 Top view SVG.** Footprint, track width, array outline, CoM marker.
  Tests: CoM marker position matches computed CoM.
- **F2.3 Gallery export.** Render N designs to one HTML/PNG contact sheet
  with labels (design hash, score if available).
  Tests: gallery of 12 renders without error; labels present.

**Exit criteria:** any valid design → side+top schematic; gallery works.
Learning guide + phase commit + push.

**Learning guide topics:** rocker-bogie geometry, CoM and stability,
schematic-as-spec (drawing generated from the same parameters the simulator
scores).

## 6. Phase 3 — Terrain + mission simulator (ground truth)

**Goal:** one candidate drives one mission traverse; score + failure mode out.

- **F3.1 Terrain generator.** Seeded procedural traverse: distance, slope
  profile, rock size distribution, soil slip factor, science stops.
  Canonical mission v1: Mars-style rocky traverse (final spec may change —
  keep it a config, not hardcoded).
  Tests: determinism under seed; slope/rock stats within configured ranges.
- **F3.2 Drive model.** Torque vs slope, slip losses, max climbable slope
  from wheel diameter + clearance, rock traversal limit ≈ wheel radius,
  traverse speed/time.
  Tests: sanity vs known rovers (Perseverance-class wheels climb ~0.5 m
  rocks; Sojourner-class fails them); flat terrain = no slip stall.
- **F3.3 Energy model.** Solar input over the sol (area, tilt, dust factor,
  distance-from-sun factor), drive/heater/comms loads, battery SoC trace;
  mission fails if SoC hits zero.
  Tests: energy conservation; bigger array monotonically helps; night
  traverse drains battery.
- **F3.4 Stability + thermal margins.** Tip-over margin from CoM height vs
  track width on side slopes; heater power vs cold soak (simple lumped
  model). State limits in docstrings: no real terramechanics, no dust
  storms, rigid body, no wheel wear.
  Tests: taller mast reduces tip margin; margin sign flips past critical
  slope.
- **F3.5 Mission runner + scoring.** `simulate(design, mission) -> Result`
  with: completed?, traverse time, energy margin, stability margin, stops
  reached, failure mode enum (`ENERGY_DEATH`, `SLOPE_STALL`, `ROCK_BLOCK`,
  `TIP_OVER`, `TIMEOUT`, `SUCCESS`), SoC trace. Vectorized batch mode for
  thousands of designs.
  Tests: batch == loop results; failure modes trigger on crafted designs;
  1,000-design batch runs in seconds, not minutes.

**Exit criteria:** simulator scores real-rover reconstructions plausibly
(Perseverance-class completes canonical mission; Sojourner-class struggles),
batch mode fast. Learning guide + phase commit + push.

**Learning guide topics:** terramechanics basics, energy budgeting over a
sol, why the simulator is "ground truth" and where it stops being true.

## 7. Phase 4 — Surrogate + search loop

**Goal:** propose → evaluate → select → retrain, end to end.

- **F4.1 Dataset generation.** Sample valid designs (respecting
  compatibility), simulate in batch, save dataset with versions/seeds.
  Tests: no invalid designs in dataset; class balance of failure modes
  reported.
- **F4.2 Surrogate ensemble.** PyTorch MLPs (≥5 members) predicting score +
  margins + failure-mode probabilities from encoded design + mission spec.
  Report MAE, calibration, speed-up vs simulator.
  Tests: beats mean-predictor baseline; ensemble disagreement higher
  out-of-distribution.
- **F4.3 Genetic search.** Selection/crossover/mutation over part slots +
  knobs, scored by surrogate, compatibility-repaired offspring.
  Tests: fitness improves over generations on a toy landscape; offspring
  always valid or repaired.
- **F4.4 Experiment Run A (naive).** Search trusting surrogate only; take
  top-k winners to the real simulator; plot predicted vs true score
  (the collapse plot). Save artifacts to `runs/`.
  Tests: pipeline runs end to end on small budget; plot file produced.
- **F4.5 Experiment Run B (closed loop).** Periodic simulator validation of
  top candidates, retrain on failures, uncertainty penalty. Winners
  re-checked in simulator; compare A vs B honestly.
  Tests: Run B winners' true scores ≥ Run A winners' (if not, log why in
  BLOCKERS.md — do not fudge).
- **F4.6 BoTorch comparison (stretch within phase).** Bayesian optimization
  on continuous knobs with best part combo fixed. Skip if time-boxed;
  log decision.

**Exit criteria:** both runs reproducible from seed; collapse plot +
closed-loop comparison exist. Learning guide + phase commit + push.

**Learning guide topics:** surrogate modeling, Goodhart/optimizer
exploitation of model error, ensembles + uncertainty, GA vs BO trade-offs.

## 8. Phase 5 — Self-learning framework

**Goal:** the system remembers every simulation and proposes better next time.

- **F5.1 Experience log.** SQLite: every simulation (design, mission,
  result, failure mode, versions, seed, timestamp). Append-only.
  Tests: insert/query; duplicate design+mission deduped or versioned.
- **F5.2 Part credit stats.** Per-part and per-part-pair success rates and
  margin contributions, sliced by terrain type. Exposed as a report CLI.
  Tests: stats match hand-computed values on a fixture log.
- **F5.3 Warm-start proposals.** Search initialization biased by credit
  stats for the target terrain; measure generations-to-good-design vs cold
  start on a held-out terrain.
  Tests: warm start ≥ cold start on fixture; no leakage of test terrain
  into stats.
- **F5.4 Active learning.** Acquisition = predicted score + uncertainty;
  spend real simulations where the surrogate is unsure; retrain cadence
  configurable.
  Tests: uncertainty of queried region drops after retrain.

**Exit criteria:** second mission on a new terrain demonstrably benefits
from first mission's experience (or honest negative result logged).
Learning guide + phase commit + push.

**Learning guide topics:** credit assignment, active learning, catastrophic
forgetting / distribution shift across terrains.

## 9. Phase 6 — Self-fixing framework

**Goal:** failed designs get diagnosed and minimally repaired, verified by
re-simulation.

- **F6.1 Failure diagnosis.** Rule-based first (from failure mode + margins:
  e.g. ENERGY_DEATH with low array area → power subsystem), producing a
  structured diagnosis.
  Tests: crafted failures diagnosed to the right subsystem.
- **F6.2 Repair operators.** Minimal part swaps targeting the diagnosis
  (bigger array, larger wheels, lower mast, bigger battery…), respecting
  compatibility and mass cap; ranked by predicted improvement (surrogate)
  and swap cost.
  Tests: repairs are valid designs; single-swap minimality respected.
- **F6.3 Repair loop.** Diagnose → propose repairs → simulate top repair →
  repeat until success or budget exhausted. Report repair trace.
  Tests: a deliberately crippled Perseverance-like design gets repaired to
  mission success within budget; loop terminates.
- **F6.4 Repair gallery.** Before/after schematics + what changed and why,
  exported for README.
  Tests: gallery renders; diff summary correct.

**Exit criteria:** crippled-design repair demo works end to end.
Learning guide + phase commit + push.

**Learning guide topics:** fault diagnosis, minimal-change repair, why
verification by simulator is non-negotiable.

## 10. Phase 7 — LLM proposer/critic (optional, local-first)

**Goal:** advisory intelligence on top, never trusted without simulation.

- **F7.1 Interface.** `Proposer` protocol with `OllamaProposer` (local) and
  `APIProposer` (key from env, never committed) and `NullProposer`.
  Tests: NullProposer path = full pipeline still works.
- **F7.2 Failure-log critic.** LLM reads diagnosis + repair trace, suggests
  alternative swaps / new synthetic part ideas; suggestions enter the same
  repair pipeline and must pass compatibility + simulation.
  Tests: malformed LLM output rejected safely; suggestions validated.
- **F7.3 Explanation generator.** Plain-language summary of why a design
  won/failed, for README/gallery captions. Human reviews before publishing
  (see §11).

**Exit criteria:** pipeline identical with LLM off; with local model on,
suggestions flow through validation. Learning guide + phase commit + push.

**Learning guide topics:** LLM-as-proposer vs LLM-as-judge, validation
boundaries, local vs API trade-offs.

## 11. Phase 8 — Packaging + README story

- **F8.1 CLI.** `rover-sim catalog|simulate|search|repair|report` with
  sensible defaults; `--seed` everywhere.
- **F8.2 README.** The story: loop diagram, schematic gallery, collapse
  plot, closed-loop fix, self-learning result, repair demo, where the
  physics stops. Written for a founder reading in 5 minutes.
- **F8.3 three.js viewer (stretch).** Inspect winning design in 3D from the
  same parameter vector. Only after F8.1–F8.2.
- **F8.4 Final verification.** Fresh clone → install → test suite → demo
  script runs → produces gallery + plots. Fix until true.

**Exit criteria:** stranger can clone, run, and see the story. Final commit
+ push. Overnight report in `OVERNIGHT_REPORT.md`: what was built, test
results, plots produced, blockers, what needs Tushaar's eyes.

---

## 12. Learning guide template (every phase)

`docs/learning/phase-N.md`, written for Tushaar, ~1 page:

1. **What we built** — 3–5 lines, plain language.
2. **Concepts you now own** — each concept: 2-line explanation + why it
   matters here + one thing to try/read (paper, doc, or experiment in the
   repo).
3. **Decisions + trade-offs** — what was chosen, what was rejected, why.
4. **Check yourself** — 3 questions he should be able to answer in a
   technical deep-dive after this phase.
5. **Where it can break** — known limits of this phase's models/code.

## 13. Approval-gated — DO NOT DO, leave for Tushaar

Everything below needs his explicit approval. Build up to the line, stop,
and list status in `OVERNIGHT_REPORT.md`:

- Creating/pushing to a **public** GitHub repo under his account, repo name,
  and visibility (private push to an existing repo he designates is fine
  only if he has already said so).
- Applying to Nostia or contacting anyone; using the project in any
  application text.
- Spending money: paid API keys, cloud GPU, paid datasets.
- Publishing the README/gallery anywhere public; posting about it.
- Final mission spec choice if it changes the story (Mars traverse is the
  working default).
- Merging/replacing the spacecraft version of the project with this rover
  version.
- Any LLM-generated explanation text going into the public README verbatim
  without his review.

## 14. Overnight run contract

Tushaar kicks this off, does nothing overnight, wakes to an almost-finished
working product. That means: phases executed in order, tests green on
`main` at all times, commits + pushes per feature/phase, learning guides
written, blockers logged not hidden, approval items untouched and listed,
and `OVERNIGHT_REPORT.md` waiting at the end. If time runs short, finish
the current phase cleanly rather than starting the next one badly —
Phases 1–4 alone are a complete, demoable product; 5–8 compound it.
