# BOGIE — Bayesian Optimization of Ground-vehicle Integrated Equipment

*Rover schematic planning simulator — draft. Named Dec 20, 2026: BOGIE, after the rocker-bogie suspension every serious rover rides on.*

Drafted Dec 19, 2026. Companion/alternate to the Nostia surrogate-exploitation
project: same design-loop DNA, but the vehicle is a planetary rover and the
output includes a generated schematic, not just a score.

## The idea in one paragraph

Refined Dec 20, 2026 (voice): the end goal is a **database of parts** that
get swapped in and out to find the best combination for a specific terrain
and task — Nostia's loop, but for traversing terrain with a machine in mind
instead of traversing space. You specify a mission (traverse distance,
terrain, slope/rock field, solar conditions, science stops); the system
assembles candidate rovers from the parts database (chassis, wheels,
rocker-bogie links, mast/camera, solar array, battery, arm), renders each as
a clean 2D schematic (side + top view), and simulates it driving the
mission: energy balance over the sol, slope climbing, rock clearance,
thermal margins, traverse time. Wrapped around every simulation run is a
**self-learning framework**: it records each task, the parts combination,
and how it played out in the physics simulator, and learns from past
simulations — which parts/combinations work for which terrain and task —
so each new search starts smarter than the last. Local models first
(surrogate + proposer on-device); API calls to other AI tools only where a
local model isn't enough (e.g. an LLM proposer/critic suggesting part swaps
or explaining failures). Headline experiment carries over: naive
surrogate-guided search exploits surrogate error (rovers that look great on
paper and die on the first slope); closed-loop validation against the
simulator fixes it.

## Why a rover, why a schematic

- Rovers make the trade-offs legible: bigger wheels climb better but cost
  mass and power; more solar area helps energy but raises the center of
  mass; a taller mast sees farther but tips easier. Every parameter fights
  another one — good search problem, easy to explain in a deep-dive.
- The schematic is the differentiator. Most design-loop demos output a
  number. This outputs a drawing you can look at and critique — and the
  drawing is generated from the same parameters the simulator scores, so
  what you see is exactly what was simulated.
- Adjacent to Nostia's loop (generate → simulate → select) without copying
  their vehicle; also stands alone as a portfolio piece.

## Parts database (the core asset)

- Catalog of swappable parts, each with physical specs: wheels (diameter,
  width, mass, grip/slip coefficients), chassis frames, rocker-bogie link
  sets, motors (torque, power draw), batteries (Wh, mass), solar arrays
  (area, efficiency, tilt), masts/cameras, arms, heaters, comms.
- Compatibility rules: mount points, mass/power budgets, voltage, geometry
  constraints (wheel diameter vs clearance, array area vs chassis footprint).
  Invalid combinations are rejected before simulation, not scored zero.
- A design = one part chosen per slot (+ a few continuous knobs like array
  tilt). Search is combinatorial over the catalog, not just continuous —
  closer to how real vehicles get configured, and the schematic falls out
  of the chosen parts.
- Catalog seeded from **real rover parts** (decided Dec 20, 2026): pull
  published specs from flown rovers — Sojourner, Spirit/Opportunity,
  Curiosity, Perseverance, Lunokhod, Yutu/Yutu-2, Pragyan — wheel sizes,
  masses, power systems, array areas, battery capacities, mast heights.
  Then synthetically generate variants around those real anchor points
  (scaled/interpolated options per slot) so the search space is bigger than
  history but grounded in hardware that actually flew. No heavy database
  needed for v1 — versioned catalog files are enough; parts later carry
  learned performance stats from simulation history (see below).

## Self-learning framework

- Every simulation run is logged as experience: mission/terrain spec, parts
  combination, outcome (success/failure mode, margins, where it died).
- Surrogate model trained on that log predicts outcomes for untested
  combinations — fast scoring for search.
- Part-level credit assignment: aggregate stats per part and per part-pair
  per terrain type ("big wheels + small battery fails on long flat
  traverses; wins on rocky slopes"). This is the compounding memory: the
  system gets better at proposing combinations for a new terrain/task
  because it remembers how past tasks played out in the simulator.
- Active learning: when the surrogate is uncertain about a promising
  combination, spend a real simulation on it and retrain — the closed loop.
- Local-first: surrogate + search run locally (PyTorch). Optional API layer:
  an LLM proposer/critic that reads failure logs and suggests part swaps or
  new catalog entries; keep it advisory, simulator stays ground truth.

## The build

1. **Parametric rover.** Design vector: chassis length/width/height, wheel
   count (4/6), wheel diameter/width, rocker-bogie link lengths, ground
   clearance, mast height, solar array area + tilt, battery Wh, arm length,
   total mass budget split (structure / power / payload). In the refined
   version these come from the parts database above rather than free
   continuous values.
2. **Schematic renderer.** SVG (or matplotlib patches) side + top view from
   the parameter vector: wheels at correct positions/diameters, bogie links,
   mast, array, arm envelope, center-of-mass marker, clearance line. Clean
   engineering-drawing style, dimension labels optional. Exportable PNG/SVG
   per candidate; gallery view for a generation of candidates.
3. **Mission planning simulator (ground truth).** A sample mission
   simulation (decided Dec 20, 2026): one rover navigating a terrain
   traverse for a specific mission — Nostia's "every candidate flies the
   mission in simulation," translated to ground: every candidate drives
   the traverse before it can be selected.
   - Terrain: procedurally generated traverse — slope profile, rock size
     distribution, soil slip factor; seeded so runs are reproducible.
   - Drive model: torque vs slope, slip losses, max climbable slope from
     wheel diameter + clearance; rock traversal limit ~ wheel radius.
   - Energy: solar input over the sol (array area, tilt, dust factor),
     drive + heater + comms loads, battery state of charge; mission fails
     if SoC hits zero before the traverse ends.
   - Stability: tip-over margin from CoM height vs track width on side
     slopes.
   - Score: traverse completed?, time, energy margin, stability margin,
     science stops reached. State where the model breaks: no real terramechanics,
     no dust storms, rigid-body only, no wheel wear.
4. **Surrogate model.** PyTorch MLP (or small ensemble for uncertainty)
   trained on simulated designs → predicts score/margins from parameters +
   mission spec. Report error and speed-up vs simulator.
5. **Search loop.** Genetic algorithm over the design space scored by the
   surrogate; elites rendered as schematics each generation so you can watch
   the morphology evolve.
6. **The experiment.**
   - Run A (naive): trust the surrogate; winners collapse under the real
     simulator (predicted traverse success vs actual). Plot error vs
     distance from training distribution.
   - Run B (closed loop): validate top candidates in the simulator, retrain
     on failures, uncertainty penalty from ensemble disagreement. Winners
     hold up; show their schematics side by side with Run A's mirages.
7. **README as the story.** Schematic gallery, collapse plot, fix, physics
   limits. The before/after rover drawings are the hook.

## Stretch

- Interactive viewer: sliders for parameters, schematic + sim score update
  live (the demo you'd screen-share in a deep-dive).
- Multi-mission robustness: score one design across several terrain seeds;
  search for rovers that generalize instead of overfitting one traverse.
- Implicit/SDF geometry or graph representation of the schematic for a
  generative model that proposes layouts, not just parameters.

## Open questions to lock before building

- ~~Parts catalog source~~ — decided Dec 20: seed from real flown-rover
  parts, synthetically generate variants around them; catalog files, no
  heavy database for v1.
- Mission spec fixed (one canonical traverse) or sampled per evaluation?
  Fixed is cleaner for the experiment; sampled is the robustness stretch.
- 4-wheel vs 6-wheel rocker-bogie: support both, or 6 only for scope?
- Score as single scalar or Pareto front (energy margin vs traverse time vs
  stability)? Scalar first; Pareto is a nice second act.
- Relation to the spacecraft version: build rover instead, after, or merge
  (one loop, two vehicles)?

## Tech stack (mapped to Nostia's postings + our additions)

Checked nostia.io + careers Dec 20, 2026. Their simulation-relevant asks:
generative models over parametric/mesh geometry; surrogates predicting
structural/thermal/propulsion performance; search loop that proposes,
evaluates, selects, retrains; "a model is trusted only where the simulation
backs it up"; Python + PyTorch/JAX; geometric deep learning / implicit
representations / graph networks; Bayesian optimization or RL for design;
simulation pipeline fast, reproducible, massively parallel (GPU/cloud),
versioned models/inputs/outputs; geometry/CAD kernels (OpenCascade, CGAL);
three.js/WebGL inspection tools; physics first, say where models stop.

Stack per subsystem — Nostia-aligned first, our additions marked:

- **Core language: Python** everywhere (their baseline). NumPy/SciPy for
  physics; Pydantic schemas for parts/missions/designs so every run is
  typed and reproducible.
- **Parts database: SQLite + JSON catalog files** (versioned in git).
  Parts, compatibility rules, and the experience log live here; swap to
  Postgres only if it outgrows one machine. *(Our addition — they don't
  specify a parts catalog, but "whole vehicle, subsystems sized against
  each other" is the same idea.)*
- **Physics simulator: hand-rolled NumPy model, vectorized** so thousands
  of candidates evaluate in parallel (their "massively parallel" ask,
  laptop-scale). JAX if we want autodiff through the physics / GPU batching
  — also on their list. Document where it stops being true.
- **Surrogate: PyTorch** MLP ensemble (uncertainty from disagreement) —
  directly their ML role. Graph network over the parts-assembly graph as
  the stretch (their geometric DL / graph networks line): parts as nodes,
  mounts as edges.
- **Search: genetic algorithm over part slots + Bayesian optimization
  comparison** (BoTorch) — both named in their posting. RL proposer only
  as stretch.
- **Schematic/geometry: SVG generation** for 2D schematics now;
  **three.js** viewer for 3D inspection later (their visualization ask).
  OpenCascade (pythonocc) only if real CAD solids become necessary —
  heavy dependency, defer.
- **Reproducibility: seeded runs, versioned catalog + model + inputs per
  result** (their simulation-platform ask). MLflow or plain run folders
  with config hashes; pytest for numerical correctness checks.
- **Self-learning framework** *(our addition, not a Nostia requirement)*:
  experience log in SQLite → surrogate retraining + part/part-pair credit
  stats per terrain; active learning picks which uncertain candidates get
  real simulations.
- **Self-fixing framework** *(our addition)*: failure-mode classifier on
  sim outcomes (energy death, slope stall, tip-over, clearance) → repair
  operators that propose the minimal part swap fixing the diagnosed failure
  → re-simulate to verify. Local LLM (small open model via Ollama) or API
  model as advisory proposer/critic reading failure logs; never trusted
  without simulator validation — which is exactly their "trusted only where
  simulation backs it up" principle applied to the LLM too.
- **Local-first**: everything above runs on his machine; API calls optional
  and swappable behind one interface.

## Rough build order (one focused day)

- Hour 1: parameter vector + schematic renderer (get a rover drawing out)
- Hour 2: terrain + drive/energy/stability simulator; sanity checks
  (known rover-ish numbers: ~0.9 m wheels climb ~0.5 m rocks, etc.)
- Hour 3: dataset + surrogate; search loop; Run A collapse
- Hour 4: closed-loop fix; schematic gallery; README; push
