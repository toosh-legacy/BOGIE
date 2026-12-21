# Design Studio: watching a design improve, one verified change at a time

The Design Studio is the web app's landing view. Pick a mission and a starting design, and it
shows the loop BOGIE runs: drive the design, see where it fails, change one part, drive again.
Each step shows which part changed and why, who proposed the change, what the surrogate
predicted before the simulator ran, and what the simulator then reported. The 3D view replays a
MuJoCo drive of each design's CAD-built rover over the same stretch of the mission route.

Code: `search/iterate.py` (the loop), `fidelity/trajectory.py` (recorded MuJoCo drives),
`viz/studio.py` (JSON payloads), `server.py` (`rover-sim serve`), `scripts/web/export_studio.py`
(precomputed replays), `web/src/components/Studio*.tsx` (the view).

## What one step contains

| Field | Meaning |
|---|---|
| `change` | One part swap (`battery: Sojourner LiSOCl2 primary pack → Curiosity Li-ion pair`) or one knob step (drive speed ±0.1, array tilt ±5°) |
| `proposer` | Which proposer's candidate was kept: `repair`, `surrogate` or `generative` |
| `diagnosis` | For a failed design: failure mode, where it happened, suspect subsystems and the evidence (`fixing.diagnose`, extended to the Phase 9 hazards) |
| `prediction` | The surrogate's score mean, 90% conformal interval and P(success) for the new design, computed before simulating it |
| `result` | The fast simulator's verdict over the whole route: mode, distance, score, margins |
| `trace` | Battery state of charge along the route (fast simulator, downsampled) |
| `considered` | Every candidate simulated this step, with its prediction and simulated score, including rounds where none helped |
| `rationale` | One paragraph assembled from the numbers above (no language model) |
| `drive` | A recorded MuJoCo drive over the route's hardest 40 m window |

## How the proposers choose parts

All three proposers suggest **single changes** to the current design. Every candidate must pass
the compatibility rules (`catalog.compat`) and the mission's mass cap before it is considered.

1. **Repair (rule-based).** From the diagnosis, take the suspect slots (an `ENERGY_DEATH` points
   at power, battery and heater) and propose swaps that raise the quantity that slot should
   improve (battery capacity, daily energy in, stall torque, wheel diameter, ...), ranked by gain
   against added mass. This is `fixing.propose_repairs`; `iterate.py` adds metrics for
   `OVERHEAT`, `RADIATION_DOSE`, `COMMS_LOSS`, `WHEEL_FAILURE` and `MOTOR_FAILURE`.
2. **Surrogate.** Enumerate every compatible single swap and knob step (about 200–300 per
   design), and rank them by the surrogate ensemble's 90% conformal lower bound. Ranking by the
   lower bound rather than the mean avoids designs the model is unsure about (see
   [calibration.md](calibration.md) and the Run A / Run B result in [phase-4.md](phase-4.md)).
3. **Generative.** Run the CVAE's latent search once per mission (`ml.generative.latent_search`,
   small settings: 2 restarts × 4 iterations × 64 samples) to get designs it thinks suit the
   mission, then offer each part of those designs that differs from the current one as a single
   swap, ranked by the same lower bound.

Each step simulates up to four candidates in one vectorized batch: the best from each proposer
that offered any, then the next best by lower bound. The best simulated score is kept if it beats
the current score by at least 0.002. If none does, those candidates are excluded and the next ones
are tried. Nothing is kept on prediction alone.

Once a design finishes the route (the success score is always above 0.5, failures below 0.45),
the loop switches to **improve** steps: same proposers, but a change must keep the design
successful and raise the score (lighter, faster, more margin). It stops after four improvements
or two rounds without a verified gain.

If torch or the trained models are missing, only the repair proposer runs and there are no
predictions; the loop still works.

### The models

`iterate.load_models` picks the newest generator under `runs/models/generative/` trained on the
same catalog version as the experiment catalog, and the surrogate saved beside it. That
surrogate was saved without conformal calibration, so the Studio calibrates it once on 1,600
freshly simulated random designs (400 each on four missions) and caches the result in
`runs/models/studio/calibration-<surrogate version>.json`. The calibration designs are single-seed
simulations, while the surrogate was trained on seed-averaged scores, so the intervals are on the
wide side.

## Starting designs (scenarios)

- **crippled**: Perseverance with Sojourner's primary (non-rechargeable) battery. Sojourner's
  wheels, motors and heater are added too where the result is still compatible; on the exported
  missions they are not, so the starting fault is the battery. It drives the 40 m window fine in
  MuJoCo but dies of `ENERGY_DEATH` a few hundred metres down the route. The battery trace shows
  why.
- **random**: the first of 64 seeded random compatible designs that fails before 70% of the
  route, preferring a mobility failure (rock block, slope stall, tip-over), so the MuJoCo replay
  shows the rover stalling and the fix that gets it through.

## The 3D replay

`fidelity.trajectory.record_drive` builds the same articulated MuJoCo model as
`mujoco_rover.drive_route` (CAD solids, rocker/bogie hinges or sprung struts, velocity-servo
wheels, soil friction from the mission's drive model) on the route's hardest 40 m window
(`hardest_start`, which does not depend on the design, so every step drives identical ground). It
runs the same controller and stop rules (stuck, tipped, high-centred), and every 0.2 s of
simulated time it records the chassis pose, each linkage angle and each wheel's spin angle. The
viewer interpolates between frames.

The exported terrain grid is the section's surface model (centre-line profile plus side slope)
over ±12 m. MuJoCo collides only with the corridor between the dashed lines; the rest is the same
surface, drawn for context. Rocks are the ellipsoids MuJoCo collides with, after the route planner
has removed isolated oversize rocks it would drive around. On `mars_jezero_real_v1` and
`mars_gale_real_v1` the profile comes from HiRISE DTMs of the real traverses.

The procedural rover is rebuilt from the recorded body tree, so rockers and bogies articulate and
wheels turn. If a CAD GLB exists for the design (`web/public/data/cad/<hash>.glb`), it is shown
instead as one rigid mesh, without linkage motion.

## Live mode

```bash
rover-sim serve            # http://127.0.0.1:8765
cd web && npm run dev      # the Studio's "Live" button lights up when it finds the server
```

`rover-sim serve` is a standard-library HTTP server bound to 127.0.0.1. It refuses non-loopback
addresses, because it has no authentication, and it answers cross-origin requests only from
localhost pages.

| Endpoint | Returns |
|---|---|
| `GET /api/health` | `{"ok": true, "proposers": [...]}` |
| `GET /api/missions` | Missions in `catalog/missions/` and the scenarios |
| `GET /api/iterate?mission=&scenario=&steps=8&seed=0&drives=1` | Server-Sent Events: `header`, then one `step` per design as soon as it is simulated (with its MuJoCo drive when `drives=1`), then `done` or `error` |

A fast-simulator step takes well under a second. A MuJoCo drive of 40 m takes 5–25 s of wall
time, depending on the rover's speed and the gravity, so live runs with drives stream a step
every few seconds. With `drives=0` the whole sequence takes about two seconds. The page checks
for the server with a 0.9 s timeout and never waits on it. To point the page at another port, set
`localStorage['bogie-api']`.

## Precomputed replays

```bash
python scripts/web/export_studio.py                  # 4 missions x 2 scenarios, about 7 minutes
python scripts/web/export_studio.py --missions titan_dunes_v1 --scenarios random --steps 6
python scripts/web/export_studio.py --summary-only   # refresh the past-missions table only
```

Output: `web/public/data/studio/index.json`, one `<mission>/<scenario>.json` per scenario (steps,
schematics, route profile; about 90–125 KB) and one `<mission>/<scenario>/step<N>.json` per
MuJoCo drive (30–200 KB each, loaded only when that step is shown). `index.json` also carries the
past-missions summary (gallery success rate, most common failure, best design per mission).

## Limits

- **Scores are fast-simulator scores.** The MuJoCo window is a mobility check over 40 m of the
  route. Energy, thermal, radiation and comms failures happen elsewhere on the route and appear
  only in the battery trace and the outcome, not in the drive.
- **The surface is 2.5-D.** The route is a centre-line profile with a side slope, not a full
  terrain model. The ±12 m apron uses the same surface model; only the corridor is simulated.
- **Greedy, one change at a time.** The loop is a hill climb. It finds a working design quickly
  and shows each decision, but it is not a global optimiser; `search.genetic` and
  `fidelity.multifidelity` are.
- **Synthetic parts.** The surrogate and generator often pick synthetic catalog variants
  (`Synthetic chassis 11 (chassis_curiosity x chassis_sojourner, t=0.34)`). Their numbers
  interpolate real parts, so a design that uses them is a design study, not a flight design.
- **The terrain seed is fixed** (seed 0, as in the rest of the web export). A design that passes
  on this seed may fail on another; robust selection over seeds is what `search.experiments` does.
