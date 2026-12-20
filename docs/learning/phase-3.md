# Phase 3: Terrain and mission simulator (ground truth)

## What we built

- `terrain.py` generates a seeded traverse: correlated slope and side-slope profiles, soil slip, rock fields with realistic size distributions, and science stops.
- `physics.py` holds vectorized models for drive (traction, torque, slip, speed, power), energy (closed-form solar over the sol, battery ledger), thermal (lumped heat loss against RHU, RTG and heater) and stability (roll and pitch tip margins, rock-induced roll).
- `simulator.py` drives every rover segment by segment on its own clock. Rovers drive in a daylight window, keep a battery reserve, stop for science, and wait through the night. The run returns a failure mode, margins, a score and a SoC trace.
- Outcomes: Perseverance and Curiosity complete the canonical 2 km Mars traverse in about 3 sols. Sojourner fails on rocks or energy, MER sometimes stalls on loose slopes, and Pragyan cold-soaks on its first Mars night. 1000 designs simulate in about 0.4 s.

## Concepts you now own

**Terramechanics basics (and our shortcut).** A wheel on soil needs traction greater than the climbing plus rolling-resistance force: μ·W·cosθ ≥ W(sinθ + c_rr·cosθ), so tanθ_max ≈ μ − c_rr. Real terramechanics (Bekker, Wong) derives μ and c_rr from soil cohesion, friction angle and sinkage. We use an empirical μ = grip·(1 − soil slip) and c_rr rising with ground pressure. Wide, large wheels lower the pressure and so the resistance.
*Read:* Wong, *Theory of Ground Vehicles*, ch. 2. *Try:* raise `soil_slip_mean` in the mission YAML and watch MER's climb limit fall.

**Energy budgeting over a sol.** Solar output follows sin(π·τ/D) through the day, so a whole sol delivers peak × 2D/π. That is about 64% of what you would get with peak sun all day. A solar rover has to bank enough during the day for the night's heaters plus sleep avionics. An RTG rover runs a deficit while driving and recovers overnight. The ledger in `energy_step` conserves energy exactly, and a test asserts it.
*Try:* `simulate(from_rover(cat, "mer", array_tilt_deg=25), ...)` against tilt 0. Tilt helps a little.

**Why the simulator is ground truth, and where it stops being true.** Every later phase trusts this model instead of the surrogate. It is deterministic, seeded and versioned. But it is *our* truth, not Mars's: it has no terramechanics, no dust storms, rigid bodies only, no wheel wear, a single-node thermal model and pre-planned paths. A design that wins here can still lose on Mars. That gap is the honest limit to state in any deep-dive.

## Decisions and trade-offs

- **Event-driven, vectorized.** Each iteration advances every rover by one event (a segment, a stop or a wait), so rovers on very different clocks still share one numpy step. This was chosen over fixed time steps, which skip hazards at high speed (Lunokhod covers 80 m in 6 minutes).
- **Added `COLD_SOAK`** to the spec's failure enum. The heater-vs-cold-soak model needed a failure to report.
- **Mars path slope capped at 20°** after the first run. A 24° loose hill stalled Perseverance on seed 0. The terrain models the *planned* path, and planners route around such hills, so the cap reflects the assumption rather than hiding a failure. MER still stalls on loose 20° slopes on some seeds.
- **Score:** any finisher scores at least 0.5 and any failure at most 0.45, scaled by progress. This keeps search pressure on finishing first, then on speed, energy and stability margins.
- **simulate = batch of 1**, so the batch-equals-loop test checks that rovers don't leak state into each other.

## Check yourself

1. Why does a solar rover's whole-sol energy equal peak × 2D/π, and what does tilting the array change?
2. Perseverance and Lunokhod have similar wheels. Why can one climb 0.5 m rocks and not the other?
3. Name two ways the simulator could rank a design higher than real Mars would.

## Where it can break

- The rock-block rule (two or more oversize rocks in a 5 m segment) and the detour cost are heuristics.
- The score's top end saturates. Strong finishers cluster near 0.97–0.99, so search differences among good designs are small.
- Many catalog inputs (wheel torque, grip, loads) are estimates. Outcomes are plausible, not validated against flight data.
- Energy is balanced per interval. Long waits are split at sunrise and sunset, but within-interval SoC dips are not resolved.
