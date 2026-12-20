# Phase 6: Self-fixing

## What we built

- `fixing.py` adds four pieces:
  - `diagnose` maps a failure mode and its margins to an ordered list of suspect subsystems, with evidence. For example, ENERGY_DEATH puts power first and storage second, and compares daily energy in against standby need.
  - `propose_repairs` lists single-slot swaps that raise the diagnosed quantity (bigger battery, higher-torque motor, lower mast…). They must stay compatible and under the mass cap, and are ranked by gain minus mass cost, or by a surrogate when one is given.
  - `repair_loop` runs diagnose → propose → simulate the top repair → keep it only if the simulated score rose, until SUCCESS or the budget is spent.
  - `export_repair_gallery` writes before/after schematics, a diff, and why each change was made.
- Demo: Perseverance with Sojourner's battery dies of ENERGY_DEATH and is repaired in 2 simulations (two battery upgrades). Of 114 random failed designs, 101 were repaired to success, using 2.7 simulations on average (`runs/summaries/repair.json`).

## Concepts you now own

**Fault diagnosis.** We map a symptom (the failure mode plus margins) to likely causes (subsystems). Rules are transparent and testable, and they encode physics we already trust. A learned diagnoser would need labelled failures we don't have.
*Try:* `diagnose(d, simulate(d, m, cat), cat, m).evidence` on MER or Sojourner.

**Minimal-change repair.** We change one slot per step, so every step can be explained ("the battery was too small"), and a reviewer can accept or reject each change. A full re-search might find a better design, but it would not be a *repair* of this one.

**Verification is non-negotiable.** Diagnosis and ranking are heuristics; the simulator decides. Some proposed repairs get rejected: the trace records tried-but-not-accepted steps, and those are the evidence that the heuristic was wrong.

## Decisions and trade-offs

- **Rules first, surrogate optional.** Ranking by relative gain minus mass cost needs no model. The `predict` hook lets Phase 4's ensemble rank instead.
- **Improvement-only acceptance.** A swap is kept only if the score rises, so the loop never makes a design worse. It can stall in a local optimum; the budget stops it.
- **Knob repairs are not implemented** (tilt and speed). Every repair is a part swap, which keeps the "single slot" minimality rule clean.

## Check yourself

1. Why must every accepted repair be simulated, even when the surrogate is confident?
2. A SLOPE_STALL design gets a stronger motor and still stalls. What might the diagnosis have missed?
3. Why prefer one-slot repairs over handing the failed design to the GA?

## Where it can break

- Rules cover one dominant cause. Coupled failures (heavy arm → stall and tip) get a single fix at a time.
- SLOPE_STALL is the weakest case: 23 of 33 fixed. Slip-limited stalls need grip and diameter changes together, which one swap cannot do.
- Gains are measured on part attributes, not on mission outcome, so the top-ranked repair can be useless. The simulator then rejects it.
