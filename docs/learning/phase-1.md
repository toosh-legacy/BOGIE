# Phase 1: Parts catalog and design representation

## What we built

- A typed parts catalog (`catalog/v1/parts.yaml`) with ten slots, seeded from seven flown rovers: Sojourner, MER, Curiosity, Perseverance, Lunokhod-1, Yutu-2 and Pragyan.
- Reconstructions of those rovers, one part per slot (`catalog/v1/rovers.yaml`). Each comes within 1% of its published mass.
- A seeded generator of synthetic variants (`synthetic.py`). It interpolates between real parts in log space, so the search space is bigger than history but stays close to hardware that flew.
- Eight compatibility rules (`compat.py`). They reject impossible rovers before any simulation runs and say why.
- A `Design` object (`design.py`): one part per slot plus two knobs. It encodes to a vector for ML and has a stable hash for dedupe.

## Concepts you now own

**Mass, power and mobility trades between real rovers.** Sojourner (11.5 kg, 16 W array, primary batteries) and Perseverance (1025 kg, 110 W MMRTG) are not the same design scaled up. The power source changes what the whole vehicle can afford. An RTG gives the same power day and night, so the battery only has to buffer peaks. A solar rover has to store enough energy to get through the night.
*Try:* `python -c "from rover_sim.catalog.parts import load_catalog; c=load_catalog(); print([(p.id,p.mass_kg) for p in c.by_slot['power']])"`, then compare the watts each rover gets per kilogram of power hardware.

**Picking parts is not continuous optimization.** A design picks one item from each discrete list. There is no gradient between "MER wheel" and "Curiosity wheel", which is why we use a GA and treat one-hot encodings carefully. Synthetic variants fill the gaps, but the space stays combinatorial: about 7^10 combinations before variants, about 27^10 with 20 variants per slot.
*Read:* the "mixed-integer" sections of the BoTorch docs. They explain why BO usually fixes the discrete choices and tunes the continuous knobs.

**Compatibility as constraint satisfaction.** Each rule is a constraint on a function of several parts. For example, motor torque must be at least m·g·sin(θ)·r/n, and that depends on every slot's mass, the wheel radius and the wheel count. Returning *which* rule failed, with its value and limit, is what lets the self-fixing phase (Phase 6) pick a targeted repair.
*Try:* run `check_compatibility` on Perseverance with `motor_sojourner` swapped in and read the message.

## Decisions and trade-offs

- **The chassis carries the mass residual.** Published sub-system masses are rare, so the other slots are estimates and the chassis absorbs the difference from the published total. This makes the 20% mass test partly true by construction. What it really checks is the bookkeeping (counting wheels and motors per wheel), not the estimates. Every estimated part says so in `notes`.
- **The `power` slot holds both solar arrays and RTGs**, using a `kind` field, instead of a separate RTG slot. A rover has one primary power source, and keeping it in one slot means the search can trade solar against nuclear.
- **The suspension sets the wheel count** (6 or 8), so wheels and motors are counted per wheel. This covers the 4/6-wheel open question without adding a separate knob.
- **YAML rather than JSON for the catalog**, so estimates can sit next to the numbers as comments. The catalog version is a content hash, so every run records exactly which numbers it used.
- **Rejected for now:** a SQLite parts DB. Plain files in git are enough for v1. SQLite comes in Phase 5, for the experience log.

## Check yourself

1. Why does `WHEEL_CLEARANCE` bound clearance/diameter from both sides? What goes wrong physically at each end?
2. If you double the wheel diameter and keep the motor, which rule is likely to trip first, and why?
3. Why does the encoder decode with argmax instead of thresholding at 0.5?

## Where it can break

- Most sub-system masses, wheel torques and power draws are estimates. The catalog is plausible, not authoritative.
- The compatibility rules use simple formulas: a constant 2× array deploy factor, a single design slope, a fixed heater duty. Real rovers carry much more detailed margin policies.
- Synthetic variants interpolate each field on its own, so a variant can pair a small wheel diameter with a large mass. That is physically odd but inside the envelope.
- The lunar mission treats a 24 h planning window inside a lunar day as a "sol". Lunar night survival is not modelled.
