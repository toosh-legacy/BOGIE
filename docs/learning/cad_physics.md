# From CAD to physics: driving the CAD rover in MuJoCo

Code: `src/rover_sim/geometry/cad.py` (B-rep, mass properties, tessellation) · `src/rover_sim/fidelity/mujoco_rover.py`
(CAD → articulated MJCF → route drive) · `src/rover_sim/fidelity/multifidelity.py` (fast sim ↔ MuJoCo loop)
· tests: `tests/test_mujoco_rover.py`, `tests/test_multifidelity.py`
· scripts: `scripts/physics/validate_physics.py`, `scripts/physics/multifidelity_run.py`, `scripts/physics/mujoco_drive_demo.py`

![MuJoCo drive of the CAD Curiosity over the rockiest 12 m of a Mars route](../img/mujoco_drive.gif)

## Why CAD alone is not a physics simulation

A CAD model (here OpenCascade B-rep solids built with build123d) is **geometry**: exact surfaces,
volumes, centroids and inertia integrals. It answers "does it fit?", "what does it weigh, where is
the centre of mass?", "do the wheels hit each other?". It has no time, no forces, no contact, no
joints that move, no motors and no ground. To know whether the rover *climbs* a 20° slope you
need to integrate Newton–Euler equations with contact and friction over time - a physics engine.

So the pipeline is: **CAD supplies the bodies, MuJoCo supplies the dynamics.**

## The pipeline (`mujoco_rover.build_model`)

1. **B-rep → rigid bodies.** `build_rover_solid` tags every solid with the articulated body it rides
   on (`Part.body`: chassis, `rocker_L`, `bogie_L`, `strut0_L`, `wheel_L0`, ...). Mast, arm, array/RTG,
   comms, navigation cameras and avionics ride on the chassis; steering actuators ride on the link
   that carries their corner wheel.
2. **Mass properties from OpenCascade.** `cad.part_mass_properties` spreads each catalog mass group
   over its solids by volume and takes the inertia tensor from OCCT's exact volume integral
   (`BRepGProp.VolumeProperties`), scaled by that density. Bodies combine their parts with the
   parallel-axis theorem and go into MJCF as `<inertial fullinertia=...>`. Test: the CAD wheel's
   I_yy equals m r²/2 to 0.1 %; total mass equals the layout mass exactly (uncovered mass → chassis).
3. **B-rep → meshes.** `cad.tessellate_part` runs OCCT's incremental mesher. MuJoCo uses the convex
   hull of each mesh for collision (wheels ≈ 42-gon prisms, chassis box, suspension links); the rest are
   visual-only meshes. `write_mjcf_bundle` writes the MJCF + one OBJ per part for MuJoCo's viewer.
4. **Joints and actuators.** Rocker-bogie: rocker hinges at the CAD pivot, left and right rockers
   coupled by an equality constraint `q_L = -q_R` (the differential bar), bogie hinge at the CAD bogie
   pivot. Independent suspension: a vertical slide per wheel with a spring (3 cm static sag) and
   damper (ζ = 0.7). Wheels: hinges driven by velocity servos saturating at the **motor part's stall
   torque**.
5. **Terrain.** The route's centre-line elevation (integrated from per-segment slope) and side slope
   (interpolated between segment centres) become **heightfields, one per 5 m segment**, so each segment
   carries its own friction. Rocks are half-buried ellipsoids at their route position: lateral position
   from the terrain if it has one, else seeded in a corridor of ±0.75 × track. Like the fast simulator's
   planner, isolated rocks above the rover's rock limit are removed (driven around); clusters stay.
6. **Gravity** is the mission body's (`mission.gravity_mps2`), not rotated - slopes are real geometry.
7. **Drive** (`drive_route` → `DriveResult`). Place the rover on the plane fitted under its wheels,
   settle 1 s, command constant wheel speed, step at a fixed 2 ms until it covers the section, tips
   (chassis up-axis z < 0.5), or makes < 10 % of commanded progress in 6 s (stuck; *high-centred* if the
   belly or a link is touching terrain). Records distance, max roll/pitch, per-wheel load share (and
   the lowest instantaneous share - a lifted wheel), tractive energy (positive actuator work / 0.35),
   sim time and wall time. Deterministic: same inputs → bit-identical results (tested).

### Contact mapping (`_contact_model`)

| mission drive model | sliding μ per segment | wheel-hinge drag torque |
|---|---|---|
| empirical | grip × (1 − soil slip of the segment) - the fast sim's traction coefficient | crr × static wheel load × r |
| terramechanics | grouser × (tan φ + c·b·L / W_wheel) - Mohr-Coulomb shear limit of that segment's soil | (compaction + bulldozing + internal rolling) × (r − sinkage), Bekker, at static load |

Rocks get the bare wheel grip. Rolling resistance is joint drag rather than MuJoCo's contact rolling
friction on purpose: with elliptic friction cones, rolling friction shares the cone with sliding and
steals traction (an 18° ramp became unclimbable at μ = 0.58 before this change).

### Speed

Real rovers crawl (~4 cm/s). We drive at a fixed Froude number, v = 0.3 √(g r) (0.1–0.3 m/s), so
v²/(g r) ≈ 0.09 - still quasi-static - and a 12 m section takes ~5–20 s of wall time on one CPU core.
Heightfield cells are 0.5 r (4–15 cm): finer cells multiply heightfield–hull contacts for little gain.

## What B-rep → mesh → MJCF loses

- **Exact surfaces → convex hulls.** Grousers and concave features vanish from collision; wheel
  traction comes from μ instead of grouser interlock (so step climbing is a lower bound).
- **Soft contact.** MuJoCo contacts are slightly compliant and allow a little creep under high
  friction utilisation; good for stability, slightly pessimistic for traction-limited climbs.
- **Rigid ground.** No sinkage, ruts, bulldozing or slip-sinkage in the contact itself. Soil enters
  only as μ and hinge drag (table above). **Terramechanics stays in the fast simulator**; MuJoCo adds
  what the fast simulator cannot do: 3-D multibody dynamics - load transfer through the linkage,
  wheels lifting, combined grade + cross-slope friction demand, rocks under one wheel line, belly
  strikes.
- **One drag value per wheel** for the whole section (a hinge has one frictionloss), and a
  Coulomb limit with no slip–thrust curve (Janosi), so slip energy is under-counted versus the fast sim.
- **No steering, no motor power limit** beyond stall torque, no thermal/electrical model.

## How the two are combined

- `validate_physics.py --drives` checks the tiers against each other on identical route windows.
- `fidelity.drive_verify` re-checks a design by driving the route's worst windows.
- `multifidelity.run_loop`: fast sim screens → surrogate ranks → MuJoCo verifies the top of the ranking
  → a logistic fidelity-correction model (`FidelityCorrection`, on physics margins including the
  friction-cone margin) re-ranks the queue after each verdict → picks are the best verified passes.

## Results

### Fast simulator vs MuJoCo on the same route windows (`scripts/physics/validate_physics.py --drives`)

7 flown rovers × 3 missions (mars_rocky, mars_jezero_delta, lunar_south_pole) × 3 windows (steepest,
rockiest, worst side slope, 12 m each) = 63 drives. Output: `runs/summaries/physics_validation.json`
(`route_drives`) and `physics_validation_drives.png`.

| | |
|---|---|
| pass/fail agreement | **78 %** (49/63) |
| fast pass → MuJoCo pass | 48 of 51 |
| fast pass → MuJoCo fail | 3 (2 stall, 1 tip) - all on a 20° climb with 10° side slope and ~23 % soil slip |
| fast stall → MuJoCo pass | 5 (lunar south pole, terramechanics, small wheels) |
| fast rock-block → MuJoCo pass | 6 (small rovers, Jezero / lunar) |
| tractive energy MuJoCo / fast (both pass) | median **0.68**, IQR 0.54–0.86 (n = 48); 0.83–1.22 on the rock windows of mars_rocky |
| wall time per 12 m drive | median **11 s**, max 20 s (one CPU core, 2 ms step) |

The three disagreement groups are each explainable, and each points at a different model limit:

1. **Fast pass → MuJoCo slide (combined friction demand).** The fast simulator checks traction along
   the path only. On a 20° climb with a 10° cross slope, the grade pull (≈ 0.38 W) and the cross-slope
   pull (≈ 0.17 W) share one Coulomb cone: √(0.38² + 0.17²) ≈ 0.42 W > μN ≈ 0.39 W, so the light
   rovers slide (and Yutu-2 slides sideways into a roll). This is real physics the fast model misses;
   `multifidelity.hf_features` includes this friction-cone margin.
2. **Fast stall → MuJoCo pass (soil).** Rigid ground cannot reproduce slip-sinkage stalls in soft
   regolith; the Bekker drag and Mohr-Coulomb μ only cover part of it. Expected: terramechanics stays
   in the fast simulator.
3. **Fast rock-block → MuJoCo pass (3-D rock placement).** The fast simulator assumes every rock in a
   blocked segment must be climbed. In 3-D, rocks at seeded lateral positions often pass between the
   wheels or under the belly. Partly an artefact of seeded lateral positions.

Energy: MuJoCo is lower mainly because the fast simulator charges slip energy (wheel travel /
(1 − slip), plus load-induced slip) that a Coulomb contact barely produces, most of all for small
wheels in soft soil (Sojourner on Jezero: 0.11). On firm ground with rocks the two agree within ±20 %.

### Multi-fidelity loop vs fast-sim-only (`scripts/physics/multifidelity_run.py`)

2 missions (mars_rocky, lunar_south_pole) × 3 seeds, k = 3 picks per arm. Both arms share the same
screen: 300 random designs plus 40 surrogate/GA candidates fast-simulated (equal fast-sim budget).
Output: `runs/summaries/multifidelity.{json,png}`.

| | fast-sim only | multi-fidelity |
|---|---|---|
| top-3 picks failing the MuJoCo drive on the search route | **3 / 18** (2 runs of 6; mars_rocky seeds 0 and 2) | 0 by construction |
| held-out MuJoCo pass rate (2 unseen terrain seeds, steepest window) | 94 % | **100 %** |
| held-out fast-sim score | 0.744 | **0.764** |
| fast-sim score on the search route | 0.959 | 0.956 (−0.003) |
| extra cost | - | 3.3 MuJoCo drives, ~26 s per run (screen itself ~7 s) |

When a top design failed, the correction model learned from it right away. In mars_rocky seed 0 it
skipped from rank 1 to rank 24 and rank 29, past designs with the same failing margins. The lunar
runs had no MuJoCo failures, so the two arms picked the same designs. Six runs are a small
sample: the effect is real but modest, and it shows up only on missions whose hardest windows mix
grade and cross slope.


## Generated designs through CAD and MuJoCo (`fidelity/design_pipeline.py`)

Until now only the seven flown rovers became CAD models. `run_pipeline` now builds the B-rep of any
design (including the cVAE's), checks it, drives it and exports it:

```
generate (cVAE) ──► fast sim, 3 seeds ──► build_rover_solid + feasibility ──► drive_route (hardest window) ──► STEP + GLB
                         robust?                 CAD go / no-go                  pass / stall / high-centre / tip
```

`geometry.cad.feasibility` is the CAD go/no-go. Each check catches something the fast simulator's
lumped parameters cannot see, and all seven flown-rover reconstructions pass every check:

| Failure | Test | Why the fast sim misses it |
|---|---|---|
| `wheel_collision` | a wheel overlaps any other solid, or two tyres are < 5 mm apart | wheels are a radius and a count, not solids |
| `motion_collision` | solids on different articulated bodies overlap (e.g. a steering actuator inside the chassis), apart from links meeting at pivots | there are no bodies |
| `ground_contact` | a non-wheel solid within 5 mm of flat ground at rest (low RTG, drooping arm) | only body clearance is modelled |
| `articulation` | swinging a rocker (with its bogie) or a bogie by ±5° drives a wheel into the chassis or a neighbour | no suspension kinematics; MuJoCo's rover parts do not self-collide either |
| `mass_mismatch` | CAD CoM more than 5% of the wheelbase from the layout CoM, or mass off by > 2% | the stability model would be using wrong numbers |

The articulation threshold is low because the CAD is schematic: the Sojourner reconstruction's body
overhangs its wheels by 2 cm and collides at 10°. The report also gives the free swing (5, 10 or 20°)
and warns, without failing, when the CAD bounding box differs from the layout's by > 10% (usually a
navigation camera drawn above the mast head).

Results (`scripts/ml/generative_cad_eval.py`, `generative_cad.json`; 3 missions × 40 designs per arm):

| Arm (3 missions × 40 designs) | Fast sim: robust success | CAD feasible | Fast-sim successes failing CAD | MuJoCo pass (hardest 12 m window) | End-to-end survival |
|---|---|---|---|---|---|
| Random valid designs | 7.5% | 84.2% | 2 / 9 | 5 / 7 | 4.2% |
| cVAE + surrogate ranking | 85.0% | 99.2% | 1 / 102 | 34 / 45 | 61.0% |
| cVAE + surrogate ranking + CAD filter | 85.0% | 100% | 0 / 102 | 34 / 45 | 61.4% |

Failure modes among the 19 random designs that failed CAD (a design can fail several): ground
contact 11, wheel collision 8, motion collision 3, mass mismatch 3. Two of the nine random designs
that passed the fast simulator on every seed failed CAD, both because the chassis box overlapped the tyres (one also had steering actuators inside the chassis). The guided cVAE produced one CAD failure in 120 (a body–tyre overlap on the steep traverse).

The web viewer gets the same treatment: `scripts/web/export_web.py` builds each mission's 12 generated
designs as solids, writes a compact GLB (one mesh per part, no normals, ~40 kB per rover;
6.8 MB for 168 rovers), stores the CAD verdict and drives up to 3 per mission in MuJoCo. In the
last export 155 of 168 (unguided) generated designs passed CAD and 40 of 42 drives passed.

## Limits and next steps

- Sections are 12 m; whole-route MuJoCo drives (km) would take hours per design.
- Rock shapes are ellipsoids; lateral rock positions are seeded unless the terrain provides them.
- A deformable-terrain engine (e.g. Project Chrono SCM, or a Bekker contact model inside MuJoCo via
  a plugin) would close the soil gap; the drag/μ mapping is the cheap stand-in.
- CAD feasibility is judged on schematic solids (boxes, cylinders, bars); interference between payload
  parts rigidly mounted on the same body (mast through a solar array, arm stowed against the chassis)
  is ignored as a drawing simplification. A detailed CAD of each part would make the checks binding.
- Generated designs are driven on one window of one terrain seed; failures there are real, passes are
  not a whole-route guarantee.
- The fidelity-correction model has very few labels per run (≤ 8); it is a re-ranking prior, not a
  classifier to trust on its own.
