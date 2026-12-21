# Phase 10: Real terrain, physics v2 and three new components

## 1. What we built
- **Real terrain from real data.** We downloaded HiRISE stereo DTMs (Jezero, two Gale), MOLA tiles and the Perseverance and Curiosity traverse layers (about 1.33 GB, in `runs/external/`, gitignored; checksums in `docs/data_provenance.md` §5). `external_data.lonlat_to_dtm_xy` projects each traverse point into DTM pixels with the PDS equirectangular formulas. `dtm_route_profile` finds the longest stretch of the path inside valid DTM data and samples slope, side slope, heading change and elevation every 5 m. `build_route_file` caches 3 km of it as a small JSON in `catalog/routes/`, with both input digests. Missions name a route (`terrain.route: jezero_m20_v1`), so CI never needs the 1 GB of source files. Rebuild with `python scripts/data/fetch_external.py --build-routes`.
- **Terrain realism** (`terrain.py`). Each feature is opt-in and draws from its own seeded stream, so terrains that don't ask for it are unchanged:
  - Golombek–Rapp rocks: cumulative fractional area F(D) = k e^(−qD), q = 1.79 + 0.152/k, number density dN = −4 dF / (π D²), rock height = D/2.
  - A lateral position `rock_y_m` for every rock.
  - Ripple fields: drift sand plus a stoss-flank climb and a bump height, placed only where the planner would accept them.
  - Crater rims at 0.036 D (Pike 1977), either crossed (pitch bump) or skirted (side slope).
  - Heading changes along the route.
  - `profile_stats`: slope mean, standard deviation and correlation length, to compare a procedural AR(1) route with a DTM.
- **Catalog v2** (`catalog/v2/`, now the default; v1 is frozen). It adds three slots, appended so the first ten keep their order:
  - `avionics`: always-on power, MIPS, minimum and maximum temperature, dose tolerance.
  - `navigation`: blind / teleop / stereo / lidar, hazard range, avoid fraction, processing time.
  - `steering`: skid / Ackermann / explicit, steered wheels, power, yaw rate.

  Wheels gain grouser height, grouser count and material. Suspension gains `rigid` and `travel_m`. All seven flown rovers are reconstructed with cited or flagged-estimated values. Their masses still sum exactly to the published figures and their always-on power is unchanged: the new parts were carved out of the chassis residual. Lunokhod-1's body no longer overlaps its wheels (1.3 m wide on a 1.6 m track).
- **Component limits always apply.** The avionics minimum and maximum temperature tighten the mission's limits, which feeds COLD_SOAK and OVERHEAT. Its dose tolerance tightens RADIATION_DOSE. The neutral `<slot>_none` parts that a v1 catalog receives carry no limits.
- **Physics v2** (`physics: v2`, needs `drive_model: terramechanics`; `physics.segments_v2`):
  - suspension load sharing on rough ground (per-wheel loads W(1 ± d));
  - geometric step climb;
  - grouser thrust;
  - wheel material on rigid ground;
  - ice friction that depends on temperature;
  - slip–sinkage;
  - a 60% slip fault;
  - skid / Ackermann / explicit turning costs;
  - stop-and-look autonomous navigation, with rock avoidance and switchbacks;
  - rocks that hit one wheel line or pass under the belly;
  - signed roll from one-side rock lift;
  - dynamic tipping from speed over bumps, relative to g.
- **Missions.**
  - New: `mars_jezero_real_v1` (Perseverance's real route), `mars_gale_real_v1` (Curiosity's real route up lower Mount Sharp) and `mars_steep_traverse_v1` (a crater-wall contour drive where TIP_OVER finally happens).
  - Hardened with physical reasons: `lunar_south_pole_v1` (crater-saturated highlands, ejecta boulders, stereo blind in shadow) and `europa_ice_v1` (sublimation-sculpted ice roughness, ice blocks, part dose tolerance).
- **Downstream.**
  - `synthetic.NUMERIC_FIELDS` has the new slots; integer fields are rounded.
  - The GNN graph has 13 nodes and 7 new edges, plus nav/steering kind features.
  - `experience.py` tolerates pre-v2 rows.
  - Old surrogate and generative checkpoints no longer load because the design vector grew. Retrain them.

Outcomes, catalog v2, seeds 0 and 1 (flown rovers at seed 0, then 300 random valid designs):

| Mission | Flown rovers (seed 0) | Random-valid success | Failure mix (600 runs) |
|---|---|---|---|
| mars_jezero_real_v1 | Perseverance, Curiosity, Yutu-2 SUCCESS; MER SLOPE_STALL @55%; Lunokhod ENERGY_DEATH; Sojourner, Pragyan COLD_SOAK | 20% | OVERHEAT 131, COLD_SOAK 122, SLOPE_STALL 89, ROCK_BLOCK 72, ENERGY_DEATH 36, TIMEOUT 27, TIP_OVER 2 |
| mars_gale_real_v1 | Perseverance, Curiosity SUCCESS; MER SLOPE_STALL @12% (Mount Sharp grade); Yutu-2 ROCK_BLOCK @70%; Lunokhod ENERGY_DEATH; Sojourner, Pragyan COLD_SOAK | 19% | OVERHEAT 126, SLOPE_STALL 109, COLD_SOAK 106, ROCK_BLOCK 85, ENERGY_DEATH 36, TIMEOUT 24, TIP_OVER 2 |
| mars_steep_traverse_v1 | Perseverance, Curiosity, MER, Yutu-2 SUCCESS; Sojourner, Lunokhod COLD_SOAK; Pragyan ROCK_BLOCK | 22% | OVERHEAT 135, COLD_SOAK 110, ROCK_BLOCK 101, ENERGY_DEATH 43, SLOPE_STALL 37, TIMEOUT 25, **TIP_OVER 19** |
| lunar_south_pole_v1 (hardened) | Perseverance, Curiosity SUCCESS; Lunokhod ROCK_BLOCK; MER, Sojourner, Yutu-2, Pragyan SLOPE_STALL | 15% (was 43%) | ROCK_BLOCK 238, SLOPE_STALL 134, TIMEOUT 53, ENERGY_DEATH 47, MOTOR_FAILURE 22, COLD_SOAK 14, TIP_OVER 4 |
| europa_ice_v1 (hardened) | Perseverance SUCCESS; Curiosity ENERGY_DEATH @58%; solar rovers ENERGY_DEATH; Pragyan ROCK_BLOCK | 22% (was 35%) | RADIATION_DOSE 256, SLOPE_STALL 93, ROCK_BLOCK 81, TIMEOUT 16, ENERGY_DEATH 16, TIP_OVER 5 |

The new Mars missions opt in to the hot case (`electronics_max_c: 50`), so OVERHEAT shows up there: a small body bolted to an MMRTG cooks. Before phase 10, TIP_OVER had occurred in 0 of ~660k simulations.

## 2. Concepts you now own
- **Rock abundance k.** k is the fraction of the ground covered by rocks. One number fixes the whole size distribution because big rocks are rarer in a predictable way: the curve steepens as k falls. *Why it matters:* a landing-site team quotes "k = 5%", and that is now a mission parameter. *Try:* `generate_terrain` with k = 0.02 and k = 0.12, then compare `len(rock_size_m)`.
- **Which wheel hits the rock.** A rock matters only if it lies under a wheel line, within (wheel width + rock diameter)/2 of it, or under the belly and taller than the clearance. Lifting one side rolls the body. The rocker-bogie differential passes on half of that roll; a rigid frame passes on all of it. On a side slope the side the rock is on decides whether roll is added or removed.
- **Step climb from statics.** A wheel on a step edge climbs while tan a ≤ (μ + P/W)/(1 − μ P/W), with h = r(1 − cos a). A rocker-bogie's partner wheels push (P/W = 2μ), so it climbs about 0.4–0.5 D. That matches the MuJoCo cross-check. The "1 D" marketing figure needs grousers hooking the rock edge.
- **Load sharing.** Sinkage grows faster than linearly with load (z ∝ W^(2/3) for n = 1). So two wheels at 1.35 W and 0.65 W lose more to rutting than two at W each. A suspension's job on rough ground is to keep d small; travel is the budget.
- **Slip–sinkage and the slip fault.** A spinning wheel digs a deeper rut. Thrust gains a longer shear patch, but bulldozing grows faster, so pull peaks and then falls. Real rovers stop driving when visual odometry reports more slip than a limit. The model does the same at 60%.
- **Gravity.** Traction, grade, sinkage load and bulldozing weight all scale with g. The climbable slope is therefore nearly body-independent (a test checks Mars vs Moon within 4°). What g changes is dynamic tipping: a bump's vertical acceleration 8 h v²/l² is compared with g, so Lunokhod at 0.28 m/s on the Moon loses far more margin than Curiosity at 0.04 m/s on Mars.
- **Autonomy costs speed.** Stop-and-look driving takes step / v + processing per step of hazard_range / 2. The catalog's `processing_s` values reproduce the published rates: MER ~10 m/h, Perseverance's AutoNav ~120 m/h. The navigation part only pays off where hazards are dense.
- **Byte identity.** The new slots get neutral placeholders on v1 catalogs, and `Design.canonical` drops them, so hashes are unchanged. All new terrain streams are separate RNGs, and every new mechanism is gated. Result: the 9 untouched missions give identical results on catalog v1 (`tests/snapshots/v1_results_pre_phase10.json` was recorded before any change).

## 3. Decisions and trade-offs
- **Catalog v2 instead of editing v1.** It keeps every old run reproducible and lets the byte-identity test compare against the pre-change code. The cost is that two catalogs coexist, and v1 designs cannot be resolved against v2.
- **Loads and limits always, behaviour only in v2.** Power, mass, minimum temperature and dose tolerance are facts about a part, so they apply on every mission. The hot case stays opt-in per mission, as in phase 9. The avionics maximum tightens it only where the mission sets `electronics_max_c`. Applying it everywhere made every flown rover OVERHEAT on `lunar_daylight_v1`, including Yutu-2 and Pragyan, which really did drive in lunar daylight. Their radiators are what the lumped hot-case model leaves out. Where the hot case is on, a Sojourner-size body bolted to an MMRTG reaches ~160 °C, and about 40% of random Mars designs are like that.
- **Real routes are cached, not computed at run time.** Profiles are a few kB and the DTMs are hundreds of MB. Provenance (digests, start index, method, raw slope maxima) travels with the profile.
- **Ground planning is a mission parameter** (`ground_avoid_fraction`). The v1 model said "the path is pre-planned around big rocks". Golombek rocks are real counts, so the share of wheel hazards the ground team removes has to be explicit: 0.9 for Mars with navcam stereo, 0.85 at the lunar pole, 0.7 on Europa. It is zero in shadow, because planners need images too.
- **Slip-sinkage does not feed compaction.** If the extra rut is fed into compaction resistance (∝ z²), pull collapses: MER could not climb 2° on firm soil. The extra sinkage is excavated soil (Lyasko 2010), so it lengthens the shear patch and feeds bulldozing only.
- **Hardening by physics, not by fiat.** The lunar pole got craters, ejecta boulders and dark hazard cameras. Europa got honest ice friction (which made it *easier*: μ ≈ 0.5 at 110 K) and then penitente-like roughness and ice blocks. No compatibility rule was changed.

## 4. Check yourself
1. Why does Europa's ice become *grippier* in physics v2, and what made the mission harder anyway?
2. A rock 0.25 m tall sits 1.1 m left of the path centreline. Does it matter to Curiosity (track 2.3 m, wheel width 0.4 m)? To MER (track ~1.2 m)?
3. Why can a lidar rover cross a permanently shadowed stretch that blinds a stereo rover, and which field in the catalog encodes it?
4. Name two reasons the same rover's TIP_OVER margin is lower on the Moon than on Mars for the same terrain.
5. A v1 design `{10 slots}` and the same design with `avionics: avionics_none` added: same hash? Why does that matter for the experience database?

## 5. Where it can break
- Suspension spread factors (0.15 / 0.35 / 0.9), roll shares, dynamic gains, the slip-sinkage coefficient (0.6), the grouser law and the material factors are engineering estimates. Each is a single constant in `physics.py` / `terramechanics.py`, documented where it is defined.
- Real routes:
  - The MSL layer has no sol field, so drive order is file order.
  - DTM/traverse registration error can put segments on scarp edges; slopes are clipped at 30°.
  - Rocks, soil and ripples on the real routes are still procedural.
- Dynamic tipping uses a single-bump vertical-acceleration estimate, not a dynamic simulation. The MuJoCo tier is the check for that.
- The navigation model has no localisation error and no false positives. Switchbacks are taken only where the straight segment stalls, without checking whether they are wise.
- Ice friction is a linear fit to ice-on-ice data (Schulson & Fortt 2012). Metal-on-ice and spiked wheels are not modelled.
- TIP_OVER still needs side slopes above ~30°. Most designs have static roll limits of 40–60°, so it stays a minority mode (about 4% of random valid designs on `mars_steep_traverse_v1`).
- The default catalog changed to v2 (13 slots):
  - Surrogate and generative checkpoints trained before this phase no longer load.
  - The design vector, GNN node count and experience-DB columns all grew.
  - Experience databases created before v2 must be rebuilt (their tables lack the new `p_*` columns).
