# Phase 9: Beyond Mars (bodies, new hazards, four off-Mars missions)

## 1. What we built
- **Body catalog.** `catalog/bodies/{mars,moon,europa,titan,earth}.yaml`, loaded by `rover_sim/catalog/bodies.py`. Each body has gravity, day length, daylight hours, sunlight at the body, atmosphere (none / thin / thick, transmission, pressure), day and night surface temperatures, radiation dose rate, a convection multiplier and a default soil. Every value has a citation in `sources`.
- **`Mission.body_ref`.** A mission that sets `body_ref: titan` gets every planet field it leaves out from the body file: gravity, sunlight, day length, temperatures, dose rate, convection and soil. Fields the mission sets itself always win. `body` is now a string, checked against the catalog. Missions without `body_ref` are unchanged.
- **Four new failure modes**, added at the end of `FailureMode` so the existing codes 1–8 keep their numbers. Each is switched on by a mission field and is off by default:

  | Mode | Mission field(s) | Rule |
  |---|---|---|
  | `OVERHEAT` | `electronics_max_c` (default 1000) | Checked each afternoon: hot-case box temperature = ambient + (avionics + comms + RHU + 2% of RTG waste heat) / (4 × box conductance) |
  | `RADIATION_DOSE` | `radiation_tolerance_krad` (default None) | Dose = body rate (behind 100 mil Al) × exp(-(areal − 0.69)/0.67) × Earth days; areal = chassis mass / chassis surface area |
  | `COMMS_LOSS` | `comms_min_kbps` (default None) | The design's radio rate is below the minimum, so it can't be commanded and fails at x = 0 |
  | (safe mode) | `comms_blackout_sols` (default []) | No driving inside the windows; survival loads continue. Dying in a window shows up as `ENERGY_DEATH` or `COLD_SOAK` |
  | `MOTOR_FAILURE` | `motor_failure_threshold` (default 0) | Needs a live environment. Fails on wear-out (`motor_factor(km)` < threshold) or a seeded random hard failure, hazard = wheels × `motor_degradation_per_km` |

- **Terrain shadow.** `shadow_fraction` of the route (seeded, smoothed noise; `shadow_corr_m` sets the stretch length) gets no sunlight.
- **Thick-atmosphere thermal.** `convection_multiplier` scales the warm-box conductance: Mars and vacuum 1, Earth 1.5, Titan 3.
- **Four new soils** in `terramechanics.SOILS`, all cited: `lunar_polar_regolith`, `water_ice` (rigid, mu ≈ 0.25), `titan_organic_sand`, `ice_regolith_mix`.
- **Four new missions**, all using `terramechanics`:
  - `lunar_south_pole_v1`: sun 3° up, 500 h of light then ~9 days of night at −200 °C, 35% of the route shadowed, 5 km, lunar ageing, motor failure on.
  - `europa_ice_v1`: 500 m on ice, ~4% of Earth's sunlight, 40 krad/day against a 30 krad tolerance, ground-in-the-loop driving (4 h per 85 h sol), Jupiter-occultation blackouts.
  - `titan_dunes_v1`: 1.35 g, 1.5 bar at 94 K, no usable solar, organic-sand dunes, ≥ 10 kbps direct-to-Earth link.
  - `earth_atacama_analog_v1`: 1 g, 40 °C afternoons against a +50 °C electronics limit.

Outcomes at seed 0 (flown rovers, then 300 random valid designs):

| Mission | Flown rovers | Random success | Random failure mix |
|---|---|---|---|
| lunar_south_pole_v1 | Curiosity SUCCESS; Perseverance MOTOR_FAILURE (seeded early draw); Lunokhod ENERGY_DEATH; MER, Sojourner, Yutu-2, Pragyan SLOPE_STALL | 45% | ENERGY_DEATH 69, SLOPE_STALL 49, MOTOR_FAILURE 30, COLD_SOAK 9, TIMEOUT 8 |
| europa_ice_v1 | Perseverance, Curiosity SUCCESS; the other 5 ENERGY_DEATH (solar) | 49% | RADIATION_DOSE 96, ROCK_BLOCK 36, ENERGY_DEATH 18 |
| titan_dunes_v1 | Perseverance, Curiosity SLOPE_STALL; Sojourner, Lunokhod COMMS_LOSS; others ENERGY_DEATH | 24% | SLOPE_STALL 136, COMMS_LOSS 81, ENERGY_DEATH 6, TIMEOUT 4 |
| earth_atacama_analog_v1 | Perseverance, Curiosity, Lunokhod, Yutu-2 OVERHEAT; MER SLOPE_STALL; Sojourner, Pragyan ROCK_BLOCK | 13% | OVERHEAT 141, SLOPE_STALL 57, ROCK_BLOCK 38, ENERGY_DEATH 17 |

## 2. Concepts you now own
- **Body vs mission.** Planet facts belong to the body. Choices like route, timeline and tolerances belong to the mission. *Why it matters:* one cited number feeds every mission on that body, so it can't drift between files. *Try:* add `catalog/bodies/enceladus.yaml` and a mission with only `body_ref`, `mass_cap_kg` and a terrain.
- **Opt-in hazards and bit-identity.** Every new mechanism defaults to "off", and the defaults are exact no-ops (for example, conductance × 1.0). The old missions were run on the old and new code with the flown rovers plus 120 random designs, seeds 0 and 1. The summaries and SoC traces came out byte-identical. *Why it matters:* past results and trained surrogates stay valid.
- **Hot case vs cold case.** A Mars warm box is insulated for −80 °C nights. Put it in a 40 °C desert and that insulation traps the avionics heat. The same conductance number cuts both ways, which is why Curiosity-class designs overheat in the Atacama.
- **Dose behind shielding.** Electronics doses are quoted behind a reference shield (100 mil Al) because unshielded surface doses are dominated by soft electrons that a box wall stops. The well-known "5.4 Sv/day at Europa" is a skin dose, not an electronics design number.
- **Seeded randomness that ignores batch order.** Random motor failures are seeded from (terrain seed, design hash), not from the design's position in the batch. A test confirms that `simulate()` and `simulate_batch()` agree.

## 3. Decisions and trade-offs
- **Body hazards stay out of `environment.py`.** The environment is per-sol weather and ageing, owned elsewhere. Body-level constants (dose, convection, shadow) live in `bodies.py` and the mission, and the simulator applies them.
- **Shielding comes from chassis mass / surface area.** There is no shielding part slot. The proxy rewards heavy chassis, which is physically right in direction but crude in size.
- **COMMS_LOSS is a capability gate at x = 0, not a time-varying link budget.** Blackouts don't fail a rover directly; they cost time and energy. This keeps the mode easy to read: "this radio cannot do this mission."
- **A hard motor failure ends the mission.** That is conservative: Spirit kept driving backwards, dragging its dead wheel.
- **Harsh bodies select RTG designs.** Compatibility rules (power budget, night battery) already reject most solar designs on Europa, Titan and the lunar night. So random-design success measures how RTG designs fare against terrain and hazards. On the lunar pole and Europa that is 45–50%, above the ~5–40% aim, because heavy RTG designs are shielded, warm and powered. No compatibility rules were relaxed.

## 4. Check yourself
1. Why can't `body_ref` change the result of `mars_rocky_v1`?
2. A Europa design passes compatibility but fails RADIATION_DOSE. Name two design changes that would fix it in this model, and say which one the real world would rather you made.
3. Why does Titan's convection multiplier barely matter for RTG rovers but kill solar ones (before compatibility even rejects them)?
4. Why is Curiosity OVERHEAT in the Atacama but fine on Mars, given the same hardware?

## 5. Where it can break
- Convection multipliers (1.5, 3), the hot-case factor (4) and the RTG coupling (2%) are engineering estimates, not measurements. OVERHEAT margins for flown rovers in the Atacama are within ±7 °C of the limit, so small changes flip outcomes.
- The Europa dose rate is order-of-magnitude, and its source figure is flagged as not independently located. The exponential shielding law fits trapped electrons only. It overstates shielding against galactic cosmic rays on the Moon and Mars, where no mission opts in.
- Shadow is a seeded fraction of the route with no geometry, sun azimuth or extra PSR cold. Its effect is decided by the segment at the start of each step.
- Titan has no methane rain, wind or density drag. Europa ice has no slope-dependent friction or temperature dependence. The lunar pole uses a fixed sun elevation all day.
- Adding modes grew `N_MODES` from 8 to 12. Surrogate checkpoints saved before this phase will not load, so retrain. `web/src/format.ts` lists only the 8 old modes, so the gallery will not label the new ones until that file is updated.
- The random-success test bounds (2–60%) are loose on purpose, because the flown-rover catalog is being re-checked in parallel.
