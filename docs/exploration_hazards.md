# What can stop a rover: a hazard map for any exploration mission

BOGIE started as a Mars traverse. A design loop worth generalizing needs to know *everything* that can end or degrade an exploratory rover mission on any body. This page lists those factors, says which ones BOGIE simulates today and how, and explains how the simulations fit together.

Status key: **Modelled** = in the simulator and tested · **Partial** = a simplified version exists · **Not yet** = known gap.

## How the simulation works

A *design* is 13 part slots (catalog v2 added avionics, navigation and steering) plus 2 settings: array tilt and drive speed. A *mission* is a YAML file with the body, terrain, soil, environment preset, time limit and mass cap. The pipeline:

1. **Compatibility rules** (`compat.py`) reject designs that cannot be built: over the mass cap, motors too weak, battery can't cover a night, wheels too small for the clearance.
2. **Terrain** (`terrain.py`) generates a seeded route of 5–10 m segments. Each segment has a slope, a side slope, a soil type (firm or soft patch), and rocks with a size distribution. Science stops are placed along the route.
   - Phase 10, opt-in per mission: Golombek–Rapp rock abundance with each rock's lateral position, ripple fields, crater rims, heading changes, and **real routes**: slope, side slope and heading of Perseverance's and Curiosity's actual paths over HiRISE DTMs (`catalog/routes/`).
3. **Per-segment physics** (`physics.py`, `terramechanics.py`):
   - Wheel–soil forces give slip, speed, drive power, or a stall.
   - Rocks bigger than the wheels can climb force a detour or a block.
   - Static tip margins check whether the rover rolls over.
   - **Physics v2** (`physics: v2`, phase 10): suspension load sharing, geometric step climb, grousers, wheel material, temperature-dependent ice friction, slip–sinkage, a slip-fault limit, steering costs on turns, autonomous navigation (slower, but routes around rocks; stereo is blind in shadow), rocks that hit one wheel line, and dynamic tipping from speed over bumps.
4. **Time stepping** (`simulator.py`) drives each rover on its own clock: drive in daylight, stop for science, sleep through the night.
   - Every step balances energy exactly: solar + RTG − loads → battery.
   - Every night checks heat: if heaters + RHUs + RTG waste heat can't keep electronics warm, the rover cold-soaks.
5. **Environment** (`environment.py`) changes conditions day by day:
   - Atmospheric dust (optical depth) and storms cut sunlight.
   - Dust settles on panels; occasional cleaning events restore them.
   - Seasons and storms shift temperatures.
   - The RTG decays, the battery fades, and wheels and motors wear with distance.
6. **Outcome:** either success or the *first* failure — energy death, slope stall, rock block, tip-over, cold soak, wheel failure, or timeout — with where it happened, the margins and a score.

Around that core:
- A **surrogate** (MLP or graph network) learns to predict outcomes in microseconds.
- A **search** (GA, BoTorch) proposes designs; the simulator verifies them.
- **MuJoCo** re-checks winners with full rigid-body physics.
- **OpenCascade CAD** checks the parts physically fit.
- **JAX** gives the same physics with gradients and accelerator speed.

## The hazard map

### 1. Ground and mobility

| Factor | What it does | Status in BOGIE |
|---|---|---|
| Soil bearing / sinkage | Soft ground swallows wheels and raises resistance | **Modelled**: Bekker pressure–sinkage, 10 soils (incl. lunar polar, Titan organic sand) |
| Soil shear strength | Limits traction, so slopes become impassable | **Modelled**: Mohr–Coulomb + Janosi slip |
| Loose drift / sand ripples | Embedding (Spirit at Troy, Opportunity at Purgatory) | **Modelled** (v2): ripple fields = drift sand + stoss-flank climb + bump height; slip fault at 60% |
| Slope (pitch) | Traction and torque limits | **Modelled** |
| Side slope (roll) | Tip-over, sideways slip | **Partial**: static + rock-lift + dynamic tip modelled; `mars_steep_traverse_v1` makes TIP_OVER happen; lateral slip still not |
| Rocks / obstacles | Block, detour, high-centring | **Modelled**: Golombek–Rapp size–frequency (v2), lateral position (wheel line vs belly), geometric step climb, ground + onboard avoidance, MuJoCo check |
| Sharp rocks | Wheel puncture and tear (Curiosity 2013–17) | **Modelled**: pressure-scaled wear → WHEEL_FAILURE |
| Bedrock / duricrust | Hard ground; little sinkage, high traction | **Modelled** (soils) |
| Ice / regolith-ice mix | Low friction, very high strength | **Modelled**: `water_ice` (rigid, mu ~0.25), `ice_regolith_mix`; Europa mission |
| Crevasses, voids, lava tubes | Sudden loss of vehicle | **Not yet** |
| Repeated passes (multipass) | Soil compaction changes traction | **Not yet** |
| Slip–sinkage coupling | Spinning wheels dig in | **Modelled** (v2): z = z0 (1 + 0.6 s) feeds shear patch and bulldozing |
| Suspension load sharing | Uneven ground overloads some wheels | **Modelled** (v2): rocker-bogie / independent / rigid spread vs travel |
| Grousers, wheel material | Thrust in soil; grip on rock and ice | **Modelled** (v2): grouser height/count; material factor on rigid ground; rubber brittle below −60 °C |
| Crater rims | Pitch bumps, rim-skirting cross slope | **Modelled** (v2 terrain) |
| Real terrain | Measured slopes, not statistics | **Modelled**: Jezero + Gale routes from HiRISE DTMs |

### 2. Energy

| Factor | What it does | Status |
|---|---|---|
| Day length / night length | Sets how long the battery must last | **Modelled** (per body) |
| Solar irradiance with distance from the Sun | Mars gets 43% of Earth's sunlight, Jupiter ~4% | **Modelled** (body catalog `catalog/bodies/`) |
| Atmospheric optical depth | Dust and haze cut array output | **Modelled**: seasonal tau and storms |
| Global dust storms | Weeks of near-darkness (Opportunity 2018) | **Modelled**: preset |
| Dust settling on arrays | Slow power loss, random cleaning | **Modelled** |
| Sun elevation / latitude / season | Low sun at poles, polar night | **Partial**: fixed sun elevation per mission (lunar pole 3 deg); seasons via tau only |
| Terrain shadowing (craters, PSRs) | No sun at all in shadowed regions | **Partial**: `shadow_fraction` of route segments get no sun (seeded); stereo navigation and ground planning are blind there (v2), lidar is not; no shadow-map geometry, no extra PSR cold |
| RTG decay | Pu-238 half-life + thermocouple loss | **Modelled** |
| Battery fade / cold capacity loss | Capacity drops with cycles and cold | **Partial**: cycle fade only |
| Power for science, comms, heaters | Competes with driving | **Modelled** |

### 3. Thermal

| Factor | What it does | Status |
|---|---|---|
| Night cold | Electronics and batteries freeze | **Modelled**: cold-soak check against max(mission, avionics part) minimum temperature |
| Day/night swing | Thermal cycling fatigue of solder and joints | **Not yet** |
| Storm thermal effects | Warmer nights, cooler days | **Modelled** |
| Lunar night (~14 Earth days, ~-170 °C) | Most solar rovers can't survive without RHUs | **Partial**: `lunar_south_pole_v1` (~9-day night, -200 °C), lumped thermal |
| Extreme heat (Venus ~460 °C, Mercury day) | Electronics overheat | **Partial**: `OVERHEAT` (hot-case box temperature vs `electronics_max_c`, tightened by the avionics part's maximum where the mission opts in (the three phase-10 Mars missions do: a small body around an RTG cooks)); Atacama mission; no Venus |
| Thick atmosphere (Titan, Venus) | Convective heat loss | **Partial**: body `convection_multiplier` on box conductance (Titan 3, Earth 1.5) |

### 4. Atmosphere and weather

| Factor | What it does | Status |
|---|---|---|
| Wind | Loads on arrays and masts, sand transport | **Not yet** |
| Dust devils | Clean arrays (helpful), small loads | **Partial**: cleaning events only |
| Precipitation (Titan methane rain) | Wet ground, visibility | **Not yet** |
| Pressure / density | Drag, convection, aerial scouts | **Not yet** |

### 5. Gravity and dynamics

| Factor | What it does | Status |
|---|---|---|
| Surface gravity | Traction ∝ weight; low g means low traction, easier tipping in rough motion | **Modelled** (body catalog: Moon, Mars, Earth, Europa, Titan) |
| Microgravity (asteroids, comets) | Wheels barely grip; hopping locomotion needed | **Not yet** |
| Dynamic tipping, bouncing | Speed over bumps | **Modelled** (v2): bump acceleration 8 h v² / l² vs g, by suspension kind; MuJoCo tier for full dynamics |

### 6. Radiation and space environment

| Factor | What it does | Status |
|---|---|---|
| Total ionizing dose | Electronics degrade over the mission | **Partial**: `RADIATION_DOSE` = body rate × chassis shielding × time vs min(mission, avionics part) tolerance |
| Single-event upsets | Resets, safe-mode days lost | **Not yet** |
| Jupiter system radiation (Europa) | Mission-limiting dose in days or weeks | **Partial**: `europa_ice_v1` (~40 krad/day behind 100 mil Al, order of magnitude) |
| UV / atomic oxygen | Material degradation | **Not yet** |

### 7. Wear and ageing

| Factor | Status |
|---|---|
| Wheel wear (scaled by ground pressure) | **Modelled** |
| Motor and actuator degradation (Spirit's wheel, Opportunity's steering) | **Modelled**: slower driving + `MOTOR_FAILURE` (wear threshold or seeded random hard failure), opt-in |
| Bearing and gear wear, dust ingress | **Not yet** |
| Array degradation (UV, micrometeorites) | **Not yet** |
| Battery fade | **Modelled** |
| RTG decay | **Modelled** |

### 8. Operations and autonomy

| Factor | Status |
|---|---|
| Comm windows and relay availability (Earth-planet geometry, conjunction) | **Partial**: fixed comm hours per sol; no solar conjunction blackout |
| Drive time per sol (planning cycles) | **Modelled** (max drive hours) |
| Autonomy / hazard avoidance | **Modelled** (v2): navigation part (blind / teleop / stereo / lidar), stop-and-look speed from range and compute, rock avoidance, switchbacks |
| Steering and turning | **Modelled** (v2): skid (scrub energy), Ackermann (turning radius), explicit (point turns) |
| Localization error, getting lost | **Not yet** |
| Science stops and instrument time | **Modelled** |
| Faults and safe-mode recovery | **Not yet** |

### 9. Mission and system constraints

| Factor | Status |
|---|---|
| Launch / landing mass cap | **Modelled** |
| Stowed volume (fairing, lander deck) | **Not yet**: the CAD bounding box makes it possible |
| Parts physically fitting together | **Modelled**: CAD interference checks |
| Planetary protection (sterilization limits on materials) | **Not yet** |
| Cost and heritage of parts | **Not yet** |

## Generalizing beyond Mars

The simulator is already body-agnostic in its physics. Gravity, irradiance, day length, atmosphere, soils and the environment all come from the mission YAML. What remains Mars-shaped:

1. **Done (phase 9).** `catalog/bodies/` (mars, moon, europa, titan, earth) with cited gravity, day length, sunlight, atmosphere, temperatures, radiation dose rate and default soil; missions opt in with `body_ref:`.
2. **Mostly done (phase 9).** `OVERHEAT`, `RADIATION_DOSE`, `COMMS_LOSS` (blackout windows + minimum link rate), `MOTOR_FAILURE` appended to the enum, each opt-in per mission. `LOST` (localization) is still open.
3. **Environment presets per body:**
   - Lunar polar: low sun, permanently shadowed regions, crater shadow maps. *(Phase 9: `lunar_south_pole_v1`; shadow is a seeded route fraction, not a map.)*
   - Europa / Enceladus: ice, radiation, no solar. *(Phase 9: `europa_ice_v1`.)*
   - Titan: thick atmosphere, methane weather, no solar. *(Phase 9: `titan_dunes_v1`; no weather yet.)*
   - Earth analogs (Atacama, Antarctica): for validating against field-test data. *(Phase 9: `earth_atacama_analog_v1`; no field data compared yet.)*
   - Asteroids: microgravity, hopping.
4. **Locomotion types beyond wheels:** legs, tracks, hoppers, rotorcraft scouts. Each needs its own mobility model, so the part slot becomes "locomotion" with sub-kinds.
5. **Validation data:** Earth field tests (JPL Mars Yard, NASA desert RATS), published single-wheel soil-bin tests, and flown-rover telemetry (PDS) would turn calibration into validation.

## Reading a simulation result

- **Mode + position** ("COLD_SOAK at 320 m"): the first thing that went wrong, and where. Fix that before anything else; later problems are hidden behind it.
- **Margins:**
  - Energy margin: the lowest battery state of charge seen.
  - Stability margin: the smallest tip margin in degrees.
  - Thermal margin: spare heater watts on the coldest night.
  - A design that succeeds with thin margins is fragile on other seeds.
- **Score:** finishers score 0.5–1.0, made up of 25% time, 15% energy, 15% stability and 45% mass. Failures score up to 0.45, scaled by distance covered.
- **Seeds:** one seed is one random terrain and weather draw. Trust a design only across several seeds.
- **Surrogate prediction vs simulated score:** the gap between them is the model's optimism. Large gaps on search winners mean the search is exploiting model error — the headline experiment.
- **MuJoCo check:** a fast-simulator success that fails in MuJoCo means the cheap physics was too generous for that design.
