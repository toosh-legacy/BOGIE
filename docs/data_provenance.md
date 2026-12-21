# Data provenance

Where the physical numbers in BOGIE come from, and how far each one has been checked against a
published source. Last audited 2026-12-20, against NASA/JPL press kits and mission pages, the
NASA PDS/NTRS archives, ISRO, the USGS and peer-reviewed papers.

Status key:

- **verified**: the value matches a primary or authoritative source (link given).
- **corrected**: the value or citation was wrong and has been fixed in the repository. The note
  says what changed.
- **discrepancy**: a source disagrees with the value, but the value was left alone, either on
  purpose or because it is a model parameter. See [Open discrepancies](#open-discrepancies).
- **unverifiable**: no primary source could be found online. The value is plausible but unconfirmed.
- **estimated**: an engineering estimate, not a published number. The catalog flags these with
  `estimated: true` and explains them in `notes:`.

Most sub-system masses, power draws, torques and wheel widths are **estimates**. Space agencies do
not publish them at the level of detail of one part per slot. For each rover the chassis mass is the
residual that makes the parts add up to the published vehicle mass.

## 1. Rover headline facts (`catalog/v1/rovers.yaml`, `catalog/v1/parts.yaml`)

### Perseverance (Mars 2020)

| Item | Value used | Source | Status | Note |
|---|---|---|---|---|
| Rover mass | 1025 kg | [NASA Perseverance rover components](https://science.nasa.gov/mission/mars-2020-perseverance/rover-components/) | verified | |
| Envelope L x W x H | 3.0 x 2.7 x 2.2 m | same | verified | Appears only in the chassis source string. The body box is an estimate. |
| Wheel diameter | 0.525 m | same | verified | |
| Wheel width | 0.336 m | [Rankin et al. 2022, JPL](https://www-robotics.jpl.nasa.gov/media/documents/fmwi-rankin-2022-0225-final.pdf) (M2020 wheel 33.6 cm wide, 52.3 cm with grousers; MSL 40.0 / 50.0 cm) | **corrected** | Was 0.40 m, copied from Curiosity. |
| Batteries | 2 x 43 Ah, 2400 Wh | [Mars 2020 press kit, Power](https://www.jpl.nasa.gov/news/press_kits/mars_2020/launch/mission/spacecraft/power/) | verified | Wh = 2 x 43 Ah x ~28 V bus. |
| Battery mass | 26.5 kg | same ("weigh a total of 58.4 pounds (26.5 kilograms)") | **corrected** | Was an estimate of 53 kg. The 26.5 kg difference went into the chassis residual (642 to 668.5 kg), so the rover total is still 1025 kg. |
| MMRTG | 110 W, 45 kg | same; [NASA MMRTG fact sheet](https://science.nasa.gov/wp-content/uploads/2024/02/mmrtg-factsheet-updated-5-18-20-1.pdf) | verified | |
| Top speed | 0.042 m/s (152 m/h) | rover components page | verified | |
| Arm reach / turret | 2.1 m / 45 kg | rover components page; [Mars 2020 press kit, rover](https://www.jpl.nasa.gov/news/press_kits/mars_2020/launch/mission/spacecraft/perseverance_rover/) | verified | The total arm mass of 80 kg is an estimate. |
| Wheelbase / track / clearance | 2.2 / 2.3 / 0.6 m | Curiosity heritage (JPL PIA11422); Rankin et al. 2022 say the MSL and M2020 rovers are nearly identical in size | **corrected** (wheelbase) | Wheelbase was 2.7 m. There is no separate Perseverance figure, so it uses Curiosity's. Track is an estimate. |
| Mast height, comms rate, heater, motor torque/power | see parts.yaml | | estimated | |

### Curiosity (MSL)

| Item | Value used | Source | Status | Note |
|---|---|---|---|---|
| Rover mass | 899 kg | [JPL, Five things about Curiosity](https://www.jpl.nasa.gov/news/five-things-about-nasas-mars-curiosity-rover/); MSL press kits | verified | |
| Envelope | ~3.0 x 2.7 x 2.2 m | MSL press kit (10 ft x 9 ft x 7 ft) | **corrected** (string) | The source string said 2.8 m wide and 2.1 m high. |
| Wheel diameter / width | 0.50 / 0.40 m | [NASA, Curiosity's and Perseverance's wheels](https://science.nasa.gov/resource/curiositys-and-perseverances-wheels/); [Rankin et al. 2022, JPL](https://www-robotics.jpl.nasa.gov/media/documents/fmwi-rankin-2022-0225-final.pdf) | verified | |
| Batteries | 2 x 42 Ah, 2350 Wh | [Lakdawalla, Planetary Society book excerpt](https://www.planetary.org/articles/0514-book-excerpt-curiosity-mmrtg) | verified (secondary) | |
| Top speed | 0.040 m/s | [NASA "Learn About Me: Curiosity"](https://mars.nasa.gov/multimedia/interactives/learncuriosity/index-2.html) (4 cm/s) | verified | |
| Ground clearance | 0.60 m | [JPL PIA11422](https://www.jpl.nasa.gov/images/pia11422-next-nasa-mars-rover-gets-its-wheels) ("about 60 centimeters") | verified | |
| Wheelbase | 2.2 m | [JPL PIA11422](https://www.jpl.nasa.gov/images/pia11422-next-nasa-mars-rover-gets-its-wheels): "The wheel base is 2.2 meters, or 7 feet." | **corrected** | Was 2.7 m. "Wheel base" is read as the distance between front and rear wheel centres, as the simulator uses it. |
| Arm reach / turret | 2.2 m / ~30 kg | MSL press kit | verified | The total arm mass of 67 kg is an estimate. |
| MMRTG at landing | ~114 W | Lakdawalla 2018 | verified | |

### Spirit / Opportunity (MER)

| Item | Value used | Source | Status | Note |
|---|---|---|---|---|
| Rover mass | 174 kg | [MER launch press kit](https://www.jpl.nasa.gov/news/press_kits/merlaunch.pdf) ("174-kilogram (384-pound) rover") | **corrected** | Was 185 kg (a secondary-source figure). The chassis residual went from 110.6 to 99.6 kg and the rated mass from 205 to 191 kg. |
| Envelope | 1.6 L x 2.3 W x 1.5 H m | MER launch press kit | verified | |
| Wheel diameter | 0.26 m | MER launch press kit ("wheel diameter of 26 centimeters") | verified | Width is an estimate. |
| Solar array | 1.3 m2, ~140 W | MER launch press kit (1.3 m2 triple-junction, 140 W, ~900 Wh/sol at start) | verified | The efficiency of 0.185 is back-solved, not published. |
| Batteries | 2 x 8 Ah, ~450 Wh | [NTRS 20090022179](https://ntrs.nasa.gov/citations/20090022179) (Rover Battery Assembly Unit, two 8-cell 8 Ah Li-ion batteries) | verified | The catalog note called the 8 Ah figure an estimate. It is published, and the note now says so. |
| RHUs | 8 x 1 W | MER launch press kit | verified | |
| Top speed | 0.05 m/s | NASA/JPL MER site | unverifiable | Widely quoted (5 cm/s), but no primary source was opened. |
| UHF rate | 128 kbit/s | NASA/JPL MER site | unverifiable | Widely quoted. |

### Sojourner (Mars Pathfinder)

| Item | Value used | Source | Status | Note |
|---|---|---|---|---|
| Rover mass | 10.5 kg | NSSDCA Mars Pathfinder Rover (MESURPR) | **corrected** | Was 11.5 kg, the design allocation. The chassis residual went from 6.1 to 5.1 kg and the rated mass from 13 to 11.5 kg. |
| Envelope | 0.65 x 0.48 x 0.30 m | [JPL Robotics, Pathfinder](https://www-robotics.jpl.nasa.gov/what-we-do/flight-projects/pathfinder/) | verified | PDS gives 0.63 x 0.48 x 0.28 m deployed. |
| Wheel diameter | 0.13 m | | unverifiable | Commonly quoted, but no primary source was found. |
| Solar array | 0.22 m2, 16 W peak | PDS MPF rover description | verified | NSSDCA gives a nominal 13 W and Wikipedia ~15 W. |
| Battery | LiSOCl2, 150 Wh, primary | PDS (nine D-cells, "up to 150 W-hr") | verified | |
| RHUs, speed, modem | 3 x 1 W, 1 cm/s, 9.6 kbit/s | JPL MPF pages | unverifiable | Widely quoted. |

### Lunokhod 1

| Item | Value used | Source | Status | Note |
|---|---|---|---|---|
| Rover mass | 756 kg | NSSDCA Luna 17/Lunokhod 1; [DTIC AD0733960](https://apps.dtic.mil/sti/pdfs/AD0733960.pdf) | verified | The Lunokhod programme article gives 840 kg (with lander adapters). |
| Wheels | 8 x 0.51 m | NSSDCA; [Space.com](https://www.space.com/35090-lunokhod-1.html) | verified | Width is an estimate. |
| Speeds | ~1 and ~2 km/h | NSSDCA; DTIC ("normal operating speed ... vicinity of 1 km/hr") | verified | 0.28 m/s is the 1 km/h setting. |
| Body length "~2.3 m" | | | unverifiable | Sources give 1.35 m high and 2.15 m wide (across the wheels), with lengths from 1.7 m to 2.2 m. |
| Battery, solar area, Po-210 output, comms rate | | | estimated | No published figures were found. |

### Yutu-2 (Chang'e-4)

| Item | Value used | Source | Status | Note |
|---|---|---|---|---|
| Rover mass | 140 kg | [Planetary Society, Chang'e-4](https://www.planetary.org/space-missions/change-4) ("140-kilogram rover") | **corrected** | Was 135 kg. The chassis residual went from 79.2 to 84.2 kg and the rated mass from 150 to 154 kg. No CNSA primary source could be found online. |
| Envelope | 1.5 x 1.0 x 1.0 m published | Planetary Society / Wikipedia | not used numerically | The chassis box (1.0 x 0.8 x 0.6 m) is an estimate inside the envelope. |
| Top speed | ~200 m/h | CNSA | unverifiable | Widely quoted. |
| Wheels (0.30 x 0.15 m), battery, arrays, RHU output | | | estimated | Yutu-class wheel papers quote about 300 x 150 mm, but this was not confirmed. |

### Pragyan (Chandrayaan-3)

| Item | Value used | Source | Status | Note |
|---|---|---|---|---|
| Rover mass | 26 kg | [ISRO Chandrayaan-3 details](https://www.isro.gov.in/Chandrayaan3_Details.html) | verified | |
| Power | 50 W | same | verified | |
| Comms | via lander only | same | verified | Rate is an estimate. |
| Envelope 0.917 x 0.75 x 0.397 m | | | unverifiable | Not on ISRO's page. Secondary sources give about 0.9 x 0.75 x 0.85 m. |
| Speed | ~1 cm/s | secondary sources | unverifiable | |
| Battery, wheels, arrays | | | estimated | |

### Shared

| Item | Value used | Source | Status | Note |
|---|---|---|---|---|
| MMRTG | ~110 W BOL, 45 kg | [NASA MMRTG fact sheet](https://science.nasa.gov/wp-content/uploads/2024/02/mmrtg-factsheet-updated-5-18-20-1.pdf) | verified | |
| `grip`, motor `stall_torque_nm`, `power_w`, sub-system masses, `avionics_power_w`, `rated_mass_kg` | all rovers | | estimated | Engineering estimates throughout. `rated_mass_kg` = rover mass + 10 %. |

## 2. Soil parameters (`src/rover_sim/sim/terramechanics.py`, `SOILS`)

| Soil | Values | Source | Status | Note |
|---|---|---|---|---|
| `lunar_regolith` | n=1, k_c=1.4 kN/m^2, k_phi=820 kN/m^3, c=0.17 kPa, phi=35 deg, K=0.018 m | Bekker lunar soil as reproduced by Wong, *Theory of Ground Vehicles* | verified (widely reproduced) | This is the standard Bekker/Wong lunar set (K = 1.78 cm). The exact table was not opened online. |
| `dry_sand` | n=1.1, k_c=0.99, k_phi=1528.43, c=1.04 kPa, phi=28 deg | Wong, *Theory of Ground Vehicles*, Ch. 2 terrain-values table (Land Locomotion Lab dry sand) | verified (widely reproduced) | The citation said "Table 2.x". It now names the Ch. 2 terrain-values table. K=0.025 m and density are estimates. |
| `mars_regolith_nominal` | n=1, k_c=1.4, k_phi=820, c=1 kPa, phi=30 deg | [Apostolopoulos 2001, CMU-RI-TR-01-08](https://www.ri.cmu.edu/publications/analytical-configuration-of-wheeled-robotic-locomotion); Ding et al. 2011, J. Terramech. 48(1):27-45 | **corrected** (citation) | The report number was CMU-RI-TR-01-21 and is now 01-08. The moduli are the lunar Bekker set reused for Mars, which is a modelling choice. c and phi are illustrative. |
| `mars_drift_sand` | phi=28 deg, c=1 kPa, rho=1300 | [Moore et al. 1987, USGS PP 1389](https://pubs.usgs.gov/publication/pp1389) | discrepancy (deliberate) | Moore et al. give phi ~18 deg, c 0.7-3.0 kPa and rho ~1200 kg/m3 for drift material. The code knowingly uses 28 deg (calibrated, explained in the citation). Moduli are estimates. |
| `mars_duricrust` | c=5.5 kPa, phi=31 deg, rho=1600 | Moore et al. 1987 (blocky material) | verified | The USGS summary gives phi ~30 deg, c 1.5-16 kPa and rho 1600 for blocky material. 5.5 kPa / 30.8 deg are the commonly reproduced best estimates. The PP-1389 table could not be opened (HTTP 403). The moduli k_c=20 and k_phi=2500 are estimates. |
| `bedrock` | idealised | modelling convention | estimated | |
| `shear_k_m` for the Mars soils, `density_kg_m3` (except where noted) | | | estimated | |

## 3. Environment and ageing (`src/rover_sim/sim/environment.py`)

| Item | Value used | Source | Status | Note |
|---|---|---|---|---|
| Tau climatology (`tau_base` 0.5, seasonal amplitude) | 0.5 +/- 0.2-0.4 | [Lemmon et al. 2015, Icarus 251:96-111](https://ntrs.nasa.gov/citations/20150008268) | verified (citation) | Paper title, journal and volume are correct. The quoted ranges are approximate readings of its figures. |
| 2018 global storm | tau 10.8 on 10 Jun 2018 (sol 5111); 22 Wh/sol; MRO first detected 30 May | [JPL, Opportunity hunkers down](https://www.jpl.nasa.gov/news/opportunity-hunkers-down-during-dust-storm/); [PIA22521](https://www.jpl.nasa.gov/images/pia22521-shades-of-martian-darkness/) (">650 Wh in early May to just 22 on June 10") | verified | One NASA graphic gives tau 10.5 and 21 Wh for the same day. The `mars_global_storm` preset's `storm_tau_peak` is now 10.8 (**corrected** from 8.0, commit b55f0de). |
| Guzewich et al. 2019 | | [GRL 46:71-79, doi:10.1029/2018GL080839](https://doi.org/10.1029/2018GL080839) | verified | Peak tau at Gale was 8.5. |
| Array dust deposition | 0.22 %/sol | [Lorenz et al. 2021, PSS 207:105337](https://doi.org/10.1016/j.pss.2021.105337) (typical 0.2 %/sol, range 0.05-2 %/sol); MER ~0.25 %/sol | verified | |
| Stella & Herman 2010, IEEE PVSC | | | unverifiable | The paper could not be found online. The citation is kept, and the claim is backed by Lorenz et al. 2021. |
| Vicente-Retortillo et al. 2018 | | Sci. Rep. 8:17576 | verified (citation) | |
| Cleaning event rate / recovery | 0.005 /sol, 30 % | | estimated | |
| RTG decline | Pu-238 0.79 %/yr + 4.0 %/yr thermoelectric = ~4.8 %/yr | [JPL MMRTG presentation (New Frontiers 4)](https://newfrontiers.larc.nasa.gov/NF4/PDF_FILES/02-Zakrajsek.pdf) (4.8 %/yr "representative of the MSL MMRTG on a relatively hot Mars", with a 3.8 % curve also shown) | verified | This is a hot-Mars, upper-envelope planning rate. Lakdawalla's 114 W at landing falling to a projected 54 W after 17 years implies ~4.4 %/yr. |
| Woerner, "A Progress Report on the eMMRTG" | | J. Electron. Mater. 45:1278-1283, [doi:10.1007/s11664-015-3998-8](https://doi.org/10.1007/s11664-015-3998-8) | verified (citation) | It covers eMMRTG trades. The 4.8 %/yr figure is better sourced to the JPL presentation, which has been added. |
| Curiosity MMRTG power | ~114 W | Lakdawalla 2018 | **corrected** (string) | The string said "at launch". The source says "at landing". |
| Battery fade | 2e-4 per cycle | Ratnakumar, Smart et al., JPL MER battery reports ([NTRS 20090022179](https://ntrs.nasa.gov/citations/20090022179), [NTRS 20060051687](https://ntrs.nasa.gov/citations/20060051687)) | **corrected** (citation) / estimated value | The cited title "Performance demonstration of MER Li-ion batteries in excess of 5000 cycles" could not be found and was replaced with real NTRS records. Those records report "marginal" capacity change after ~800 sols, which is consistent with a small fade. The per-cycle number is an estimate. |
| Curiosity wheel wear | 0.03 /km rocky; failure at 0.4 integrity | [JPL, Breaks observed in rover wheel treads (21 Mar 2017)](https://jpl.nasa.gov/news/breaks-observed-in-rover-wheel-treads/): two grousers broken at 16.0 km; three broken = ~60 % of useful life | **corrected** (citation) | The headline was given as "Routine Check-Up Finds Wheel Breaks". The rate is an estimate calibrated to this event. |
| Arvidson et al. 2017 | | J. Terramechanics 73:73-93 ([Caltech record](https://authors.library.caltech.edu/77768)) | verified (citation) | |
| Spirit wheel failure | right-front drive actuator stalled sol 779 (13 Mar 2006), ~6.8 km odometry | [JPL Spirit wheel updates](https://www.jpl.nasa.gov/news/right-front-wheel-rotations/); SpaceRef status 15 Mar 2006 (6,797 m) | verified | |
| Opportunity steering | right-front steering actuator stalled sol 433 (Apr 2005) | [SpaceRef MER status 18 Apr 2005](https://spaceref.com/status-report/nasa-mars-rover-status-report-18-april-2005/) | verified | Sol and month added to the string. |
| Motor degradation | 0.005 /km | | estimated | |

## 4. Catalog v2 components and wheel details (`catalog/v2/`, phase 10)

`catalog/v1/` is frozen so old runs stay reproducible. `catalog/v2/` is the default from phase 10.
For every flown rover, the masses of the three new parts were taken out of the chassis residual and
their always-on power out of the chassis bus load, so each rover still sums to its published mass
and draws the same always-on power (tests/test_phase10.py checks both).

| Item | Value used | Source | Status | Note |
|---|---|---|---|---|
| RAD750 throughput / dose class (Perseverance, Curiosity) | 400 MIPS, 100 krad | BAE Systems RAD750 product sheet | verified (class) | Board mass and power estimated. |
| RAD6000 (MER) | 22 MIPS at 20 MHz, 100 krad | BAE RAD6000 sheet (~35 MIPS at 33 MHz); JPL-MER (20 MHz) | estimated | Scaled by clock. |
| Sojourner computer | 80C85, ~0.1 MIPS | JPL-MPF | estimated | |
| Lunokhod-1 electronics | +5 C survival minimum | NSSDCA-L1 (pressurised, thermally controlled tub) | estimated | No autonomy: compute ~0, driven from Earth. |
| Yutu-2, Pragyan computers | 100 / 50 MIPS | not published | estimated | |
| HPSC, Snapdragon (concept options) | 20 000 / 10 000 MIPS; 100 / 10 krad | NASA HPSC project; JPL Ingenuity press kit | estimated | |
| AutoNav rates | MER ~10 m/h, blind ~124 m/h; M2020 up to ~120 m/h | Biesiadecki & Maimone 2006 (IEEE Aerospace); NASA M2020 press kit | verified (secondary) | `processing_s` back-solved to reproduce these. |
| Steering | 4 corner steering actuators on MER/MSL/M2020/Sojourner/Yutu-2; skid steer on Lunokhod-1, Pragyan | mission pages | verified (Lunokhod: NSSDCA), estimated (Pragyan, Yutu-2) | Actuator mass/power/yaw rate estimated. |
| Curiosity grousers | 24 chevron grousers, ~7.5 mm | NASA "Curiosity's and Perseverance's wheels"; Arvidson et al. 2017, J. Field Robotics 34(3):495 | verified | |
| Perseverance grousers | 48, gently curved | NASA wheels page | verified (count) | Height assumed as MSL's. |
| Other grousers | MER 31 x 5 mm, Sojourner 20 x 10 mm, Lunokhod 24 x 20 mm (wire mesh), Yutu-2 24 x 10 mm, Pragyan 12 x 8 mm | photographs | estimated | |
| **Lunokhod-1 body width** | 1.3 m (v1: 1.6 m) | ru.wikipedia "Луноход-1" (citing kem93): track 1600 mm, wheelbase 1705 mm, wheels 510 x 200 mm, clearance 380 mm, width over wheels 1.60 m, 2.15 m at the upper part | **corrected** | v1 put a 1.6 m box on a 1.6 m track, overlapping the wheels. The tub is a truncated cone, small end down; between the wheels (inner edges 1.4 m apart) it is modelled as 1.3 m wide. The en.wikipedia figures (1.7 m long, 1.6 m wide, 1.35 m high) disagree with ru.wikipedia (1.92 m high, 4.42 m long with the lid open); the NSSDCA page could not be loaded on 2026-12-21. |

## 5. Downloaded real data and derived routes (phase 10)

Downloaded 2026-12-21 with `python scripts/data/fetch_external.py --ids ... --yes` into `runs/external/`
(gitignored). Parsed only by our own numpy PDS3 / JSON readers; nothing in them is executed.

| Dataset | Bytes | sha256 |
|---|---|---|
| hirise_dtm_jezero_002387_003798 (DTEEC_002387_1985_003798_1985_A01.IMG) | 320 045 704 | 268bd5912f0aa0e0b0be8db9004085c2ace78f559377acad0a47b32878c7ccea |
| hirise_dtm_gale_009149_009294 (DTEEC_009149_1750_009294_1750_U01.IMG) | 390 551 132 | 74881a6f7af9f3dcacbee72cf148020467bba5fac5dec4b5349a614397455e32 |
| hirise_dtm_gale_001488_001752 (DTEEC_001488_1750_001752_1750_U02.IMG) | 360 402 944 | 9359ca71b31e2689d9e2f38dd56fa83b051a09e360f8566730092a0f4cbe80bb |
| mola_megdr_128ppd_jezero_tile (megt44n000hb.img) | 129 761 280 | 14022166079edafc99650f354e5a634e6eb2c2ea544b444c01cd8ee55437df36 |
| mola_megdr_128ppd_gale_tile (megt00n090hb.img) | 129 761 280 | 764946162d4c650abfb22aa284595a15374a7185f302a639c19e6602c67a1d6e |
| mola_megdr_4ppd_topo (megt90n000cb.img, fetched earlier) | 2 073 600 | 25f16fb7aaf857898dcf98bc4f841341a24f8b9f7e98453ca083bc45d897ca2c |
| m2020_traverse (M20_traverse.json) | 1 726 404 | 529fd1cc12542ca019877ed98f8b8b616fcf5e32071feab5e292ac5ef1453387 |
| m2020_waypoints (M20_waypoints.json) | 606 614 | 81773ca36b97779769ddd2b74b7d9e7449810a14c044b9504f24789075d3a15d |
| msl_traverse (MSL_traverse.json) | 1 362 825 | 6416beba1ba678dbde62b9d986f40184b49ed9e4e6211c13a156ec482804a818 |
| msl_waypoints (MSL_waypoints.json) | 669 944 | 67c8399144b03c63e0ce1df8b20fc7c59a3b464b33101dafc9117a653f2d25cc |

The fixed PDS products are now pinned in `catalog/external/manifest.yaml`; the MMGIS traverse layers
grow as the rovers drive, so they stay unpinned.

**Routes** (`catalog/routes/*.json`, built by `python scripts/data/fetch_external.py --build-routes`):
the traverse's lon/lat points are projected into DTM pixels with the PDS equirectangular formulas,
the longest stretch inside valid DTM data is resampled every 5 m, and slope, side slope (2 m baseline),
heading change and elevation are cached for the first 600 segments (3 km). Each file records both
input digests.

| Route | DTM overlap | Slope mean / std / corr. length | Side-slope std | Relief |
|---|---|---|---|---|
| jezero_m20_v1 (Perseverance, crater floor) | 13.6 km of the M20 path inside the DTM; first 3 km used | 0.4 / 2.5 deg / 5 m | 2.6 deg | 23 m |
| gale_msl_v1 (Curiosity, lower Mount Sharp) | 24 km of the MSL path inside the DTM; first 3 km (file order) used | 3.3 / 3.3 deg / 20 m | 4.5 deg | 171 m |

Caveats: the MSL layer carries no sol field, so file order is taken as drive order; DTM-to-traverse
registration error (tens of metres is typical between HiRISE products and MMGIS basemaps) can put a
5 m segment on a scarp edge, so slopes are clipped at +-30 deg (the 3 km stretches used never reach
that: raw maxima 10.7 / 12.2 deg slope). The second Gale DTM (001488_001752) does not overlap the MSL path at all; the
MOLA tiles cover both sites but at ~463 m/px are far too coarse for 5 m segments, so they stay as
regional context / a fallback. Rocks, soil and ripples on the real
routes are still procedural (Golombek–Rapp k from Golombek et al. 2012, Space Sci. Rev. 170:641).

## Open discrepancies

All discrepancies found in the audit have been fixed except one, which is deliberate:

- **Mars drift sand** (`src/rover_sim/sim/terramechanics.py`): the code uses phi = 28 deg and 1300 kg/m3. Moore et al. 1987
  give ~18 deg and ~1200 kg/m3. The 28 deg value is a documented calibration: with 18 deg, no flown
  rover could cross level drift in this rigid-wheel model, which contradicts the real traverses.

Fixed after the first audit: the Curiosity and Perseverance wheelbase (2.7 to 2.2 m), the MER mass (185 to 174 kg), the
Sojourner mass (11.5 to 10.5 kg), the Yutu-2 mass (135 to 140 kg), the Perseverance wheel width (0.40 to 0.336 m)
and the global-storm peak tau (8.0 to 10.8). In each rover the parts still add up to the published mass, because the
chassis residual absorbed the change.
