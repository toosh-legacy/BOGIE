# Mission runs: a random rover, then surrogate vs critic, one to three changes at a time

The web app has three views: **Home** (what BOGIE does; subsections Results and Parts catalog),
**Mission** (pick a mission and run a simulation; subsections Design gallery and Repair cases) and
**Logs** (every saved run; subsection Experiment runs). This page explains the Mission run, how it
is stored and how the Logs filter it.

Code: `search/run_loop.py` (the loop), `sim/terrain_classes.py` (terrain "suspects"),
`data/run_store.py` (SQLite), `viz/studio.py` (`stream_run`: events with geometry and MuJoCo
drives), `server.py` (`rover-sim serve`), `scripts/web/seed_runs.py` (seed runs and the static
snapshot), `search/playthrough.py` (full-route playthrough records),
`web/src/components/{MissionView,RunPlayer,Playthrough,MissionStrip,Logs,Home}.tsx`, `web/src/playback.ts`.

## The loop

```
iteration 0     a seeded random valid design            (ml.dataset.sample_valid_designs)
iteration i     surrogate proposal  vs  critic proposal  (one to three changes each)
                simulate both on 3 terrain seeds         (fast simulator)
                the better one wins the round; it is kept if it beats the current design
stop            converged | 10 iterations | no proposals left
```

- **Surrogate: beam search over combinations.** Depth 1 is every compatible single part swap and
  knob step (array tilt ±5°, drive speed ±0.1), about 200–300 per design. Depth 2 extends the 12 best
  designs of depth 1 by one more change in a slot not yet changed, depth 3 the 12 best of depth 2;
  every intermediate design must be compatible. About 6,000 designs are scored per round (under a
  second). Each is ranked by the surrogate ensemble's 90% conformal lower bound (see
  [calibration.md](calibration.md)) minus 0.01 per extra change, so a combination is proposed only
  when the model is confident it beats the best single change; ties go to fewer changes
  (`run_loop.beam_candidates`, `BEAM_WIDTH`, `CHANGE_PENALTY`).
- **Critic.** `iterate.diagnose_any` names the failure mode, where it happened and the suspect slots
  (an `ENERGY_DEATH` points at power, battery and heater; a `ROCK_BLOCK` at wheels and suspension;
  `OVERHEAT`, `RADIATION_DOSE`, `COMMS_LOSS`, `WHEEL_FAILURE` and `MOTOR_FAILURE` have their own
  rules). `fixing.propose_repairs` then picks the swap that raises the quantity that slot should
  improve (battery capacity, daily energy in, stall torque, wheel diameter...) for the least added
  mass. On a design that already finishes, the critic shores up the weakest margin (charge below
  25%, tip margin below 5°) or, with healthy margins, sheds mass from the heaviest slot. The critic
  never picks the same design as the surrogate in the same round.
- **Critic bundles and the stall detector.** Some failures need two parts at once: an energy death
  needs storage *and* generation, a rock block wheels *and* suspension. `run_loop.COUPLED` lists the
  slots a bundled repair changes together (energy death: battery + power (+ heater); rock block:
  wheel + suspension; slope stall: motor + wheel; tip-over: suspension (track width) + mast (+ arm);
  cold soak: heater + power; and one pair per Phase 9 hazard). `bundle_pick` takes the three best
  single repairs per slot and picks the compatible combination with the best summed rank. The critic
  bundles two changes when the diagnosis is itself coupled (energy death with generation below 1.2×
  standby), when its previous fix left the same failure mode, or when the run has stalled for
  `STALL_ROUNDS` = 2 rounds without a kept change; three changes after four stalled rounds.
- **Single-change mode.** `run_iterations(..., max_changes=1)` is the original loop (one change per
  proposer per round); the server and the saved runs use `max_changes=3`.
- **LLM critic (opt-in, off by default).** `run_iterations(..., llm=OllamaProposer())` (or
  `APIProposer`) asks a language model for swaps given the diagnosis. Each suggestion is checked
  (known slot and part, compatible, under the mass cap) before it can be simulated; with no valid
  suggestion the rule-based critic answers. The server does not enable it.
- **Robustness.** Each proposal is simulated on terrain seeds `seed`, `seed+1`, `seed+2`. Its score
  is the mean; it counts as a success only if it finishes on all three. The reported mode is the
  worst seed's.
- **Keeping.** The round's winner (higher mean score) is kept only if it beats the current design
  by 0.002 and, once the current design finishes every seed, still does. Nothing is kept on a
  prediction.

### Stop rule

| `stop_reason` | When |
|---|---|
| `converged` | The current design finishes on every seed and neither proposer's change improved it this round. This is the "optimal" stop: a local optimum for these two proposers, not a global one. |
| `max_iterations` | 10 rounds done. |
| `no_proposals` | Neither proposer has an untried compatible change. |

A failing design never converges: if neither change helps, both are marked tried and the next
round proposes different ones, up to 10.

### Saved runs: 14 missions × seeds 0–2 (`scripts/web/seed_runs.py`)

42 runs, 164 rounds, multi-change proposals on (`max_changes=3`), three-seed calibration:

| | Runs | Converged | Best design finishes every seed | Mean score start → best | Rounds won surrogate / critic / tie |
|---|---|---|---|---|---|
| **All missions** | 42 | 40 | 40 | 0.30 → 0.89 | **103 / 57 / 4** |
| Atacama analog | 3 | 2 | 2 | | 7 / 11 / 4 |
| Europa ice | 3 | 3 | 3 | | 8 / 0 / 0 |
| Lunar daylight | 3 | 3 | 3 | | 1 / 8 / 0 |
| Lunar south pole | 3 | 3 | 3 | | 8 / 3 / 0 |
| Mars dust season | 3 | 3 | 3 | | 4 / 6 / 0 |
| Mars Gale (real route) | 3 | 2 | 2 | | 17 / 1 / 0 |
| Mars global storm | 3 | 3 | 3 | | 8 / 3 / 0 |
| Mars Jezero delta | 3 | 3 | 3 | | 7 / 2 / 0 |
| Mars Jezero (real route) | 3 | 3 | 3 | | 11 / 0 / 0 |
| Mars long haul | 3 | 3 | 3 | | 9 / 0 / 0 |
| Mars rocky | 3 | 3 | 3 | | 6 / 5 / 0 |
| Mars sandy | 3 | 3 | 3 | | 6 / 9 / 0 |
| Mars steep traverse | 3 | 3 | 3 | | 8 / 0 / 0 |
| Titan dunes | 3 | 3 | 3 | | 3 / 9 / 0 |

Stop reasons: 40 converged, 2 hit the iteration limit (Atacama seed 1 stuck at 0.03 with an
`OVERHEAT` neither proposer fixed; Gale seed 1 reached 0.72 but still hits a `ROCK_BLOCK` on one
seed). Each run took 7–45 s end to end with drives on 4 processes; the decisions take one to five
seconds.

- **Who proposes multi-change fixes.** The surrogate proposed 83 multi-change designs in 164 rounds
  (51 kept); the critic bundled 13 times (4 kept). Of the kept changes, 68 were the surrogate's and
  36 the critic's.
- **Where the critic wins.** Titan, lunar daylight, Mars sandy, dust season and Atacama: missions
  where the surrogate is weak (Titan's calibrated interval is the whole [0, 1]) or where the fix is
  a targeted one (a heater, comms, a battery that bridges the night). The surrogate wins the large
  jumps, now often two or three parts at once (wheel + motor + suspension on a rocky route).
- **In-loop calibration check.** Over the 321 simulated proposals, the stored 90% interval
  contained the simulated three-seed score 88% of the time (mean width 0.39). Split by proposer:
  98% for the surrogate's picks (chosen for a high lower bound, so the truth rarely falls below
  it) and 77% for the critic's (18% fell below the lower bound: the model is optimistic about
  designs it did not choose).

### Single vs multi-change (`scripts/experiments/multichange.py`, `runs/summaries/multichange.json`)

Same loop, same calibration, 4 missions (Jezero real route, lunar south pole, Titan dunes, Europa
ice) × seeds 0–4, no drives; the only difference is `max_changes`:

| | Mean best score | Best finishes every seed | Converged | Mean iterations | Simulator evaluations per run |
|---|---|---|---|---|---|
| Single change (`max_changes=1`) | 0.72 (median 0.89) | 14 / 20 | 14 / 20 | 5.6 | 34.8 |
| Multi-change (`max_changes=3`) | **0.92** (median 0.93) | **20 / 20** | **20 / 20** | **3.5** | **24.0** |

Paired by (mission, seed): multi-change better in 17 runs, worse in 2 (Europa seed 4 by 0.032,
Titan seed 1 by 0.011) and within 0.001 in 1 (Europa seed 2). Iterations to converge, among converged runs: 3.7 (single) vs 3.5
(multi). The big gains are on runs single-change could not finish: Titan seeds 0, 2, 3 (0.54, 0.39,
0.13 → 0.95–0.97) and the two stuck seeds:

| Stuck seed | Previous snapshot (single change, single-seed calibration) | Single change, new calibration | Multi-change, new calibration |
|---|---|---|---|
| Europa ice, seed 0 | 0.07 → 0.07, 10 it, `max_iterations` (`SLOPE_STALL`) | 0.07 → 0.07, 10 it, 63 evaluations | **0.07 → 0.93**, converged in 3 it, 21 evaluations |
| Lunar south pole, seed 0 | 0.00 → 0.01, 10 it, `max_iterations` (`SLOPE_STALL`) | 0.00 → 0.01, 10 it, 48 evaluations | **0.00 → 0.93**, converged in 3 it, 21 evaluations |

Both were stuck on a slope stall where wheel, motor and suspension each help only together: Europa
seed 0 was fixed by a three-part surrogate proposal (wheel + motor + navigation) and then a
suspension swap; lunar seed 0 by motor + wheel + navigation, then suspension + wheel + arm.
The calibration alone does not unstick them; the multi-change proposals do.

![Single vs multi-change](../../runs/summaries/multichange.png)

## The playthrough (full route, start to end)

`#/mission` opens the last mission viewed (else the mission whose best run scores highest) and
`#/mission/<id>` opens that mission's **best saved run**: converged runs first, then the highest
best score, then fewer iterations (`runs.ts::bestRun`). The player starts on the run's best kept
design and plays it start to end; its side schematic (plan view too for kept designs) sits beside
the player. `#/missions` is the mission picker; the saved runs are listed under the player.

**Data** (`search/playthrough.py`, attached by `run_loop._entry` as `entry.play`, one record per
terrain seed; per-seed `header.tracks` from `route_track`):

| Field | Content |
|---|---|
| `t, x, s, a` | The fast simulator's trace, at most 300 rows: time (0.01 h), chainage (m), charge (0.1 %), activity per row (`0` wait, `1` drive, `2` science stop, from the new `Result.act_trace`). Rows where the activity changes are always kept |
| `events` | start, science stops reached, up to 8 close calls (tip margin under 5°, a rock over the climb limit detoured, a slope over 85 % of the climb limit), finish or failure, each with chainage and time |
| `fail` | **what** (plain words), **where/when** (m, h, terrain classes at that segment), **why** (each number against its limit: rock height vs `rock_limit_m`, slope vs the climb limit (`max_climbable_slope_deg`, or a bisection on `drive_v2` for physics v2), tip margin and side slope vs the static roll-over angle, energy in per sol vs standby need, night heat balance, electronics temperature vs limit, dose, data rate, mission time), **which parts** (`diagnose_any`'s suspect slots with part names) |
| `out` | energy used and generated, minimum charge, tip and thermal margins, sols, science stops |
| `tracks[seed]` | elevation (400 points), terrain-class bands (`[from, to]` m per class), the 80 largest rocks, science stops |

The numbers explain the simulator's verdict with the same physics; they do not re-decide it.
Live runs stream the same fields (`iteration` events carry `play`, the `header` carries `tracks`),
so a new run gets the full playthrough as it streams. While a live run is still searching, the
player stays on the random start (any design can be picked); when the search ends it moves to the
best design. `GET /api/runs/<id>/schematic/<idx>/<role>`
draws a design's schematics; the snapshot has one `schematics/<hash>.json` per distinct design.

**Clock** (`web/src/playback.ts`): one playback clock over the whole traverse. Drive and science
stop time play at full weight; each wait (night, low battery, blackout) is capped at 0.5 h, so a
long traverse does not spend most of its playback parked. The best design of the run on that
seed sets the scale (240 s at 1×; speed 1–64×, default 8×). When the rover reaches the MuJoCo
window (seed `seed` only, where the drive was recorded) the clock switches to the drive's own
time: the 3D rover moves, the strip marker follows its x, the badge says "MuJoCo physics", and the
fast simulator's time and charge advance by chainage. Before the window the 3D rover is parked at
the window start ("MuJoCo window at 315–335 m"); after it the strip continues on the fast
simulator. If MuJoCo and the fast simulator disagree about the window, the player says so; the
score follows the fast simulator over the whole route.

**Player** (`components/{Playthrough,MissionStrip}.tsx`): the mission strip has terrain-class
lanes, an event lane (click or Enter to jump), the elevation profile with big rocks and the
MuJoCo window, the route inked to where the rover is, and the battery line with the 25 % reserve.
Hover shows chainage, elevation, terrain, when the rover got there and its charge; click jumps
there. Controls: play/pause, previous/next event, scrub, speed. A design stepper walks every
simulated design of the run in order; the seed switcher shows each seed's outcome (seeds other
than the drive's play with a close-up follow view instead of 3D); "Compare with the previous
design" overlays the design the round started from (ghost marker at the same mission time, dashed
battery line). At the end: an outcome bar on success, or a failure callout anchored at the stop
chainage with what, where/when, why, responsible parts, MuJoCo's own verdict when the failure is
inside the window (a "fast sim stop" post marks it in 3D), and what the next iteration changed
and whether that fixed it (with a link to play that design). With reduced motion the player does
not autoplay: it opens at the end state.

Example callout (Mars rocky, seed 0 run, its random start on seed 0):

> **Rock block** Rocks blocked the way. At 1,255 m of 2,000 m (63%), sol 7, 2.6 h · Rock field ·
> seed 0. *Largest rock* 0.20 m rock vs 0.19 m the rover can climb. *Rocks over the limit* 2 rocks
> too tall in one 5 m segment (2 leave no way through). *Wheel diameter* wheels 0.35 m, belly
> clearance 0.36 m (independent). *Responsible* Wheels, Suspension. *Next* Iteration 1, surrogate:
> Wheels → Lunokhod-1 wire-mesh wheel, Chassis → Synthetic chassis 1, Heater → MER RHUs + electric
> heaters. Now finishes every seed (score 0.63 → 0.88). [Play that design]

## The MuJoCo drive

After the decisions (about one to three seconds of fast simulation), every simulated design is
driven in MuJoCo (`fidelity.trajectory.record_drive`) over the route's hardest 20 m window for seed
`seed` (`mujoco_rover.hardest_start`, design-independent, so all designs drive identical ground),
recorded at 4 frames per simulated second. A drive takes 2–13 s of wall time, so live runs show all
iterations first and fill in the drives, kept designs first; until a design's drive arrives its
playthrough runs on the fast simulator with the close-up view.

The drive is a mobility check over 20 m. Energy, thermal, radiation and comms failures happen
elsewhere on the route; the playthrough shows them on the strip and in the callout.

## Terrain suspects

`sim/terrain_classes.py` tags every route segment with the classes whose condition holds there,
from fields the terrain generator already produces:

| Class | Condition |
|---|---|
| soft sand | soft-soil patch (not a ripple field) |
| ripples | aeolian ripple / TAR crossing |
| rock field | inside a dense rock field |
| steep slope | \|slope\| ≥ 15° |
| cross-slope | \|side slope\| ≥ 10° |
| crater rim | on a crossed or skirted small-crater rim (`Terrain.crater`, new, does not change any simulation) |
| shadow | terrain shadow (`simulator.shadow_mask`, lunar polar route) |
| ice | the soil is water ice |

A mission's suspects are the classes on its route with their share (seed 0). A failure is
attributed to the classes at the segment where the rover stopped (`open ground` when none apply).
That says where it failed, not why; the critic's diagnosis says why. The thresholds are for
filtering, not physics.

## Storage (`runs/studio.sqlite`, gitignored)

| Table | Rows |
|---|---|
| `runs` | id, mission, seed, max_iter, n_seeds, created/finished, status, n_iterations, stop_reason, start/best score, best design hash and mode, catalog and score versions, header JSON (route, suspects) |
| `iterations` | (run_id, idx, role) with role `start` / `surrogate` / `critic`; `won`, `kept`; design JSON and hash; the first change's slot/old/new, every change as JSON (`changes`), their count (`n_changes`, 0 for the start) and `change_label` (all changes joined by " · "); predicted mean/lo/hi and P(success); mode, mean score, distance, robust success, margins; failure segment, x and terrain classes (`,rock_field,ice,`); the rest as JSON; the MuJoCo trajectory as zlib-compressed JSON |
| `part_usage` | (run_id, idx, role, slot, part_id), for "used / not used" |
| `mission_suspects` | (mission, class, label, share) |
| `schema_version` | 2 |

Tables are created with `CREATE ... IF NOT EXISTS`, so opening an older file adds what is missing;
a version-1 file gets the `changes` and `n_changes` columns, filled from each row's single change.
`part_usage` is written from each design's full part list, so "used / not used" stays correct for
multi-change proposals.

Filters (`RunStore.query_iterations`, `list_runs`, `win_stats`; the same names on `GET /api/runs`):
`mission`, `suspect` (a class present where the design failed), `part` with `used=true|false`,
`mode`, `proposer_won=surrogate|critic|tie`, `changes=single|multi`. A run matches when any of its
iterations match. The run player's cards list every change of a proposal ("Battery A → B",
"Wheels C → D") with a "2 changes" badge; the Logs change column shows all of them.

## Server

```bash
rover-sim serve                 # http://127.0.0.1:8765, runs/studio.sqlite
rover-sim serve --db other.sqlite
cd web && npm run dev           # "Run simulation" is enabled when the page finds the server
```

| Endpoint | Returns |
|---|---|
| `GET /api/health` | `{"ok": true, "ready": bool, "surrogate": bool, "notes": [...]}`; answers at once while models load |
| `GET /api/missions` | missions with their suspects |
| `POST /api/runs` | body `{"mission", "seed"?, "max_iter"? (≤ 10), "n_seeds"? (≤ 5)}` → `{"id", "seed"}`; the run starts on a background thread |
| `GET /api/runs/<id>/stream` | Server-Sent Events: `header` (with per-seed `tracks`), `iteration` (per round; entries carry their per-seed `play`), `summary`, `drive` (per trajectory), `done` or `error`. A finished run replays from the database |
| `GET /api/runs?filters` | `{"runs", "iterations", "stats"}` |
| `GET /api/runs/<id>` | a run with its iterations (no trajectories) |
| `GET /api/runs/<id>/drive/<idx>/<role>` | one trajectory |
| `GET /api/runs/<id>/schematic/<idx>/<role>` | that design's side and plan schematics (SVG) |
| `GET /api/iterate?...` | the older Design Studio stream (`search.iterate`), kept for scripts |

The server binds loopback only (it has no authentication), answers cross-origin requests only from
localhost pages, refuses `POST` from other origins, and caps the body at 4 KB. The page probes it
with a 0.9 s timeout; set `localStorage['bogie-api']` to use another port.

## Static snapshot

```bash
python scripts/web/seed_runs.py                     # 14 missions x seeds 0-2 (~25 min with drives, 4 processes)
python scripts/web/seed_runs.py --export-only       # re-export from runs/studio.sqlite
```

replaces any earlier run of the same mission and seed, then writes
`web/public/data/runs_snapshot/`: `index.json` (missions with suspects, runs, iteration rows),
`runs/<id>.json` (with every design's per-seed playthrough and the per-seed tracks),
`drives/<id>/<idx>-<role>.json` (every third frame, `--stride`) and `schematics/<hash>.json` (side
view per distinct design, plus the plan view for kept designs). The committed snapshot holds the
42 runs above: 690 files, 22.7 MB (drives 10 MB, runs with playthroughs 7.9 MB, schematics 4.9 MB,
index 0.5 MB). Regenerating with the playthrough left every run's decisions unchanged (same
iterations, stop reasons and scores). Without the server
the Mission view plays these runs and the Logs filter them in the browser with the same rules.

## The older Design Studio loop

`search.iterate.iter_steps` (three proposers: repair, surrogate, CVAE; up to four candidates per
step; improve steps after success) still backs `scripts/web/export_studio.py`, whose
`web/public/data/studio/index.json` also carries the past-missions summary shown on the mission
picker. The run loop above reuses its single-change enumeration, diagnosis and predictor.

## Limits

- **Greedy, up to three changes at a time.** Still a hill climb from a random start. Multi-change
  proposals got the two stuck seeds unstuck, but "converged" means no proposal from either proposer
  (up to three changes, beam width 12) helps, not a global optimum; `search.genetic` and
  `fidelity.multifidelity` search globally. The beam trusts the surrogate: where its interval is
  the whole [0, 1] (Titan), the surrogate ranks by its mean and multi-change proposals are a guess
  that the simulator then checks.
- **Three seeds.** Robust over three terrain draws, not a distribution.
- **Fast-simulator scores.** The MuJoCo window is 20 m of mobility; the score is the whole route.
- **Synthetic parts.** The surrogate often picks synthetic catalog variants; a design that uses them
  is a design study, not a flight design.
- **Calibration.** The intervals are calibrated on three-seed means with the run loop's seed scheme
  (split conformal, one quantile per mission): 0.90 held-out coverage at 90 %, 0.92 on beam
  proposals. They are wider than before (0.38 vs 0.35 mean width), because the old ones
  under-covered (0.84); see [calibration.md](calibration.md#three-seed-calibration-for-mission-runs-runssummariescalibration_3seedjson).
- **Playthrough explanations are post hoc.** They re-read the physics at the failure segment;
  for physics v2 the rock numbers use the v1 climb limit (v2 also lets rovers steer around rocks)
  and the climb limit comes from a bisection on a uniform slope with ripple bumps but no rock lift.
  The fast simulator has no temperature or slip trace over time, so the strip shows charge only;
  temperatures and margins appear in the callout and outcome as single numbers. The trace is
  downsampled to 300 rows (activity changes kept), so short events between rows are interpolated.
