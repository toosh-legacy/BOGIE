# Mission runs: a random rover, then surrogate vs critic, one part at a time

The web app has three views: **Home** (what BOGIE does; subsections Results and Parts catalog),
**Mission** (pick a mission and run a simulation; subsections Design gallery and Repair cases) and
**Logs** (every saved run; subsection Experiment runs). This page explains the Mission run, how it
is stored and how the Logs filter it.

Code: `search/run_loop.py` (the loop), `sim/terrain_classes.py` (terrain "suspects"),
`data/run_store.py` (SQLite), `viz/studio.py` (`stream_run`: events with geometry and MuJoCo
drives), `server.py` (`rover-sim serve`), `scripts/web/seed_runs.py` (seed runs and the static
snapshot), `web/src/components/{MissionView,RunPlayer,Logs,Home}.tsx`.

## The loop

```
iteration 0     a seeded random valid design            (ml.dataset.sample_valid_designs)
iteration i     surrogate proposal  vs  critic proposal  (one change each)
                simulate both on 3 terrain seeds         (fast simulator)
                the better one wins the round; it is kept if it beats the current design
stop            converged | 10 iterations | no proposals left
```

- **Surrogate.** Every compatible single part swap and knob step (array tilt ±5°, drive speed ±0.1),
  about 200–300 per design, ranked by the surrogate ensemble's 90% conformal lower bound. Ranking by
  the lower bound rather than the mean avoids designs the model is unsure about (see
  [calibration.md](calibration.md)).
- **Critic.** `iterate.diagnose_any` names the failure mode, where it happened and the suspect slots
  (an `ENERGY_DEATH` points at power, battery and heater; a `ROCK_BLOCK` at wheels and suspension;
  `OVERHEAT`, `RADIATION_DOSE`, `COMMS_LOSS`, `WHEEL_FAILURE` and `MOTOR_FAILURE` have their own
  rules). `fixing.propose_repairs` then picks the swap that raises the quantity that slot should
  improve (battery capacity, daily energy in, stall torque, wheel diameter...) for the least added
  mass. On a design that already finishes, the critic shores up the weakest margin (charge below
  25%, tip margin below 5°) or, with healthy margins, sheds mass from the heaviest slot. The critic
  never picks the same design as the surrogate in the same round.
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

### Example runs (seeded, `scripts/web/seed_runs.py`)

| Mission | Seed | Iterations | Stop | Score (start → best) | Rounds won (surrogate / critic / tie) |
|---|---|---|---|---|---|
| Jezero (real route) | 0 | 5 | converged | 0.37 → 0.82 | 5 / 0 / 0 |
| Jezero (real route) | 1 | 3 | converged | 0.03 → 0.90 | 1 / 2 / 0 |
| Lunar south pole | 0 | 10 | max_iterations | 0.00 → 0.01 | 7 / 0 / 3 |
| Lunar south pole | 1 | 10 | max_iterations | 0.14 → 0.64 | 8 / 2 / 0 |
| Titan dunes | 0 | 6 | converged | 0.02 → 0.96 | 4 / 2 / 0 |
| Titan dunes | 1 | 3 | converged | 0.00 → 0.96 | 1 / 2 / 0 |
| Europa ice | 0 | 10 | max_iterations | 0.07 → 0.07 | 0 / 10 / 0 |
| Europa ice | 1 | 5 | converged | 0.01 → 0.89 | 3 / 2 / 0 |

Over these 52 rounds the surrogate won 29, the critic 20, and 3 were ties. Each run took 13–164 s
end to end, almost all of it MuJoCo drives; the decisions take one to three seconds.

The surrogate tends to win the large jumps (a better wheel or motor that clears the route); the
critic wins targeted fixes (comms on a design that loses contact, a battery that bridges the night).
Europa seed 0 and lunar south pole seed 0 show the loop's limit: a hill climb from a poor start, one
part at a time, can stall on a plateau where no single swap helps (the critic "wins" Europa's rounds
only by losing less). The Logs view gives the win rate under any filter.

## The animation

After the decisions (about one to three seconds of fast simulation), every simulated design is
driven in MuJoCo (`fidelity.trajectory.record_drive`) over the route's hardest 20 m window for seed
`seed` (`mujoco_rover.hardest_start`, design-independent, so all designs drive identical ground),
recorded at 4 frames per simulated second. A drive takes 2–13 s of wall time, so live runs show all
iterations first and fill in the animations, kept designs first. The player auto-plays every
simulation in order (start, then surrogate and critic per round) at 8× by default; "Winners only"
skips the losing proposals.

The drive is a mobility check over 20 m. Energy, thermal, radiation and comms failures happen
elsewhere on the route; they show in the outcome and the per-seed results, not in the drive.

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
| `iterations` | (run_id, idx, role) with role `start` / `surrogate` / `critic`; `won`, `kept`; design JSON and hash; change slot/old/new; predicted mean/lo/hi and P(success); mode, mean score, distance, robust success, margins; failure segment, x and terrain classes (`,rock_field,ice,`); the rest as JSON; the MuJoCo trajectory as zlib-compressed JSON |
| `part_usage` | (run_id, idx, role, slot, part_id), for "used / not used" |
| `mission_suspects` | (mission, class, label, share) |
| `schema_version` | 1 |

Tables are created with `CREATE ... IF NOT EXISTS`, so opening an older file adds what is missing.

Filters (`RunStore.query_iterations`, `list_runs`, `win_stats`; the same names on `GET /api/runs`):
`mission`, `suspect` (a class present where the design failed), `part` with `used=true|false`,
`mode`, `proposer_won=surrogate|critic|tie`. A run matches when any of its iterations match.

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
| `GET /api/runs/<id>/stream` | Server-Sent Events: `header`, `iteration` (per round), `summary`, `drive` (per trajectory), `done` or `error`. A finished run replays from the database |
| `GET /api/runs?filters` | `{"runs", "iterations", "stats"}` |
| `GET /api/runs/<id>` | a run with its iterations (no trajectories) |
| `GET /api/runs/<id>/drive/<idx>/<role>` | one trajectory |
| `GET /api/iterate?...` | the older Design Studio stream (`search.iterate`), kept for scripts |

The server binds loopback only (it has no authentication), answers cross-origin requests only from
localhost pages, refuses `POST` from other origins, and caps the body at 4 KB. The page probes it
with a 0.9 s timeout; set `localStorage['bogie-api']` to use another port.

## Static snapshot

```bash
python scripts/web/seed_runs.py                     # 4 missions x seeds 0, 1 (~10 min with drives)
python scripts/web/seed_runs.py --export-only       # re-export from runs/studio.sqlite
```

writes `web/public/data/runs_snapshot/`: `index.json` (missions with suspects, runs, iteration
rows), `runs/<id>.json` and `drives/<id>/<idx>-<role>.json` (every second frame). Without the server
the Mission view plays these runs and the Logs filter them in the browser with the same rules.

## The older Design Studio loop

`search.iterate.iter_steps` (three proposers: repair, surrogate, CVAE; up to four candidates per
step; improve steps after success) still backs `scripts/web/export_studio.py`, whose
`web/public/data/studio/index.json` also carries the past-missions summary shown on the mission
picker. The run loop above reuses its single-change enumeration, diagnosis and predictor.

## Limits

- **Greedy, one change at a time.** A hill climb from a random start. It can stall (Europa seed 0)
  and "converged" means no single change from either proposer helps, not a global optimum;
  `search.genetic` and `fidelity.multifidelity` search globally.
- **Three seeds.** Robust over three terrain draws, not a distribution.
- **Fast-simulator scores.** The MuJoCo window is 20 m of mobility; the score is the whole route.
- **Synthetic parts.** The surrogate often picks synthetic catalog variants; a design that uses them
  is a design study, not a flight design.
- **The surrogate's calibration is approximate** (calibrated on single-seed simulations while the
  score here is a three-seed mean), so the intervals are on the wide side.
