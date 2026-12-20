"""Mission runner (F3.5): every candidate drives the traverse before it can be selected.

`simulate_batch(designs, mission, catalog, seed)` runs N rovers over the same
seeded terrain, vectorized: one numpy step per event, every rover advancing
on its own clock. `simulate()` is the batch of one, so the two paths cannot
drift apart.

Each rover repeats, until it finishes, dies or runs out of time:

    in drive window, battery above reserve, drive-hours left today:
        at a science stop?  -> deploy arm for stop_duration_h
        next segment fatal? -> fail there (TIP_OVER > ROCK_BLOCK > SLOPE_STALL)
        else                -> drive one segment (time and energy from physics)
    otherwise wait to the next boundary (window start, sunset, sunrise; or one
    hour when only the battery is low), integrating energy over the wait.

After every step: SoC < 0 -> ENERGY_DEATH; first night with negative thermal
margin -> COLD_SOAK (an addition to the spec's enum; the spec's heater-vs-cold-
soak model needs a failure to point at); clock past max_sols -> TIMEOUT.

Scoring (scalar, in [0, 1]; SCORE_VERSION v2-mass):
    success: 0.5 + 0.5 * (0.25 time + 0.15 energy + 0.15 stability + 0.45 mass)
             mass_score = 1 - mass / mission mass cap (launch mass is cost)
    failure: 0.45 * progress
so any finisher outranks any failure, and among failures, farther is better.
v1 (no mass term) saturated at ~0.99 for every RTG-class finisher; see
docs/learning/phase-4.md for why that hid the surrogate-exploitation effect.

Physics limits: see physics.py's module docstring (no terramechanics, no dust
storms, rigid body, no wheel wear, lumped thermal node).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .design import Design
from .mission import Mission
from .parts import Catalog
from .physics import (
    Params,
    design_params,
    drive_segments,
    energy_step,
    rock_limit_m,
    thermal_margin_w,
    tip_margin_deg,
)
from .terrain import Terrain, generate_terrain

ROCK_BLOCK_COUNT = 2  # oversize rocks in one 5 m segment -> no way through
DETOUR_PER_ROCK = 3.0  # metres of detour per oversize rock, x rock size
RESERVE_FRACTION = 0.25  # rechargeable rovers stop driving below this SoC
WINDOW_START_H = 1.0  # hours after sunrise before driving
WINDOW_END_BEFORE_SUNSET_H = 1.0
WHEEL_WEAR_REF_KPA = 11.0  # Curiosity: 899 kg x 3.71 / 6 wheels / (0.4 m x 0.125 m) patch
START_H = 1.0  # mission clock starts one hour after sunrise of sol 0


class FailureMode(str, Enum):
    SUCCESS = "SUCCESS"
    ENERGY_DEATH = "ENERGY_DEATH"
    SLOPE_STALL = "SLOPE_STALL"
    ROCK_BLOCK = "ROCK_BLOCK"
    TIP_OVER = "TIP_OVER"
    COLD_SOAK = "COLD_SOAK"
    TIMEOUT = "TIMEOUT"
    WHEEL_FAILURE = "WHEEL_FAILURE"


MODES = list(FailureMode)
_CODE = {m: i + 1 for i, m in enumerate(MODES)}  # 0 = still running


@dataclass
class Result:
    design_hash: str
    mode: FailureMode
    progress: float
    distance_m: float
    fail_x_m: float | None
    time_h: float
    drive_hours: float
    energy_margin: float  # min SoC fraction seen
    stability_margin_deg: float  # min tip margin over traversed segments
    thermal_margin_w: float
    stops_reached: int
    score: float
    solar_in_wh: float
    load_wh: float
    soc_trace: np.ndarray = field(repr=False)  # (k, 3): t_h, x_m, soc_frac
    mission_id: str = ""
    terrain_seed: int = 0

    @property
    def completed(self) -> bool:
        return self.mode == FailureMode.SUCCESS

    @property
    def time_sols(self) -> float:
        return self.time_h / self._sol_h if self._sol_h else float("nan")

    _sol_h: float = 0.0

    def summary(self) -> dict:
        return {
            "design_hash": self.design_hash,
            "mode": self.mode.value,
            "progress": round(self.progress, 6),
            "fail_x_m": self.fail_x_m,
            "time_h": round(self.time_h, 4),
            "time_sols": round(self.time_sols, 4),
            "drive_hours": round(self.drive_hours, 4),
            "energy_margin": round(self.energy_margin, 6),
            "stability_margin_deg": round(self.stability_margin_deg, 4),
            "thermal_margin_w": round(self.thermal_margin_w, 3),
            "stops_reached": self.stops_reached,
            "score": round(self.score, 6),
            "solar_in_wh": round(self.solar_in_wh, 3),
            "load_wh": round(self.load_wh, 3),
        }


@dataclass(frozen=True)
class Hazards:
    seg_time_h: np.ndarray  # (N,S) inf where stalled
    drive_w: np.ndarray  # (N,S)
    fatal: np.ndarray  # (N,S) int code, 0 = passable
    tip_margin: np.ndarray  # (N,S)


def segment_hazards(p: Params, terrain: Terrain, mission: Mission) -> Hazards:
    N, S = p.n, terrain.n_segments
    drive = drive_segments(p, terrain.slope_deg, terrain.slip, mission, terrain.soft)
    lim = rock_limit_m(p, mission)
    over = terrain.rock_size_m[None, :] > lim[:, None]  # (N,R)
    rows, cols = np.nonzero(over)
    counts = np.zeros((N, S))
    detour = np.zeros((N, S))
    np.add.at(counts, (rows, terrain.rock_seg[cols]), 1.0)
    np.add.at(detour, (rows, terrain.rock_seg[cols]), DETOUR_PER_ROCK * terrain.rock_size_m[cols])
    blocked = counts >= ROCK_BLOCK_COUNT
    tip = tip_margin_deg(p, terrain.side_slope_deg, terrain.slope_deg, terrain.max_rock_per_segment())
    fatal = np.zeros((N, S), dtype=int)
    fatal[drive.stall] = _CODE[FailureMode.SLOPE_STALL]
    fatal[blocked] = _CODE[FailureMode.ROCK_BLOCK]
    fatal[tip < 0] = _CODE[FailureMode.TIP_OVER]
    with np.errstate(divide="ignore"):
        seg_t = np.where(drive.v_mps > 0, (terrain.segment_m + detour) / np.maximum(drive.v_mps, 1e-12) / 3600.0, np.inf)
    return Hazards(seg_t, drive.power_w, fatal, tip)


SCORE_VERSION = "v2-mass"


def _score(mode_code: np.ndarray, progress, time_h, min_soc, stab, mass, mission: Mission) -> np.ndarray:
    max_h = mission.max_sols * mission.sol_length_h
    time_s = np.clip(1 - time_h / max_h, 0, 1)
    energy_s = np.clip(min_soc / 0.6, 0, 1)
    stab_s = np.clip(stab / 30.0, 0, 1)
    mass_s = np.clip(1 - mass / mission.mass_cap_kg, 0, 1)
    ok = 0.5 + 0.5 * (0.25 * time_s + 0.15 * energy_s + 0.15 * stab_s + 0.45 * mass_s)
    return np.where(mode_code == _CODE[FailureMode.SUCCESS], ok, 0.45 * progress)


def simulate_batch(
    designs: list[Design], mission: Mission, cat: Catalog, seed: int = 0, terrain: Terrain | None = None
) -> list[Result]:
    if not designs:
        return []
    terrain = terrain or generate_terrain(mission.terrain, seed)
    p = design_params(designs, cat, mission)
    hz = segment_hazards(p, terrain, mission)
    N, S = p.n, terrain.n_segments
    L, D = mission.sol_length_h, mission.daylight_hours
    w0, w1 = WINDOW_START_H, max(D - WINDOW_END_BEFORE_SUNSET_H, WINDOW_START_H + 0.5)
    t_max = mission.max_sols * L
    stops = terrain.stop_seg
    K = len(stops)
    cold = thermal_margin_w(p, mission) < 0
    reserve = np.where(p.rechargeable > 0.5, RESERVE_FRACTION * p.batt_wh, 0.0)
    rows = np.arange(N)

    t = np.full(N, START_H)
    seg = np.zeros(N, dtype=int)
    soc = p.batt_wh.copy()
    status = np.zeros(N, dtype=int)
    drive_today = np.zeros(N)
    day_of = np.zeros(N)
    drive_total = np.zeros(N)
    stop_ptr = np.zeros(N, dtype=int)
    min_soc = np.ones(N)
    solar_in = np.zeros(N)
    load = np.zeros(N)
    fail_seg = np.full(N, -1)
    traces_t, traces_x, traces_s, traces_m = [np.full(N, START_H)], [np.zeros(N)], [np.ones(N)], [np.ones(N, bool)]

    # Weather + ageing (benign environment skips all of this, keeping old missions bit-identical)
    ecfg = mission.env_config()
    live_env = ecfg != type(ecfg)()
    if live_env:
        from dataclasses import replace as _replace

        from .environment import generate_environment

        env = generate_environment(ecfg, int(np.ceil(mission.max_sols)) + 2, seed)
        sun_f = env.solar_transmission_factor * env.dust_factor
        span = max(mission.electronics_min_c - mission.ambient_night_c, 1e-6)
        rocky_cum = np.concatenate([[0], np.cumsum(terrain.rock_field.astype(float))])
        # wheel wear scales with ground pressure (Curiosity-class ~11 kPa = reference)
        press_kpa = p.weight_n / p.n_wheels / (p.wheel_w * 0.25 * p.wheel_d) / 1000.0
        wear_scale = press_kpa / WHEEL_WEAR_REF_KPA
        p0 = p
    km_seg = terrain.segment_m / 1000.0

    seg_c = np.minimum(seg, S - 1)
    for _ in range(200_000):
        act = status == 0
        if not act.any():
            break
        tau = np.mod(t, L)
        sol = np.floor(t / L)
        new_day = sol > day_of
        drive_today[new_day] = 0.0
        day_of = np.maximum(day_of, sol)
        if live_env:
            si = np.minimum(sol.astype(int), len(sun_f) - 1)
            night_gap = np.maximum(mission.electronics_min_c - (mission.ambient_night_c + env.ambient_night_delta_c[si]), 0.0)
            p = _replace(
                p0,
                solar_peak_w=p0.solar_peak_w * sun_f[si],
                rtg_w=p0.rtg_w * env.rtg_factor[si],
                batt_wh=p0.batt_wh * env.battery_capacity_factor(sol),
                conductance=p0.conductance * night_gap / span,
            )
            soc = np.minimum(soc, p.batt_wh)
            reserve = np.where(p.rechargeable > 0.5, RESERVE_FRACTION * p.batt_wh, 0.0)
            cold = thermal_margin_w(p, mission) < 0

        seg_c = np.minimum(seg, S - 1)
        in_window = (tau >= w0) & (tau < w1)
        can_drive = act & in_window & (drive_today < mission.max_drive_hours_per_sol) & (soc >= reserve) & (seg < S)
        at_stop = (stop_ptr < K) & (seg == stops[np.minimum(stop_ptr, max(K - 1, 0))] if K else np.zeros(N, bool))
        do_stop = can_drive & at_stop
        fatal_here = hz.fatal[rows, seg_c]
        die_here = can_drive & ~do_stop & (fatal_here > 0)
        do_drive = can_drive & ~do_stop & ~die_here

        status[die_here] = fatal_here[die_here]
        fail_seg[die_here] = seg[die_here]

        dur = np.zeros(N)
        extra = np.zeros(N)
        dur[do_stop] = mission.terrain.stop_duration_h
        extra[do_stop] = p.arm_w[do_stop] + p.camera_w[do_stop]
        seg_time = hz.seg_time_h[rows, seg_c]
        if live_env:  # worn motors drive slower
            seg_time = seg_time / np.maximum(env.motor_factor(seg * km_seg), 0.2)
        dur[do_drive] = seg_time[do_drive]
        extra[do_drive] = hz.drive_w[rows, seg_c][do_drive] + p.camera_w[do_drive]

        wait = act & ~do_stop & ~do_drive & ~die_here
        low_batt = wait & in_window & (soc < reserve)
        target = np.where(tau < w0, w0, np.where(tau < D, D, L))
        target = np.where(low_batt, np.minimum(tau + 1.0, D), target)
        dur[wait] = (target - tau)[wait]
        dur = np.where(act & ~die_here, np.maximum(dur, 1e-9), 0.0)

        t1 = t + dur
        soc1, led = energy_step(p, mission, soc, t, t1, extra)
        moving = act & ~die_here
        soc = np.where(moving, soc1, soc)
        solar_in += np.where(moving, led.solar_in_wh, 0.0)
        load += np.where(moving, led.load_wh, 0.0)

        crossed_night = moving & (np.mod(t1, L) > D) | (moving & (np.floor(t1 / L) > sol))
        froze = crossed_night & cold & (status == 0)
        dead = moving & (soc < 0) & (status == 0)
        timeout = moving & (t1 > t_max) & (status == 0)

        seg = np.where(do_drive, seg + 1, seg)
        if live_env and ecfg.wheel_failure_threshold > 0:
            km = seg * km_seg
            rocky = rocky_cum[np.minimum(seg, S)] / np.maximum(seg, 1)
            worn = do_drive & env.wheel_failed(km * wear_scale, rocky) & (status == 0)
            status[worn] = _CODE[FailureMode.WHEEL_FAILURE]
            fail_seg[worn] = seg[worn]
        drive_today += np.where(do_drive, dur, 0.0)
        drive_total += np.where(do_drive, dur, 0.0)
        stop_ptr = np.where(do_stop, stop_ptr + 1, stop_ptr)
        t = np.where(moving, t1, t)

        for mask, mode in ((dead, FailureMode.ENERGY_DEATH), (froze, FailureMode.COLD_SOAK), (timeout, FailureMode.TIMEOUT)):
            hit = mask & (status == 0)
            status[hit] = _CODE[mode]
            fail_seg[hit] = seg[hit]
        done = (status == 0) & (seg >= S) & (stop_ptr >= K)
        status[done] = _CODE[FailureMode.SUCCESS]

        min_soc = np.where(moving, np.minimum(min_soc, np.maximum(soc, 0) / p.batt_wh), min_soc)
        traces_t.append(t.copy())
        traces_x.append(seg * terrain.segment_m)
        traces_s.append(np.clip(soc / p.batt_wh, 0, 1))
        traces_m.append(moving)
    else:  # pragma: no cover
        raise RuntimeError("simulation did not terminate")

    progress = seg / S
    trav_margin = np.array([hz.tip_margin[i, : max(seg[i], 1)].min() for i in range(N)])
    score = _score(status, progress, t - START_H, min_soc, trav_margin, p.mass, mission)
    T, X, Sc, M = (np.stack(a, axis=1) for a in (traces_t, traces_x, traces_s, traces_m))
    therm = thermal_margin_w(p0 if live_env else p, mission)

    out = []
    for i, d in enumerate(designs):
        mode = MODES[status[i] - 1]
        tr = np.stack([T[i, M[i]], X[i, M[i]], Sc[i, M[i]]], axis=1)
        r = Result(
            design_hash=d.hash,
            mode=mode,
            progress=float(progress[i]),
            distance_m=float(seg[i] * terrain.segment_m),
            fail_x_m=None if mode == FailureMode.SUCCESS else float(seg[i] * terrain.segment_m),
            time_h=float(t[i] - START_H),
            drive_hours=float(drive_total[i]),
            energy_margin=float(min_soc[i]),
            stability_margin_deg=float(trav_margin[i]),
            thermal_margin_w=float(therm[i]),
            stops_reached=int(stop_ptr[i]),
            score=float(score[i]),
            solar_in_wh=float(solar_in[i]),
            load_wh=float(load[i]),
            soc_trace=tr,
            mission_id=mission.id,
            terrain_seed=terrain.seed,
        )
        r._sol_h = L
        out.append(r)
    return out


def simulate(design: Design, mission: Mission, cat: Catalog, seed: int = 0, terrain: Terrain | None = None) -> Result:
    return simulate_batch([design], mission, cat, seed=seed, terrain=terrain)[0]
