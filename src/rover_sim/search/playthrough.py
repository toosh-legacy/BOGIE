"""Full-route playthrough data for the web app's mission player.

For every simulated design and terrain seed of a mission run (`search.run_loop`), the player
replays the fast simulator's whole traverse, start to end, and stops at a failure to explain
it. This module turns a `Result` (with its `soc_trace` and `act_trace`) into that record:

    playthrough(design, result, terrain, cat, mission) ->
        {seed, mode, score, distance_m, time_h,
         t, x, s, a        downsampled trace: time (0.01 h), chainage (m), charge (0.1 %),
                           activity per row ("0" wait, "1" drive, "2" science stop, as a string)
         events            start, science stops, close calls (tip margin, oversize rocks, slope
                           near the climb limit) and the finish or failure, each with x and t
         fail              what / where / why (the numbers against their limits) / which parts,
                           None on success
         out}              outcome numbers: energy used and generated, min charge, margins

and `route_track(mission, terrain)` into the design-independent part (elevation, terrain-class
bands, the largest rocks, science stops) the strip draws once per seed. The numbers come from
the same physics the simulator used (`sim.physics`); they explain the simulator's verdict,
they do not re-decide it. Nothing here changes a score.
"""

from __future__ import annotations

import numpy as np

from rover_sim.catalog.compat import daily_baseline_wh, daily_energy_in_wh, resolve
from rover_sim.catalog.design import Design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import Catalog
from rover_sim.sim.simulator import ROCK_BLOCK_COUNT, Result, segment_hazards
from rover_sim.sim.terrain import Terrain
from rover_sim.sim.terrain_classes import LABELS, classes_at, segment_classes

MAX_POINTS = 300  # trace rows kept per design and seed
MAX_CLOSE = 8  # close-call events kept per design and seed
MAX_STOPS = 20
TRACK_POINTS = 400  # elevation profile points per seed
TRACK_ROCKS = 80  # largest rocks drawn on the strip
CLOSE_TIP_DEG = 5.0  # tip margin counted as a close call (iterate.GOOD_TIP_DEG)
CLOSE_SLOPE = 0.85  # slope / climb limit counted as a close call

WHAT: dict[str, str] = {
    "SUCCESS": "Finished the route",
    "ENERGY_DEATH": "The battery ran flat",
    "SLOPE_STALL": "The wheels could not climb the slope",
    "ROCK_BLOCK": "Rocks blocked the way",
    "TIP_OVER": "The rover tipped over",
    "COLD_SOAK": "The electronics froze overnight",
    "TIMEOUT": "Ran out of mission time",
    "WHEEL_FAILURE": "A wheel wore through",
    "OVERHEAT": "The electronics overheated",
    "RADIATION_DOSE": "The electronics took too much radiation",
    "COMMS_LOSS": "The radio is too weak to command the rover",
    "MOTOR_FAILURE": "A drive motor failed",
}


def _r(v, d: int = 2):
    return None if v is None or not np.isfinite(v) else round(float(v), d)


def _why(label: str, value, limit, unit: str, text: str, bad: bool = True) -> dict:
    return {"label": label, "value": _r(value, 3), "limit": _r(limit, 3), "unit": unit, "text": text, "bad": bad}


def _downsample(n: int, act: np.ndarray, k: int = MAX_POINTS) -> np.ndarray:
    """Row indices to keep: first, last and every activity change first, then evenly spaced."""
    if n <= k:
        return np.arange(n)
    change = np.zeros(n, bool)
    change[[0, n - 1]] = True
    if n > 2:
        d = act[1:] != act[:-1]
        change[1:][d] = True
        change[:-1][d] = True
    keep = np.flatnonzero(change)
    if len(keep) >= k:
        return np.unique(keep[np.linspace(0, len(keep) - 1, k).round().astype(int)])
    rest = np.setdiff1d(np.arange(n), keep)
    fill = rest[np.linspace(0, len(rest) - 1, k - len(keep)).round().astype(int)] if len(rest) else rest
    return np.unique(np.concatenate([keep, fill]))


def _t_at(tr: np.ndarray, x: float) -> float:
    """Mission time (h after start) when the trace first reaches chainage x."""
    i = int(np.searchsorted(tr[:, 1], x - 1e-6))
    i = min(i, len(tr) - 1)
    return float(tr[i, 0])


def _groups(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) runs of True."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _v2_climb(p, terrain: Terrain, mission: Mission, seg: int) -> tuple[float, str]:
    """Physics v2: the steepest climb this design manages on segment `seg`'s soil (bisection on a
    uniform slope; ripple bumps counted, rock lift not) and why it stalls there."""
    from rover_sim.sim import physics as ph

    S = terrain.n_segments
    soft = terrain.soft if terrain.soft is not None else np.zeros(S, bool)
    soil = ph.soil_v2(p, mission, soft, S)
    bump = terrain.bump_m if terrain.bump_m is not None else np.zeros(S)
    bs = terrain.bump_slope_deg if terrain.bump_slope_deg is not None else np.zeros(S)
    rough = ph.BASE_ROUGHNESS_M + bump[None, :]
    reason = str(ph.drive_v2(p, terrain.slope_deg + bs, mission, soil, rough).stall_reason[0, seg])
    lo, hi = 0.0, 60.0
    for _ in range(12):
        m = (lo + hi) / 2
        if ph.drive_v2(p, np.full(S, m), mission, soil, rough).stall[0, seg]:
            hi = m
        else:
            lo = m
    return lo, reason


def explain(
    design: Design, r: Result, terrain: Terrain, cat: Catalog, mission: Mission, hz=None, p=None
) -> dict | None:
    """What failed, where, why (numbers against limits) and which parts; None on success."""
    from rover_sim.search.iterate import diagnose_any
    from rover_sim.sim import physics as ph

    mode = r.mode.value
    if mode == "SUCCESS":
        return None
    if p is None:
        p = ph.design_params([design], cat, mission)
    S, seg_m = terrain.n_segments, terrain.segment_m
    x = r.fail_x_m if r.fail_x_m is not None else r.distance_m
    seg = min(max(int(x // seg_m), 0), S - 1)
    parts = resolve(cat, design.parts)
    why: list[dict] = []
    if mode == "ROCK_BLOCK":
        lim = float(ph.rock_limit_m(p, mission)[0])
        rocks = np.sort(terrain.rock_size_m[terrain.rock_seg == seg])[::-1]
        n_over = int((rocks > lim).sum())
        big = float(rocks[0]) if len(rocks) else 0.0
        why.append(_why("Largest rock", big, lim, "m", f"{big:.2f} m rock vs {lim:.2f} m the rover can climb"))
        why.append(
            _why(
                "Rocks over the limit",
                n_over,
                ROCK_BLOCK_COUNT,
                "",
                f"{n_over} rock{'s' if n_over != 1 else ''} too tall in one {seg_m:.0f} m segment"
                f" ({ROCK_BLOCK_COUNT} leave no way through)",
            )
        )
        why.append(
            _why(
                "Wheel diameter",
                parts["wheel"].diameter_m,
                None,
                "m",
                f"wheels {parts['wheel'].diameter_m:.2f} m, belly clearance {parts['suspension'].ground_clearance_m:.2f} m"
                f" ({parts['suspension'].kind})",
                bad=False,
            )
        )
    elif mode == "SLOPE_STALL":
        slope = float(terrain.slope_deg[seg])
        if terrain.bump_slope_deg is not None:
            slope += float(terrain.bump_slope_deg[seg])
        if mission.physics == "v2":
            lim, reason = _v2_climb(p, terrain, mission, seg)
        else:
            lim = float(ph.max_climbable_slope_deg(p, float(terrain.slip[seg]))[0])
            dt = ph.drive_segments(p, terrain.slope_deg, terrain.slip, mission, terrain.soft)
            reason = str(dt.stall_reason[0, seg])
        why.append(_why("Slope", slope, lim, "°", f"{slope:.1f}° climb vs {lim:.1f}° the wheels and motors can manage"))
        if reason:
            why.append(
                _why(
                    "Limited by",
                    None,
                    None,
                    "",
                    "wheel grip on this soil (traction)" if reason == "traction" else "motor stall torque",
                )
            )
        why.append(
            _why(
                "Drive",
                parts["motor"].stall_torque_nm,
                None,
                "N·m",
                f"motor stall torque {parts['motor'].stall_torque_nm:.0f} N·m, wheel grip {parts['wheel'].grip:.2f},"
                f" soil slip {terrain.slip[seg]:.0%}",
                bad=False,
            )
        )
    elif mode == "TIP_OVER":
        if hz is None:
            hz = segment_hazards(p, terrain, mission)
        tip = float(hz.tip_margin[0, seg])
        crit = float(ph.critical_side_slope_deg(p)[0])
        side = float(abs(terrain.side_slope_deg[seg]))
        why.append(_why("Tip margin", tip, 0.0, "°", f"tip margin {tip:.1f}° (below 0° the rover rolls)"))
        why.append(_why("Side slope", side, crit, "°", f"{side:.1f}° side slope vs {crit:.1f}° static roll-over angle"))
        why.append(
            _why(
                "Geometry",
                parts["suspension"].track_width_m,
                None,
                "m",
                f"track {parts['suspension'].track_width_m:.2f} m, mast {parts['mast'].height_m:.2f} m",
                bad=False,
            )
        )
    elif mode == "ENERGY_DEATH":
        e_in, base = daily_energy_in_wh(parts, mission, design.array_tilt_deg), daily_baseline_wh(parts, mission)
        bat = parts["battery"]
        short = e_in < base
        why.append(_why("Charge", 0.0, 0.0, "%", "battery charge reached 0%"))
        why.append(
            _why(
                "Energy in per sol",
                e_in,
                base,
                "Wh",
                f"{e_in:.0f} Wh generated per sol vs {base:.0f} Wh standby need",
                bad=short,
            )
        )
        why.append(
            _why(
                "Battery",
                bat.capacity_wh,
                None,
                "Wh",
                f"battery {bat.capacity_wh:.0f} Wh"
                + (
                    ", not rechargeable: generation cannot refill it"
                    if not bat.rechargeable
                    else ("" if short else ": too small to bridge the night and the drives")
                ),
                bad=not bat.rechargeable or not short,
            )
        )
    elif mode == "COLD_SOAK":
        m = float(ph.thermal_margin_w(p, mission)[0])
        why.append(
            _why("Night heat balance", m, 0.0, "W", f"{m:.1f} W heat balance at {mission.ambient_night_c:.0f} °C night")
        )
        why.append(
            _why(
                "Heating",
                parts["heater"].power_w,
                None,
                "W",
                f"heater {parts['heater'].power_w:.0f} W + RHU {parts['heater'].rhu_thermal_w:.0f} W",
                bad=False,
            )
        )
    elif mode == "OVERHEAT":
        hot = float(ph.electronics_hot_c(p, mission)[0])
        lim = float(p.elec_max_c[0])
        why.append(_why("Electronics temperature", hot, lim, "°C", f"{hot:.0f} °C hot-case vs {lim:.0f} °C limit"))
    elif mode == "RADIATION_DOSE":
        lim = float(p.rad_tol_krad[0])
        why.append(
            _why(
                "Dose tolerance",
                lim,
                None,
                "krad",
                f"avionics tolerate {lim:.0f} krad; reached after {r.time_h / 24:.0f} Earth days",
            )
        )
    elif mode == "COMMS_LOSS":
        rate = float(parts["comms"].data_rate_kbps)
        why.append(
            _why(
                "Data rate",
                rate,
                mission.comms_min_kbps,
                "kbps",
                f"{rate:.1f} kbps vs {mission.comms_min_kbps:.1f} kbps needed",
            )
        )
    elif mode == "TIMEOUT":
        lim = mission.max_sols * mission.sol_length_h
        why.append(
            _why(
                "Mission time", r.time_h, lim, "h", f"{r.time_h:.0f} h used of {lim:.0f} h ({mission.max_sols:g} sols)"
            )
        )
        why.append(
            _why(
                "Speed",
                parts["motor"].max_speed_mps * design.drive_speed_frac,
                None,
                "m/s",
                f"motor {parts['motor'].max_speed_mps:.3f} m/s at {design.drive_speed_frac:.0%} speed",
                bad=False,
            )
        )
    elif mode in ("WHEEL_FAILURE", "MOTOR_FAILURE"):
        km = r.distance_m / 1000.0
        why.append(_why("Odometry", km, None, "km", f"failed after {km:.2f} km of driving"))
    dg = diagnose_any(design, r, cat, mission)
    subs = dg.subsystems if dg else []
    return {
        "mode": mode,
        "what": WHAT.get(mode, mode),
        "x_m": _r(x, 1),
        "t_h": _r(r.time_h, 2),
        "seg": seg,
        "classes": classes_at(mission, terrain, x),
        "why": why,
        "parts": [{"slot": s, "id": design.parts[s], "name": parts[s].name} for s in subs if s in design.parts],
        "evidence": dg.evidence if dg else [],
    }


def playthrough(design: Design, r: Result, terrain: Terrain, cat: Catalog, mission: Mission) -> dict:
    """The whole-route record of one design on one terrain seed (see the module docstring)."""
    from rover_sim.sim import physics as ph

    tr = np.asarray(r.soc_trace, float).reshape(-1, 3).copy()
    tr[:, 0] -= tr[0, 0] if len(tr) else 0.0  # hours after the start
    act = np.asarray(r.act_trace if r.act_trace is not None else np.zeros(len(tr)), int)
    keep = _downsample(len(tr), act)
    p = ph.design_params([design], cat, mission)
    hz = segment_hazards(p, terrain, mission)
    S, seg_m = terrain.n_segments, terrain.segment_m
    reached = min(int(round(r.distance_m / seg_m)), S)

    ev: list[dict] = [{"k": "start", "x": 0.0, "t": 0.0, "label": "Start"}]
    for k, s in enumerate(terrain.stop_seg[: r.stops_reached][:MAX_STOPS]):
        x = float(s) * seg_m
        ev.append({"k": "stop", "x": _r(x, 1), "t": _r(_t_at(tr, x), 2), "label": f"Science stop {k + 1}"})
    # close calls on segments the rover drove over: low tip margin, an oversize rock to detour, a
    # slope near the climb limit (grouped into stretches, worst first)
    if reached > 0:
        tip = hz.tip_margin[0, :reached]
        lim = float(ph.rock_limit_m(p, mission)[0])
        over = np.zeros(S)
        big = terrain.rock_size_m > lim
        np.add.at(over, terrain.rock_seg[big], 1.0)
        over = over[:reached]
        climb = np.ravel(ph.max_climbable_slope_deg(p, terrain.slip))[:reached] if mission.physics != "v2" else None
        slope = terrain.slope_deg[:reached]
        cands = []
        for a, b in _groups(tip < CLOSE_TIP_DEG):
            i = a + int(np.argmin(tip[a:b]))
            cands.append(((CLOSE_TIP_DEG - tip[i]) / CLOSE_TIP_DEG, i, f"Tip margin {tip[i]:.1f}°", "tip"))
        for a, b in _groups(over > 0):
            i = a + int(np.argmax(over[a:b]))
            cands.append(
                (
                    over[i] / ROCK_BLOCK_COUNT,
                    i,
                    f"Detoured {int(over[i])} rock{'s' if over[i] > 1 else ''} over {lim:.2f} m",
                    "rock",
                )
            )
        if climb is not None:
            ratio = np.where(climb > 0, slope / np.maximum(climb, 1e-6), 0.0)
            for a, b in _groups(ratio > CLOSE_SLOPE):
                i = a + int(np.argmax(ratio[a:b]))
                cands.append((ratio[i], i, f"{slope[i]:.0f}° slope, {ratio[i]:.0%} of the climb limit", "slope"))
        cands.sort(key=lambda c: -c[0])
        for _, i, label, kind in cands[:MAX_CLOSE]:
            x = float(i) * seg_m
            ev.append({"k": "close", "x": _r(x, 1), "t": _r(_t_at(tr, x), 2), "label": label, "cause": kind})
    fail = explain(design, r, terrain, cat, mission, hz=hz, p=p)
    end_t = float(tr[-1, 0]) if len(tr) else 0.0
    if fail is None:
        ev.append({"k": "finish", "x": _r(r.distance_m, 1), "t": _r(end_t, 2), "label": "Finished"})
    else:
        ev.append({"k": "fail", "x": fail["x_m"], "t": _r(end_t, 2), "label": WHAT.get(fail["mode"], fail["mode"])})
        fail["t_h"] = _r(end_t, 2)
    ev.sort(key=lambda e: (e["t"] if e["t"] is not None else 0.0, e["x"] or 0.0))
    sol = mission.sol_length_h
    return {
        "seed": int(terrain.seed),
        "mode": r.mode.value,
        "score": _r(r.score, 4),
        "distance_m": _r(r.distance_m, 1),
        "time_h": _r(end_t, 2),
        "t": [int(round(v * 100)) for v in tr[keep, 0]],
        "x": [int(round(v)) for v in tr[keep, 1]],
        "s": [int(round(v * 1000)) for v in tr[keep, 2]],
        "a": "".join(str(int(v)) for v in act[keep]),
        "events": ev,
        "fail": fail,
        "out": {
            "energy_wh": _r(r.load_wh, 0),
            "solar_wh": _r(r.solar_in_wh, 0),
            "min_soc": _r(r.energy_margin, 3),
            "tip_deg": _r(r.stability_margin_deg, 1),
            "thermal_w": _r(r.thermal_margin_w, 1),
            "sols": _r(end_t / sol, 2) if sol else None,
            "drive_h": _r(r.drive_hours, 2),
            "stops": int(r.stops_reached),
            "n_stops": int(len(terrain.stop_seg)),
        },
    }


def route_track(mission: Mission, terrain: Terrain) -> dict:
    """Design-independent strip data for one seed: profile, class bands, big rocks, stops."""
    S, seg_m = terrain.n_segments, terrain.segment_m
    idx = np.unique(np.linspace(0, S, min(S + 1, TRACK_POINTS)).round().astype(int))
    bands = {}
    for c, m in segment_classes(mission, terrain).items():
        g = _groups(m)
        if g:
            bands[c] = [[round(a * seg_m, 1), round(b * seg_m, 1)] for a, b in g]
    order = np.argsort(-terrain.rock_size_m)[:TRACK_ROCKS]
    rocks = sorted(
        [round((float(terrain.rock_seg[i]) + 0.5) * seg_m, 1), round(float(terrain.rock_size_m[i]), 2)] for i in order
    )
    return {
        "seed": int(terrain.seed),
        "length_m": round(float(S * seg_m), 1),
        "segment_m": seg_m,
        "x_m": [round(float(v) * seg_m, 1) for v in idx],
        "elevation_m": [round(float(terrain.elevation_m[v]), 2) for v in idx],
        "bands": bands,
        "labels": {c: LABELS[c] for c in bands},
        "rocks": rocks,
        "stops": [round(float(s) * seg_m, 1) for s in terrain.stop_seg],
    }


__all__ = ["playthrough", "route_track", "explain", "WHAT", "MAX_POINTS"]
