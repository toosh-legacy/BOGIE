"""Vectorized rover physics: drive (F3.2), energy (F3.3), stability + thermal (F3.4).

Everything here works on arrays over N designs (and S terrain segments), so a
batch of thousands of candidates is evaluated with a handful of numpy ops.

Where this model stops being true (state it wherever results are shown):

* No real terramechanics (Bekker/Wong). Rolling resistance and slip are
  empirical functions of ground pressure, soil slip factor and traction
  utilisation, not of sinkage, cohesion or shear strength.
* Rigid body, quasi-static. No dynamics, no suspension compliance, no wheel
  wear, no actuator thermal limits.
* No dust storms, no seasons; one fixed sun profile and a constant dust factor.
* Path is pre-planned: slopes are path slopes; rocks above the limit are
  detoured unless a rock field is too dense to thread.
* Lumped single-node thermal model. Thick atmospheres scale its conductance by
  ``mission.convection_multiplier`` (1 for vacuum/Mars; see bodies.py).
* Phase 10: component loads and limits (avionics power, temperature range and dose
  tolerance; navigation and steering power) always apply - they are properties of
  the parts, and the neutral v1 placeholders have none. Mobility behaviour of the new
  parts lives in the "physics v2" section at the end of this file and runs only
  for missions with ``physics: v2``.
* Phase 9 hazards (opt-in per mission): hot-case electronics temperature
  (``electronics_hot_c``) and total-dose shielding from chassis areal density
  (``shielding_areal_density_g_cm2`` / ``radiation_shielding_factor``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np

from rover_sim.catalog.compat import resolve, total_mass
from rover_sim.catalog.design import Design
from rover_sim.catalog.mission import Mission, solar_peak_w
from rover_sim.catalog.parts import Catalog
from rover_sim.geometry.layout import layout

if TYPE_CHECKING:
    from rover_sim.sim.terramechanics import Soil

# ----------------------------------------------------------------------------- constants
DRIVE_EFFICIENCY = 0.35  # electrical -> tractive (motor + gearbox + wheel)
IDLE_MOTOR_FRACTION = 0.15  # motor controller/brake draw while driving, x rated power
RATED_LOAD_FRACTION = 0.30  # catalog max_speed is quoted at ~30% stall torque
CRR_BASE = 0.04  # rolling resistance on firm regolith
CRR_PER_KPA = 0.002  # extra rolling resistance per kPa ground pressure (sinkage proxy)
LOAD_SLIP_GAIN = 0.5  # slip added at full traction utilisation (quadratic)
ROCK_FACTOR = {"rocker_bogie": 1.0, "independent": 0.55, "rigid": 0.4}  # climbable rock / wheel diameter
ROCK_CLEARANCE_FACTOR = 1.0  # rock must also pass under the belly
RTG_WASTE_HEAT_RATIO = 17.0  # MMRTG: ~2000 W thermal per ~110 W electric
THERMAL_CONDUCTANCE_W_PER_K_M2 = 0.15  # insulated warm-electronics box
# Hot case: louvres / radiators / heat-rejection loops open, so the box sheds heat
# several times faster than its cold-case (insulated) conductance. Engineering estimate.
HOT_CASE_CONDUCTANCE_FACTOR = 4.0
# Fraction of RTG waste heat that reaches the electronics in the hot case (MSL's heat-
# rejection system dumps most of the ~2 kW through radiators; tens of W reach the WEB).
RTG_HOT_CASE_COUPLING = 0.02
# Shielding: body dose rates are quoted behind the spacecraft-design reference of 100 mil
# (2.54 mm) aluminium = 0.69 g/cm2. Dose behind areal density x (g/cm2) is scaled by
# exp(-(x - 0.69) / X0); X0 = 0.67 g/cm2 reproduces the Juno vault (1 cm Ti ~ 4.5 g/cm2
# cuts Jovian electron dose ~800x: NASA Juno mission fact sheet). Areal density is taken as
# chassis mass / chassis surface area (the box walls shield the electronics inside).
# Crude: valid for trapped electrons; real dose-depth curves flatten at depth
# (bremsstrahlung), and galactic cosmic rays (Moon, Mars) are barely attenuated by a few g/cm2.
RAD_REFERENCE_G_CM2 = 0.69
RAD_ATTENUATION_G_CM2 = 0.67


@dataclass(frozen=True)
class Params:
    """Per-design physical parameters, each an array of shape (N,)."""

    mass: np.ndarray
    n_wheels: np.ndarray
    wheel_r: np.ndarray
    wheel_d: np.ndarray
    wheel_w: np.ndarray
    grip: np.ndarray
    clearance: np.ndarray
    rock_factor: np.ndarray
    stall_torque: np.ndarray
    motor_power: np.ndarray
    max_speed: np.ndarray
    speed_frac: np.ndarray
    batt_wh: np.ndarray
    rechargeable: np.ndarray
    solar_peak_w: np.ndarray
    rtg_w: np.ndarray
    avionics_w: np.ndarray
    heater_w: np.ndarray
    rhu_w: np.ndarray
    comms_w: np.ndarray
    camera_w: np.ndarray
    arm_w: np.ndarray
    conductance: np.ndarray
    com_h: np.ndarray
    com_x: np.ndarray
    track: np.ndarray
    wheelbase: np.ndarray
    weight_n: np.ndarray
    crr: np.ndarray
    # phase 10 (components + physics v2)
    elec_min_c: np.ndarray  # survival minimum: max(mission, avionics part)
    elec_max_c: np.ndarray  # operating maximum: min(mission, avionics part)
    rad_tol_krad: np.ndarray  # min(mission, avionics part); inf = off
    nav_kind: np.ndarray  # NAV_KINDS index
    nav_w: np.ndarray
    nav_range: np.ndarray
    nav_avoid: np.ndarray
    nav_proc_s: np.ndarray  # stop-and-look time per step on this rover's computer
    steer_kind: np.ndarray  # STEER_KINDS index
    steer_n: np.ndarray
    steer_w: np.ndarray
    turn_rate: np.ndarray  # deg/s
    susp_kind: np.ndarray  # SUSP_KINDS index
    travel: np.ndarray  # m
    grouser_h: np.ndarray
    grouser_n: np.ndarray
    material: np.ndarray  # WHEEL_MATERIALS index

    @property
    def n(self) -> int:
        """Number of designs."""
        return len(self.mass)

    def take(self, idx) -> Params:
        """Subset of designs by index."""
        return Params(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})


NAV_KINDS = ("blind", "teleop", "stereo", "lidar")
STEER_KINDS = ("skid", "ackermann", "explicit")
SUSP_KINDS = ("rocker_bogie", "independent", "rigid")
WHEEL_MATERIALS = ("aluminium", "titanium", "wire_mesh", "rubber", "composite")
DEFAULT_TRAVEL_PER_D = {"rocker_bogie": 1.0, "independent": 0.6, "rigid": 0.05}  # x wheel diameter
MIPS_REF = 300.0  # navigation processing_s is quoted at this throughput


def _component_fields(p, mission: Mission) -> dict:
    av, nav, st, su, wh = p["avionics"], p["navigation"], p["steering"], p["suspension"], p["wheel"]
    tol = [t for t in (mission.radiation_tolerance_krad, av.radiation_tolerance_krad) if t is not None]
    proc = nav.processing_s if nav.kind == "teleop" else nav.processing_s * MIPS_REF / max(av.compute_mips, 1e-3)
    return dict(
        elec_min_c=mission.electronics_min_c
        if av.min_temp_c is None
        else max(mission.electronics_min_c, av.min_temp_c),
        # the hot case is an opt-in hazard (phase 9): the part's limit tightens it only where the mission models it
        elec_max_c=(
            mission.electronics_max_c
            if av.max_temp_c is None or mission.electronics_max_c >= 1000.0
            else min(mission.electronics_max_c, av.max_temp_c)
        ),
        rad_tol_krad=min(tol) if tol else np.inf,
        nav_kind=NAV_KINDS.index(nav.kind),
        nav_w=nav.power_w,
        nav_range=nav.hazard_range_m,
        nav_avoid=nav.avoid_fraction,
        nav_proc_s=proc,
        steer_kind=STEER_KINDS.index(st.kind),
        steer_n=st.steered_wheels,
        steer_w=st.power_w,
        turn_rate=st.turn_rate_deg_s,
        susp_kind=SUSP_KINDS.index(su.kind),
        travel=su.travel_m if su.travel_m > 0 else DEFAULT_TRAVEL_PER_D[su.kind] * wh.diameter_m,
        grouser_h=wh.grouser_height_m,
        grouser_n=wh.grouser_count,
        material=WHEEL_MATERIALS.index(wh.material),
    )


def design_params(designs: list[Design], cat: Catalog, mission: Mission) -> Params:
    """Per-design physical parameters as arrays over N designs (mass, CoM, wheels, power, loads)."""
    rows = []
    for d in designs:
        p = resolve(cat, d.parts)
        g = layout(d, cat)
        su, wh, mo, pw, ch = p["suspension"], p["wheel"], p["motor"], p["power"], p["chassis"]
        m = total_mass(p)
        n = su.wheel_count
        weight = m * mission.gravity_mps2
        patch = wh.width_m * 0.25 * wh.diameter_m
        p_kpa = weight / n / patch / 1000.0
        area = 2 * (ch.length_m * ch.width_m + ch.length_m * ch.height_m + ch.width_m * ch.height_m)
        solar = solar_peak_w(pw.area_m2, pw.efficiency, mission, d.array_tilt_deg) if pw.kind == "solar" else 0.0
        rows.append(
            dict(
                mass=m,
                n_wheels=n,
                wheel_r=wh.diameter_m / 2,
                wheel_d=wh.diameter_m,
                wheel_w=wh.width_m,
                grip=wh.grip,
                clearance=su.ground_clearance_m,
                rock_factor=ROCK_FACTOR[su.kind],
                stall_torque=mo.stall_torque_nm,
                motor_power=mo.power_w,
                max_speed=mo.max_speed_mps,
                speed_frac=d.drive_speed_frac,
                batt_wh=p["battery"].capacity_wh,
                rechargeable=float(p["battery"].rechargeable),
                solar_peak_w=solar,
                rtg_w=pw.rtg_power_w if pw.kind == "rtg" else 0.0,
                avionics_w=ch.avionics_power_w + p["avionics"].power_w,
                heater_w=p["heater"].power_w,
                rhu_w=p["heater"].rhu_thermal_w,
                comms_w=p["comms"].power_w,
                camera_w=p["mast"].camera_power_w,
                arm_w=p["arm"].power_w,
                conductance=THERMAL_CONDUCTANCE_W_PER_K_M2 * area * mission.convection_multiplier,
                com_h=g.com[2],
                com_x=g.com[0],
                track=su.track_width_m,
                wheelbase=su.wheelbase_m,
                weight_n=weight,
                crr=CRR_BASE + CRR_PER_KPA * p_kpa,
                **_component_fields(p, mission),
            )
        )
    return Params(**{f.name: np.array([r[f.name] for r in rows], dtype=float) for f in fields(Params)})


# ----------------------------------------------------------------------------- drive (F3.2)


# MuJoCo cross-check (scripts/physics/validate_physics.py): plain-friction rigid-body rocker-bogies climb
# ~0.4 D; the 1.0 D rule assumes grouser grip on rock edges. Realistic missions use 0.75 D.
ROCK_FACTOR_CALIBRATED = {"rocker_bogie": 0.75, "independent": 0.55, "rigid": 0.4}


def rock_limit_m(p: Params, mission: Mission | None = None) -> np.ndarray:
    """Largest rock the rover can drive over: ~wheel diameter for a rocker-bogie
    (the bogie lever pushes the climbing wheel), ~half that for independent
    suspension; never more than the belly clearance."""
    factor = p.rock_factor
    if mission is not None and mission.drive_model == "terramechanics":
        factor = np.where(
            p.rock_factor >= 0.99,
            ROCK_FACTOR_CALIBRATED["rocker_bogie"],
            np.minimum(p.rock_factor, ROCK_FACTOR_CALIBRATED["independent"]),
        )
    return np.minimum(factor * p.wheel_d, ROCK_CLEARANCE_FACTOR * p.clearance)


def max_climbable_slope_deg(p: Params, soil_slip: float | np.ndarray) -> np.ndarray:
    """Steepest uphill path slope before traction or motor torque runs out."""
    mu = p.grip * (1 - np.asarray(soil_slip))
    traction = np.degrees(np.arctan(np.maximum(mu - p.crr, 0.0)))
    sin_t = p.stall_torque * p.n_wheels / p.wheel_r / p.weight_n
    # sin(theta) + crr*cos(theta) <= sin_t  ->  solve approximately with cos ~ 1 for crr term
    torque = np.degrees(np.arcsin(np.clip(sin_t - p.crr, 0.0, 1.0)))
    return np.minimum(traction, torque)


@dataclass(frozen=True)
class DriveTable:
    """Per design x segment drive results: speed, electrical power, slip and stalls."""

    v_mps: np.ndarray  # ground speed (N,S)
    power_w: np.ndarray  # electrical drive power (N,S)
    slip: np.ndarray  # total slip (N,S)
    stall: np.ndarray  # bool (N,S)
    stall_reason: np.ndarray  # str (N,S): "", "traction", "torque"


GROUSER_REF_GRIP = 0.55  # lowest catalog grip (smooth-ish wheel) = soil model reference; grousers add thrust
INTERNAL_ROLLING = 0.01  # bearing/drivetrain losses as a fraction of wheel load (terramechanics mode)


def drive_segments(
    p: Params, slope_deg: np.ndarray, soil_slip: np.ndarray, mission: Mission, soft: np.ndarray | None = None
) -> DriveTable:
    """Drive speed, power and stalls for every design on every segment (empirical or Bekker-Wong model)."""
    if mission.drive_model == "terramechanics":
        return _drive_terramechanics(p, slope_deg, mission, soft)
    th = np.radians(np.asarray(slope_deg, dtype=float))[None, :]
    soil = np.asarray(soil_slip, dtype=float)[None, :]
    W = p.weight_n[:, None]
    crr = p.crr[:, None]
    sin_t, cos_t = np.sin(np.abs(th)), np.cos(th)
    uphill = th >= 0
    # Force the wheels must transmit: climbing + rolling uphill; braking minus rolling downhill.
    f_need = np.where(uphill, W * (sin_t + crr * cos_t), np.maximum(W * (sin_t - crr * cos_t), 0.0))
    f_drive = np.where(uphill, f_need, 0.0) + np.where(uphill, 0.0, W * crr * cos_t)  # motoring force
    traction = p.grip[:, None] * (1 - soil) * W * cos_t
    util = np.divide(f_need, traction, out=np.full_like(f_need, np.inf), where=traction > 0)
    torque_wheel = f_need * p.wheel_r[:, None] / p.n_wheels[:, None]
    stall_traction = util > 1.0
    stall_torque = torque_wheel > p.stall_torque[:, None]
    stall = stall_traction | stall_torque
    reason = np.where(stall_torque, "torque", np.where(stall_traction, "traction", ""))

    slip = np.clip(soil + LOAD_SLIP_GAIN * np.minimum(util, 1.0) ** 2 * (1 - soil), 0.0, 0.95)
    v_cmd = (p.max_speed * p.speed_frac)[:, None]
    tq_frac = torque_wheel / p.stall_torque[:, None]
    v_torque = p.max_speed[:, None] * np.clip((1 - tq_frac) / (1 - RATED_LOAD_FRACTION), 0.0, 1.5)
    p_avail = (p.n_wheels * p.motor_power)[:, None] * DRIVE_EFFICIENCY
    v_power = np.divide(p_avail, f_drive, out=np.full_like(f_drive, np.inf), where=f_drive > 0)
    v_wheel = np.minimum(np.minimum(v_cmd, v_torque), v_power)
    v = np.where(stall, 0.0, v_wheel * (1 - slip))
    power = f_drive * v_wheel / DRIVE_EFFICIENCY + (p.n_wheels * IDLE_MOTOR_FRACTION * p.motor_power)[:, None]
    return DriveTable(v, np.where(stall, 0.0, power), slip, stall, reason)


def segment_soils(mission: Mission, soft: np.ndarray | None, n_segments: int) -> Soil:
    """Stacked soil parameters per segment: the mission soil, or its soft soil where ``soft`` is set."""
    from rover_sim.sim.terramechanics import SOILS, stack_soils

    cfg = mission.terrain
    soft = np.zeros(n_segments, bool) if soft is None else np.asarray(soft, bool)
    base, loose = SOILS[cfg.soil], SOILS[cfg.soft_soil]
    return stack_soils([loose if s else base for s in soft])


def _drive_terramechanics(p: Params, slope_deg: np.ndarray, mission: Mission, soft: np.ndarray | None) -> DriveTable:
    """Bekker-Wong drive: per-wheel load on the slope, slip solved so drawbar pull
    carries the grade; soil resistance (compaction, bulldozing) replaces rolling resistance."""
    from rover_sim.sim.terramechanics import (
        bulldozing_resistance_n,
        compaction_resistance_n,
        sinkage_m,
        slip_for_drawbar,
    )

    th = np.radians(np.asarray(slope_deg, dtype=float))[None, :]
    S = th.shape[1]
    soil = segment_soils(mission, soft, S)
    g = mission.gravity_mps2
    W = p.weight_n[:, None]
    n = p.n_wheels[:, None]
    d, w = p.wheel_d[:, None], p.wheel_w[:, None]
    load = W * np.cos(th) / n
    grade = W * np.sin(th) / n  # per wheel, signed (negative downhill)
    grouser = np.clip(p.grip / GROUSER_REF_GRIP, 0.7, 1.3)[:, None]
    req = np.maximum(grade, 0.0)
    slip, stalled_t = slip_for_drawbar(req, load, d, w, soil, g, grouser_factor=grouser, rolling_coeff=INTERNAL_ROLLING)
    z = sinkage_m(load, d, w, soil)
    resist = (
        compaction_resistance_n(load, d, w, soil) + bulldozing_resistance_n(z, d, w, soil, g) + INTERNAL_ROLLING * load
    )
    f_wheel = np.maximum(grade + resist, 0.0)  # tractive force each wheel must deliver
    torque_wheel = f_wheel * (p.wheel_r[:, None] - z)
    stall_torque = torque_wheel > p.stall_torque[:, None]
    stall = stalled_t | stall_torque
    reason = np.where(stall_torque, "torque", np.where(stalled_t, "traction", ""))
    slip = np.clip(slip, 0.0, 0.95)
    f_drive = f_wheel * n
    v_cmd = (p.max_speed * p.speed_frac)[:, None]
    tq_frac = torque_wheel / p.stall_torque[:, None]
    v_torque = p.max_speed[:, None] * np.clip((1 - tq_frac) / (1 - RATED_LOAD_FRACTION), 0.0, 1.5)
    p_avail = (p.n_wheels * p.motor_power)[:, None] * DRIVE_EFFICIENCY
    v_power = np.divide(p_avail, f_drive, out=np.full_like(f_drive, np.inf), where=f_drive > 0)
    v_wheel = np.minimum(np.minimum(v_cmd, v_torque), v_power)
    v = np.where(stall, 0.0, v_wheel * (1 - slip))
    power = f_drive * v_wheel / DRIVE_EFFICIENCY + (p.n_wheels * IDLE_MOTOR_FRACTION * p.motor_power)[:, None]
    return DriveTable(v, np.where(stall, 0.0, power), slip, stall, reason)


# ----------------------------------------------------------------------------- energy (F3.3)


def solar_power_w(p: Params, mission: Mission, tau_h: np.ndarray) -> np.ndarray:
    """Instantaneous array output at local time tau (hours after sunrise)."""
    D = mission.daylight_hours
    tau = np.asarray(tau_h) % mission.sol_length_h
    if mission.sun_profile == "constant":
        shape = (tau < D).astype(float)
    else:
        shape = np.where(tau < D, np.sin(np.pi * np.clip(tau, 0, D) / D), 0.0)
    return p.solar_peak_w * shape


def solar_cumulative_wh(p: Params, mission: Mission, t_h: np.ndarray) -> np.ndarray:
    """Array energy delivered from t=0 (sunrise of sol 0) to t, closed form."""
    t = np.asarray(t_h, dtype=float)
    L, D = mission.sol_length_h, mission.daylight_hours
    sols = np.floor(t / L)
    tau = np.minimum(t - sols * L, D)
    if mission.sun_profile == "constant":
        per_sol, part = D, tau
    else:
        per_sol = 2 * D / math.pi
        part = D / math.pi * (1 - np.cos(math.pi * tau / D))
    return p.solar_peak_w * (sols * per_sol + part)


def night_cumulative_h(mission: Mission, t_h: np.ndarray) -> np.ndarray:
    """Cumulative night hours elapsed by mission time ``t_h``."""
    t = np.asarray(t_h, dtype=float)
    L, D = mission.sol_length_h, mission.daylight_hours
    sols = np.floor(t / L)
    return sols * (L - D) + np.maximum(t - sols * L - D, 0.0)


def heater_draw_w(p: Params, mission: Mission, night: bool = True) -> np.ndarray:
    """Electric heater power needed to hold electronics at their minimum temperature."""
    ambient = mission.ambient_night_c if night else mission.ambient_day_c
    loss = p.conductance * np.maximum(p.elec_min_c - ambient, 0.0)
    passive = p.rhu_w + p.rtg_w * RTG_WASTE_HEAT_RATIO
    return np.maximum(loss - passive, 0.0)


def thermal_margin_w(p: Params, mission: Mission) -> np.ndarray:
    """Spare heating capacity on the coldest night (W). Negative = cold soak."""
    loss = p.conductance * np.maximum(p.elec_min_c - mission.ambient_night_c, 0.0)
    return p.heater_w + p.rhu_w + p.rtg_w * RTG_WASTE_HEAT_RATIO - loss


def electronics_hot_c(p: Params, mission: Mission, ambient_day_c: float | np.ndarray | None = None) -> np.ndarray:
    """Hot-case electronics temperature (C): ambient + internal dissipation / hot-case conductance.

    Internal heat: avionics + comms (worst case: transmitting) + RHUs + the RTG fraction that
    couples into the box. Conductance: cold-case value (already x convection) x hot-case factor.
    """
    amb = mission.ambient_day_c if ambient_day_c is None else ambient_day_c
    q = p.avionics_w + p.comms_w + p.rhu_w + p.rtg_w * RTG_WASTE_HEAT_RATIO * RTG_HOT_CASE_COUPLING
    return amb + q / np.maximum(p.conductance * HOT_CASE_CONDUCTANCE_FACTOR, 1e-9)


def overheat_margin_c(p: Params, mission: Mission, ambient_day_c=None) -> np.ndarray:
    """Degrees below the electronics maximum on the hottest afternoon. Negative = OVERHEAT."""
    return p.elec_max_c - electronics_hot_c(p, mission, ambient_day_c)


def shielding_areal_density_g_cm2(designs: list[Design], cat: Catalog) -> np.ndarray:
    """Chassis mass spread over the chassis surface, g/cm2 (shielding proxy)."""
    out = []
    for d in designs:
        ch = resolve(cat, d.parts)["chassis"]
        area = 2 * (ch.length_m * ch.width_m + ch.length_m * ch.height_m + ch.width_m * ch.height_m)
        out.append(ch.mass_kg / area / 10.0)
    return np.array(out, dtype=float)


def radiation_shielding_factor(areal_g_cm2: np.ndarray) -> np.ndarray:
    """Dose at the electronics relative to the body's 100-mil-Al reference rate (>1 = thinner walls)."""
    return np.exp(-(np.asarray(areal_g_cm2, float) - RAD_REFERENCE_G_CM2) / RAD_ATTENUATION_G_CM2)


def base_loads_w(p: Params, mission: Mission) -> tuple[np.ndarray, np.ndarray]:
    """(day, night) non-drive loads, comms averaged over the sol."""
    comms_avg = p.comms_w * mission.comm_hours_per_sol / mission.sol_length_h
    day = p.avionics_w + heater_draw_w(p, mission, night=False) + comms_avg
    night = (
        p.avionics_w * mission.sleep_avionics_fraction + np.minimum(heater_draw_w(p, mission), p.heater_w) + comms_avg
    )
    return day, night


@dataclass(frozen=True)
class EnergyLedger:
    """Cumulative energy flows: solar and RTG input, loads and energy wasted with a full battery."""

    solar_in_wh: np.ndarray
    rtg_in_wh: np.ndarray
    load_wh: np.ndarray
    wasted_wh: np.ndarray


def energy_step(
    p: Params, mission: Mission, soc_wh: np.ndarray, t0_h: np.ndarray, t1_h: np.ndarray, extra_load_w: np.ndarray
) -> tuple[np.ndarray, EnergyLedger]:
    """Advance battery state of charge over [t0, t1] for every design.

    Sources: array (closed-form integral of the sun profile) + RTG.
    Loads: day/night base loads (split by how much of the interval is night) +
    `extra_load_w` (driving, arm, camera) over the whole interval.
    Rechargeable batteries absorb any surplus up to capacity; the rest is
    wasted (shunted). Primary batteries cannot charge: sources serve loads
    directly and only the deficit comes out of the battery.

    The balance is taken over the interval as a whole, so intervals must be
    short relative to a sol for the SoC floor to be meaningful; the simulator
    splits intervals at sunrise/sunset. Exactly conserves energy:
    soc1 - soc0 = solar + rtg - load - wasted.
    """
    dt = np.asarray(t1_h, float) - np.asarray(t0_h, float)
    solar = solar_cumulative_wh(p, mission, t1_h) - solar_cumulative_wh(p, mission, t0_h)
    night_h = night_cumulative_h(mission, t1_h) - night_cumulative_h(mission, t0_h)
    day_w, night_w = base_loads_w(p, mission)
    load = day_w * (dt - night_h) + night_w * night_h + np.asarray(extra_load_w, float) * dt
    rtg = p.rtg_w * dt
    net = solar + rtg - load
    recharge = p.rechargeable > 0.5
    raw = soc_wh + net
    soc_r = np.minimum(raw, p.batt_wh)
    wasted_r = raw - soc_r
    soc_p = soc_wh + np.minimum(net, 0.0)
    wasted_p = np.maximum(net, 0.0)
    soc = np.where(recharge, soc_r, soc_p)
    wasted = np.where(recharge, wasted_r, wasted_p)
    return soc, EnergyLedger(solar, rtg, load, wasted)


# ----------------------------------------------------------------------------- stability (F3.4)


def critical_side_slope_deg(p: Params) -> np.ndarray:
    """Static roll-over angle: CoM projection reaches the downhill wheel line."""
    return np.degrees(np.arctan2(p.track / 2, p.com_h))


def critical_pitch_deg(p: Params) -> np.ndarray:
    """Static pitch angle at which the CoM passes over the front or rear wheel line."""
    lever = np.maximum(p.wheelbase / 2 - np.abs(p.com_x), 1e-3)
    return np.degrees(np.arctan2(lever, p.com_h))


def rock_roll_deg(p: Params, rock_m: np.ndarray) -> np.ndarray:
    """Extra body roll from one side's wheels riding up a rock. The rocker-bogie
    differential averages the two sides, so the body sees half the wheel lift."""
    lift = np.minimum(np.asarray(rock_m)[None, :], rock_limit_m(p)[:, None])
    k = np.where(p.rock_factor[:, None] >= 1.0, 0.5, 1.0)
    return np.degrees(np.arctan2(k * lift, p.track[:, None]))


def tip_margin_deg(
    p: Params, side_slope_deg: np.ndarray, slope_deg: np.ndarray, rock_m: np.ndarray | None = None
) -> np.ndarray:
    """Stability margin per segment (N,S), degrees. Negative = tips over."""
    side = np.abs(np.asarray(side_slope_deg, dtype=float))[None, :]
    if rock_m is not None:
        side = side + rock_roll_deg(p, rock_m)
    pitch = np.abs(np.asarray(slope_deg, dtype=float))[None, :]
    return np.minimum(critical_side_slope_deg(p)[:, None] - side, critical_pitch_deg(p)[:, None] - pitch)


# ============================================================================= physics v2 (phase 10)
# Opt-in per mission (`physics: v2`, terramechanics drive). Every constant below is an
# engineering estimate unless a citation says otherwise; docs/learning/phase-10.md walks
# through each one.
SUSP_LOAD_SPREAD = np.array([0.15, 0.35, 0.9])  # by SUSP_KINDS: per-wheel load deviation at full roughness
SUSP_PUSH = np.array([2.0, 1.0, 1.0])  # step climb: push from the other wheels, in units of wheel-rock friction
SUSP_ROLL_SHARE = np.array([0.5, 0.8, 1.0])  # share of a one-side wheel lift reaching body roll (v1: 0.5 / 1.0)
SUSP_DYN_GAIN = np.array([0.5, 0.4, 1.0])  # share of a bump's vertical acceleration reaching body roll
BASE_ROUGHNESS_M = 0.03  # unresolved micro-relief every segment has
MATERIAL_MU = np.array([1.0, 1.0, 1.05, 1.4, 1.0])  # by WHEEL_MATERIALS: friction multiplier on rigid ground
RUBBER_BRITTLE_C = -60.0  # rubber is glassy below ~-60 C: it loses its grip advantage (x0.8)
RIGID_KPHI = 1.0e6  # soils this stiff are "rigid" (bedrock, ice): wheel material matters there
POINT_TURN_DEG = 10.0  # explicit steering turns in place above this heading change
ACKERMANN_RADIUS_PER_WB = 1.5  # minimum turning radius / wheelbase
SWITCHBACK_DEG = 15.0  # navigating rovers take switchbacks up slopes they cannot climb straight
SWITCHBACK_ANGLE_DEG = 45.0  # angle between the switchback leg and the fall line
# Slip fault: flight software stops a drive when visual odometry measures more slip than a set
# limit (MER/MSL slip checks; Curiosity typically drives with 40-60% limits on sandy slopes,
# Rankin et al. 2022 / Arvidson et al. 2017). Above it the segment counts as a SLOPE_STALL.
SLIP_FAULT = 0.6


def step_climb_m(p: Params) -> np.ndarray:
    """Tallest step a wheel can climb, from geometry (quasi-static wheel on a step edge).

    A wheel of radius r meets a step of height h at contact angle a, h = r (1 - cos a). With
    wheel-rock friction mu (the wheel's grip) and a push P from the rest of the vehicle
    (P / W = push x mu, push 2 for a rocker-bogie whose partner wheels shove the climbing
    wheel, 1 otherwise), it climbs while tan a <= (mu + P/W) / (1 - mu P/W). Grousers hook
    the edge and add their height. Never more than the belly clearance. Plain friction gives
    ~0.3-0.5 D, matching the MuJoCo cross-check (scripts/physics/validate_physics.py); the often-quoted
    "rocker-bogie climbs 1 D" needs edge hooking this does not model.
    """
    k = p.susp_kind.astype(int)
    mu = p.grip
    push = SUSP_PUSH[k] * mu
    den = 1.0 - mu * push
    alpha = np.where(den > 1e-9, np.arctan((mu + push) / np.maximum(den, 1e-9)), np.pi / 2)
    h = p.wheel_r * (1.0 - np.cos(np.minimum(alpha, np.pi / 2))) + p.grouser_h
    return np.minimum(h, p.clearance)


@dataclass(frozen=True)
class RockContact:
    """Per design x segment rock outcome: unavoided hazards, detour length and wheel lift per side."""

    unavoided: np.ndarray  # (N,S) hazardous rocks the rover did not route around
    detour_m: np.ndarray  # (N,S) extra path length around hazardous rocks
    lift_left: np.ndarray  # (N,S) tallest climbable rock under the left wheel line
    lift_right: np.ndarray  # (N,S)


def rock_contact(p: Params, terrain, avoid: np.ndarray, seed: int, chunk: int = 64) -> RockContact:
    """Which rocks each design actually meets, from the rock's lateral position.

    Wheel lines sit at y = +-track/2; a rock of diameter 2h touches a wheel when its centre is
    within (wheel width + 2h) / 2 of the line. Rocks between the wheels pass under the belly
    and matter only above the ground clearance. A hazardous rock (too tall to climb, or a belly
    strike) is routed around with probability `avoid` (N,S); the rest count toward ROCK_BLOCK.
    """
    from rover_sim.sim.simulator import DETOUR_PER_ROCK

    N, S = p.n, terrain.n_segments
    y, h, seg = terrain.rock_y_m, terrain.rock_size_m, terrain.rock_seg
    u = np.random.default_rng([seed, 10_006]).random(len(h))
    out = {k: np.zeros((N, S)) for k in ("unavoided", "detour_m", "lift_left", "lift_right")}
    if len(h) == 0:
        return RockContact(**out)
    climb = step_climb_m(p)
    for a in range(0, N, chunk):
        sl = slice(a, min(a + chunk, N))
        T, b = p.track[sl, None] / 2, p.wheel_w[sl, None]
        half = (b + 2 * h[None, :]) / 2
        left = np.abs(y[None, :] - T) < half
        right = np.abs(y[None, :] + T) < half
        belly = (np.abs(y[None, :]) < T - b / 2) & ~left & ~right
        over = (left | right) & (h[None, :] > climb[sl, None])
        haz = over | (belly & (h[None, :] > p.clearance[sl, None]))
        avoided = haz & (u[None, :] < avoid[sl][:, seg])
        rows = np.arange(sl.stop - sl.start)
        for key, mask, val in (("unavoided", haz & ~avoided, 1.0), ("detour_m", haz, DETOUR_PER_ROCK)):
            r, c = np.nonzero(mask)
            np.add.at(out[key][sl], (rows[r], seg[c]), val * (h[c] if key == "detour_m" else 1.0))
        for key, mask in (("lift_left", left & ~over), ("lift_right", right & ~over)):
            r, c = np.nonzero(mask)
            np.maximum.at(out[key][sl], (rows[r], seg[c]), h[c])
    return RockContact(**out)


def soil_v2(p: Params, mission: Mission, soft: np.ndarray, n_segments: int) -> Soil:
    """Segment soils with the v2 friction changes: temperature-dependent ice friction and the
    wheel material on rigid ground. friction_deg becomes (N,S)."""
    from dataclasses import replace as _r

    from rover_sim.sim.terramechanics import ice_friction_deg

    soil = segment_soils(mission, soft, n_segments)
    names = np.array(str(soil.name).split("|"))
    fr = np.where(names == "water_ice", ice_friction_deg(mission.ambient_day_c), np.asarray(soil.friction_deg, float))
    rigid = np.asarray(soil.k_phi, float) >= RIGID_KPHI
    mat = MATERIAL_MU[p.material.astype(int)]
    rubber = p.material.astype(int) == WHEEL_MATERIALS.index("rubber")
    mat = np.where(rubber & (mission.ambient_day_c < RUBBER_BRITTLE_C), 0.8, mat)
    mu = np.tan(np.radians(fr))[None, :] * np.where(rigid[None, :], mat[:, None], 1.0)
    return _r(soil, friction_deg=np.degrees(np.arctan(mu)))


def drive_v2(p: Params, slope_deg: np.ndarray, mission: Mission, soil, rough_m: np.ndarray) -> DriveTable:
    """Bekker-Wong drive with load sharing, slip-sinkage and grousers (see terramechanics)."""
    from rover_sim.sim.terramechanics import drawbar_pull_v2, grouser_thrust_factor, slip_for_pull

    th = np.radians(np.broadcast_to(np.asarray(slope_deg, float), (p.n, np.shape(slope_deg)[-1])))
    g = mission.gravity_mps2
    W, n = p.weight_n[:, None], p.n_wheels[:, None]
    d, w = p.wheel_d[:, None], p.wheel_w[:, None]
    load = W * np.cos(th) / n
    grade = W * np.sin(th) / n
    spread = SUSP_LOAD_SPREAD[p.susp_kind.astype(int)][:, None] * np.clip(rough_m / p.travel[:, None], 0.0, 1.0)
    has_g = ((p.grouser_n > 0) & (p.grouser_h > 0))[:, None]
    legacy = np.clip(p.grip / GROUSER_REF_GRIP, 0.7, 1.3)[:, None]

    def grousers(L):
        return np.where(has_g, grouser_thrust_factor(p.grouser_n[:, None], p.grouser_h[:, None], d, L), legacy)

    def pull(s):
        return drawbar_pull_v2(
            load, d, w, soil, s, g, load_spread=spread, grousers=grousers, rolling_coeff=INTERNAL_ROLLING
        )[0]

    req = np.maximum(grade, 0.0)
    slip, stalled_t = slip_for_pull(pull, req)
    stalled_t = stalled_t | (slip > SLIP_FAULT)
    slip = np.clip(slip, 0.0, 0.95)
    _, resist, z = drawbar_pull_v2(
        load, d, w, soil, slip, g, load_spread=spread, grousers=grousers, rolling_coeff=INTERNAL_ROLLING
    )
    f_wheel = np.maximum(grade + resist + INTERNAL_ROLLING * load, 0.0)
    torque_wheel = f_wheel * (p.wheel_r[:, None] - z)
    stall_torque = torque_wheel > p.stall_torque[:, None]
    stall = stalled_t | stall_torque
    reason = np.where(stall_torque, "torque", np.where(stalled_t, "traction", ""))
    f_drive = f_wheel * n
    v_cmd = (p.max_speed * p.speed_frac)[:, None]
    tq_frac = torque_wheel / p.stall_torque[:, None]
    v_torque = p.max_speed[:, None] * np.clip((1 - tq_frac) / (1 - RATED_LOAD_FRACTION), 0.0, 1.5)
    p_avail = (p.n_wheels * p.motor_power)[:, None] * DRIVE_EFFICIENCY
    v_power = np.divide(p_avail, f_drive, out=np.full_like(f_drive, np.inf), where=f_drive > 0)
    v_wheel = np.minimum(np.minimum(v_cmd, v_torque), v_power)
    v = np.where(stall, 0.0, v_wheel * (1 - slip))
    power = f_drive * v_wheel / DRIVE_EFFICIENCY + (p.n_wheels * IDLE_MOTOR_FRACTION * p.motor_power)[:, None]
    return DriveTable(v, np.where(stall, 0.0, power), slip, stall, reason)


@dataclass(frozen=True)
class SegmentsV2:
    """Physics v2 per design x segment outcome: time, power, stalls, blocks, tip margin, autonav."""

    seg_time_h: np.ndarray  # (N,S)
    drive_w: np.ndarray  # (N,S) mean electrical power while on the segment
    stall: np.ndarray  # (N,S)
    blocked: np.ndarray  # (N,S)
    tip_margin: np.ndarray  # (N,S)
    autonav: np.ndarray  # (N,S) bool: drove stop-and-look


def segments_v2(p: Params, terrain, mission: Mission, shade: np.ndarray, block_count: int) -> SegmentsV2:
    """Everything physics v2 knows about each (design, segment): drive, rocks, turns, tipping."""
    N, S = p.n, terrain.n_segments
    seg_m = terrain.segment_m
    zeros = np.zeros(S)
    bump = terrain.bump_m if terrain.bump_m is not None else zeros
    bump_slope = terrain.bump_slope_deg if terrain.bump_slope_deg is not None else zeros
    bump_len = terrain.bump_len_m if terrain.bump_len_m is not None else np.ones(S)
    dpsi = np.abs(terrain.heading_change_deg) if terrain.heading_change_deg is not None else zeros
    soft = terrain.soft if terrain.soft is not None else np.zeros(S, bool)

    # navigation: stereo cameras and teleoperation TV need light; lidar does not
    sees = np.isin(p.nav_kind.astype(int), [NAV_KINDS.index("blind"), NAV_KINDS.index("lidar")])
    onboard = p.nav_avoid[:, None] * np.where(shade[None, :] & ~sees[:, None], 0.0, 1.0)
    ground = mission.terrain.ground_avoid_fraction * np.where(shade, 0.0, 1.0)[None, :]  # planners need images too
    avoid = 1.0 - (1.0 - onboard) * (1.0 - ground)
    contact = rock_contact(p, terrain, avoid, terrain.seed)
    rough = BASE_ROUGHNESS_M + bump[None, :] + 0.5 * np.maximum(contact.lift_left, contact.lift_right)

    soil = soil_v2(p, mission, soft, S)
    slope_eff = terrain.slope_deg + bump_slope
    drive = drive_v2(p, slope_eff, mission, soil, rough)
    side = np.broadcast_to(terrain.side_slope_deg[None, :], (N, S)).astype(float)
    length = np.full((N, S), seg_m)
    # switchbacks: a navigating rover that stalls on a steep segment zig-zags up it instead,
    # trading pitch for roll and a longer path
    steep = np.abs(terrain.slope_deg) > SWITCHBACK_DEG
    sb_ok = drive.stall & steep[None, :] & (onboard > 0)
    if sb_ok.any():
        beta = np.radians(SWITCHBACK_ANGLE_DEG)
        t = np.tan(np.radians(terrain.slope_deg))
        sb = drive_v2(p, np.degrees(np.arctan(t * np.cos(beta))) + bump_slope, mission, soil, rough)
        use = sb_ok & ~sb.stall
        drive = DriveTable(
            *(
                np.where(use, getattr(sb, f), getattr(drive, f))
                for f in ("v_mps", "power_w", "slip", "stall", "stall_reason")
            )
        )
        side = np.where(use, np.abs(side) + np.degrees(np.arctan(np.abs(t) * np.sin(beta)))[None, :], side)
        length = np.where(use, seg_m / np.cos(beta), length)

    # steering: what the heading change on each segment costs
    kind = p.steer_kind.astype(int)[:, None]
    rad = np.radians(dpsi)[None, :]
    v_wheel = np.where(drive.slip < 1, drive.v_mps / np.maximum(1 - drive.slip, 1e-6), 0.0)
    v_safe = np.maximum(v_wheel, 1e-6)
    mu_lat = np.tan(np.radians(np.asarray(soil.friction_deg, float)))
    point = (kind == STEER_KINDS.index("explicit")) & (dpsi[None, :] > POINT_TURN_DEG)
    t_turn = np.where(point, dpsi[None, :] / np.maximum(p.turn_rate[:, None], 1e-6), 0.0)
    e_turn = np.where(point, (p.steer_n * p.steer_w)[:, None] * t_turn, 0.0)
    skid = kind == STEER_KINDS.index("skid")
    t_skid = p.track[:, None] / 2 * rad / v_safe
    e_skid = mu_lat * p.weight_n[:, None] * p.wheelbase[:, None] / 2 * rad / DRIVE_EFFICIENCY
    t_turn = np.where(skid, t_skid, t_turn)
    e_turn = np.where(skid, e_skid, e_turn)
    ack = kind == STEER_KINDS.index("ackermann")
    arc = ACKERMANN_RADIUS_PER_WB * p.wheelbase[:, None] * rad
    length = length + np.where(ack, 2 * np.maximum(arc - seg_m, 0.0), 0.0)

    # autonomous navigation: stop-and-look in hazardous stretches (rock fields, ripples, steep)
    hazardous = terrain.rock_field[None, :] | (bump[None, :] > 0) | steep[None, :] | (contact.unavoided > 0)
    autonav = hazardous & (p.nav_kind[:, None] > 0) & (p.nav_range[:, None] > 0)
    dist = length + contact.detour_m
    with np.errstate(divide="ignore", invalid="ignore"):
        t_drive = np.where(drive.v_mps > 0, dist / np.maximum(drive.v_mps, 1e-12), np.inf)
    steps = dist / np.maximum(p.nav_range[:, None] / 2, 1e-6)
    t_proc = np.where(autonav, steps * p.nav_proc_s[:, None], 0.0)
    t_total = t_drive + t_proc + t_turn  # s
    with np.errstate(invalid="ignore"):
        e = drive.power_w * t_drive + np.where(autonav, p.nav_w[:, None] * (t_drive + t_proc), 0.0) + e_turn
        drive_w = np.where(np.isfinite(t_total) & (t_total > 0), e / np.where(np.isfinite(t_total), t_total, 1.0), 0.0)

    # tipping: static side slope, one-side rock lift (signed: + side slope = right side up),
    # bump pitch, and the dynamic share of bump accelerations at this speed and gravity
    share = SUSP_ROLL_SHARE[p.susp_kind.astype(int)][:, None]
    roll_rock = np.degrees(np.arctan2(share * contact.lift_right, p.track[:, None])) - np.degrees(
        np.arctan2(share * contact.lift_left, p.track[:, None])
    )
    roll = np.abs(side + roll_rock)
    pitch = np.abs(terrain.slope_deg + bump_slope)[None, :]
    h_dyn = np.maximum(bump[None, :], np.maximum(contact.lift_left, contact.lift_right))
    ell = np.where(bump[None, :] > 0, bump_len[None, :], np.maximum(p.wheel_d[:, None] / 2, 2 * h_dyn))
    acc = 8.0 * h_dyn * v_wheel**2 / np.maximum(ell, 1e-3) ** 2
    dyn = np.degrees(np.arctan(SUSP_DYN_GAIN[p.susp_kind.astype(int)][:, None] * acc / mission.gravity_mps2))
    tip = np.minimum(critical_side_slope_deg(p)[:, None] - roll - dyn, critical_pitch_deg(p)[:, None] - pitch - dyn)
    return SegmentsV2(t_total / 3600.0, drive_w, drive.stall, contact.unavoided >= block_count, tip, autonav)
