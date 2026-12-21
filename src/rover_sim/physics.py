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
* Phase 9 hazards (opt-in per mission): hot-case electronics temperature
  (``electronics_hot_c``) and total-dose shielding from chassis areal density
  (``shielding_areal_density_g_cm2`` / ``radiation_shielding_factor``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

from .compat import resolve, total_mass
from .design import Design
from .geometry import layout
from .mission import Mission, solar_peak_w
from .parts import Catalog

# ----------------------------------------------------------------------------- constants
DRIVE_EFFICIENCY = 0.35  # electrical -> tractive (motor + gearbox + wheel)
IDLE_MOTOR_FRACTION = 0.15  # motor controller/brake draw while driving, x rated power
RATED_LOAD_FRACTION = 0.30  # catalog max_speed is quoted at ~30% stall torque
CRR_BASE = 0.04  # rolling resistance on firm regolith
CRR_PER_KPA = 0.002  # extra rolling resistance per kPa ground pressure (sinkage proxy)
LOAD_SLIP_GAIN = 0.5  # slip added at full traction utilisation (quadratic)
ROCK_FACTOR = {"rocker_bogie": 1.0, "independent": 0.55}  # climbable rock / wheel diameter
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

    @property
    def n(self) -> int:
        return len(self.mass)

    def take(self, idx) -> "Params":
        return Params(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})


def design_params(designs: list[Design], cat: Catalog, mission: Mission) -> Params:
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
                mass=m, n_wheels=n, wheel_r=wh.diameter_m / 2, wheel_d=wh.diameter_m, wheel_w=wh.width_m,
                grip=wh.grip, clearance=su.ground_clearance_m, rock_factor=ROCK_FACTOR[su.kind],
                stall_torque=mo.stall_torque_nm, motor_power=mo.power_w, max_speed=mo.max_speed_mps,
                speed_frac=d.drive_speed_frac, batt_wh=p["battery"].capacity_wh,
                rechargeable=float(p["battery"].rechargeable), solar_peak_w=solar,
                rtg_w=pw.rtg_power_w if pw.kind == "rtg" else 0.0, avionics_w=ch.avionics_power_w,
                heater_w=p["heater"].power_w, rhu_w=p["heater"].rhu_thermal_w, comms_w=p["comms"].power_w,
                camera_w=p["mast"].camera_power_w, arm_w=p["arm"].power_w,
                conductance=THERMAL_CONDUCTANCE_W_PER_K_M2 * area * mission.convection_multiplier, com_h=g.com[2], com_x=g.com[0],
                track=su.track_width_m, wheelbase=su.wheelbase_m, weight_n=weight,
                crr=CRR_BASE + CRR_PER_KPA * p_kpa,
            )
        )
    return Params(**{f.name: np.array([r[f.name] for r in rows], dtype=float) for f in fields(Params)})


# ----------------------------------------------------------------------------- drive (F3.2)


# MuJoCo cross-check (scripts/validate_physics.py): plain-friction rigid-body rocker-bogies climb
# ~0.4 D; the 1.0 D rule assumes grouser grip on rock edges. Realistic missions use 0.75 D.
ROCK_FACTOR_CALIBRATED = {"rocker_bogie": 0.75, "independent": 0.55}


def rock_limit_m(p: Params, mission: Mission | None = None) -> np.ndarray:
    """Largest rock the rover can drive over: ~wheel diameter for a rocker-bogie
    (the bogie lever pushes the climbing wheel), ~half that for independent
    suspension; never more than the belly clearance."""
    factor = p.rock_factor
    if mission is not None and mission.drive_model == "terramechanics":
        factor = np.where(p.rock_factor >= 0.99, ROCK_FACTOR_CALIBRATED["rocker_bogie"], ROCK_FACTOR_CALIBRATED["independent"])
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


def segment_soils(mission: Mission, soft: np.ndarray | None, n_segments: int):
    from .terramechanics import SOILS, stack_soils

    cfg = mission.terrain
    soft = np.zeros(n_segments, bool) if soft is None else np.asarray(soft, bool)
    base, loose = SOILS[cfg.soil], SOILS[cfg.soft_soil]
    return stack_soils([loose if s else base for s in soft])


def _drive_terramechanics(p: Params, slope_deg: np.ndarray, mission: Mission, soft: np.ndarray | None) -> DriveTable:
    """Bekker-Wong drive: per-wheel load on the slope, slip solved so drawbar pull
    carries the grade; soil resistance (compaction, bulldozing) replaces rolling resistance."""
    from .terramechanics import bulldozing_resistance_n, compaction_resistance_n, sinkage_m, slip_for_drawbar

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
    resist = compaction_resistance_n(load, d, w, soil) + bulldozing_resistance_n(z, d, w, soil, g) + INTERNAL_ROLLING * load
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
    t = np.asarray(t_h, dtype=float)
    L, D = mission.sol_length_h, mission.daylight_hours
    sols = np.floor(t / L)
    return sols * (L - D) + np.maximum(t - sols * L - D, 0.0)


def heater_draw_w(p: Params, mission: Mission, night: bool = True) -> np.ndarray:
    """Electric heater power needed to hold electronics at their minimum temperature."""
    ambient = mission.ambient_night_c if night else mission.ambient_day_c
    loss = p.conductance * max(mission.electronics_min_c - ambient, 0.0)
    passive = p.rhu_w + p.rtg_w * RTG_WASTE_HEAT_RATIO
    return np.maximum(loss - passive, 0.0)


def thermal_margin_w(p: Params, mission: Mission) -> np.ndarray:
    """Spare heating capacity on the coldest night (W). Negative = cold soak."""
    loss = p.conductance * max(mission.electronics_min_c - mission.ambient_night_c, 0.0)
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
    return mission.electronics_max_c - electronics_hot_c(p, mission, ambient_day_c)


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
    night = p.avionics_w * mission.sleep_avionics_fraction + np.minimum(heater_draw_w(p, mission), p.heater_w) + comms_avg
    return day, night


@dataclass(frozen=True)
class EnergyLedger:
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
    lever = np.maximum(p.wheelbase / 2 - np.abs(p.com_x), 1e-3)
    return np.degrees(np.arctan2(lever, p.com_h))


def rock_roll_deg(p: Params, rock_m: np.ndarray) -> np.ndarray:
    """Extra body roll from one side's wheels riding up a rock. The rocker-bogie
    differential averages the two sides, so the body sees half the wheel lift."""
    lift = np.minimum(np.asarray(rock_m)[None, :], rock_limit_m(p)[:, None])
    k = np.where(p.rock_factor[:, None] >= 1.0, 0.5, 1.0)
    return np.degrees(np.arctan2(k * lift, p.track[:, None]))


def tip_margin_deg(p: Params, side_slope_deg: np.ndarray, slope_deg: np.ndarray, rock_m: np.ndarray | None = None) -> np.ndarray:
    """Stability margin per segment (N,S), degrees. Negative = tips over."""
    side = np.abs(np.asarray(side_slope_deg, dtype=float))[None, :]
    if rock_m is not None:
        side = side + rock_roll_deg(p, rock_m)
    pitch = np.abs(np.asarray(slope_deg, dtype=float))[None, :]
    return np.minimum(critical_side_slope_deg(p)[:, None] - side, critical_pitch_deg(p)[:, None] - pitch)
