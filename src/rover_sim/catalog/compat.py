"""Compatibility rules (F1.4): constraint satisfaction before simulation.

Invalid combinations are rejected here, before any simulation is spent on
them, and the checker returns *every* violated rule with the offending value
and the limit, so search and repair code can act on the reason - not a bare
bool.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from rover_sim.catalog.mission import Mission, solar_daily_wh
from rover_sim.catalog.parts import PER_WHEEL_SLOTS, SLOTS, Catalog, PartBase

# Rule constants (documented here so the learning guide can point at them).
SUSPENSION_OVERLOAD_FACTOR = 1.25  # linkage tolerates 25% over its design mass
ARRAY_DEPLOY_FACTOR = 2.0  # deployable wings may extend to 2x the deck area
CLEARANCE_RATIO = (0.5, 1.6)  # ground clearance / wheel diameter
WHEEL_GAP = 1.05  # adjacent wheels need 5% gap along the wheelbase


class ViolationCode(str, Enum):
    """Machine-readable reason a part combination is rejected."""

    MASS_CAP = "MASS_CAP"
    SUSPENSION_OVERLOAD = "SUSPENSION_OVERLOAD"
    ARRAY_FOOTPRINT = "ARRAY_FOOTPRINT"
    WHEEL_CLEARANCE = "WHEEL_CLEARANCE"
    WHEEL_SPACING = "WHEEL_SPACING"
    MOTOR_TORQUE = "MOTOR_TORQUE"
    POWER_BUDGET = "POWER_BUDGET"
    BATTERY_RESERVE = "BATTERY_RESERVE"
    STEERING = "STEERING"  # phase 10: more steered wheels than the suspension carries


@dataclass(frozen=True)
class Violation:
    """One violated rule: its code, a human message, the offending value and the limit."""

    code: ViolationCode
    message: str
    value: float
    limit: float


Parts = Mapping[str, PartBase]


def resolve(cat: Catalog, selection: Mapping[str, str]) -> dict[str, PartBase]:
    """Turn {slot: part_id} into {slot: Part}, validating slots."""
    missing = set(SLOTS) - set(selection)
    extra = set(selection) - set(SLOTS)
    if missing or extra:
        raise ValueError(f"bad selection: missing={sorted(missing)} extra={sorted(extra)}")
    out = {}
    for slot, pid in selection.items():
        p = cat.get(pid)
        if p.slot != slot:
            raise ValueError(f"part {pid} is a {p.slot}, cannot fill slot {slot}")
        out[slot] = p
    return out


def wheel_count(parts: Parts) -> int:
    """Number of wheels, set by the suspension part."""
    return parts["suspension"].wheel_count  # type: ignore[attr-defined]


def total_mass(parts: Parts) -> float:
    """Rover mass in kg, counting per-wheel slots (wheel, motor) once per wheel."""
    n = wheel_count(parts)
    return sum(p.mass_kg * (n if s in PER_WHEEL_SLOTS else 1) for s, p in parts.items())


def daily_energy_in_wh(parts: Parts, mission: Mission, tilt_deg: float = 0.0) -> float:
    """Energy generated per sol in Wh: RTG output x sol length, or the solar diurnal integral."""
    pw = parts["power"]
    if pw.kind == "rtg":  # type: ignore[attr-defined]
        return pw.rtg_power_w * mission.sol_length_h  # type: ignore[attr-defined]
    return solar_daily_wh(pw.area_m2, pw.efficiency, mission, tilt_deg)  # type: ignore[attr-defined]


def standby_loads_w(parts: Parts, mission: Mission) -> tuple[float, float]:
    """(day_w, night_w) non-driving electrical loads."""
    av = parts["chassis"].avionics_power_w + parts["avionics"].power_w  # type: ignore[attr-defined]
    heater = parts["heater"].power_w  # type: ignore[attr-defined]
    day = av
    night = av * mission.sleep_avionics_fraction + heater * mission.heater_night_duty
    return day, night


def daily_baseline_wh(parts: Parts, mission: Mission) -> float:
    """Non-driving energy use per sol in Wh: day/night standby loads plus comms passes."""
    day, night = standby_loads_w(parts, mission)
    comms = parts["comms"].power_w * mission.comm_hours_per_sol  # type: ignore[attr-defined]
    return day * mission.daylight_hours + night * mission.night_hours + comms


def check_compatibility(parts: Parts, mission: Mission, tilt_deg: float = 0.0) -> list[Violation]:
    """Return every violated rule for this part set on this mission (empty list = compatible)."""
    V = ViolationCode
    out: list[Violation] = []
    susp = parts["suspension"]
    wheel = parts["wheel"]
    chassis = parts["chassis"]
    pw = parts["power"]
    n = wheel_count(parts)
    m = total_mass(parts)

    if m > mission.mass_cap_kg:
        out.append(
            Violation(
                V.MASS_CAP,
                f"total mass {m:.1f} kg exceeds mission cap {mission.mass_cap_kg:.0f} kg",
                m,
                mission.mass_cap_kg,
            )
        )

    rated = susp.rated_mass_kg * SUSPENSION_OVERLOAD_FACTOR  # type: ignore[attr-defined]
    if m > rated:
        out.append(
            Violation(
                V.SUSPENSION_OVERLOAD, f"{m:.1f} kg on a linkage rated for {susp.rated_mass_kg:.0f} kg (+25%)", m, rated
            )
        )  # type: ignore[attr-defined]

    if pw.kind == "solar":  # type: ignore[attr-defined]
        deck = chassis.length_m * chassis.width_m * ARRAY_DEPLOY_FACTOR  # type: ignore[attr-defined]
        if pw.area_m2 > deck:  # type: ignore[attr-defined]
            out.append(
                Violation(
                    V.ARRAY_FOOTPRINT,
                    f"array {pw.area_m2:.2f} m2 exceeds {ARRAY_DEPLOY_FACTOR}x deck area ({deck:.2f} m2)",
                    pw.area_m2,
                    deck,
                )
            )  # type: ignore[attr-defined]

    ratio = susp.ground_clearance_m / wheel.diameter_m  # type: ignore[attr-defined]
    lo, hi = CLEARANCE_RATIO
    if not lo <= ratio <= hi:
        out.append(
            Violation(
                V.WHEEL_CLEARANCE,
                f"clearance/diameter {ratio:.2f} outside [{lo}, {hi}] (wheel {wheel.diameter_m:.2f} m, clearance {susp.ground_clearance_m:.2f} m)",
                ratio,
                hi if ratio > hi else lo,
            )
        )  # type: ignore[attr-defined]

    per_side = n // 2
    spacing = susp.wheelbase_m / max(per_side - 1, 1)  # type: ignore[attr-defined]
    need = wheel.diameter_m * WHEEL_GAP  # type: ignore[attr-defined]
    if spacing < need:
        out.append(
            Violation(
                V.WHEEL_SPACING,
                f"wheel pitch {spacing:.2f} m < {need:.2f} m needed for {wheel.diameter_m:.2f} m wheels",
                spacing,
                need,
            )
        )  # type: ignore[attr-defined]

    r = wheel.diameter_m / 2  # type: ignore[attr-defined]
    need_t = m * mission.gravity_mps2 * math.sin(math.radians(mission.design_slope_deg)) * r / n
    if parts["motor"].stall_torque_nm < need_t:  # type: ignore[attr-defined]
        out.append(
            Violation(
                V.MOTOR_TORQUE,
                f"wheel torque {parts['motor'].stall_torque_nm:.1f} N*m < {need_t:.1f} N*m to hold a {mission.design_slope_deg:.0f} deg slope",
                parts["motor"].stall_torque_nm,
                need_t,
            )
        )  # type: ignore[attr-defined]

    e_in = daily_energy_in_wh(parts, mission, tilt_deg)
    e_base = daily_baseline_wh(parts, mission)
    if e_in < e_base:
        out.append(
            Violation(V.POWER_BUDGET, f"daily energy in {e_in:.0f} Wh < standby need {e_base:.0f} Wh", e_in, e_base)
        )

    batt = parts["battery"]
    _, night_w = standby_loads_w(parts, mission)
    rtg_w = pw.rtg_power_w if pw.kind == "rtg" else 0.0  # type: ignore[attr-defined]
    night_need = max(night_w - rtg_w, 0.0) * mission.night_hours
    usable = batt.capacity_wh * mission.battery_dod  # type: ignore[attr-defined]
    if night_need > usable:
        out.append(
            Violation(
                V.BATTERY_RESERVE,
                f"night survival needs {night_need:.0f} Wh, battery usable {usable:.0f} Wh",
                usable,
                night_need,
            )
        )

    steer = parts["steering"]
    if steer.steered_wheels > n:  # type: ignore[attr-defined]
        out.append(
            Violation(
                V.STEERING, f"{steer.steered_wheels} steered wheels on a {n}-wheel rover", steer.steered_wheels, n
            )
        )  # type: ignore[attr-defined]

    return out


def is_compatible(parts: Parts, mission: Mission, tilt_deg: float = 0.0) -> bool:
    """True when ``check_compatibility`` finds no violation."""
    return not check_compatibility(parts, mission, tilt_deg)
