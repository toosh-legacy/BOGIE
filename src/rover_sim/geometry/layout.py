"""Rover layout from a design: where every part sits, and the centre of mass.

One function, `layout(design, catalog)`, turns part specs into positions. The
schematic renderer draws from it and the simulator's stability model reads
its CoM, so the drawing and the physics come from exactly the same numbers.

Frame: x forward, y left, z up, origin on the ground under the body centre.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from rover_sim.catalog.compat import resolve, total_mass
from rover_sim.catalog.design import Design
from rover_sim.catalog.parts import Catalog

RTG_REF_W = 110.0  # MMRTG; RTG drawing scales with (power / ref)^(1/3)
RTG_SIZE_M = (0.64, 0.66)  # MMRTG ~0.64 m diameter x 0.66 m long


@dataclass(frozen=True)
class MassItem:
    """A point mass at a position in the rover frame."""

    name: str
    mass_kg: float
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class RoverGeometry:
    """Positions and sizes of every part, the mass items and the centre of mass for one design."""

    design_hash: str
    wheel_count: int
    wheel_diameter_m: float
    wheel_width_m: float
    wheelbase_m: float
    track_width_m: float
    clearance_m: float
    suspension_kind: str
    body_length_m: float
    body_width_m: float
    body_height_m: float
    wheel_x: tuple[float, ...]
    mast_x: float
    mast_height_m: float
    camera_on_body: bool
    power_kind: str
    array_length_m: float
    array_width_m: float
    array_tilt_deg: float
    rtg_scale: float
    arm_reach_m: float
    shoulder_x: float
    shoulder_z: float
    comms_xy: tuple[float, float]
    total_mass_kg: float
    mass_items: tuple[MassItem, ...] = field(repr=False)
    com: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def wheel_radius_m(self) -> float:
        """Wheel radius in m."""
        return self.wheel_diameter_m / 2

    @property
    def body_bottom_z(self) -> float:
        """Height of the body underside (ground clearance) in m."""
        return self.clearance_m

    @property
    def body_top_z(self) -> float:
        """Height of the body top in m."""
        return self.clearance_m + self.body_height_m

    @property
    def deck_z(self) -> float:
        """Height of the equipment deck, 4 cm above the body top."""
        return self.body_top_z + 0.04

    @property
    def rtg_dims_m(self) -> tuple[float, float]:
        """RTG diameter and length in m, scaled by ``rtg_scale``."""
        return (RTG_SIZE_M[0] * self.rtg_scale, RTG_SIZE_M[1] * self.rtg_scale)

    @property
    def rtg_center(self) -> tuple[float, float]:
        """(x, z) of the RTG, mounted angled off the rear deck like MSL/M2020."""
        d, length = self.rtg_dims_m
        return (-self.body_length_m / 2 - 0.30 * length, self.body_top_z - 0.15 * d)

    @property
    def x_extent(self) -> tuple[float, float]:
        """Fore-aft extent (min, max) of wheels, body and any RTG in m."""
        lo = min(-self.wheelbase_m / 2 - self.wheel_radius_m, -self.body_length_m / 2)
        hi = max(self.wheelbase_m / 2 + self.wheel_radius_m, self.body_length_m / 2)
        if self.power_kind == "rtg":
            lo = min(lo, self.rtg_center[0] - self.rtg_dims_m[1] * 0.6)
        lo = min(lo, -self.array_length_m / 2)
        hi = max(hi, self.array_length_m / 2)
        # stowed arm: the elbow (shoulder + 0.28 reach) protrudes forward on
        # short-wheelbase rovers; same polyline as the schematic and CAD.
        hi = max(hi, self.shoulder_x + 0.28 * self.arm_reach_m)
        return lo, hi

    @property
    def z_top(self) -> float:
        """Highest point of mast, body or tilted array in m."""
        tilt = math.radians(self.array_tilt_deg)
        array_top = self.deck_z + 0.06 + math.sin(tilt) * self.array_length_m / 2
        return max(self.mast_height_m + 0.06, self.body_top_z, array_top)


def _com(items: list[MassItem]) -> tuple[float, float, float]:
    m = sum(i.mass_kg for i in items)
    return (
        sum(i.mass_kg * i.x for i in items) / m,
        sum(i.mass_kg * i.y for i in items) / m,
        sum(i.mass_kg * i.z for i in items) / m,
    )


def layout(design: Design, cat: Catalog) -> RoverGeometry:
    """Place every part of a design in the rover frame and compute the centre of mass."""
    p = resolve(cat, design.parts)
    ch, su, wh, mo = p["chassis"], p["suspension"], p["wheel"], p["motor"]
    pw, ma, arm, comms = p["power"], p["mast"], p["arm"], p["comms"]
    n = su.wheel_count  # type: ignore[attr-defined]
    k = n // 2
    wb = su.wheelbase_m  # type: ignore[attr-defined]
    tw = su.track_width_m  # type: ignore[attr-defined]
    r = wh.diameter_m / 2  # type: ignore[attr-defined]
    L, W, H = ch.length_m, ch.width_m, ch.height_m  # type: ignore[attr-defined]
    clr = su.ground_clearance_m  # type: ignore[attr-defined]
    top = clr + H

    wheel_x = tuple(wb / 2 - i * wb / (k - 1) for i in range(k)) if k > 1 else (0.0,)

    mast_x = 0.30 * L
    mast_h = ma.height_m  # type: ignore[attr-defined]
    camera_on_body = mast_h < top + 0.10

    if pw.kind == "solar":  # type: ignore[attr-defined]
        a_l = math.sqrt(pw.area_m2 * L / W)  # type: ignore[attr-defined]
        a_w = pw.area_m2 / a_l  # type: ignore[attr-defined]
        rtg_scale = 0.0
    else:
        a_l = a_w = 0.0
        rtg_scale = (pw.rtg_power_w / RTG_REF_W) ** (1 / 3)  # type: ignore[attr-defined]

    shoulder_x, shoulder_z = L / 2, clr + 0.5 * H
    comms_xy = (-0.25 * L, 0.25 * W)

    geo_wo_com = dict(
        design_hash=design.hash,
        wheel_count=n,
        wheel_diameter_m=wh.diameter_m,  # type: ignore[attr-defined]
        wheel_width_m=wh.width_m,  # type: ignore[attr-defined]
        wheelbase_m=wb,
        track_width_m=tw,
        clearance_m=clr,
        suspension_kind=su.kind,  # type: ignore[attr-defined]
        body_length_m=L,
        body_width_m=W,
        body_height_m=H,
        wheel_x=wheel_x,
        mast_x=mast_x,
        mast_height_m=mast_h,
        camera_on_body=camera_on_body,
        power_kind=pw.kind,  # type: ignore[attr-defined]
        array_length_m=a_l,
        array_width_m=a_w,
        array_tilt_deg=design.array_tilt_deg,
        rtg_scale=rtg_scale,
        arm_reach_m=arm.reach_m,  # type: ignore[attr-defined]
        shoulder_x=shoulder_x,
        shoulder_z=shoulder_z,
        comms_xy=comms_xy,
        total_mass_kg=total_mass(p),
    )

    items: list[MassItem] = []
    per_wheel = wh.mass_kg + mo.mass_kg
    for x in wheel_x:
        for y in (tw / 2, -tw / 2):
            items.append(MassItem("wheel+motor", per_wheel, x, y, r))
    for y in (tw / 2, -tw / 2):
        items.append(MassItem("suspension", su.mass_kg / 2, 0.0, y, (clr + r) / 2))
    items.append(MassItem("chassis", ch.mass_kg, 0.0, 0.0, clr + 0.5 * H))
    items.append(MassItem("battery", p["battery"].mass_kg, 0.0, 0.0, clr + 0.3 * H))
    items.append(MassItem("heater", p["heater"].mass_kg, 0.0, 0.0, clr + 0.5 * H))
    if pw.kind == "solar":  # type: ignore[attr-defined]
        items.append(MassItem("power", pw.mass_kg, 0.0, 0.0, top + 0.06))
    else:
        tmp = RoverGeometry(**geo_wo_com, mass_items=())
        rx, rz = tmp.rtg_center
        items.append(MassItem("power", pw.mass_kg, rx, 0.0, rz))
    if camera_on_body:
        items.append(MassItem("mast", ma.mass_kg, L / 2, 0.0, min(mast_h, top)))
    else:
        items.append(MassItem("mast", ma.mass_kg, mast_x, 0.0, top + 0.6 * (mast_h - top)))
    items.append(MassItem("arm", arm.mass_kg, shoulder_x + 0.05, 0.0, shoulder_z))
    items.append(MassItem("comms", comms.mass_kg, comms_xy[0], comms_xy[1], top + 0.1))
    # phase 10 slots (skipped when massless, e.g. the v1 placeholders, so v1 layouts are unchanged)
    if p["avionics"].mass_kg > 0:
        items.append(MassItem("avionics", p["avionics"].mass_kg, 0.0, 0.0, clr + 0.5 * H))
    if p["navigation"].mass_kg > 0:  # hazard cameras low on the body, nav cameras on the mast: split
        nav_m = p["navigation"].mass_kg
        items.append(MassItem("navigation", nav_m / 2, L / 2, 0.0, clr + 0.2 * H))
        items.append(MassItem("navigation", nav_m / 2, mast_x, 0.0, max(mast_h, top)))
    if p["steering"].mass_kg > 0:  # actuators on the corner wheels
        corners = [(x, y) for x in (wheel_x[0], wheel_x[-1]) for y in (tw / 2, -tw / 2)]
        for x, y in corners:
            items.append(MassItem("steering", p["steering"].mass_kg / len(corners), x, y, r + 0.1))

    return RoverGeometry(**geo_wo_com, mass_items=tuple(items), com=_com(items))
