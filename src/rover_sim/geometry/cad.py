"""B-rep CAD model of a rover design (OpenCascade via build123d).

`build_rover_solid(design, cat)` turns the same `layout()` numbers the SVG
schematics and the stability model use into named solids: chassis, wheels,
rocker/bogie links, mast + camera head, solar array or RTG, arm, comms dish.
On top of that sit engineering checks the analytic rules cannot do - exact
bounding box, solid-solid interference between wheels, distance of body and
links to the ground, and a mass-property cross-check of the layout CoM - plus
STEP / STL / GLB export.

Frame (same as `geometry.py`): x forward, y left, z up, metres, ground z=0.
Requires the optional `build123d` package (OCP = OpenCascade bindings).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from build123d import (
    Axis,
    Box,
    Color,
    Compound,
    Cylinder,
    Pos,
    Rot,
    Shape,
    Unit,
    export_gltf,
    export_step,
    export_stl,
    import_step,
)

from rover_sim.catalog.compat import resolve
from rover_sim.catalog.design import Design
from rover_sim.catalog.parts import Catalog
from rover_sim.geometry.layout import RoverGeometry, layout

TOL_VOL = 1e-9  # m^3; anything below is numerical noise, not interference

# Feasibility thresholds (`feasibility`). All seven flown-rover reconstructions pass them.
GROUND_MARGIN_M = 0.005  # a non-wheel solid this close to flat ground touches it at rest
WHEEL_GAP_MIN_M = 0.005  # adjacent tyres closer than this rub
ARTICULATION_DEG = 5.0  # minimum rocker/bogie swing without a wheel collision (see `articulation_check`)
ARTICULATION_STEPS = (5.0, 10.0, 20.0)  # swings tried to report the free travel
COM_TOL_FRAC = 0.05  # CAD vs layout CoM disagreement, as a fraction of the wheelbase
MASS_TOL_FRAC = 0.02  # CAD vs layout total mass disagreement
ENVELOPE_WARN_FRAC = 0.10  # CAD vs layout bounding-box span; a warning, not a failure

_COLORS = {
    "chassis": (0.80, 0.78, 0.72),
    "wheel": (0.25, 0.25, 0.27),
    "suspension": (0.55, 0.57, 0.60),
    "mast": (0.85, 0.85, 0.85),
    "power": (0.15, 0.22, 0.45),
    "arm": (0.70, 0.70, 0.72),
    "comms": (0.92, 0.92, 0.92),
    "navigation": (0.20, 0.20, 0.22),
    "steering": (0.45, 0.47, 0.50),
}


def _slot_mass(p: dict, slot: str) -> float:
    """Mass of an optional slot (catalog v2: avionics, navigation, steering); 0 if absent."""
    part = p.get(slot)
    return float(getattr(part, "mass_kg", 0.0) or 0.0) if part is not None else 0.0


@dataclass
class Part:
    """One named B-rep solid, its mass group and the articulated body it rides on."""

    name: str  # unique, e.g. "wheel_L0"
    group: str  # mass group: wheel, suspension_L/R, chassis, power, mast, arm, comms
    solid: Shape
    body: str = "chassis"  # articulated body it rides on: chassis | rocker_L | bogie_L | strut_L0 | wheel_L0 ...


@dataclass
class RoverCAD:
    """All solids of a rover design plus the layout and catalog masses they came from."""

    geo: RoverGeometry
    parts: list[Part]
    masses: dict[str, float]  # mass group -> kg (catalog)
    compound: Compound = field(repr=False, default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        kids = []
        for p in self.parts:
            p.solid.label = p.name
            kids.append(p.solid)
        self.compound = Compound(children=kids, label=f"rover_{self.geo.design_hash}")

    def part(self, name: str) -> Part:
        """Solid by unique name."""
        return next(p for p in self.parts if p.name == name)

    def by_group(self, prefix: str) -> list[Part]:
        """Solids whose mass group starts with ``prefix``."""
        return [p for p in self.parts if p.group.startswith(prefix)]


# ---------------------------------------------------------------- primitives


def _box(cx: float, cy: float, cz: float, lx: float, ly: float, lz: float) -> Shape:
    return Pos(cx, cy, cz) * Box(lx, ly, lz)


def _bar(p0: tuple[float, float], p1: tuple[float, float], y: float, w: float, t: float) -> Shape:
    """Rectangular bar in the x-z plane at lateral position y, from p0 to p1 (x, z)."""
    dx, dz = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dz) + t  # overlap the joints by half a thickness each end
    ang = math.degrees(math.atan2(dz, dx))
    mid = ((p0[0] + p1[0]) / 2, y, (p0[1] + p1[1]) / 2)
    # +rotation about y maps +x towards -z, so rotate by -angle
    return Pos(*mid) * Rot(0, -ang, 0) * Box(length, w, t)


def _wheel(x: float, y: float, r: float, width: float, grousers: int) -> Shape:
    w = Pos(x, y, r) * Rot(90, 0, 0) * Cylinder(r * 0.94 if grousers else r, width)
    if grousers:
        rib_h = r * 0.06
        for i in range(grousers):
            a = 360.0 * i / grousers
            rib = (
                Pos(x, y, r)
                * Rot(0, a, 0)
                * Pos(r * 0.94 + rib_h / 2 - 1e-4, 0, 0)
                * Box(rib_h, width, max(0.006, 0.05 * r))
            )
            w = w + rib
    return w


def suspension_pivots(g: RoverGeometry) -> dict:
    """Pivot points (x, z) of the suspension linkage, shared by the CAD links and the
    articulated MuJoCo model so both hinge about the same axes.

    rocker_bogie: {"rocker": (x, z), "bogie": (x, z) | None, "bogie_wheels": [i, ...]}
    independent:  {"rocker": None, "bogie": None, "bogie_wheels": []}
    """
    r = g.wheel_radius_m
    piv_z = g.clearance_m + 0.12 * g.body_height_m
    if g.suspension_kind != "rocker_bogie":
        return {"rocker": None, "bogie": None, "bogie_wheels": []}
    k = len(g.wheel_x)
    if k >= 3:
        bw = [k - 2, k - 1]  # the rear pair rides on the bogie
        bx = sum(g.wheel_x[i] for i in bw) / 2
        return {"rocker": (0.08 * g.wheelbase_m, piv_z), "bogie": (bx, r + 0.45 * (piv_z - r)), "bogie_wheels": bw}
    return {"rocker": (0.0, piv_z), "bogie": None, "bogie_wheels": []}


def _suspension(g: RoverGeometry, side: float) -> list[tuple[Shape, str]]:
    """Link solids of one side, each tagged with the articulated body it belongs to
    (body names without the side suffix: rocker, bogie, strut<i>)."""
    r, w = g.wheel_radius_m, g.wheel_width_m
    t = max(0.015, 0.10 * r)  # link section
    y = side * (g.track_width_m / 2 - w / 2 - t / 2 - 0.01)
    hubs = [(x, r) for x in g.wheel_x]
    pv = suspension_pivots(g)
    links: list[tuple[Shape, str]] = []
    if pv["bogie"] is not None:
        piv, bp = pv["rocker"], pv["bogie"]
        rest = hubs[1:]
        links.append((_bar(piv, hubs[0], y, t, t), "rocker"))
        links.append((_bar(piv, bp, y, t, t), "rocker"))
        links += [(_bar(bp, h, y, t, t), "bogie") for h in rest[-2:]]
        links += [(_bar(piv, h, y, t, t), "rocker") for h in rest[:-2]]
    elif pv["rocker"] is not None:
        links += [(_bar(pv["rocker"], h, y, t, t), "rocker") for h in hubs]
    else:
        half = g.body_length_m / 2 - 0.05
        for i, h in enumerate(hubs):
            ax = max(min(h[0], half), -half)
            links.append((_bar((ax, g.clearance_m), h, y, t, t), f"strut{i}"))
    return links


# ---------------------------------------------------------------- builder


def build_rover_solid(design: Design, cat: Catalog, grousers: int = 0) -> RoverCAD:
    """Parametric B-rep assembly of a design; `.compound` is the named Compound."""
    g = layout(design, cat)
    p = resolve(cat, design.parts)
    parts: list[Part] = []

    def add(name: str, group: str, solid: Shape, body: str = "chassis") -> None:
        color = _COLORS[group.split("_")[0]]
        solid.color = Color(*color)
        parts.append(Part(name, group, solid, body))

    L, W, H = g.body_length_m, g.body_width_m, g.body_height_m
    top = g.body_top_z
    r = g.wheel_radius_m

    add("chassis", "chassis", _box(0, 0, g.clearance_m + H / 2, L, W, H))

    k = len(g.wheel_x)
    for side, tag in ((1.0, "L"), (-1.0, "R")):
        for i, x in enumerate(g.wheel_x):
            add(
                f"wheel_{tag}{i}",
                "wheel",
                _wheel(x, side * g.track_width_m / 2, r, g.wheel_width_m, grousers),
                f"wheel_{tag}{i}",
            )
        for j, (link, body) in enumerate(_suspension(g, side)):
            add(f"link_{tag}{j}", f"suspension_{tag}", link, f"{body}_{tag}")
    assert sum(1 for q in parts if q.group == "wheel") == 2 * k

    # mast + camera head
    head = (min(0.16, 0.22 * L), 0.12 * min(1.0, max(0.3, L / 1.5)), 0.0)
    hw, hy = head[0], head[1]
    hh = hw * 0.55
    if g.camera_on_body:
        add("camera_head", "mast", _box(L / 2 - hw * 0.6 + hw / 2, 0, min(g.mast_height_m, top), hw, hy, hh))
    else:
        mr = max(0.012, 0.03 * min(1.0, L))
        mlen = g.mast_height_m - hh / 2 - top
        add("mast", "mast", Pos(g.mast_x, 0, top + mlen / 2) * Cylinder(mr, mlen))
        add("camera_head", "mast", _box(g.mast_x, 0, g.mast_height_m, hw, hy, hh))

    # power
    if g.power_kind == "solar":
        tilt = g.array_tilt_deg
        thick = max(0.025, 0.012 * g.array_length_m)
        pz = g.deck_z + 0.03
        plate = Pos(0, 0, pz) * Rot(0, -tilt, 0) * Pos(0, 0, thick / 2) * Box(g.array_length_m, g.array_width_m, thick)
        add("solar_array", "power", plate)
        post_r = max(0.01, 0.02 * L)
        add("array_post", "power", Pos(0, 0, (top + pz) / 2) * Cylinder(post_r, pz - top + 1e-3))
    else:
        d, length = g.rtg_dims_m
        rx, rz = g.rtg_center
        core_r = d / 2 * 0.55
        body = Rot(0, 90, 0) * Cylinder(core_r, length)  # axis along x
        for i in range(8):
            fin = (
                Rot(i * 45.0, 0, 0)
                * Pos(0, 0, core_r + (d / 2 - core_r) / 2 - 1e-3)
                * Box(length * 0.9, 0.012, d / 2 - core_r)
            )
            body = body + fin
        add("rtg", "power", Pos(rx, 0, rz) * Rot(0, -30.0, 0) * body)

    # arm (stowed, two links) - same polyline as the side schematic
    R = g.arm_reach_m
    sh = (g.shoulder_x, g.shoulder_z)
    el = (sh[0] + 0.28 * R, sh[1] - 0.10 * R)
    wr = (sh[0] + 0.08 * R, max(sh[1] - 0.25 * R, 0.25 * r))
    at = max(0.015, 0.035 * R)
    add("arm_upper", "arm", _bar(sh, el, 0.0, at, at))
    add("arm_lower", "arm", _bar(el, wr, 0.0, at, at))

    # comms: HGA dish on a short post
    cx, cy = g.comms_xy
    dr = min(0.15, 0.12 * max(L, 0.3))
    add("comms_post", "comms", Pos(cx, cy, top + 0.03) * Cylinder(dr * 0.15, 0.06))
    add("comms_dish", "comms", Pos(cx, cy, top + 0.075) * Cylinder(dr, 0.03))

    # catalog v2 slots, drawn where geometry.layout puts their mass (skipped when massless)
    if _slot_mass(p, "navigation") > 0:  # hazard cameras low on the nose, nav cameras beside the mast head
        cam = max(0.03, 0.05 * L)
        add("hazcam", "navigation", _box(L / 2 + cam / 2, 0, g.clearance_m + 0.2 * H, cam, 3 * cam, cam))
        add("navcam", "navigation", _box(g.mast_x, 0, max(g.mast_height_m, top) + cam, cam, 3 * cam, cam))
    if _slot_mass(p, "steering") > 0:  # actuators above the corner wheels, riding on the link that carries them
        pv = suspension_pivots(g)
        sr = max(0.02, 0.25 * g.wheel_width_m)
        for side, tag in ((1.0, "L"), (-1.0, "R")):
            for i in sorted({0, k - 1}):
                if g.suspension_kind == "rocker_bogie":
                    body = f"bogie_{tag}" if i in pv["bogie_wheels"] else f"rocker_{tag}"
                else:
                    body = f"strut{i}_{tag}"
                add(
                    f"steer_{tag}{i}",
                    "steering",
                    Pos(g.wheel_x[i], side * g.track_width_m / 2, 2 * r + 0.05) * Cylinder(sr, 0.1),
                    body,
                )

    masses = {
        "chassis": p["chassis"].mass_kg + p["battery"].mass_kg + p["heater"].mass_kg + _slot_mass(p, "avionics"),
        "navigation": _slot_mass(p, "navigation"),
        "steering": _slot_mass(p, "steering"),
        "wheel": 2 * k * (p["wheel"].mass_kg + p["motor"].mass_kg),
        "suspension_L": p["suspension"].mass_kg / 2,
        "suspension_R": p["suspension"].mass_kg / 2,
        "power": p["power"].mass_kg,
        "mast": p["mast"].mass_kg,
        "arm": p["arm"].mass_kg,
        "comms": p["comms"].mass_kg,
    }
    return RoverCAD(g, parts, masses)


# ---------------------------------------------------------------- checks


def bbox_check(cad: RoverCAD) -> dict:
    """Kernel bounding box vs the layout's analytic extents (x, z; y = track+wheel)."""
    bb = cad.compound.bounding_box()
    g = cad.geo
    lo, hi = g.x_extent
    lay = {
        "x": (lo, hi),
        "y": (-(g.track_width_m + g.wheel_width_m) / 2, (g.track_width_m + g.wheel_width_m) / 2),
        "z": (0.0, g.z_top),
    }
    cadb = {"x": (bb.min.X, bb.max.X), "y": (bb.min.Y, bb.max.Y), "z": (bb.min.Z, bb.max.Z)}
    out: dict = {"cad": {}, "layout": {}, "span_rel_err": {}}
    for ax in "xyz":
        s_c = cadb[ax][1] - cadb[ax][0]
        s_l = lay[ax][1] - lay[ax][0]
        out["cad"][ax] = [round(v, 4) for v in cadb[ax]]
        out["layout"][ax] = [round(v, 4) for v in lay[ax]]
        out["span_rel_err"][ax] = round((s_c - s_l) / s_l, 4)
    return out


def _ground() -> Shape:
    return _box(0, 0, -0.05, 100.0, 100.0, 0.1)  # top face at z = 0


def interference(solids: list[tuple[str, Shape]]) -> list[dict]:
    """Every pair of solids that overlaps (shared volume > TOL_VOL)."""
    hits = []
    for i in range(len(solids)):
        for j in range(i + 1, len(solids)):
            (na, a), (nb, b) = solids[i], solids[j]
            ba, bb = a.bounding_box(), b.bounding_box()
            if (
                ba.max.X < bb.min.X
                or bb.max.X < ba.min.X
                or ba.max.Y < bb.min.Y
                or bb.max.Y < ba.min.Y
                or ba.max.Z < bb.min.Z
                or bb.max.Z < ba.min.Z
            ):
                continue
            common = a & b
            vol = common.volume if common is not None else 0.0
            if vol > TOL_VOL:
                hits.append({"a": na, "b": nb, "overlap_m3": round(vol, 7)})
    return hits


def clearance_check(cad: RoverCAD) -> dict:
    """Body/links to ground distance, wheel-wheel and body-wheel interference."""
    ground = _ground()
    body = cad.part("chassis").solid
    links = cad.by_group("suspension")
    wheels = cad.by_group("wheel")
    gap = {}
    for side in ("L", "R"):
        row = sorted((w for w in wheels if w.name[6] == side), key=lambda w: -cad.geo.wheel_x[int(w.name[7:])])
        gaps = [a.solid.distance_to(b.solid) for a, b in zip(row, row[1:])]
        gap[side] = round(min(gaps), 4) if gaps else None
    ww = interference([(w.name, w.solid) for w in wheels])
    bw = interference([("chassis", body)] + [(w.name, w.solid) for w in wheels])
    bw = [h for h in bw if "chassis" in (h["a"], h["b"])]
    return {
        "body_ground_m": round(body.distance_to(ground), 4),
        "links_ground_m": round(min(link.solid.distance_to(ground) for link in links), 4) if links else None,
        "min_wheel_gap_m": min(gaps) if (gaps := [v for v in gap.values() if v is not None]) else None,
        "wheel_wheel_interference": ww,
        "body_wheel_interference": bw,
        "collides": bool(ww),
    }


def mass_properties(cad: RoverCAD) -> dict:
    """CoM from solid centroids, catalog mass per group split by volume; vs layout CoM."""
    groups: dict[str, list[Part]] = {}
    for p in cad.parts:
        groups.setdefault(p.group, []).append(p)
    m_tot = 0.0
    acc = [0.0, 0.0, 0.0]
    for grp, members in groups.items():
        vols = [max(q.solid.volume, 1e-12) for q in members]
        vsum = sum(vols)
        for q, v in zip(members, vols):
            m = cad.masses[grp] * v / vsum
            c = q.solid.center()  # centre of mass of a uniform solid
            acc[0] += m * c.X
            acc[1] += m * c.Y
            acc[2] += m * c.Z
            m_tot += m
    com = tuple(a / m_tot for a in acc)
    lay = cad.geo.com
    delta = tuple(c - c_lay for c, c_lay in zip(com, lay))
    return {
        "mass_kg": round(m_tot, 3),
        "layout_mass_kg": round(cad.geo.total_mass_kg, 3),
        "com_cad": [round(v, 4) for v in com],
        "com_layout": [round(v, 4) for v in lay],
        "com_delta": [round(v, 4) for v in delta],
        "com_delta_m": round(math.sqrt(sum(d * d for d in delta)), 4),
    }


def _gprops(solid: Shape) -> tuple[float, tuple[float, float, float], list[list[float]]]:
    """Exact B-rep volume, centroid and inertia tensor (unit density, about the centroid,
    world axes) from OpenCascade's GProp - no tessellation involved."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    gp = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid.wrapped, gp)
    c = gp.CentreOfMass()
    mat = gp.MatrixOfInertia()
    inertia = [[mat.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)]
    return gp.Mass(), (c.X(), c.Y(), c.Z()), inertia


def part_mass_properties(cad: RoverCAD) -> dict[str, dict]:
    """Per-part mass, CoM and inertia tensor for rigid-body simulation.

    Each catalog mass group is spread over its solids by volume (uniform density
    per group); the inertia is OpenCascade's exact volume integral scaled by that
    density. Mass the CAD groups do not cover (parts without a drawn solid, e.g.
    slots added to the catalog later) is added to the chassis box so the total
    always equals the layout mass.
    """
    groups: dict[str, list[Part]] = {}
    for p in cad.parts:
        groups.setdefault(p.group, []).append(p)
    gp = {p.name: _gprops(p.solid) for p in cad.parts}
    out: dict[str, dict] = {}
    for grp, members in groups.items():
        vsum = sum(max(gp[q.name][0], 1e-12) for q in members)
        rho = cad.masses.get(grp, 0.0) / vsum
        for q in members:
            vol, com, inertia = gp[q.name]
            out[q.name] = {
                "mass_kg": rho * vol,
                "com": com,
                "inertia": [[rho * v for v in row] for row in inertia],
                "body": q.body,
                "volume_m3": vol,
            }
    extra = cad.geo.total_mass_kg - sum(v["mass_kg"] for v in out.values())
    if abs(extra) > 1e-9:  # uncovered mass -> chassis (uniform box density)
        ch = out["chassis"]
        s = (ch["mass_kg"] + extra) / max(ch["mass_kg"], 1e-12)
        ch["mass_kg"] *= s
        ch["inertia"] = [[v * s for v in row] for row in ch["inertia"]]
    return out


def tessellate_part(
    solid: Shape, tol: float = 0.005, angular_tol: float = 0.2
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Triangle mesh (vertices, faces) of a solid via OpenCascade's incremental mesher."""
    verts, faces = solid.tessellate(tol, angular_tol)
    return [(v.X, v.Y, v.Z) for v in verts], [tuple(f) for f in faces]


def run_checks(cad: RoverCAD) -> dict:
    """All CAD engineering checks for a design: bounding box, clearances and mass properties."""
    return {
        "design_hash": cad.geo.design_hash,
        "solids": len(cad.parts),
        "bbox": bbox_check(cad),
        "clearance": clearance_check(cad),
        "mass": mass_properties(cad),
    }


def _motion_pair_allowed(a: Part, b: Part) -> bool:
    """Overlaps the schematic solids have by construction where two moving bodies meet.

    Links of one side meet at their pivots, and a link may pass through a small chassis at its
    pivot (Sojourner and Pragyan do in this schematic). Every other overlap between parts on
    different articulated bodies would bind or collide when the suspension moves.
    """
    links = a.group.startswith("suspension") and b.group.startswith("suspension")
    if links:
        return a.group == b.group
    pair = {a.group.split("_")[0], b.group.split("_")[0]}
    return pair == {"chassis", "suspension"} and "chassis" in (a.name, b.name)


def motion_interference(cad: RoverCAD) -> list[dict]:
    """Overlaps that involve a wheel, or two articulated bodies, beyond the allowed joint overlaps.

    Overlaps between payload solids rigidly mounted on the same body (mast through a solar array,
    arm stowed against the chassis) are drawing simplifications and are ignored.
    """
    by_name = {p.name: p for p in cad.parts}
    hits = interference([(p.name, p.solid) for p in cad.parts])
    out = []
    for h in hits:
        a, b = by_name[h["a"]], by_name[h["b"]]
        wheel = "wheel" in (a.group, b.group)
        if wheel or (a.body != b.body and not _motion_pair_allowed(a, b)):
            out.append(h)
    return out


def _articulation_hits(cad: RoverCAD, deg: float) -> list[dict]:
    """Wheel collisions with every rocker (with its bogie) and every bogie swung by +/- ``deg``."""
    pv = suspension_pivots(cad.geo)
    chassis_solids = [(p.name, p.solid) for p in cad.parts if p.body == "chassis"]
    hits: list[dict] = []
    for tag in ("L", "R"):
        wheels = [p for p in cad.parts if p.name.startswith(f"wheel_{tag}")]
        moves = [("rocker", pv["rocker"], wheels)]
        if pv["bogie"] is not None:
            moves.append(("bogie", pv["bogie"], [w for w in wheels if int(w.name[7:]) in set(pv["bogie_wheels"])]))
        for joint, (px, pz), moving in moves:
            fixed = [(w.name, w.solid) for w in wheels if w not in moving]
            axis = Axis((px, 0.0, pz), (0.0, 1.0, 0.0))
            for sign in (1.0, -1.0):
                rotated = [(f"{w.name}@{joint}{sign * deg:+.0f}", w.solid.rotate(axis, sign * deg)) for w in moving]
                for h in interference(rotated + chassis_solids + fixed):
                    if sum("@" in n for n in (h["a"], h["b"])) == 1:  # a moved wheel against something that stayed
                        hits.append(h)
    return hits


def articulation_check(cad: RoverCAD, min_deg: float = ARTICULATION_DEG) -> dict:
    """Swing the rockers and bogies and look for wheels hitting the chassis or a neighbour.

    A rotated wheel must not overlap any solid on the chassis body, or a wheel on the same side
    that did not move with it. The fast simulator and MuJoCo (rover parts do not self-collide
    there) both miss this. ``free_deg`` is the largest swing in ARTICULATION_STEPS with no hit;
    the design fails if it collides at ``min_deg``. The bar is low because the CAD is schematic:
    the Sojourner reconstruction's body overhangs its wheels by 2 cm and collides at 10 degrees.
    Independent suspensions are skipped.
    """
    if suspension_pivots(cad.geo)["rocker"] is None:
        return {"applicable": False, "min_deg": min_deg, "free_deg": None, "hits": []}
    free, hits = 0.0, []
    for deg in sorted({min_deg, *ARTICULATION_STEPS}):
        hits = _articulation_hits(cad, deg)
        if hits:
            break
        free = deg
    fail = free < min_deg
    return {"applicable": True, "min_deg": min_deg, "free_deg": free, "hits": hits if fail else []}


def feasibility(cad: RoverCAD, articulation_deg: float = ARTICULATION_DEG) -> dict:
    """Geometric go/no-go for a design the fast simulator cannot judge.

    Failures (any one rejects the design):
      ``wheel_collision``   a wheel overlaps another solid, or two tyres are closer than WHEEL_GAP_MIN_M
      ``motion_collision``  parts on different articulated bodies overlap outside their joints
      ``ground_contact``    a non-wheel solid reaches within GROUND_MARGIN_M of flat ground at rest
      ``articulation``      a wheel hits the chassis or a neighbour when the suspension swings
      ``mass_mismatch``     CAD CoM or total mass disagrees with ``geometry.layout`` (the fast
                            simulator's stability model would be using the wrong numbers)
    Warnings: ``envelope`` (CAD bounding box differs from the layout's analytic extents).
    """
    clear = clearance_check(cad)
    mass = mass_properties(cad)
    bbox = bbox_check(cad)
    motion = motion_interference(cad)
    artic = articulation_check(cad, articulation_deg)
    low = [
        {"part": p.name, "min_z_m": round(z, 4)}
        for p in cad.parts
        if p.group != "wheel" and (z := p.solid.bounding_box().min.Z) < GROUND_MARGIN_M
    ]
    wheel_hits = [h for h in motion if h["a"].startswith("wheel") or h["b"].startswith("wheel")]
    other_hits = [h for h in motion if h not in wheel_hits]
    gap = clear["min_wheel_gap_m"]
    failures: dict[str, str] = {}
    if wheel_hits or (gap is not None and gap < WHEEL_GAP_MIN_M):
        what = ", ".join(sorted({f"{h['a']}/{h['b']}" for h in wheel_hits})[:3]) or f"tyre gap {gap:.3f} m"
        failures["wheel_collision"] = what
    if other_hits:
        failures["motion_collision"] = ", ".join(sorted({f"{h['a']}/{h['b']}" for h in other_hits})[:3])
    if low:
        failures["ground_contact"] = ", ".join(f"{q['part']} at z={q['min_z_m']:.3f} m" for q in low[:3])
    if artic["hits"]:
        failures["articulation"] = "free swing < {:.0f} deg: {}".format(
            articulation_deg, ", ".join(sorted({f"{h['a']}/{h['b']}" for h in artic["hits"]})[:3])
        )
    wb = max(cad.geo.wheelbase_m, 1e-6)
    mass_err = abs(mass["mass_kg"] - mass["layout_mass_kg"]) / max(mass["layout_mass_kg"], 1e-9)
    if mass["com_delta_m"] > COM_TOL_FRAC * wb or mass_err > MASS_TOL_FRAC:
        failures["mass_mismatch"] = f"CoM off by {mass['com_delta_m']:.3f} m, mass by {100 * mass_err:.1f}%"
    warnings = {}
    env = {ax: e for ax, e in bbox["span_rel_err"].items() if abs(e) > ENVELOPE_WARN_FRAC}
    if env:
        warnings["envelope"] = ", ".join(f"{ax} span {100 * e:+.0f}%" for ax, e in env.items())
    return {
        "design_hash": cad.geo.design_hash,
        "passed": not failures,
        "failures": failures,
        "warnings": warnings,
        "clearance": {k: v for k, v in clear.items() if not isinstance(v, list)},
        "mass": mass,
        "bbox_span_rel_err": bbox["span_rel_err"],
        "motion_interference": motion,
        "articulation": artic,
    }


# ---------------------------------------------------------------- export


def export_step_file(cad: RoverCAD, path: str | Path) -> Path:
    """Write the assembly as a STEP file (metres)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    export_step(cad.compound, str(path), unit=Unit.M)
    return path


def export_stl_file(cad: RoverCAD, path: str | Path, tol: float = 0.002) -> Path:
    """Write the assembly as a tessellated STL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    export_stl(cad.compound, str(path), tolerance=tol, angular_tolerance=0.2)
    return path


def export_glb_file(cad: RoverCAD, path: str | Path, tol: float = 0.002) -> Path:
    """Binary glTF in metres; OCCT's writer converts Z-up to glTF's Y-up."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = export_gltf(cad.compound, str(path), unit=Unit.M, binary=True, linear_deflection=tol, angular_deflection=0.2)
    if not ok:
        raise RuntimeError(f"glTF export failed: {path}")
    return path


def export_glb_compact(cad: RoverCAD, path: str | Path, tol: float = 0.01, angular_tol: float = 0.5) -> Path:
    """Small binary glTF for the web viewer: one mesh per part, positions and indices only.

    OCCT's writer emits one primitive per B-rep face, so its JSON alone is ~100 kB per rover.
    Here each part is a single primitive with a base colour; normals are omitted, which glTF
    allows (viewers then shade flat, a fitting look for CAD). Z-up metres are converted to
    glTF's Y-up: (x, y, z) -> (x, z, -y).
    """
    import json as _json
    import struct

    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    views, accessors, meshes, nodes, materials, mat_ix = [], [], [], [], [], {}

    def view(data: bytes, target: int) -> int:
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target})
        blob.extend(data)
        return len(views) - 1

    for part in cad.parts:
        verts, faces = tessellate_part(part.solid, tol, angular_tol)
        if not faces:
            continue
        v = np.asarray(verts, np.float32)[:, [0, 2, 1]] * np.array([1, 1, -1], np.float32)
        # B-rep faces are meshed separately; without normals their shared edge vertices can be merged
        v, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True)
        f = inv.reshape(-1)[np.asarray(faces, np.int64)].astype(np.uint32)
        small = len(v) < 65536
        idx = f.astype(np.uint16 if small else np.uint32).tobytes()
        accessors.append(
            {
                "bufferView": view(v.tobytes(), 34962),
                "componentType": 5126,
                "count": len(v),
                "type": "VEC3",
                "min": v.min(0).tolist(),
                "max": v.max(0).tolist(),
            }
        )
        accessors.append(
            {
                "bufferView": view(idx, 34963),
                "componentType": 5123 if small else 5125,
                "count": f.size,
                "type": "SCALAR",
            }
        )
        grp = part.group.split("_")[0]
        if grp not in mat_ix:
            mat_ix[grp] = len(materials)
            materials.append(
                {"name": grp, "pbrMetallicRoughness": {"baseColorFactor": [*_COLORS[grp], 1.0], "metallicFactor": 0.0}}
            )
        prim = {"attributes": {"POSITION": len(accessors) - 2}, "indices": len(accessors) - 1, "material": mat_ix[grp]}
        meshes.append({"name": part.name, "primitives": [prim]})
        nodes.append({"name": part.name, "mesh": len(meshes) - 1})
    while len(blob) % 4:
        blob.append(0)
    doc = {
        "asset": {"version": "2.0", "generator": "rover_sim.geometry.cad"},
        "scene": 0,
        "scenes": [{"name": f"rover_{cad.geo.design_hash}", "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    js = _json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    out = struct.pack("<III", 0x46546C67, 2, total)
    out += struct.pack("<II", len(js), 0x4E4F534A) + js
    out += struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    path.write_bytes(out)
    return path


def reimport_step_solids(path: str | Path) -> int:
    """Count the solids in a STEP file (round-trip check)."""
    return len(import_step(str(path)).solids())


__all__ = [
    "Part",
    "RoverCAD",
    "build_rover_solid",
    "suspension_pivots",
    "bbox_check",
    "clearance_check",
    "interference",
    "mass_properties",
    "motion_interference",
    "articulation_check",
    "feasibility",
    "run_checks",
    "export_step_file",
    "export_stl_file",
    "export_glb_file",
    "export_glb_compact",
    "reimport_step_solids",
    "part_mass_properties",
    "tessellate_part",
]
