"""CAD-driven articulated rover that drives a section of its mission route in MuJoCo.

Pipeline (one call: `drive_route`):

1. **CAD -> rigid bodies.** `build_rover_solid` (OpenCascade B-rep) gives named
   solids, each tagged with the articulated body it rides on (chassis, rocker,
   bogie, strut, wheel). Per body we sum OpenCascade's exact mass properties
   (`cad.part_mass_properties`: catalog mass spread by volume, inertia tensor
   from the B-rep volume integral, parallel-axis combined) - no hand estimates.
2. **B-rep -> meshes.** Each solid is tessellated by OCCT's mesher. MuJoCo uses
   the convex hull of each mesh for collision (wheels, chassis box, suspension
   links); mast, array/RTG, arm and comms are visual-only meshes riding on the
   chassis (their mass is still in the chassis inertia).
3. **Joints and actuators.** rocker_bogie: rocker hinges at the CAD pivot,
   left/right rockers coupled by a differential (equality: q_L = -q_R), bogie
   hinges at the CAD bogie pivot. independent: per-wheel vertical slide with a
   spring-damper (static sag SUSP_STATIC_DEFLECTION_M, damping ratio 0.7).
   Wheels are hinges driven by velocity servos whose torque saturates at the
   motor part's stall torque.
4. **Terrain.** The route's elevation profile (from per-segment slope) and side
   slope become heightfields, one per 5 m segment so each segment carries its
   own friction; rocks are half-buried ellipsoids. Gravity = mission body.
5. **Drive.** Settle, then command a constant wheel speed and integrate with a
   fixed timestep (deterministic, headless) until the chassis has covered the
   section, tipped, or stopped making progress.

Contact mapping (see `_contact_model` and docs/learning/cad_physics.md):
    empirical missions: sliding mu on a segment = wheel grip x (1 - soil slip of that segment)
        - the same traction coefficient the fast simulator's empirical drive model uses.
    terramechanics missions: mu = Mohr-Coulomb shear limit of the segment's soil, and the
        Bekker compaction + bulldozing resistance becomes wheel-hinge drag (below).
    rolling resistance       = dry friction on each wheel hinge, crr x (static wheel load) x r
        - crr from physics.design_params (base + ground-pressure sinkage proxy). Not MuJoCo's
          contact rolling friction: with elliptic cones it shares the friction cone with
          sliding and steals traction (an 18 deg ramp became unclimbable at mu = 0.58).
    rocks                    = wheel grip (bare rock, no soil slip)
Terrain geoms carry the friction and win the contact-parameter priority.

What MuJoCo does NOT model here: soil deformation (rigid ground, no sinkage,
no bulldozing; terramechanics stays in the fast simulator), grouser interlock
(convex hulls round them off), motor power limits beyond stall torque, wheel
steering (the rover drives straight; the planner is assumed to have routed
around isolated oversize rocks, like the fast simulator's detour rule).

Speed: Mars rovers crawl at ~4 cm/s; simulating that is slow. We drive at a
fixed Froude number v = FROUDE x sqrt(g r) (0.1-0.3 m/s) so the run stays
quasi-static (v^2 / (g r) = FROUDE^2 ~ 0.09) and a 15 m section takes seconds.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from rover_sim.catalog.compat import resolve
from rover_sim.catalog.design import Design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import Catalog

TIMESTEP = 0.002  # s, fixed
FROUDE = 0.3  # drive speed v = FROUDE * sqrt(g r)
KV_LAG_FRAC = 0.5  # velocity servo hits stall torque at this fractional speed error
SETTLE_S = 1.0
CHECK_EVERY = 25  # steps between attitude/progress/contact samples
STUCK_WINDOW_S = 6.0  # no progress over this long -> stuck
STUCK_PROGRESS_FRAC = 0.1  # "no progress" = < 10 % of commanded travel in the window
TIP_UP_Z = 0.5  # chassis up-axis z below this (60 deg) -> tipped
TIME_FACTOR = 2.5  # time limit = this x nominal section time + settle
SUSP_STATIC_DEFLECTION_M = 0.03
LEAD_M, TAIL_M = 3.0, 4.0  # heightfield margin behind the start and past the finish
HFIELD_DX_PER_R = 0.5  # heightfield cell = this x wheel radius, clipped to [HFIELD_DX_MIN, HFIELD_DX_MAX]
HFIELD_DX_MIN, HFIELD_DX_MAX = 0.04, 0.15  # m; finer cells multiply hfield-hull contacts (cost) for little gain
ROCK_START_CLEAR_M = 1.5  # no rocks under the rover's starting footprint
CORRIDOR_FRAC = 0.75  # seeded rock lateral positions: |y| < this x track width
DRIVE_EFFICIENCY = 0.35  # same electrical->tractive factor as physics.py
WHEEL_MESH_ANG_TOL = 0.15  # rad; ~42-sided wheel hull

# collision bits: rover touches terrain only (rover parts do not self-collide)
_ROVER = 'contype="2" conaffinity="1"'
_TERRAIN = 'contype="1" conaffinity="2"'
_VISUAL = 'contype="0" conaffinity="0" group="1"'
TERRAIN_GROUP = 3


def _f(*v: float) -> str:
    return " ".join(f"{x:.6g}" for x in v)


# ============================================================================ terrain section


@dataclass
class Section:
    """A stretch of route in local coordinates: x forward from the start, y left, z up."""

    length_m: float
    xp: np.ndarray  # profile sample x (local), increasing
    zp: np.ndarray  # centre-line elevation at xp
    side_deg: np.ndarray  # side slope at xp (+ = left side higher)
    rocks: list[tuple[float, float, float, int]] = field(default_factory=list)  # (x, y, height, segment)
    seg_edges: np.ndarray = field(default_factory=lambda: np.zeros(0))  # local x of segment boundaries
    seg_slip: np.ndarray = field(default_factory=lambda: np.zeros(0))  # soil slip per segment chunk
    seg_index: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # route segment ids per chunk
    seg_soft: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))  # chunk lies in a soft-soil patch
    start_m: float = 0.0
    terrain_seed: int | None = None

    def height(self, x, y) -> np.ndarray:
        """Ground height at (x, y): profile elevation plus the side-slope tilt."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        return np.interp(x, self.xp, self.zp) + y * np.tan(np.radians(np.interp(x, self.xp, self.side_deg)))

    def summary(self) -> dict:
        """Start, length and slope statistics of the section."""
        slope = np.degrees(np.arctan(np.diff(self.zp) / np.maximum(np.diff(self.xp), 1e-9)))
        return {
            "start_m": self.start_m,
            "length_m": self.length_m,
            "max_uphill_deg": float(slope.max(initial=0)),
            "max_side_deg": float(np.abs(self.side_deg).max(initial=0)),
            "n_rocks": len(self.rocks),
            "max_rock_m": float(max((r[2] for r in self.rocks), default=0.0)),
            "mean_slip": float(self.seg_slip.mean()) if len(self.seg_slip) else 0.0,
        }


def flat_section(length_m: float, rocks: list[tuple[float, float, float]] | None = None, slip: float = 0.0) -> Section:
    """A flat test section of ``length_m`` with optional rocks ``(x, y, height)`` and soil slip."""
    xp = np.array([-LEAD_M, length_m + TAIL_M])
    return Section(
        length_m,
        xp,
        np.zeros(2),
        np.zeros(2),
        [(x, y, h, 0) for x, y, h in (rocks or [])],
        np.array([-LEAD_M, length_m + TAIL_M]),
        np.array([slip]),
        np.array([0]),
        np.array([False]),
    )


def _rock_xy(terrain, seg_m: float, track_m: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Rock positions along/across the route: the terrain's own fields when it has them
    (route x and lateral offset), else seeded (uniform in the segment, uniform in a corridor
    CORRIDOR_FRAC x track either side of the path centre)."""
    n = len(terrain.rock_seg)
    rng = np.random.default_rng([seed, int(terrain.seed), 0xB0C])
    x = getattr(terrain, "rock_x_m", None)
    if x is None:
        x = (terrain.rock_seg + rng.uniform(0.05, 0.95, n)) * seg_m
    else:
        rng.uniform(size=n)  # keep the stream aligned whichever fields exist
    y = None
    for name in ("rock_y_m", "rock_lateral_m", "rock_offset_m"):
        y = getattr(terrain, name, None)
        if y is not None:
            break
    if y is None:
        y = rng.uniform(-CORRIDOR_FRAC * track_m, CORRIDOR_FRAC * track_m, n)
    return np.asarray(x, float), np.asarray(y, float)


def route_section(terrain, start_m: float, section_m: float, track_m: float, seed: int = 0) -> Section:
    """Cut [start_m, start_m + section_m] out of a procedural route (terrain.Terrain)."""
    seg = terrain.segment_m
    S = terrain.n_segments
    total = S * seg
    start_m = float(np.clip(start_m, 0.0, max(total - section_m, 0.0)))
    # centre-line profile at every route vertex in range, plus margins (clamped to the route)
    xr = np.arange(0, S + 1) * seg
    lo, hi = start_m - LEAD_M, start_m + section_m + TAIL_M
    xs = np.unique(np.concatenate([[lo, hi], xr[(xr > lo) & (xr < hi)]]))
    z = np.interp(xs, xr, terrain.elevation_m)
    z -= np.interp(start_m, xr, terrain.elevation_m)
    # side slope: piecewise linear between segment centres (a smooth twist, not a step)
    xc = (np.arange(S) + 0.5) * seg
    side = np.interp(xs, xc, terrain.side_slope_deg)
    xs_local = xs - start_m
    i0, i1 = int(max(lo, 0) // seg), int(min(math.ceil(hi / seg), S))
    i1 = max(i1, i0 + 1)
    edges = np.clip(np.arange(i0, i1 + 1) * seg, lo, hi) - start_m
    edges[0], edges[-1] = -LEAD_M, section_m + TAIL_M
    rx, ry = _rock_xy(terrain, seg, track_m, seed)
    keep = (rx >= start_m + ROCK_START_CLEAR_M) & (rx <= start_m + section_m)
    rocks = [
        (float(rx[i] - start_m), float(ry[i]), float(terrain.rock_size_m[i]), int(terrain.rock_seg[i]))
        for i in np.nonzero(keep)[0]
    ]
    soft = terrain.soft[i0:i1].astype(bool) if getattr(terrain, "soft", None) is not None else np.zeros(i1 - i0, bool)
    return Section(
        section_m,
        xs_local,
        z,
        side,
        rocks,
        edges,
        terrain.slip[i0:i1].astype(float),
        np.arange(i0, i1),
        soft,
        start_m,
        int(terrain.seed),
    )


def hardest_start(terrain, section_m: float, kind: str = "mixed") -> float:
    """Design-independent start of the most demanding window of the route.

    kind: "mixed" (rocks, climbs and side slope, each normalised by a typical limit,
    squared and summed), "slope" (steepest climb), "rock" (largest rocks), "side"
    (worst cross slope)."""
    seg = terrain.segment_m
    S = terrain.n_segments
    w = max(1, int(round(section_m / seg)))
    rock = terrain.max_rock_per_segment() / 0.3
    up = np.maximum(terrain.slope_deg, 0) / 20.0
    side = np.abs(terrain.side_slope_deg) / 20.0
    load = {"mixed": rock**2 + up**2 + side**2, "slope": up, "rock": rock, "side": side}[kind]
    if S <= w:
        return 0.0
    win = (
        np.convolve(load, np.ones(w), mode="valid")
        if kind == "mixed"
        else np.array([load[i : i + w].max() for i in range(S - w + 1)])
    )
    return float(int(np.argmax(win)) * seg)


# ============================================================================ CAD -> MJCF


@dataclass
class _Body:
    name: str
    parent: str | None
    origin: np.ndarray  # world position of the body frame / joint at build time
    parts: list[str] = field(default_factory=list)
    joint: str = ""  # MJCF joint element (relative), filled per kind


def _combine(props: dict, names: list[str], origin: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, CoM (relative to origin) and inertia about that CoM of a set of parts."""
    m = sum(props[n]["mass_kg"] for n in names)
    com = sum(props[n]["mass_kg"] * np.array(props[n]["com"]) for n in names) / max(m, 1e-12)
    inertia = np.zeros((3, 3))
    for n in names:
        p = props[n]
        d = np.array(p["com"]) - com
        inertia += np.array(p["inertia"]) + p["mass_kg"] * (d @ d * np.eye(3) - np.outer(d, d))
    return m, com - origin, inertia


def _hfield_xml(sec: Section, ylim: float, dx: float) -> tuple[str, str]:
    """(assets, geoms) for one heightfield per segment chunk."""
    assets, geoms = [], []
    ny = max(3, int(round(2 * ylim / dx)) + 1)
    ys = np.linspace(-ylim, ylim, ny)
    for c in range(len(sec.seg_edges) - 1):
        x0, x1 = float(sec.seg_edges[c]), float(sec.seg_edges[c + 1])
        if x1 - x0 < 1e-6:
            continue
        nx = max(3, int(round((x1 - x0) / dx)) + 1)
        xs = np.linspace(x0, x1, nx)
        Z = sec.height(xs[None, :], ys[:, None])  # (ny, nx): rows run along y
        zmin, zmax = float(Z.min()), float(Z.max())
        span = max(zmax - zmin, 1e-4)
        data = ((Z - zmin) / span)[::-1]  # MuJoCo hfield row 0 is at +y
        name = f"terrain{c}"
        assets.append(
            f'<hfield name="{name}" nrow="{ny}" ncol="{nx}" size="{_f((x1 - x0) / 2, ylim, span, 0.5)}" '
            f'elevation="{" ".join(f"{v:.5f}" for v in data.ravel())}"/>'
        )
        geoms.append(
            f'<geom name="{name}" type="hfield" hfield="{name}" pos="{_f((x0 + x1) / 2, 0, zmin)}" '
            f'class="terrain" friction="{{mu{c}}}"/>'
        )
    return "".join(assets), "".join(geoms)


def _start_pose(sec: Section, wheel_x, track_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Chassis pose resting on the least-squares plane under the wheel contact points
    (pitched and rolled with the ground), a few mm up, so the rover does not drop and
    slide on a slope before the drive starts."""
    import mujoco

    pts = np.array([(x, s * track_m / 2) for x in wheel_x for s in (1, -1)], float)
    z = sec.height(pts[:, 0], pts[:, 1])
    A = np.c_[np.ones(len(pts)), pts]
    a, b, c = np.linalg.lstsq(A, z, rcond=None)[0]
    n = np.array([-b, -c, 1.0])
    n /= np.linalg.norm(n)
    ex = np.array([1.0, 0.0, b])
    ex -= ex @ n * n
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    mat = np.c_[ex, ey, n]  # columns = body axes in world
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat.ravel())
    lift = float(np.max(z - (a + pts @ np.array([b, c])))) + 0.003
    return np.array([0.0, 0.0, a + lift]), quat


def _contact_model(design: Design, cat: Catalog, mission: Mission, sec: Section, geo) -> tuple[list[float], float]:
    """(Coulomb mu per heightfield chunk, wheel-hinge drag torque N m) for the mission's drive model.

    empirical:       mu = grip x (1 - soil slip);  drag = crr x static wheel load x r
    terramechanics:  mu = grouser x (tan phi + c b L / W_wheel)   (Mohr-Coulomb shear limit)
                     drag = (compaction + bulldozing + internal rolling) x (r - sinkage)
                     with Bekker sinkage at the static wheel load, per chunk soil (base or
                     soft patch); the drag is the section's length-weighted mean (one hinge,
                     one value). MuJoCo ground stays rigid: the soil enters only as these
                     two numbers, the same resistances the fast simulator charges.
    """
    from rover_sim.sim.physics import GROUSER_REF_GRIP, INTERNAL_ROLLING, design_params

    p = design_params([design], cat, mission)
    grip = float(p.grip[0])
    r = geo.wheel_radius_m
    load = float(p.weight_n[0]) / geo.wheel_count
    if mission.drive_model != "terramechanics":
        return [max(grip * (1 - float(s)), 0.02) for s in sec.seg_slip], float(p.crr[0]) * load * r
    from rover_sim.sim import terramechanics as tm

    cfg = mission.terrain
    soft_flags = sec.seg_soft if len(sec.seg_soft) == len(sec.seg_slip) else np.zeros(len(sec.seg_slip), bool)
    grouser = float(np.clip(grip / GROUSER_REF_GRIP, 0.7, 1.3))
    d, w, g = geo.wheel_diameter_m, geo.wheel_width_m, float(mission.gravity_mps2)
    mus, drags, lens = [], [], []
    edges = sec.seg_edges
    for c, soft in enumerate(soft_flags):
        soil = tm.SOILS[cfg.soft_soil if soft else cfg.soil]
        z = float(tm.sinkage_m(load, d, w, soil))
        L = float(tm.contact_length_m(d, z))
        mu = grouser * (math.tan(math.radians(soil.friction_deg)) + soil.cohesion_kpa * 1e3 * w * L / max(load, 1e-9))
        res = (
            float(tm.compaction_resistance_n(load, d, w, soil) + tm.bulldozing_resistance_n(z, d, w, soil, g))
            + INTERNAL_ROLLING * load
        )
        mus.append(float(np.clip(mu, 0.05, 1.5)))
        drags.append(res * max(r - z, 0.5 * r))
        lens.append(
            max(float(min(edges[c + 1], sec.length_m) - max(edges[c], 0.0)), 0.0) if len(edges) > c + 1 else 1.0
        )
    wts = np.array(lens) if sum(lens) > 0 else np.ones(len(lens))
    return mus, float(np.average(drags, weights=wts))


@dataclass
class BuiltModel:
    """A compiled MuJoCo model of one CAD rover on one route section, with geom lookups."""

    xml: str
    model: object
    wheel_names: list[str]
    wheel_geoms: dict[str, int]
    belly_geoms: set[int]  # chassis + link collision geoms (high-centre detection)
    terrain_geoms: set[int]
    wheel_radius_m: float
    total_mass_kg: float
    section: Section
    mu: dict = field(default_factory=dict)
    meshes: dict = field(default_factory=dict, repr=False)  # name -> (verts, faces), body-local


def build_model(
    design: Design,
    cat: Catalog,
    mission: Mission,
    terrain: Section | None = None,
    mesh_tol: float | None = None,
    visual: bool = True,
) -> BuiltModel:
    """Articulated MJCF of the CAD assembly on a terrain section, compiled."""
    import mujoco

    from rover_sim.geometry.cad import build_rover_solid, part_mass_properties, suspension_pivots, tessellate_part

    sec = terrain or flat_section(10.0)
    cad = build_rover_solid(design, cat)
    geo = cad.geo
    props = part_mass_properties(cad)
    parts = resolve(cat, design.parts)
    wh, mo = parts["wheel"], parts["motor"]
    g = float(mission.gravity_mps2)
    r, tw = geo.wheel_radius_m, geo.track_width_m
    stall = float(mo.stall_torque_nm)
    grip = float(wh.grip)
    v = FROUDE * math.sqrt(g * r)
    omega = v / r
    kv = stall / (KV_LAG_FRAC * omega)
    tol = mesh_tol or max(0.002, 0.01 * r)
    M = geo.total_mass_kg
    k = len(geo.wheel_x)
    rb = geo.suspension_kind == "rocker_bogie"
    pv = suspension_pivots(geo)

    # ---- body tree (world origins at build time)
    bodies: dict[str, _Body] = {"chassis": _Body("chassis", None, np.zeros(3))}
    for s, tag in ((1, "L"), (-1, "R")):
        y = s * tw / 2
        if rb:
            bodies[f"rocker_{tag}"] = _Body(f"rocker_{tag}", "chassis", np.array([pv["rocker"][0], y, pv["rocker"][1]]))
            if pv["bogie"] is not None:
                bodies[f"bogie_{tag}"] = _Body(
                    f"bogie_{tag}", f"rocker_{tag}", np.array([pv["bogie"][0], y, pv["bogie"][1]])
                )
        for i, x in enumerate(geo.wheel_x):
            hub = np.array([x, y, r])
            if rb:
                parent = f"bogie_{tag}" if i in pv["bogie_wheels"] else f"rocker_{tag}"
            else:
                parent = f"strut{i}_{tag}"
                bodies[parent] = _Body(parent, "chassis", hub.copy())
            bodies[f"wheel_{tag}{i}"] = _Body(f"wheel_{tag}{i}", parent, hub)
    for p in cad.parts:
        bodies[p.body if p.body in bodies else "chassis"].parts.append(p.name)

    # ---- meshes (body-local vertices)
    meshes: dict[str, tuple[list, list]] = {}
    collide = {p.name for p in cad.parts if p.group in ("chassis", "wheel") or p.group.startswith("suspension")}
    by_name = {p.name: p for p in cad.parts}
    for b in bodies.values():
        for n in b.parts:
            if n not in collide and not visual:
                continue
            ang = WHEEL_MESH_ANG_TOL if by_name[n].group == "wheel" else 0.3
            vs, fs = tessellate_part(by_name[n].solid, tol, ang)
            meshes[n] = ([tuple(np.array(vv) - b.origin) for vv in vs], fs)

    wheel_names = [f"wheel_{tag}{i}" for tag in ("L", "R") for i in range(k)]

    def body_xml(name: str) -> str:
        b = bodies[name]
        parent_origin = bodies[b.parent].origin if b.parent else np.zeros(3)
        pos = b.origin - parent_origin
        out = [f'<body name="{name}" pos="{_f(*pos)}">']
        if name == "chassis":
            out.append('<freejoint name="root"/>')
        elif name.startswith("rocker") or name.startswith("bogie"):
            out.append(
                f'<joint name="{name}" type="hinge" axis="0 1 0" damping="{0.01 * M:.6g}" armature="{1e-3 * M * r * r:.6g}"/>'
            )
        elif name.startswith("strut"):
            n_w = geo.wheel_count
            kspring = M * g / n_w / SUSP_STATIC_DEFLECTION_M
            cdamp = 2 * 0.7 * math.sqrt(kspring * M / n_w)
            m_unsprung = sum(
                _combine(props, bodies[c].parts, bodies[c].origin)[0] for c in bodies if bodies[c].parent == name
            )
            preload = -(M / n_w - m_unsprung) * g / kspring
            out.append(
                f'<joint name="{name}" type="slide" axis="0 0 1" stiffness="{kspring:.6g}" springref="{preload:.6g}" '
                f'damping="{cdamp:.6g}" range="{_f(-2 * r, 2 * r)}"/>'
            )
        elif name.startswith("wheel"):
            out.append(
                f'<joint name="{name}" type="hinge" axis="0 1 0" armature="{1e-4 * M * r * r:.6g}" '
                f'frictionloss="{drag:.6g}"/>'
            )
        if b.parts:
            m, com, inertia = _combine(props, b.parts, b.origin)
            inertia = inertia + 1e-9 * np.eye(3)
            out.append(
                f'<inertial pos="{_f(*com)}" mass="{max(m, 1e-6):.6g}" '
                f'fullinertia="{_f(inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2])}"/>'
            )
        else:
            out.append(f'<inertial pos="0 0 0" mass="1e-4" diaginertia="{_f(1e-6, 1e-6, 1e-6)}"/>')
        for n in b.parts:
            if n not in meshes:
                continue
            cls = "rover" if n in collide else "visual"
            out.append(f'<geom name="{n}" type="mesh" mesh="m_{n}" class="{cls}"/>')
        for c in bodies:
            if bodies[c].parent == name:
                out.append(body_xml(c))
        out.append("</body>")
        return "".join(out)

    # ---- terrain
    ylim = max(3.0, tw + 2.0)
    hf_assets, hf_geoms = _hfield_xml(sec, ylim, float(np.clip(HFIELD_DX_PER_R * r, HFIELD_DX_MIN, HFIELD_DX_MAX)))
    seg_mu, drag = _contact_model(design, cat, mission, sec, geo)
    mu = {f"mu{c}": _f(m_, 0.005, 0.0001) for c, m_ in enumerate(seg_mu)}
    hf_geoms = hf_geoms.format(**mu)
    rock_xml = "".join(
        f'<geom name="rock{j}" type="ellipsoid" pos="{_f(x, y, float(sec.height(x, y)))}" size="{_f(1.2 * h, h, h)}" '
        f'class="terrain" friction="{_f(grip, 0.005, 0.0001)}" rgba=".55 .45 .38 1"/>'
        for j, (x, y, h, _) in enumerate(sec.rocks)
    )
    mesh_assets = "".join(
        f'<mesh name="m_{n}" vertex="{" ".join(_f(*vv) for vv in vs)}" face="{" ".join(" ".join(map(str, f_)) for f_ in fs)}"/>'
        for n, (vs, fs) in meshes.items()
    )
    actuators = "".join(
        f'<velocity name="{n}_motor" joint="{n}" kv="{kv:.6g}" forcerange="{_f(-stall, stall)}"/>' for n in wheel_names
    )
    equality = '<joint joint1="rocker_L" joint2="rocker_R" polycoef="0 -1 0 0 0"/>' if rb else ""
    pos0, quat0 = _start_pose(sec, geo.wheel_x, tw)
    xml = f"""<mujoco model="rover-{geo.design_hash[:8]}">
<compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
<option timestep="{TIMESTEP}" gravity="0 0 {-g:.6g}" integrator="implicitfast" cone="elliptic" impratio="10"/>
<default>
<default class="rover"><geom {_ROVER} condim="3" friction="0.5 0.005 0.0001" priority="0" rgba=".75 .72 .65 1"/></default>
<default class="visual"><geom {_VISUAL} rgba=".85 .85 .88 1"/></default>
<default class="terrain"><geom {_TERRAIN} condim="3" priority="1" group="{TERRAIN_GROUP}" rgba=".72 .55 .42 1"/></default>
</default>
<asset>{hf_assets}{mesh_assets}</asset>
<worldbody>
<light pos="0 0 20" dir="0 0 -1" directional="true"/>
{hf_geoms}{rock_xml}
{body_xml("chassis").replace('<body name="chassis" pos="0 0 0">', f'<body name="chassis" pos="{_f(*pos0)}" quat="{_f(*quat0)}">', 1)}
</worldbody>
<equality>{equality}</equality>
<actuator>{actuators}</actuator>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)

    def gid(n: str) -> int:
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)

    wheel_geoms = {n: gid(n) for n in wheel_names}
    belly = {gid(p.name) for p in cad.parts if p.name in collide and p.group != "wheel"}
    terr = {i for i in range(model.ngeom) if model.geom_group[i] == TERRAIN_GROUP}
    return BuiltModel(
        xml,
        model,
        wheel_names,
        wheel_geoms,
        belly,
        terr,
        r,
        M,
        sec,
        {
            "wheel_grip": grip,
            "segment_mu": [float(x) for x in seg_mu],
            "wheel_drag_nm": drag,
            "contact_model": mission.drive_model,
            "drive_speed_mps": v,
            "stall_torque_nm": stall,
        },
        meshes,
    )


def write_mjcf_bundle(
    design: Design, cat: Catalog, mission: Mission, out_dir: str | Path, terrain: Section | None = None
) -> Path:
    """Write the model as an MJCF + one OBJ per part (open in MuJoCo's `simulate` viewer)."""
    built = build_model(design, cat, mission, terrain)
    out = Path(out_dir)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    xml = built.xml
    import re

    for n, (vs, fs) in built.meshes.items():
        obj = "".join(f"v {_f(*vv)}\n" for vv in vs) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in fs)
        (out / "meshes" / f"{n}.obj").write_text(obj, encoding="utf-8")
        xml = re.sub(
            rf'<mesh name="m_{re.escape(n)}" vertex="[^"]*" face="[^"]*"/>',
            f'<mesh name="m_{n}" file="meshes/{n}.obj"/>',
            xml,
        )
    path = out / "rover.xml"
    path.write_text(xml, encoding="utf-8")
    return path


# ============================================================================ drive


@dataclass
class DriveResult:
    """Outcome of one MuJoCo route-section drive: distance, stuck/tipped/high-centred flags, attitude, wheel loads, energy."""

    design_hash: str
    mission_id: str
    start_m: float
    section_m: float
    distance_m: float
    completed: bool
    stuck: bool
    tipped: bool
    high_centred: bool
    max_roll_deg: float
    max_pitch_deg: float
    wheel_load_share: dict[str, float]
    min_wheel_share: float  # lowest instantaneous share any wheel had (0 = wheel lifted)
    energy_wh: float  # electrical, tractive only (mechanical work / DRIVE_EFFICIENCY)
    energy_j_per_m: float
    sim_s: float
    wall_s: float
    n_rocks: int
    drive_speed_mps: float
    mu: dict = field(default_factory=dict)

    @property
    def outcome(self) -> str:
        """One-word outcome: tip, pass, high_centre or stall."""
        if self.tipped:
            return "tip"
        if self.completed:
            return "pass"
        return "high_centre" if self.high_centred else "stall"

    def to_json(self) -> dict:
        """All fields plus ``outcome``, JSON-ready."""
        return {**asdict(self), "outcome": self.outcome}


def ground_height(model, data, x: float, y: float) -> float:
    """Terrain height under (x, y) by ray cast against terrain geoms only."""
    import mujoco

    gg = np.zeros(6, np.uint8)
    gg[TERRAIN_GROUP] = 1
    gid = np.zeros(1, np.int32)
    top = 100.0
    dist = mujoco.mj_ray(model, data, np.array([x, y, top]), np.array([0.0, 0.0, -1.0]), gg, 1, -1, gid)
    return top - dist if dist >= 0 else float("nan")


def _attitude(xmat: np.ndarray) -> tuple[float, float, float]:
    R = xmat.reshape(3, 3)
    roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    pitch = math.degrees(math.asin(float(np.clip(-R[2, 0], -1, 1))))
    return roll, pitch, float(R[2, 2])


def _wheel_loads(
    model, data, wheel_ids: dict[int, int], n: int, belly: set[int], terr: set[int]
) -> tuple[np.ndarray, bool]:
    import mujoco

    f = np.zeros(n)
    f6 = np.zeros(6)
    belly_touch = False
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = c.geom1, c.geom2
        w = wheel_ids.get(a, wheel_ids.get(b, -1))
        if w >= 0:
            mujoco.mj_contactForce(model, data, i, f6)
            f[w] += abs(f6[0])
        elif (a in belly and b in terr) or (b in belly and a in terr):
            belly_touch = True
    return f, belly_touch


def drive_built(built: BuiltModel, design_hash: str = "", mission_id: str = "") -> DriveResult:
    """Drive a built model along its section under the wheel controller and report the outcome."""
    import mujoco

    t_wall = time.perf_counter()
    m = built.model
    d = mujoco.MjData(m)
    sec = built.section
    v = built.mu["drive_speed_mps"]
    omega = v / built.wheel_radius_m
    wheel_ids = {gid: j for j, gid in enumerate(built.wheel_geoms.values())}
    n_w = len(wheel_ids)
    chassis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chassis")

    d.ctrl[:] = 0.0
    for _ in range(int(SETTLE_S / TIMESTEP)):
        mujoco.mj_step(m, d)
    x0 = float(d.xpos[chassis][0])
    d.ctrl[:] = omega
    t_max = TIME_FACTOR * sec.length_m / v + 5.0
    n_steps = int(t_max / TIMESTEP)
    win = max(1, int(STUCK_WINDOW_S / (CHECK_EVERY * TIMESTEP)))
    hist: list[float] = []
    loads = np.zeros(n_w)
    min_share = 1.0
    max_roll = max_pitch = 0.0
    work = 0.0
    completed = stuck = tipped = belly = False
    step = 0
    for step in range(1, n_steps + 1):
        mujoco.mj_step(m, d)
        pw = d.actuator_force * d.actuator_velocity
        work += float(pw[pw > 0].sum()) * TIMESTEP
        if step % CHECK_EVERY:
            continue
        x = float(d.xpos[chassis][0]) - x0
        roll, pitch, upz = _attitude(d.xmat[chassis])
        max_roll = max(max_roll, abs(roll))
        max_pitch = max(max_pitch, abs(pitch))
        f, belly = _wheel_loads(m, d, wheel_ids, n_w, built.belly_geoms, built.terrain_geoms)
        tot = f.sum()
        if tot > 0:
            loads += f
            min_share = min(min_share, float(f.min() / tot))
        hist.append(x)
        if upz < TIP_UP_Z:
            tipped = True
            break
        if x >= sec.length_m:
            completed = True
            break
        if len(hist) > win and hist[-1] - hist[-1 - win] < STUCK_PROGRESS_FRAC * v * win * CHECK_EVERY * TIMESTEP:
            stuck = True
            break
    dist = float(d.xpos[chassis][0]) - x0
    shares = loads / loads.sum() if loads.sum() > 0 else np.full(n_w, 1.0 / n_w)
    e_j = work / DRIVE_EFFICIENCY
    return DriveResult(
        design_hash,
        mission_id,
        sec.start_m,
        sec.length_m,
        round(dist, 4),
        completed,
        stuck or not (completed or tipped),
        tipped,
        bool(belly and not completed and not tipped),
        round(max_roll, 3),
        round(max_pitch, 3),
        {n: round(float(s), 5) for n, s in zip(built.wheel_names, shares)},
        round(min_share, 4),
        round(e_j / 3600.0, 6),
        round(e_j / max(dist, 1e-6), 3),
        round(step * TIMESTEP, 3),
        round(time.perf_counter() - t_wall, 3),
        len(sec.rocks),
        round(v, 4),
        built.mu,
    )


def planner_rocks(sec: Section, rock_limit: float, block_count: int) -> Section:
    """Drop isolated oversize rocks the route planner would drive around (same rule as
    the fast simulator: a segment with >= block_count oversize rocks is impassable, any
    fewer are detoured). Rocks the rover can climb, and blocking clusters, stay."""
    from collections import Counter

    over = Counter(sg for _, _, h, sg in sec.rocks if h > rock_limit)
    kept = [rk for rk in sec.rocks if rk[2] <= rock_limit or over[rk[3]] >= block_count]
    return Section(**{**sec.__dict__, "rocks": kept})


def drive_route(
    design: Design,
    cat: Catalog,
    mission: Mission,
    terrain=None,
    section_m: float = 12.0,
    seed: int = 0,
    start_m: float | None = None,
) -> DriveResult:
    """Drive `design` over a section of its mission route in MuJoCo.

    terrain: a terrain.Terrain (route; the section starts at `start_m`, default the
    hardest window), a ready `Section`, or None (generate the mission route with `seed`).
    """
    from rover_sim.geometry.layout import layout
    from rover_sim.sim.physics import design_params, rock_limit_m
    from rover_sim.sim.simulator import ROCK_BLOCK_COUNT
    from rover_sim.sim.terrain import generate_terrain

    if not isinstance(terrain, Section):
        terrain = terrain if terrain is not None else generate_terrain(mission.terrain, seed)
        geo = layout(design, cat)
        if start_m is None:
            start_m = hardest_start(terrain, section_m)
        sec = route_section(terrain, start_m, section_m, geo.track_width_m, seed)
        lim = float(rock_limit_m(design_params([design], cat, mission), mission)[0])
        sec = planner_rocks(sec, lim, ROCK_BLOCK_COUNT)
    else:
        sec = terrain
    built = build_model(design, cat, mission, sec, visual=False)
    res = drive_built(built, design.hash, mission.id)
    return res


__all__ = [
    "Section",
    "flat_section",
    "route_section",
    "hardest_start",
    "build_model",
    "write_mjcf_bundle",
    "DriveResult",
    "drive_built",
    "drive_route",
    "ground_height",
    "planner_rocks",
]
