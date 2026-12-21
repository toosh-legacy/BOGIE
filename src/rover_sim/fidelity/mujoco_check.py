"""High-fidelity rigid-body cross-check of the analytic mobility model (MuJoCo).

`build_mjcf` turns `layout(design, cat)` into a MuJoCo model: a chassis box
carrying the rest of the mass (placed so the total CoM equals the layout CoM),
cylindrical wheels on hinge joints driven by torque-limited velocity actuators
(limit = motor stall torque), and either a rocker-bogie (passive rocker pivots
linked by a differential, plus bogie pivots) or per-wheel spring-dampers.

Three experiments compare against the closed-form model in `physics.py`:

* `max_step_height`   - bisection on a full-width rectangular step  vs `rock_limit_m`
* `tip_side_slope_deg` - quasi-static gravity roll sweep until the uphill wheels unload
                         vs `critical_side_slope_deg`
* `max_ramp_deg`      - bisection on slope (gravity pitched) with forward-progress test
                         vs traction/torque-limited `max_climbable_slope_deg` (report only)

Simplifications (deliberate, documented): rocker/bogie links do not collide
(only wheels and the chassis box touch terrain); terrain is rigid (no sinkage,
no rolling resistance); ramps and side slopes are modelled by rotating gravity,
which is exact for a uniform infinite slope.

Requires the optional dependency `mujoco` (`pip install mujoco`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from rover_sim.catalog.compat import resolve
from rover_sim.catalog.design import Design
from rover_sim.catalog.parts import Catalog
from rover_sim.geometry.layout import RoverGeometry, layout

TIMESTEP = 0.002
DRIVE_OMEGA = 1.5  # rad/s wheel speed command (low speed; v = omega * r)
KV_LAG_FRAC = 0.5  # velocity servo reaches stall torque at this fractional speed error
SETTLE_S = 0.8
TIP_SWEEP_DEG_PER_S = 5.0
TIP_UNLOAD_FRAC = 0.02  # uphill wheels carry < 2 % of weight -> tipping
RAMP_DRIVE_S = 5.0
RAMP_PROGRESS_FRAC = 0.3  # must achieve >= 30 % of commanded distance
SUSP_STATIC_DEFLECTION_M = 0.03  # independent suspension spring sag
TERRAIN_MU = 0.01  # wheels win the friction combine via geom priority

# collision groups: rover touches terrain only
_ROVER = 'contype="2" conaffinity="1"'
_TERRAIN = 'contype="1" conaffinity="2"'


def _f(*v: float) -> str:
    return " ".join(f"{x:.6g}" for x in v)


def _gravity_vec(g: float, terrain: dict) -> tuple[float, float, float]:
    kind = terrain.get("kind", "flat")
    if kind == "ramp":  # uphill is +x
        a = math.radians(terrain.get("slope_deg", 0.0))
        return (-g * math.sin(a), 0.0, -g * math.cos(a))
    if kind == "tilt":  # downhill is -y (right side), uphill wheels are +y
        a = math.radians(terrain.get("tilt_deg", 0.0))
        return (0.0, -g * math.sin(a), -g * math.cos(a))
    return (0.0, 0.0, -g)


def step_x(geo: RoverGeometry) -> float:
    """x of the step's vertical face: just ahead of the front wheel."""
    return geo.wheelbase_m / 2 + geo.wheel_radius_m + 0.05 * geo.wheel_radius_m + 0.005


def _box_inertia(m: float, a: float, b: float, c: float) -> tuple[float, float, float]:
    return (m * (b * b + c * c) / 12, m * (a * a + c * c) / 12, m * (a * a + b * b) / 12)


def build_mjcf(
    design: Design, cat: Catalog, gravity: float, terrain: dict | None = None, wheel_mu: float | None = None
) -> str:
    """MJCF XML for the design on the given terrain.

    terrain: {"kind": "flat"} | {"kind": "ramp", "slope_deg": a} |
             {"kind": "step", "height_m": h} | {"kind": "tilt", "tilt_deg": a}
    """
    terrain = terrain or {"kind": "flat"}
    geo = layout(design, cat)
    parts = resolve(cat, design.parts)
    wh, mo, su = parts["wheel"], parts["motor"], parts["suspension"]
    mu = float(wheel_mu if wheel_mu is not None else wh.grip)
    stall = float(mo.stall_torque_nm)
    r, w = geo.wheel_radius_m, geo.wheel_width_m
    tw, clr = geo.track_width_m, geo.clearance_m
    L, W, H = geo.body_length_m, geo.body_width_m, geo.body_height_m
    xs = list(geo.wheel_x)
    k = len(xs)
    m_wheel = float(wh.mass_kg + mo.mass_kg)
    m_susp = float(su.mass_kg)
    M = geo.total_mass_kg
    rocker_bogie = geo.suspension_kind == "rocker_bogie"
    kv = stall / (KV_LAG_FRAC * DRIVE_OMEGA)  # saturates at stall when this far behind command

    # pivot heights (rocker at belly level, at least above wheel centres)
    z_rock = max(clr, 1.2 * r)
    z_bog = 0.5 * (r + z_rock)

    # mass bookkeeping: links get suspension mass, chassis gets the rest at the
    # position that makes the total CoM equal the layout CoM
    links: list[tuple[float, float, float, float]] = []  # (m, x, y, z) world
    wheel_items = [(m_wheel, x, s * tw / 2, r) for x in xs for s in (1, -1)]
    if rocker_bogie:
        for s in (1, -1):
            links.append((0.5 * m_susp, 0.0, s * tw / 2, z_rock))
    else:
        links = [(0.5 * m_susp / geo.wheel_count + 1e-3, x, s * tw / 2, r) for x in xs for s in (1, -1)]
    m_ch = M - sum(i[0] for i in wheel_items) - sum(i[0] for i in links)
    com = np.array(geo.com) * M
    for m_, x_, y_, z_ in wheel_items + links:
        com -= m_ * np.array([x_, y_, z_])
    ch_com = com / m_ch
    ch_h = max(H, 2 * abs(ch_com[2] - (clr + H / 2)) + H)
    ixx, iyy, izz = _box_inertia(m_ch, L, W, ch_h)

    def wheel_body(name: str, pos: tuple[float, float, float]) -> str:
        wi = (m_wheel * (3 * r * r + w * w) / 12, m_wheel * r * r / 2, m_wheel * (3 * r * r + w * w) / 12)
        return (
            f'<body name="{name}" pos="{_f(*pos)}">'
            f'<joint name="{name}_spin" type="hinge" axis="0 1 0" damping="0.0"/>'
            f'<inertial pos="0 0 0" mass="{m_wheel:.6g}" diaginertia="{_f(*wi)}"/>'
            f'<geom name="{name}_geom" type="cylinder" size="{_f(r, w / 2)}" zaxis="0 1 0" '
            f'friction="{_f(mu, 0.005, 0.0001)}" priority="1" condim="3" {_ROVER}/>'
            f"</body>"
        )

    wheel_names: list[str] = []
    body_xml: list[str] = []
    equality: list[str] = []
    if rocker_bogie:
        # groups of wheel indices hanging off each rocker end
        if k == 2:
            groups = [[0], [1]]
        elif k == 3:
            groups = [[0], [1, 2]]
        else:
            h = k // 2
            groups = [list(range(h)), list(range(h, k))]
        for s, side in ((1, "L"), (-1, "R")):
            y = s * tw / 2
            inner: list[str] = []
            for gi, grp in enumerate(groups):
                if len(grp) == 1:
                    i = grp[0]
                    nm = f"w{i}{side}"
                    wheel_names.append(nm)
                    inner.append(wheel_body(nm, (xs[i], 0.0, r - z_rock)))
                else:
                    bx = float(np.mean([xs[i] for i in grp]))
                    bn = f"bogie{gi}{side}"
                    wb_xml = []
                    for i in grp:
                        nm = f"w{i}{side}"
                        wheel_names.append(nm)
                        wb_xml.append(wheel_body(nm, (xs[i] - bx, 0.0, r - z_bog)))
                    inner.append(
                        f'<body name="{bn}" pos="{_f(bx, 0.0, z_bog - z_rock)}">'
                        f'<joint name="{bn}_pivot" type="hinge" axis="0 1 0" damping="{0.01 * M:.6g}"/>'
                        f'<inertial pos="0 0 0" mass="{1e-3:.6g}" diaginertia="{_f(*([1e-3 * M * r * r] * 3))}"/>'
                        f'<geom type="capsule" fromto="{_f(xs[grp[0]] - bx, 0, r - z_bog, xs[grp[-1]] - bx, 0, r - z_bog)}" '
                        f'size="{0.1 * r:.6g}" contype="0" conaffinity="0" mass="0" rgba=".6 .6 .6 1"/>'
                        + "".join(wb_xml)
                        + "</body>"
                    )
            body_xml.append(
                f'<body name="rocker{side}" pos="{_f(0.0, y, z_rock)}">'
                f'<joint name="rocker{side}_pivot" type="hinge" axis="0 1 0" damping="{0.01 * M:.6g}"/>'
                f'<inertial pos="0 0 0" mass="{0.5 * m_susp:.6g}" diaginertia="{_f(*([0.05 * m_susp * tw * tw] * 3))}"/>'
                f'<geom type="capsule" fromto="{_f(xs[0], 0, r - z_rock, 0, 0, 0)}" size="{0.1 * r:.6g}" '
                f'contype="0" conaffinity="0" mass="0" rgba=".6 .6 .6 1"/>' + "".join(inner) + "</body>"
            )
        # differential: left rocker angle = - right rocker angle
        equality.append('<joint joint1="rockerL_pivot" joint2="rockerR_pivot" polycoef="0 -1 0 0 0"/>')
    else:
        n = geo.wheel_count
        kspring = M * gravity / n / SUSP_STATIC_DEFLECTION_M
        cdamp = 2 * 0.7 * math.sqrt(kspring * M / n)
        preload = -(M - n * m_wheel) * gravity / n / kspring
        for s, side in ((1, "L"), (-1, "R")):
            for i, x in enumerate(xs):
                nm = f"w{i}{side}"
                wheel_names.append(nm)
                body_xml.append(
                    f'<body name="strut{i}{side}" pos="{_f(x, s * tw / 2, r)}">'
                    f'<joint name="strut{i}{side}_slide" type="slide" axis="0 0 1" stiffness="{kspring:.6g}" '
                    f'springref="{preload:.6g}" damping="{cdamp:.6g}" limited="true" range="{_f(-2 * r, 2 * r)}"/>'
                    f'<inertial pos="0 0 0" mass="{0.5 * m_susp / n + 1e-3:.6g}" diaginertia="{_f(*([1e-4 * M * r * r] * 3))}"/>'
                    + wheel_body(nm, (0.0, 0.0, 0.0))
                    + "</body>"
                )

    actuators = "".join(
        f'<velocity name="{nm}_motor" joint="{nm}_spin" kv="{kv:.6g}" forcelimited="true" '
        f'forcerange="{_f(-stall, stall)}"/>'
        for nm in wheel_names
    )
    terrain_xml = (
        f'<geom name="ground" type="plane" size="50 50 0.1" friction="{_f(TERRAIN_MU, 0.005, 0.0001)}" {_TERRAIN}/>'
    )
    if terrain.get("kind") == "step":
        h = float(terrain["height_m"])
        if h > 0:
            x0 = step_x(geo)
            terrain_xml += (
                f'<geom name="step" type="box" pos="{_f(x0 + 10, 0, h / 2)}" size="{_f(10, 10, h / 2)}" '
                f'friction="{_f(TERRAIN_MU, 0.005, 0.0001)}" {_TERRAIN}/>'
            )
            # rounded top edge: a box corner gives a face (horizontal) normal in
            # convex collision, which turns every step into a wall; a thin
            # capsule along the edge gives the physical radial normal
            rc = min(0.1 * h, 0.05 * r)
            terrain_xml += (
                f'<geom name="step_edge" type="capsule" fromto="{_f(x0 + rc, -10, h - rc, x0 + rc, 10, h - rc)}" '
                f'size="{rc:.6g}" friction="{_f(TERRAIN_MU, 0.005, 0.0001)}" {_TERRAIN}/>'
            )
    if terrain.get("kind") == "rock" and float(terrain["height_m"]) > 0:
        # one half-buried ellipsoid rock under the left wheel line: what a rover
        # actually meets (a full-width step is the much harsher worst case)
        h = float(terrain["height_m"])
        x0 = step_x(geo) + 1.2 * h
        y = geo.track_width_m / 2
        terrain_xml += (
            f'<geom name="rock" type="ellipsoid" pos="{_f(x0, y, 0)}" size="{_f(1.2 * h, max(1.5 * geo.wheel_width_m, h), h)}" '
            f'friction="{_f(TERRAIN_MU, 0.005, 0.0001)}" {_TERRAIN}/>'
        )
    gvec = _gravity_vec(gravity, terrain)
    z0 = 0.002 * r
    return f"""<mujoco model="rover-{geo.design_hash[:8]}">
<compiler angle="radian" autolimits="true"/>
<option timestep="{TIMESTEP}" gravity="{_f(*gvec)}" integrator="implicitfast" cone="elliptic" impratio="10"/>
<worldbody>
{terrain_xml}
<body name="chassis" pos="0 0 {z0:.6g}">
<freejoint name="root"/>
<inertial pos="{_f(*ch_com)}" mass="{m_ch:.6g}" diaginertia="{_f(ixx, iyy, izz)}"/>
<geom name="chassis_geom" type="box" pos="{_f(0, 0, clr + H / 2)}" size="{_f(L / 2, W / 2, H / 2)}" mass="0"
 friction="0.5 0.005 0.0001" {_ROVER} rgba=".8 .7 .5 1"/>
{"".join(body_xml)}
</body>
</worldbody>
<equality>{"".join(equality)}</equality>
<actuator>{actuators}</actuator>
</mujoco>"""


# ----------------------------------------------------------------------------- sim helpers


@dataclass
class _Sim:
    model: object
    data: object
    geo: RoverGeometry
    wheel_geoms: dict[str, int]  # name -> geom id
    weight: float


def _make(design: Design, cat: Catalog, g: float, terrain: dict | None = None, wheel_mu: float | None = None) -> _Sim:
    import mujoco

    xml = build_mjcf(design, cat, g, terrain, wheel_mu)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    geo = layout(design, cat)
    wg = {}
    for i in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
        if nm and nm.endswith("_geom") and nm.startswith("w"):
            wg[nm[:-5]] = i
    mujoco.mj_forward(m, d)
    return _Sim(m, d, geo, wg, geo.total_mass_kg * g)


def _run(sim: _Sim, seconds: float, ctrl: float = 0.0, cb=None, every: int = 10) -> bool:
    import mujoco

    n = int(round(seconds / TIMESTEP))
    sim.data.ctrl[:] = ctrl
    for i in range(n):
        mujoco.mj_step(sim.model, sim.data)
        if cb is not None and i % every == 0 and cb(sim):
            return True
    return False


def chassis_up_z(sim: _Sim) -> float:
    """z component of the chassis up-axis in world frame (1 = level)."""
    return float(sim.data.xmat[1].reshape(3, 3)[2, 2])


def chassis_pos(sim: _Sim) -> np.ndarray:
    """World position of the chassis body."""
    return np.array(sim.data.xpos[1])


def wheel_normal_forces(sim: _Sim) -> dict[str, float]:
    """Contact normal force per wheel in N, summed over that wheel's active contacts."""
    import mujoco

    inv = {v: k for k, v in sim.wheel_geoms.items()}
    out = {k: 0.0 for k in sim.wheel_geoms}
    f6 = np.zeros(6)
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        for gid in (c.geom1, c.geom2):
            if gid in inv:
                mujoco.mj_contactForce(sim.model, sim.data, i, f6)
                out[inv[gid]] += abs(f6[0])
    return out


def drive_flat(design: Design, cat: Catalog, g: float, seconds: float = 4.0) -> dict:
    """Settle and drive on flat ground; returns progress and attitude."""
    sim = _make(design, cat, g)
    _run(sim, SETTLE_S)
    x0 = chassis_pos(sim)[0]
    _run(sim, seconds, DRIVE_OMEGA)
    return {
        "progress_m": float(chassis_pos(sim)[0] - x0),
        "commanded_m": DRIVE_OMEGA * sim.geo.wheel_radius_m * seconds,
        "up_z": chassis_up_z(sim),
    }


# ----------------------------------------------------------------------------- experiments


def climbs_step(design: Design, cat: Catalog, g: float, h: float, wheel_mu: float | None = None) -> bool:
    """True when the rover drives its rear wheel over a full-width step of height ``h``."""
    sim = _make(design, cat, g, {"kind": "step", "height_m": h}, wheel_mu)
    geo = sim.geo
    r = geo.wheel_radius_m
    x0 = step_x(geo)
    _run(sim, SETTLE_S)
    dist = x0 + geo.wheelbase_m / 2 + r  # rear wheel centre must pass the face
    t_nom = dist / (DRIVE_OMEGA * r)
    wheel_bodies = [sim.model.body(f"{nm}").id for nm in sim.wheel_geoms]

    def done(s: _Sim) -> bool:
        if chassis_up_z(s) < 0.5:
            return True  # flipped: stop early (failure)
        return bool(min(s.data.xpos[b][0] for b in wheel_bodies) > x0 + 0.5 * r)

    _run(sim, 3.0 * t_nom + 2.0, DRIVE_OMEGA, done)
    zs = [sim.data.xpos[b][2] for b in wheel_bodies]
    xs = [sim.data.xpos[b][0] for b in wheel_bodies]
    return bool(chassis_up_z(sim) > 0.7 and min(xs) > x0 + 0.5 * r and min(zs) > h + 0.5 * r)


def climbs_rock(design: Design, cat: Catalog, g: float, h: float, wheel_mu: float | None = None) -> bool:
    """Drive over a single rock of height h under the left wheels; pass = upright and past it."""
    sim = _make(design, cat, g, {"kind": "rock", "height_m": h}, wheel_mu)
    geo = sim.geo
    r = geo.wheel_radius_m
    x_rock = step_x(geo) + 2.4 * h
    wheel_bodies = [sim.model.body(f"{nm}").id for nm in sim.wheel_geoms]
    _run(sim, SETTLE_S)
    dist = x_rock + geo.wheelbase_m / 2 + r
    t_nom = dist / (DRIVE_OMEGA * r)

    def done(s: _Sim) -> bool:
        return chassis_up_z(s) < 0.5 or bool(min(s.data.xpos[b][0] for b in wheel_bodies) > x_rock + r)

    _run(sim, 3.0 * t_nom + 2.0, DRIVE_OMEGA, done)
    xs = [sim.data.xpos[b][0] for b in wheel_bodies]
    return bool(chassis_up_z(sim) > 0.7 and min(xs) > x_rock + r)


def max_step_height(design: Design, cat: Catalog, g: float, n_iter: int = 7, wheel_mu: float | None = None) -> float:
    """Largest full-width rectangular step climbed at low speed (bisection, m)."""
    geo = layout(design, cat)
    lo, hi = 0.0, 2.5 * geo.wheel_diameter_m
    if climbs_step(design, cat, g, hi, wheel_mu):
        return hi
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if climbs_step(design, cat, g, mid, wheel_mu):
            lo = mid
        else:
            hi = mid
    return lo


def tip_side_slope_deg(design: Design, cat: Catalog, g: float, max_deg: float = 80.0) -> float:
    """Quasi-static roll sweep (gravity rotated about x, wheels braked, high
    friction so the rover tips before it slides). Returns the tilt at which the
    uphill wheels carry < TIP_UNLOAD_FRAC of the weight."""
    import mujoco

    sim = _make(design, cat, g, {"kind": "tilt", "tilt_deg": 0.0}, wheel_mu=5.0)
    _run(sim, SETTLE_S)
    uphill = [k for k in sim.wheel_geoms if k.endswith("L")]
    n = int(max_deg / TIP_SWEEP_DEG_PER_S / TIMESTEP)
    sim.data.ctrl[:] = 0.0
    for i in range(n):
        a = math.radians(i * TIMESTEP * TIP_SWEEP_DEG_PER_S)
        sim.model.opt.gravity[:] = (0.0, -g * math.sin(a), -g * math.cos(a))
        mujoco.mj_step(sim.model, sim.data)
        if i % 10 == 0:
            f = wheel_normal_forces(sim)
            if sum(f[k] for k in uphill) < TIP_UNLOAD_FRAC * sim.weight:
                return math.degrees(a)
    return max_deg


def climbs_ramp(design: Design, cat: Catalog, g: float, slope_deg: float, mu: float | None = None) -> bool:
    """True when the rover makes forward progress up a ramp of ``slope_deg`` with friction ``mu``."""
    sim = _make(design, cat, g, {"kind": "ramp", "slope_deg": slope_deg}, wheel_mu=mu)
    # settle with brakes on, then drive
    _run(sim, 0.3)
    x0 = chassis_pos(sim)[0]
    _run(sim, RAMP_DRIVE_S, DRIVE_OMEGA)
    prog = chassis_pos(sim)[0] - x0
    return bool(
        prog > RAMP_PROGRESS_FRAC * DRIVE_OMEGA * sim.geo.wheel_radius_m * RAMP_DRIVE_S and chassis_up_z(sim) > 0.7
    )


def max_ramp_deg(design: Design, cat: Catalog, g: float, mu: float | None = None, n_iter: int = 7) -> float:
    """Steepest uniform slope with forward progress > threshold (bisection, deg)."""
    lo, hi = 0.0, 60.0
    if climbs_ramp(design, cat, g, hi, mu):
        return hi
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if climbs_ramp(design, cat, g, mid, mu):
            lo = mid
        else:
            hi = mid
    return lo
