"""Record a MuJoCo route drive frame by frame, for animated playback (Design Studio).

`fidelity.mujoco_rover.drive_built` drives a CAD rover over a route section and reports the
outcome. This module runs the same controller and stop rules on the same compiled model, but
also samples the rover's state at a fixed frame rate:

    chassis pose      world position (m) and orientation quaternion (w, x, y, z)
    linkage angles    rocker / bogie hinge angles (rad), or strut travel (m) on independent suspension
    wheel spin        wheel hinge angles (rad)

plus a body *rig* (each articulated body's parent and offset), so a viewer can rebuild the
linkage and pose it from the frames. Frames are in section-local coordinates: x forward from
the section start, y left, z up (the frame `mujoco_rover.Section` uses).

The recording loop re-implements `drive_built`'s loop rather than calling it (that function
returns only the summary); the thresholds come from `mujoco_rover` so the verdicts agree.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from rover_sim.catalog.design import Design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import Catalog
from rover_sim.fidelity import mujoco_rover as mr

FRAME_DT_S = 0.1  # sim seconds between recorded frames (viewer interpolates between them)
TERRAIN_DX_M = 0.5  # exported elevation grid spacing along x
TERRAIN_DY_M = 0.75  # exported elevation grid spacing across the route
VIEW_HALF_M = 12.0  # exported grid half-width; the MuJoCo heightfield (the corridor) is narrower


@dataclass
class Trajectory:
    """A recorded drive: rig, frames, the terrain patch it ran on and the drive verdict."""

    rig: list[dict]  # [{name, parent, pos: [x, y, z] relative to parent, joint: hinge|slide|free|none}]
    joints: list[str]  # names of the per-frame joint columns, in order
    t: list[float]  # frame times, s since the drive started (after settling)
    pose: list[list[float]]  # per frame: x, y, z, qw, qx, qy, qz
    q: list[list[float]]  # per frame: one value per name in `joints`
    terrain: dict  # {x0, dx, nx, y0, dy, ny, corridor_half_m, z_mm: row-major (nx, ny), rocks: [[x, y, h], ...]}
    result: dict  # DriveResult.to_json()
    wheel_radius_m: float
    wheel_width_m: float
    section: dict = field(default_factory=dict)

    def to_json(self, decimals: int = 3) -> dict:
        """JSON-ready dict with floats rounded to `decimals` (3 = millimetres / milliradians)."""

        def rnd(rows):
            return [[round(float(v), decimals) for v in row] for row in rows]

        out = asdict(self)
        out["t"] = [round(v, 2) for v in self.t]
        out["pose"] = [
            [round(float(v), decimals) for v in p[:3]] + [round(float(v), 4) for v in p[3:]] for p in self.pose
        ]
        out["q"] = rnd(self.q)
        return out


def _rig(built: mr.BuiltModel) -> tuple[list[dict], list[str], list[int]]:
    """Body tree of the articulated rover and the qpos address of every non-free joint."""
    import mujoco

    m = built.model
    rig, names, adr = [], [], []
    for b in range(1, m.nbody):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        parent = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_parentid[b])) if m.body_parentid[b] else None
        kind = "none"
        if m.body_jntnum[b]:
            j = int(m.body_jntadr[b])
            kind = {0: "free", 2: "slide", 3: "hinge"}.get(int(m.jnt_type[j]), "other")
            if kind in ("slide", "hinge"):
                names.append(name)
                adr.append(int(m.jnt_qposadr[j]))
        pos = [0.0, 0.0, 0.0] if kind == "free" else [round(float(v), 4) for v in m.body_pos[b]]
        rig.append({"name": name, "parent": parent, "pos": pos, "joint": kind})
    return rig, names, adr


def terrain_patch(
    sec: mr.Section,
    corridor_half_m: float,
    view_half_m: float = VIEW_HALF_M,
    dx: float = TERRAIN_DX_M,
    dy: float = TERRAIN_DY_M,
) -> dict:
    """Elevation grid of a section, heights in integer mm.

    The grid spans +/- `view_half_m` across the route using the section's own surface model
    (centre-line profile plus side slope); MuJoCo collides only within +/- `corridor_half_m`."""
    half_width_m = max(view_half_m, corridor_half_m)
    x0, x1 = -mr.LEAD_M, sec.length_m + mr.TAIL_M
    nx = int(math.floor((x1 - x0) / dx)) + 1
    xs = x0 + dx * np.arange(nx)
    ny = int(round(2 * half_width_m / dy)) + 1
    ys = np.linspace(-half_width_m, half_width_m, ny)
    Z = sec.height(xs[:, None], ys[None, :])  # (nx, ny)
    return {
        "x0": round(x0, 3),
        "dx": dx,
        "nx": nx,
        "y0": round(-half_width_m, 3),
        "dy": round(float(ys[1] - ys[0]), 4),
        "ny": ny,
        "corridor_half_m": round(corridor_half_m, 3),
        "z_mm": np.round(Z * 1000).astype(int).ravel().tolist(),
        "rocks": [[round(x, 2), round(y, 2), round(h, 3)] for x, y, h, _ in sec.rocks],
    }


def record_built(
    built: mr.BuiltModel, design_hash: str = "", mission_id: str = "", frame_dt: float = FRAME_DT_S
) -> tuple[mr.DriveResult, list[float], list[list[float]], list[list[float]], list[dict], list[str]]:
    """Drive a built model like `drive_built` and sample frames every `frame_dt` sim seconds."""
    import mujoco

    t_wall = time.perf_counter()
    m, sec = built.model, built.section
    d = mujoco.MjData(m)
    v = built.mu["drive_speed_mps"]
    omega = v / built.wheel_radius_m
    wheel_ids = {gid: j for j, gid in enumerate(built.wheel_geoms.values())}
    n_w = len(wheel_ids)
    chassis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    rig, jnames, jadr = _rig(built)
    every = max(1, int(round(frame_dt / mr.TIMESTEP)))

    d.ctrl[:] = 0.0
    for _ in range(int(mr.SETTLE_S / mr.TIMESTEP)):
        mujoco.mj_step(m, d)
    x0 = float(d.xpos[chassis][0])
    ts, poses, qs = [], [], []

    def snap(step: int) -> None:
        ts.append(step * mr.TIMESTEP)
        poses.append([*d.qpos[0:3].tolist(), *d.qpos[3:7].tolist()])
        qs.append([float(d.qpos[a]) for a in jadr])

    snap(0)
    d.ctrl[:] = omega
    n_steps = int((mr.TIME_FACTOR * sec.length_m / v + 5.0) / mr.TIMESTEP)
    win = max(1, int(mr.STUCK_WINDOW_S / (mr.CHECK_EVERY * mr.TIMESTEP)))
    hist: list[float] = []
    loads = np.zeros(n_w)
    min_share, max_roll, max_pitch, work = 1.0, 0.0, 0.0, 0.0
    completed = stuck = tipped = belly = False
    step = 0
    for step in range(1, n_steps + 1):
        mujoco.mj_step(m, d)
        pw = d.actuator_force * d.actuator_velocity
        work += float(pw[pw > 0].sum()) * mr.TIMESTEP
        if step % every == 0:
            snap(step)
        if step % mr.CHECK_EVERY:
            continue
        x = float(d.xpos[chassis][0]) - x0
        roll, pitch, upz = mr._attitude(d.xmat[chassis])
        max_roll, max_pitch = max(max_roll, abs(roll)), max(max_pitch, abs(pitch))
        f, belly = mr._wheel_loads(m, d, wheel_ids, n_w, built.belly_geoms, built.terrain_geoms)
        if f.sum() > 0:
            loads += f
            min_share = min(min_share, float(f.min() / f.sum()))
        hist.append(x)
        if upz < mr.TIP_UP_Z:
            tipped = True
            break
        if x >= sec.length_m:
            completed = True
            break
        if (
            len(hist) > win
            and hist[-1] - hist[-1 - win] < mr.STUCK_PROGRESS_FRAC * v * win * mr.CHECK_EVERY * mr.TIMESTEP
        ):
            stuck = True
            break
    if step % every:
        snap(step)
    dist = float(d.xpos[chassis][0]) - x0
    shares = loads / loads.sum() if loads.sum() > 0 else np.full(n_w, 1.0 / n_w)
    e_j = work / mr.DRIVE_EFFICIENCY
    res = mr.DriveResult(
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
        round(step * mr.TIMESTEP, 3),
        round(time.perf_counter() - t_wall, 3),
        len(sec.rocks),
        round(v, 4),
        built.mu,
    )
    return res, ts, poses, qs, rig, jnames


def window_section(
    design: Design, cat: Catalog, mission: Mission, terrain, start_m: float, length_m: float, seed: int = 0
):
    """The route section `drive_route` would build for this design, with planner-avoided rocks removed."""
    from rover_sim.geometry.layout import layout
    from rover_sim.sim.physics import design_params, rock_limit_m
    from rover_sim.sim.simulator import ROCK_BLOCK_COUNT

    geo = layout(design, cat)
    sec = mr.route_section(terrain, start_m, length_m, geo.track_width_m, seed)
    lim = float(rock_limit_m(design_params([design], cat, mission), mission)[0])
    return mr.planner_rocks(sec, lim, ROCK_BLOCK_COUNT), geo


def record_drive(
    design: Design,
    cat: Catalog,
    mission: Mission,
    terrain=None,
    start_m: float | None = None,
    length_m: float = 40.0,
    seed: int = 0,
    frame_dt: float = FRAME_DT_S,
) -> Trajectory:
    """Drive `design` over `length_m` of its mission route in MuJoCo and record the trajectory.

    terrain: a `sim.terrain.Terrain` (default: the mission route for `seed`). start_m defaults
    to the route's hardest window of that length (design-independent, so every design in a
    comparison drives the same stretch)."""
    from rover_sim.sim.terrain import generate_terrain

    terrain = terrain if terrain is not None else generate_terrain(mission.terrain, seed)
    if start_m is None:
        start_m = mr.hardest_start(terrain, length_m)
    sec, geo = window_section(design, cat, mission, terrain, start_m, length_m, seed)
    built = mr.build_model(design, cat, mission, sec, visual=False)
    res, ts, poses, qs, rig, jnames = record_built(built, design.hash, mission.id, frame_dt)
    half = max(3.0, geo.track_width_m + 2.0)  # the MuJoCo heightfield's half-width
    return Trajectory(
        rig=rig,
        joints=jnames,
        t=ts,
        pose=poses,
        q=qs,
        terrain=terrain_patch(sec, half),
        result=res.to_json(),
        wheel_radius_m=float(geo.wheel_radius_m),
        wheel_width_m=float(geo.wheel_width_m),
        section=sec.summary(),
    )


__all__ = ["Trajectory", "record_drive", "record_built", "terrain_patch", "window_section", "FRAME_DT_S"]
