"""Drive one rover over a route section in MuJoCo, print the result, and (optionally)
render a GIF with MuJoCo's offscreen renderer.

    python scripts/physics/mujoco_drive_demo.py [rover_id] [mission_id] [--gif] [--bundle]

--gif     writes docs/img/mujoco_drive.gif (needs an OpenGL context; skipped with a
          message if the renderer cannot start, e.g. on a display-less server)
--bundle  writes runs/mujoco_bundle/<rover>/rover.xml + meshes/*.obj, openable in
          MuJoCo's `simulate` viewer (python -m mujoco.viewer --mjcf=...)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rover_sim.catalog.design import from_rover  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.catalog.parts import load_catalog  # noqa: E402
from rover_sim.fidelity import mujoco_rover as mr  # noqa: E402
from rover_sim.geometry.layout import layout  # noqa: E402
from rover_sim.sim.physics import design_params, rock_limit_m  # noqa: E402
from rover_sim.sim.simulator import ROCK_BLOCK_COUNT  # noqa: E402
from rover_sim.sim.terrain import generate_terrain  # noqa: E402

SECTION_M = 12.0


def render_gif(built: mr.BuiltModel, path: Path, fps: int = 4, width: int = 360, height: int = 225) -> bool:
    import mujoco
    import numpy as np

    try:
        renderer = mujoco.Renderer(built.model, height, width)
    except Exception as e:  # no GL context available
        print(f"renderer unavailable ({e}); skipping GIF")
        return False
    from PIL import Image

    m = built.model
    d = mujoco.MjData(m)
    ch = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    v = built.mu["drive_speed_mps"]
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = float(min(max(26 * built.wheel_radius_m, 1.5), 8.0)), -22.0, 125.0
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 1  # show terrain (group 3) and visual meshes (group 1)
    frames = []
    every = int(round(1 / (fps * mr.TIMESTEP)))
    for _ in range(int(mr.SETTLE_S / mr.TIMESTEP)):
        mujoco.mj_step(m, d)
    d.ctrl[:] = v / built.wheel_radius_m
    t_end = min(built.section.length_m / v + 2.0, 40.0)
    for i in range(int(t_end / mr.TIMESTEP)):
        mujoco.mj_step(m, d)
        if i % every == 0:
            cam.lookat[:] = d.xpos[ch]
            renderer.update_scene(d, cam, opt)
            frames.append(Image.fromarray(np.array(renderer.render())))
        if d.xpos[ch][0] > built.section.length_m:
            break
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [f.quantize(colors=64) for f in frames]  # keep the file small
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps / 3), loop=0, optimize=True)
    print(f"wrote {path} ({len(frames)} frames)")
    return True


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    rid = args[0] if args else "curiosity"
    mid = args[1] if len(args) > 1 else "mars_rocky_v1"
    try:
        cat = load_catalog()
    except FileNotFoundError:
        cat = load_catalog("v1")
    mission = load_mission(mid)
    d = from_rover(cat, rid)
    terrain = generate_terrain(mission.terrain, 0)
    st = mr.hardest_start(terrain, SECTION_M, "rock")
    sec = mr.route_section(terrain, st, SECTION_M, layout(d, cat).track_width_m, 0)
    sec = mr.planner_rocks(sec, float(rock_limit_m(design_params([d], cat, mission), mission)[0]), ROCK_BLOCK_COUNT)
    print("section:", json.dumps(sec.summary()))
    built = mr.build_model(d, cat, mission, sec, visual=True)
    res = mr.drive_built(built, d.hash, mission.id)
    print(json.dumps(res.to_json(), indent=2))
    if "--bundle" in sys.argv:
        print("bundle:", mr.write_mjcf_bundle(d, cat, mission, ROOT / "runs" / "mujoco_bundle" / rid, sec))
    if "--gif" in sys.argv:
        render_gif(built, ROOT / "docs" / "img" / "mujoco_drive.gif")


if __name__ == "__main__":
    main()
