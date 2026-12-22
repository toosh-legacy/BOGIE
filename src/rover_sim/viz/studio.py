"""Design Studio data: iteration sequences plus recorded MuJoCo drives, as JSON for the web app.

Used by `scripts/web/export_studio.py` (precomputed replays in web/public/data/studio/) and by
`rover-sim serve` (live sequences streamed step by step). One scenario is a mission, a starting
design and the steps `search.iterate.iter_steps` takes from it; each step can carry a MuJoCo
trajectory over the same window of the route (the route's hardest `window_m` stretch), so the
designs are compared on identical ground.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from concurrent.futures import Executor, Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict

import numpy as np

from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import Catalog
from rover_sim.paths import WEB_DIR
from rover_sim.search.iterate import SCENARIOS, IterationStep, StudioModels, iter_steps, start_design
from rover_sim.sim.terrain import Terrain, generate_terrain

CAD_WEB_DIR = WEB_DIR / "public" / "data" / "cad"  # GLBs exported by scripts/web/export_web.py
WINDOW_M = 40.0  # length of the MuJoCo drive window
FRAME_DT_S = 0.2  # recorded frame spacing for exports (the viewer interpolates)
ROUTE_POINTS = 600  # max points in the exported route profile


def route_payload(terrain: Terrain, start_m: float, window_m: float) -> dict:
    """The whole route's centre-line profile (decimated), its hazards and the drive window."""
    S, seg = terrain.n_segments, terrain.segment_m
    x = np.arange(S + 1) * seg
    idx = np.unique(np.linspace(0, S, min(S + 1, ROUTE_POINTS)).round().astype(int))
    rock = terrain.max_rock_per_segment()
    return {
        "segment_m": seg,
        "length_m": float(S * seg),
        "x_m": [round(float(v), 1) for v in x[idx]],
        "elevation_m": [round(float(v), 2) for v in terrain.elevation_m[idx]],
        "window": {"start_m": round(float(start_m), 1), "length_m": window_m},
        "real_route": terrain.route_id is not None,
        "route_id": terrain.route_id,
        "max_rock_m": round(float(rock.max(initial=0.0)), 3),
        "max_slope_deg": round(float(np.abs(terrain.slope_deg).max(initial=0.0)), 1),
    }


def geometry_payload(design, cat: Catalog) -> dict:
    """`geometry.layout` of a design, rounded, in the shape the web app's `Geometry` type expects."""
    from rover_sim.geometry.layout import layout

    g = layout(design, cat)
    out = asdict(g)
    out.pop("mass_items", None)
    out["rtg_dims_m"], out["rtg_center"], out["deck_z"] = list(g.rtg_dims_m), list(g.rtg_center), g.deck_z

    def r(v):
        if isinstance(v, (list, tuple)):
            return [r(x) for x in v]
        return round(float(v), 4) if isinstance(v, float) else v

    return {k: r(v) for k, v in out.items()}


def schematic_payload(design: dict, cat: Catalog, name: str | None = None, top: bool = True) -> dict:
    """Side (and, with `top`, plan) engineering schematics, SVG strings with whitespace collapsed,
    of a design given as the run loop's JSON ({"parts", "array_tilt_deg", "drive_speed_frac"})."""
    import re

    from rover_sim.catalog.design import Design
    from rover_sim.geometry.schematic import render_side, render_top

    d = Design(**design)

    def tidy(svg: str) -> str:
        return re.sub(r">\s+<", "><", re.sub(r"\n\s*", "\n", svg)).strip()

    out = {"hash": d.hash, "side": tidy(render_side(d, cat, name=name))}  # callers may key it by the run's hash
    if top:
        out["top"] = tidy(render_top(d, cat, name=name))
    return out


def drive_payload(
    step: IterationStep,
    cat: Catalog,
    mission: Mission,
    terrain: Terrain,
    start_m: float,
    window_m: float = WINDOW_M,
    seed: int = 0,
    frame_dt: float = FRAME_DT_S,
) -> dict | None:
    """MuJoCo trajectory of a step's design over the window, or None when MuJoCo/CAD is missing."""
    try:
        from rover_sim.fidelity.trajectory import record_drive
    except ImportError:
        return None
    try:
        tr = record_drive(step.design, cat, mission, terrain, start_m, window_m, seed, frame_dt)
    except ImportError:
        return None
    return tr.to_json()


def scenario_header(
    mission: Mission, scenario: str, terrain: Terrain, start_m: float, models: StudioModels, window_m: float = WINDOW_M
) -> dict:
    """Everything about a scenario except its steps."""
    return {
        "mission": {
            "id": mission.id,
            "name": mission.name,
            "body": mission.body_ref or "",
            "gravity": mission.gravity_mps2,
        },
        "scenario": scenario,
        "scenario_label": SCENARIOS.get(scenario, scenario),
        "route": route_payload(terrain, start_m, window_m),
        "proposers": models.available,
        "model_notes": models.notes,
    }


def stream_scenario(
    mission: Mission,
    scenario: str,
    cat: Catalog,
    models: StudioModels,
    seed: int = 0,
    steps: int = 10,
    drives: bool = True,
    window_m: float = WINDOW_M,
    frame_dt: float = FRAME_DT_S,
    schematics: bool = True,
) -> Iterator[tuple[str, dict]]:
    """Yield ("header", {...}) once, then ("step", step_json) per step (drive embedded when `drives`)."""
    from rover_sim.fidelity.mujoco_rover import hardest_start

    terrain = generate_terrain(mission.terrain, seed)
    start_m = hardest_start(terrain, window_m)
    yield "header", scenario_header(mission, scenario, terrain, start_m, models, window_m)
    d0 = start_design(scenario, cat, mission, seed, terrain)
    for st in iter_steps(mission, d0, cat, steps=steps, seed=seed, models=models, terrain=terrain):
        js = st.to_json(cat)
        js["geometry"] = geometry_payload(st.design, cat)
        js["cad_glb"] = (CAD_WEB_DIR / f"{st.design.hash}.glb").exists()
        if schematics:
            from rover_sim.geometry.schematic import render_side

            js["side_svg"] = render_side(st.design, cat, name=f"Step {st.index}")
        if drives:
            dr = drive_payload(st, cat, mission, terrain, start_m, window_m, seed, frame_dt)
            if dr is not None:
                js["drive"] = dr
        yield "step", js


# ----------------------------------------------------------------------------- mission runs
RUN_WINDOW_M = 20.0  # MuJoCo window for run animations (shorter than the Studio's: ~2-13 s each)
RUN_FRAME_DT_S = 0.25


def run_header(
    mission: Mission,
    terrain: Terrain,
    start_m: float,
    models: StudioModels,
    seed: int,
    max_iter: int,
    n_seeds: int,
    window_m: float = RUN_WINDOW_M,
    critic: str = "rule",
) -> dict:
    """Everything about a mission run except its iterations."""
    from rover_sim.search.playthrough import route_track
    from rover_sim.sim.terrain_classes import suspects

    seeds = [seed + k for k in range(n_seeds)]
    tracks = [
        route_track(mission, terrain if s == terrain.seed else generate_terrain(mission.terrain, s)) for s in seeds
    ]
    return {
        "mission": {
            "id": mission.id,
            "name": mission.name,
            "body": mission.body_ref or "",
            "gravity": mission.gravity_mps2,
        },
        "seed": seed,
        "seeds": seeds,
        "max_iter": max_iter,
        "route": route_payload(terrain, start_m, window_m),
        "tracks": tracks,
        "sol_h": mission.sol_length_h,
        "suspects": suspects(mission, seed, terrain),
        "surrogate": models.ensemble is not None,
        "critic": critic,
        "model_notes": models.notes,
    }


def record_drive_json(
    design, cat, mission, terrain, start_m: float, window_m: float, seed: int, frame_dt: float
) -> dict:
    """One MuJoCo drive as JSON. Module-level so a process pool can run it (picklable args)."""
    from rover_sim.fidelity.trajectory import record_drive

    return record_drive(design, cat, mission, terrain, start_m, window_m, seed, frame_dt).to_json()


def exit_with_parent() -> None:
    """Pool-worker initializer: exit when the parent process dies (a killed `rover-sim serve`
    would otherwise leave its spawned workers waiting on the call queue forever on Windows)."""
    import multiprocessing
    import threading

    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch() -> None:
        parent.join()
        os._exit(0)

    threading.Thread(target=watch, daemon=True, name="parent-watch").start()


def warm_worker() -> bool:
    """Import MuJoCo and the drive code in a pool worker ahead of the first run."""
    import rover_sim.fidelity.trajectory  # noqa: F401

    return True


def default_drive_workers() -> int:
    """Drive recording parallelism: one worker per core but one, at most 12."""
    return max(1, min((os.cpu_count() or 2) - 1, 12))


def stream_run(
    mission: Mission,
    cat: Catalog,
    models: StudioModels,
    seed: int = 0,
    max_iter: int = 10,
    n_seeds: int = 3,
    drives: bool = True,
    window_m: float = RUN_WINDOW_M,
    frame_dt: float = RUN_FRAME_DT_S,
    llm=None,
    predict=None,
    pool: Executor | None = None,
) -> Iterator[tuple[str, dict]]:
    """A mission run (`search.run_loop.run_iterations`) as events for the web app:

    ("header", {...}); ("iteration", rec) per round as soon as it is simulated (entries carry
    `geometry` and `cad_glb`); ("summary", final) once the decisions are made; ("drive",
    {idx, role, drive}) per simulated design; finally ("done", final).

    Drives are recorded in parallel on `pool` (the server passes a warm process pool; default:
    a thread pool, about 2x faster than serial since MuJoCo releases the GIL only in part).
    Each design's drive is submitted as soon as its iteration is simulated, the kept / winning
    design of a round first, and is sent when it finishes, so drive events can come before the
    summary and out of iteration order. Decisions take a few seconds; one drive takes ~5-10 s."""
    from rover_sim.search.run_loop import run_iterations

    terrain = generate_terrain(mission.terrain, seed)
    try:
        from rover_sim.fidelity.mujoco_rover import hardest_start

        start_m = hardest_start(terrain, window_m)
    except ImportError:  # pragma: no cover - MuJoCo missing
        start_m, drives = 0.0, False
    critic = getattr(llm, "name", "rule") if llm is not None else "rule"
    yield "header", run_header(mission, terrain, start_m, models, seed, max_iter, n_seeds, window_m, critic)

    own = None
    if drives and pool is None:
        own = pool = ThreadPoolExecutor(default_drive_workers(), thread_name_prefix="drive")
    futs: dict[Future, tuple[int, str]] = {}

    def submit(idx: int, role: str, d) -> None:
        try:
            f = pool.submit(record_drive_json, d, cat, mission, terrain, start_m, window_m, seed, frame_dt)
        except Exception as e:  # noqa: BLE001 - a broken pool: fall back to recording here
            f = Future()
            try:
                f.set_result(record_drive_json(d, cat, mission, terrain, start_m, window_m, seed, frame_dt))
            except Exception as e2:  # noqa: BLE001
                f.set_exception(e2 if e2 else e)
        futs[f] = (idx, role)

    def ready(block: bool) -> Iterator[tuple[str, dict]]:
        done = as_completed(list(futs)) if block else [f for f in futs if f.done()]
        for f in done:
            idx, role = futs.pop(f)
            try:
                yield "drive", {"idx": idx, "role": role, "drive": f.result()}
            except Exception as e:  # noqa: BLE001 - one failed drive must not end the run
                yield "drive_error", {"idx": idx, "role": role, "error": f"{type(e).__name__}: {e}"}

    final: dict = {}
    try:
        for rec in run_iterations(mission, cat, seed, max_iter, n_seeds, predict=predict, models=models, llm=llm):
            if rec.get("done"):
                final = rec
                break
            objs = rec.pop("_designs")
            for e in rec["entries"]:
                d = objs[e["role"]]
                e["geometry"] = geometry_payload(d, cat)
                e["cad_glb"] = (CAD_WEB_DIR / f"{d.hash}.glb").exists()
            yield "iteration", rec
            if drives:
                for e in sorted(rec["entries"], key=lambda e: not (e["kept"] or e["won"])):
                    submit(rec["idx"], e["role"], objs[e["role"]])
                yield from ready(block=False)
        yield "summary", final
        if drives:
            yield from ready(block=True)
    finally:
        for f in futs:
            f.cancel()
        if own is not None:
            own.shutdown(wait=False, cancel_futures=True)
    yield "done", final


__all__ = [
    "run_header",
    "stream_run",
    "record_drive_json",
    "default_drive_workers",
    "RUN_WINDOW_M",
    "geometry_payload",
    "route_payload",
    "drive_payload",
    "schematic_payload",
    "scenario_header",
    "stream_scenario",
    "WINDOW_M",
    "FRAME_DT_S",
]
