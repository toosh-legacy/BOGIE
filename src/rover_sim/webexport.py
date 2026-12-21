"""Export JSON for the web app (`web/public/data/`).

Everything here is real output of the catalog, terrain generator, simulator
and recorded runs. Nothing is invented: when a run has not been produced the
export says so (empty list) and the UI shows an empty state.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .compat import resolve, total_mass
from .dataset import sample_valid_designs
from .design import Design, from_rover
from .environment import generate_environment
from .experiment import experiment_catalog
from .geometry import layout
from .mission import load_mission
from .parts import SLOTS, Catalog
from .runs import RUNS_DIR, dumps
from .schematic import render_side, render_top
from .simulator import simulate_batch
from .synthetic import NUMERIC_FIELDS
from .terrain import generate_terrain

ROOT = Path(__file__).resolve().parents[2]
WEB_DATA = ROOT / "web" / "public" / "data"
DISCRETE = ("kind", "wheel_count", "rechargeable")


def _r(x: float, n: int = 4) -> float:
    return float(round(float(x), n))


def export_catalog(cat: Catalog) -> dict:
    slots = {}
    for s in SLOTS:
        rows = []
        for p in cat.by_slot[s]:
            specs = {f: _r(getattr(p, f)) for f in NUMERIC_FIELDS[s] if f != "mass_kg"}
            for f in DISCRETE:
                if hasattr(p, f):
                    specs[f] = getattr(p, f)
            rows.append(
                {
                    "id": p.id, "name": p.name, "source_rover": p.source_rover, "mass_kg": _r(p.mass_kg, 3),
                    "specs": specs, "estimated": p.estimated, "synthetic": p.synthetic, "source": p.source,
                    "notes": p.notes,
                }
            )
        slots[s] = rows
    return {"version": cat.version, "slots": slots}


def export_terrain(mission_id: str = "mars_rocky_v1", seed: int = 0) -> tuple[dict, dict]:
    m = load_mission(mission_id)
    t = generate_terrain(m.terrain, seed)
    x = np.concatenate([[0.0], t.x_m])
    mission = {
        "id": m.id, "name": m.name, "body": m.body, "distance_m": m.terrain.distance_m,
        "sol_length_h": m.sol_length_h, "daylight_hours": m.daylight_hours, "max_sols": m.max_sols,
        "gravity_mps2": m.gravity_mps2, "terrain_seed": seed, "science_stops": m.terrain.science_stops,
        "drive_model": m.drive_model, "environment_preset": m.environment_preset,
        "soil": m.terrain.soil, "soft_soil": m.terrain.soft_soil, "soft_patch_fraction": m.terrain.soft_patch_fraction,
        "terrain_kind": m.terrain.kind, "mass_cap_kg": m.mass_cap_kg,
        "environment": export_environment(m, seed),
    }
    terrain = {
        "seed": seed,
        "segment_m": t.segment_m,
        "x_m": [_r(v, 2) for v in x],
        "elevation_m": [_r(v, 3) for v in t.elevation_m],
        "slope_deg": [_r(v, 2) for v in t.slope_deg],
        "rock_field": [bool(v) for v in t.rock_field],
        "rocks": [[_r((int(s) + 0.5) * t.segment_m, 2), _r(z, 3)] for s, z in zip(t.rock_seg, t.rock_size_m)],
        "stops_m": [_r((int(s)) * t.segment_m, 2) for s in t.stop_seg],
        "soft": [bool(v) for v in (t.soft if t.soft is not None else np.zeros(len(t.slope_deg), bool))],
    }
    return mission, terrain


def export_environment(m, seed: int = 0) -> dict | None:
    """Per-sol weather/ageing the simulator sees for this mission and seed
    (same call as simulator.simulate_batch). None for the benign preset,
    which the simulator skips entirely."""
    cfg = m.env_config()
    if cfg == type(cfg)():
        return None
    env = generate_environment(cfg, int(np.ceil(m.max_sols)) + 2, seed)
    return {
        "preset": m.environment_preset,
        "tau": [_r(v, 3) for v in env.tau],
        "solar_transmission_factor": [_r(v, 4) for v in env.solar_transmission_factor],
        "dust_factor": [_r(v, 4) for v in env.dust_factor],
        "storm": [bool(v) for v in env.storm],
        "rtg_factor": [_r(v, 4) for v in env.rtg_factor],
    }


def _geometry(d: Design, cat: Catalog) -> dict:
    g = layout(d, cat)
    out = asdict(g)
    out.pop("mass_items", None)
    out["rtg_dims_m"] = list(g.rtg_dims_m)
    out["rtg_center"] = list(g.rtg_center)
    out["deck_z"] = g.deck_z
    return {k: ([_r(x, 4) for x in v] if isinstance(v, (list, tuple)) else _r(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def _downsample(tr: np.ndarray, n: int = 120) -> list[list[float]]:
    if len(tr) > n:
        idx = np.unique(np.linspace(0, len(tr) - 1, n).round().astype(int))
        tr = tr[idx]
    return [[_r(a, 3), _r(b, 2), _r(c, 4)] for a, b, c in tr]


def _entry(d: Design, label: str, kind: str, cat: Catalog, res) -> dict:
    parts = resolve(cat, d.parts)
    return {
        "hash": d.hash,
        "label": label,
        "kind": kind,
        "design": d.model_dump(),
        "parts": {s: {"id": p.id, "name": p.name, "mass_kg": _r(p.mass_kg, 3), "estimated": p.estimated, "synthetic": p.synthetic} for s, p in parts.items()},
        "mass_kg": _r(total_mass(parts), 2),
        "result": {**res.summary(), "fail_x_m": res.fail_x_m},
        "soc_trace": _downsample(res.soc_trace),
        "side_svg": render_side(d, cat, name=label),
        "top_svg": render_top(d, cat, name=label),
        "geometry": _geometry(d, cat),
    }


def export_gallery(cat: Catalog, mission_id: str = "mars_rocky_v1", seed: int = 0, n_synthetic: int = 15) -> dict:
    m = load_mission(mission_id)
    real = [(from_rover(cat, r), cat.rovers[r].name, "reconstruction") for r in cat.rovers]
    syn = sample_valid_designs(cat, m, n_synthetic, np.random.default_rng(seed + 2026))
    items = real + [(d, f"Synthetic {i + 1:02d}", "synthetic") for i, d in enumerate(syn)]
    results = simulate_batch([d for d, _, _ in items], m, cat, seed=seed)
    return {
        "catalog_version": cat.version, "mission": m.id, "terrain_seed": seed,
        "entries": [_entry(d, lab, k, cat, r) for (d, lab, k), r in zip(items, results)],
    }


def _winners(path: Path) -> dict | None:
    rp = path / "results.json"
    if not rp.exists():
        return None
    res = json.loads(rp.read_text(encoding="utf-8"))
    keep = ("hash", "predicted", "predicted_std", "true", "mode", "progress", "fail_x_m", "distance_slots")
    return {
        "name": path.name, "sim_budget": res["sim_budget"], "model_version": res["model_version"],
        "surrogate_report": res["surrogate_report"], "rounds": res.get("rounds", []),
        "winners": [{k: w.get(k) for k in keep} for w in res["winners"]],
    }


def export_runs(runs_dir: Path = RUNS_DIR) -> dict:
    """Budget sweep (several seeds per budget) plus pooled means, from the
    recorded run folders. Empty when no sweep has been run."""
    summ = runs_dir / "summaries"
    pooled_f, sweep_f = summ / "headline_pooled.json", summ / "sweep.json"
    if not (pooled_f.exists() and sweep_f.exists()):
        return {"pooled": {}, "experiments": []}
    pooled = json.loads(pooled_f.read_text(encoding="utf-8"))
    exps = []
    for row in json.loads(sweep_f.read_text(encoding="utf-8")):
        a, b = _winners(runs_dir / row["run_a"]), _winners(runs_dir / row["run_b"])
        if a and b:
            summary = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
            exps.append({"budget": row["budget"], "seed": row["seed"], "summary": summary, "run_a": a, "run_b": b})
    return {"pooled": pooled, "experiments": exps}


def export_repairs(cat: Catalog, runs_dir: Path = RUNS_DIR, terrain_seed: int = 0) -> dict:
    """Before/after repair cases. Both designs are re-simulated on the exported
    terrain so the traverse strips show recorded behaviour; any disagreement
    with the stored repair record is flagged per case."""
    f = runs_dir / "summaries" / "repair.json"
    if not f.exists():
        return {"summary": None, "cases": []}
    head = json.loads(f.read_text(encoding="utf-8"))
    gdir = runs_dir / head["run"] / "gallery"
    designs = {e["hash"]: Design.model_validate(e["design"]) for e in json.loads((gdir / "gallery.json").read_text(encoding="utf-8"))["entries"]}
    m = load_mission("mars_rocky_v1")
    cases = []
    for c in json.loads((gdir / "repairs.json").read_text(encoding="utf-8")):
        side = {}
        for k in ("before", "after"):
            h = c[k]["hash"]
            svg = gdir / "svg" / f"{h}-side.svg"
            side[k] = svg.read_text(encoding="utf-8") if svg.exists() else render_side(designs[h], cat)
        sims = simulate_batch([designs[c["before"]["hash"]], designs[c["after"]["hash"]]], m, cat, seed=terrain_seed)
        sim = {}
        for k, r in zip(("before", "after"), sims):
            sim[k] = {"mode": r.mode.value if hasattr(r.mode, "value") else str(r.mode), "progress": r.progress, "fail_x_m": r.fail_x_m, "score": r.score}
        consistent = all(sim[k]["mode"] == c[k]["mode"] for k in sim)
        cases.append({**{k: c[k] for k in ("label", "before", "after", "diff", "why", "evidence")}, "sim": sim, "consistent": consistent,
                      "sims_used": c.get("trace", {}).get("sims_used"), "side_svg": side})
    summary = {k: head[k] for k in ("random_failed", "repaired_to_success", "rate", "by_mode", "mean_sims_used", "run")}
    return {"summary": summary, "cases": cases}


MISSION_IDS = (
    "mars_rocky_v1", "mars_jezero_delta_v1", "mars_dust_season_v1", "mars_global_storm_v1",
    "mars_long_haul_v1", "mars_sandy_v1", "lunar_daylight_v1",
    "lunar_south_pole_v1", "europa_ice_v1", "titan_dunes_v1", "earth_atacama_analog_v1",
)


def export_missions(cat: Catalog, out_dir: Path, seed: int = 0, mission_ids=MISSION_IDS) -> list[dict]:
    """Per mission: mission.json (with conditions + per-sol environment),
    terrain.json and gallery.json under missions/<id>/. Returns the index rows."""
    index = []
    for mid in mission_ids:
        mission, terrain = export_terrain(mid, seed)
        gallery = export_gallery(cat, mid, seed=seed)
        d = out_dir / "missions" / mid
        d.mkdir(parents=True, exist_ok=True)
        for name, obj in (("mission.json", mission), ("terrain.json", terrain), ("gallery.json", gallery)):
            (d / name).write_text(dumps(obj), encoding="utf-8")
        modes: dict[str, int] = {}
        for e in gallery["entries"]:
            modes[e["result"]["mode"]] = modes.get(e["result"]["mode"], 0) + 1
        index.append({k: mission[k] for k in ("id", "name", "body", "distance_m", "drive_model", "environment_preset", "soil")}
                     | {"designs": len(gallery["entries"]), "modes": modes})
    return index


def export_all(out_dir: Path = WEB_DATA, seed: int = 0) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cat = experiment_catalog()
    mission, terrain = export_terrain(seed=seed)
    (out_dir / "gallery.json").unlink(missing_ok=True)  # superseded by missions/<id>/gallery.json
    files = {
        "catalog.json": export_catalog(cat),
        "mission.json": mission,  # mars_rocky_v1, used by the repairs view
        "terrain.json": terrain,
        "runs.json": export_runs(),
        "repairs.json": export_repairs(cat, terrain_seed=seed),
        "missions.json": {"seed": seed, "missions": export_missions(cat, out_dir, seed)},
    }
    for name, obj in files.items():
        (out_dir / name).write_text(dumps(obj), encoding="utf-8")
    return out_dir
