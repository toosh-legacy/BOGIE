"""Export JSON for the web app (`web/public/data/`).

Everything here is real output of the catalog, terrain generator, simulator
and recorded runs. Nothing is invented: when a run has not been produced the
export says so (empty list) and the UI shows an empty state.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .compat import resolve, total_mass
from .dataset import sample_valid_designs
from .design import Design, from_rover
from .experiment import experiment_catalog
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
    }
    return mission, terrain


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
    }


def export_gallery(cat: Catalog, mission_id: str = "mars_rocky_v1", seed: int = 0, n_synthetic: int = 20) -> dict:
    m = load_mission(mission_id)
    real = [(from_rover(cat, r), cat.rovers[r].name, "reconstruction") for r in cat.rovers]
    syn = sample_valid_designs(cat, m, n_synthetic, np.random.default_rng(seed + 2026))
    items = real + [(d, f"Synthetic {i + 1:02d}", "synthetic") for i, d in enumerate(syn)]
    results = simulate_batch([d for d, _, _ in items], m, cat, seed=seed)
    return {
        "catalog_version": cat.version, "mission": m.id, "terrain_seed": seed,
        "entries": [_entry(d, lab, k, cat, r) for (d, lab, k), r in zip(items, results)],
    }


def export_runs(cat: Catalog, runs_dir: Path = RUNS_DIR) -> list[dict]:
    out = []
    for f in sorted((runs_dir / "summaries").glob("headline_seed*.json")):
        head = json.loads(f.read_text(encoding="utf-8"))
        runs = {}
        for key in ("run_a", "run_b"):
            rp = runs_dir / head.get(key, "") / "results.json"
            if not rp.exists():
                continue
            res = json.loads(rp.read_text(encoding="utf-8"))
            winners = []
            for w in res["winners"]:
                d = Design.model_validate(w["design"])
                winners.append(
                    {
                        "hash": w["hash"], "predicted": w["predicted"], "predicted_std": w["predicted_std"],
                        "predicted_mode": w.get("predicted_mode"), "true": w["true"], "mode": w["mode"],
                        "progress": w["progress"], "fail_x_m": w["fail_x_m"], "distance_slots": w["distance_slots"],
                        "side_svg": render_side(d, cat, name=f"{key[-1].upper()} {w['hash'][:8]}"),
                    }
                )
            runs[key] = {
                "name": head[key], "winners": winners, "sim_budget": res["sim_budget"],
                "model_version": res["model_version"], "surrogate_report": res["surrogate_report"],
                "rounds": res.get("rounds", []),
            }
        summary = {k: v for k, v in head.items() if not isinstance(v, (dict, list))}
        out.append({"file": f.name, "summary": summary, **runs})
    return out


def export_all(out_dir: Path = WEB_DATA, seed: int = 0) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cat = experiment_catalog()
    mission, terrain = export_terrain(seed=seed)
    files = {
        "catalog.json": export_catalog(cat),
        "mission.json": mission,
        "terrain.json": terrain,
        "gallery.json": export_gallery(cat, seed=seed),
        "runs.json": export_runs(cat),
    }
    for name, obj in files.items():
        (out_dir / name).write_text(dumps(obj), encoding="utf-8")
    return out_dir
