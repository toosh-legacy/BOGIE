"""Export JSON for the web app (`web/public/data/`).

Everything here is real output of the catalog, terrain generator, simulator
and recorded runs. Nothing is invented: when a run has not been produced the
export says so (empty list) and the UI shows an empty state.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rover_sim.catalog.compat import resolve, total_mass
from rover_sim.catalog.design import Design, from_rover
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.catalog.synthetic import NUMERIC_FIELDS
from rover_sim.data.runs import RUNS_DIR, _default
from rover_sim.geometry.layout import layout
from rover_sim.geometry.schematic import render_side, render_top
from rover_sim.ml.dataset import sample_valid_designs
from rover_sim.paths import REPO_ROOT
from rover_sim.sim.environment import generate_environment
from rover_sim.sim.simulator import simulate_batch
from rover_sim.sim.terrain import ROCK_HEIGHT_PER_DIAMETER, ROUTE_DIR, generate_terrain

WEB_DATA = REPO_ROOT / "web" / "public" / "data"
DISCRETE = ("kind", "wheel_count", "rechargeable")


def dumps(obj) -> str:
    """Compact JSON: these files are fetched by the browser, not read by people."""
    return json.dumps(obj, separators=(",", ":"), default=_default)


def _r(x: float, n: int = 4) -> float:
    return float(round(float(x), n))


def export_catalog(cat: Catalog) -> dict:
    """Catalog JSON for the web app: parts per slot with specs and sources."""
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
                    "id": p.id,
                    "name": p.name,
                    "source_rover": p.source_rover,
                    "mass_kg": _r(p.mass_kg, 3),
                    "specs": specs,
                    "estimated": p.estimated,
                    "synthetic": p.synthetic,
                    "source": p.source,
                    "notes": p.notes,
                }
            )
        slots[s] = rows
    return {"version": cat.version, "slots": slots}


def export_terrain(mission_id: str = "mars_rocky_v1", seed: int = 0) -> tuple[dict, dict]:
    """Mission and terrain JSON for the web app's route views."""
    m = load_mission(mission_id)
    t = generate_terrain(m.terrain, seed)
    x = np.concatenate([[0.0], t.x_m])
    mission = {
        "id": m.id,
        "name": m.name,
        "body": m.body,
        "distance_m": m.terrain.distance_m,
        "sol_length_h": m.sol_length_h,
        "daylight_hours": m.daylight_hours,
        "max_sols": m.max_sols,
        "gravity_mps2": m.gravity_mps2,
        "terrain_seed": seed,
        "science_stops": m.terrain.science_stops,
        "drive_model": m.drive_model,
        "environment_preset": m.environment_preset,
        "soil": m.terrain.soil,
        "soft_soil": m.terrain.soft_soil,
        "soft_patch_fraction": m.terrain.soft_patch_fraction,
        "terrain_kind": m.terrain.kind,
        "mass_cap_kg": m.mass_cap_kg,
        "environment": export_environment(m, seed),
        "route": _route_provenance(m.terrain.route),
    }
    terrain = {
        "seed": seed,
        "segment_m": t.segment_m,
        "x_m": [_r(v, 2) for v in x],
        "elevation_m": [_r(v, 3) for v in t.elevation_m],
        "slope_deg": [_r(v, 2) for v in t.slope_deg],
        "rock_field": [bool(v) for v in t.rock_field],
        "stops_m": [_r((int(s)) * t.segment_m, 2) for s in t.stop_seg],
        "soft": [bool(v) for v in (t.soft if t.soft is not None else np.zeros(len(t.slope_deg), bool))],
        "rocks3d": _rocks3d(t, seed),
    }
    return mission, terrain


MAX_ROCKS_3D = 2500


def _rocks3d(t, seed: int, cap: int = MAX_ROCKS_3D) -> dict | None:
    """Rocks for the 3-D drive view: [along-track m, lateral m (+ = left), diameter m, height m].

    The simulator stores a segment index per rock, not an along-track position, so the position
    inside the segment is drawn here (seeded) for display only. Lateral offset and height are the
    simulator's own values; diameter = height / ROCK_HEIGHT_PER_DIAMETER (Golombek et al. 2003).
    Decimated to the `cap` largest rocks so rough real routes stay small."""
    if t.rock_y_m is None or len(t.rock_size_m) == 0:
        return None
    h = np.asarray(t.rock_size_m, float)
    keep = np.argsort(-h, kind="stable")[:cap]
    keep.sort()
    u = np.random.default_rng([seed, 77_001]).uniform(0.05, 0.95, len(h))
    x = (np.asarray(t.rock_seg, float) + u) * t.segment_m
    rows = [[_r(x[i], 1), _r(t.rock_y_m[i], 2), _r(h[i] / ROCK_HEIGHT_PER_DIAMETER, 2), _r(h[i], 2)] for i in keep]
    return {
        "total": int(len(h)),
        "shown": len(rows),
        "min_height_m": _r(h[keep].min(), 3) if len(keep) else 0.0,
        "band_m": _r(t.config.rock_band_m, 2),
        "rocks": rows,
    }


def _route_provenance(route_id: str | None) -> dict | None:
    """Where a real-route mission's terrain comes from (catalog/routes/<id>.json provenance)."""
    if not route_id:
        return None
    f = ROUTE_DIR / f"{route_id}.json"
    if not f.exists():
        return {"id": route_id}
    pv = json.loads(f.read_text(encoding="utf-8")).get("provenance", {})
    dtm = str(pv.get("dtm_file", "")).rsplit(".", 1)[0]
    return {
        "id": route_id,
        "dtm": dtm or pv.get("dtm_dataset"),
        "dtm_dataset": pv.get("dtm_dataset"),
        "credit": pv.get("credit"),
    }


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
    return {
        k: ([_r(x, 4) for x in v] if isinstance(v, (list, tuple)) else _r(v, 4) if isinstance(v, float) else v)
        for k, v in out.items()
    }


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
        "parts": {
            s: {
                "id": p.id,
                "name": p.name,
                "mass_kg": _r(p.mass_kg, 3),
                "estimated": p.estimated,
                "synthetic": p.synthetic,
            }
            for s, p in parts.items()
        },
        "mass_kg": _r(total_mass(parts), 2),
        "result": {**res.summary(), "fail_x_m": res.fail_x_m},
        "soc_trace": _downsample(res.soc_trace),
        "side_svg": render_side(d, cat, name=label),
        "top_svg": render_top(d, cat, name=label),
        "geometry": _geometry(d, cat),
    }


def generator_status(cat: Catalog) -> dict:
    """Is the latest saved generative model usable with this catalog? Reads model.json only (no torch)."""
    root = RUNS_DIR / "models" / "generative"
    cands = (
        sorted((d for d in root.glob("*") if (d / "model.json").exists()), key=lambda d: d.stat().st_mtime)
        if root.exists()
        else []
    )
    p = cands[-1] if cands else None
    if p is None:
        return {"status": "missing", "catalog": cat.version}
    meta = json.loads((p / "model.json").read_text(encoding="utf-8"))
    ok = meta.get("catalog_version") == cat.version
    return {
        "status": "ok" if ok else "incompatible",
        "model": meta.get("version", p.name),
        "path": p.as_posix(),
        "model_catalog": meta.get("catalog_version"),
        "catalog": cat.version,
    }


def generated_designs(cat: Catalog, m, status: dict, n: int = 12, seed: int = 0) -> list[Design]:
    """n designs from the latest generative model for mission m, or [] when it is not compatible."""
    if status.get("status") != "ok":
        return []
    from rover_sim.ml.generative import DesignGenerator, generate

    gen = DesignGenerator.load(status["path"], cat)
    return list(generate(gen, m, n, cat, seed=seed, verify_seeds=(seed,)).designs)


GENERATED_DRIVES = 3  # MuJoCo drives per mission in the web export (CAD-feasible fast-sim successes, ~5-10 s each)


def generated_fidelity(
    entries: list[dict], designs: list[Design], cat: Catalog, m, seed: int, cad_dir: Path, max_drives: int
) -> dict:
    """CAD checks, a compact GLB and (for a few) a MuJoCo drive for each generated gallery entry.

    Adds ``cad`` and ``mujoco`` keys to the entries in place; skipped silently when build123d is
    missing, and the drives when MuJoCo is. Returns counts and the GLB bytes written.
    """
    from rover_sim.fidelity import design_pipeline as DP

    stats = {"cad_checked": 0, "cad_feasible": 0, "drives": 0, "drive_pass": 0, "glb_bytes": 0}
    if not DP.cad_available():
        return stats
    can_drive = DP.mujoco_available() and max_drives > 0
    terrain = generate_terrain(m.terrain, seed) if can_drive else None
    for e, d in zip(entries, designs):
        if e["kind"] != "generated":
            continue
        verdict, solid = DP.cad_check(d, cat)
        e["cad"] = DP._cad_summary(verdict)
        stats["cad_checked"] += 1
        stats["cad_feasible"] += verdict["passed"]
        glb = DP.export_glb(solid, cad_dir / f"{d.hash}.glb", web=True)
        stats["glb_bytes"] += glb.stat().st_size
        if can_drive and stats["drives"] < max_drives and verdict["passed"] and e["result"]["mode"] == "SUCCESS":
            drv = DP.drive_check(d, cat, m, terrain, seed=seed)
            e["mujoco"] = {
                k: drv[k]
                for k in ("outcome", "passed", "distance_m", "section_m", "start_m", "max_roll_deg", "max_pitch_deg")
            }
            stats["drives"] += 1
            stats["drive_pass"] += drv["passed"]
    return stats


def export_gallery(
    cat: Catalog,
    mission_id: str = "mars_rocky_v1",
    seed: int = 0,
    n_synthetic: int = 15,
    gen_status: dict | None = None,
    n_generated: int = 12,
    cad_dir: Path | None = None,
    max_drives: int = GENERATED_DRIVES,
) -> dict:
    """Gallery JSON for one mission: reconstructions, synthetic and generated designs, simulated.

    With ``cad_dir``, generated designs also get CAD checks, a GLB in ``cad_dir`` and up to
    ``max_drives`` MuJoCo drives (``generated_fidelity``)."""
    m = load_mission(mission_id)
    real = [(from_rover(cat, r), cat.rovers[r].name, "reconstruction") for r in cat.rovers]
    syn = sample_valid_designs(cat, m, n_synthetic, np.random.default_rng(seed + 2026))
    items = real + [(d, f"Synthetic {i + 1:02d}", "synthetic") for i, d in enumerate(syn)]
    if gen_status:
        gen = generated_designs(cat, m, gen_status, n_generated, seed)
        items += [(d, f"Generated {i + 1:02d}", "generated") for i, d in enumerate(gen)]
    results = simulate_batch([d for d, _, _ in items], m, cat, seed=seed)
    entries = [_entry(d, lab, k, cat, r) for (d, lab, k), r in zip(items, results)]
    fidelity = None
    if cad_dir is not None:
        fidelity = generated_fidelity(entries, [d for d, _, _ in items], cat, m, seed, cad_dir, max_drives)
    return {
        "catalog_version": cat.version,
        "mission": m.id,
        "terrain_seed": seed,
        "entries": entries,
        "fidelity": fidelity,
    }


def _winners(path: Path) -> dict | None:
    rp = path / "results.json"
    if not rp.exists():
        return None
    res = json.loads(rp.read_text(encoding="utf-8"))
    keep = ("hash", "predicted", "predicted_std", "true", "mode", "progress", "fail_x_m", "distance_slots")
    return {
        "name": path.name,
        "sim_budget": res["sim_budget"],
        "model_version": res["model_version"],
        "surrogate_report": res["surrogate_report"],
        "rounds": res.get("rounds", []),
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
    designs = {
        e["hash"]: Design.model_validate(e["design"])
        for e in json.loads((gdir / "gallery.json").read_text(encoding="utf-8"))["entries"]
    }
    m = load_mission("mars_rocky_v1")
    cases = []
    for c in json.loads((gdir / "repairs.json").read_text(encoding="utf-8")):
        side = {}
        for k in ("before", "after"):
            h = c[k]["hash"]
            svg = gdir / "svg" / f"{h}-side.svg"
            side[k] = (
                svg.read_text(encoding="utf-8") if svg.exists() else render_side(designs[h], cat)
            )  # stored SVG first
        sim = {}
        try:
            sims = simulate_batch(
                [designs[c["before"]["hash"]], designs[c["after"]["hash"]]], m, cat, seed=terrain_seed
            )
        except KeyError:  # recorded against an older catalog whose parts are gone: show the stored record as-is
            sims, stale = None, True
            for k in ("before", "after"):
                fx = c[k].get("fail_x_m")
                sim[k] = {
                    "mode": c[k]["mode"],
                    "progress": 1.0 if fx is None else min(fx / m.terrain.distance_m, 1.0),
                    "fail_x_m": fx,
                    "score": c[k]["score"],
                }
        else:
            stale = False
            for k, r in zip(("before", "after"), sims):
                sim[k] = {
                    "mode": r.mode.value if hasattr(r.mode, "value") else str(r.mode),
                    "progress": r.progress,
                    "fail_x_m": r.fail_x_m,
                    "score": r.score,
                }
        consistent = all(sim[k]["mode"] == c[k]["mode"] for k in sim)
        cases.append(
            {
                **{k: c[k] for k in ("label", "before", "after", "diff", "why", "evidence")},
                "sim": sim,
                "consistent": consistent,
                "stale": stale,
                "sims_used": c.get("trace", {}).get("sims_used"),
                "side_svg": side,
            }
        )
    summary = {k: head[k] for k in ("random_failed", "repaired_to_success", "rate", "by_mode", "mean_sims_used", "run")}
    return {"summary": summary, "cases": cases}


MISSION_DIR = REPO_ROOT / "catalog" / "missions"
BODY_ORDER = ("mars", "moon", "europa", "titan", "earth")
FIRST_MISSION = "mars_rocky_v1"  # the reference mission leads its body group


def mission_ids(mission_dir: Path = MISSION_DIR) -> list[str]:
    """Every catalog/missions/*.yaml, Mars first, then by body, reference mission first, then by id."""
    rows = []
    for f in mission_dir.glob("*.yaml"):
        body = load_mission(f.stem).body
        rank = BODY_ORDER.index(body) if body in BODY_ORDER else len(BODY_ORDER)
        rows.append((rank, body, f.stem != FIRST_MISSION, f.stem))
    return [r[-1] for r in sorted(rows)]


def export_missions(
    cat: Catalog, out_dir: Path, seed: int = 0, ids: list[str] | None = None, gen_status: dict | None = None
) -> list[dict]:
    """Per mission: mission.json (with conditions + per-sol environment),
    terrain.json and gallery.json under missions/<id>/. Returns the index rows."""
    index = []
    for mid in ids if ids is not None else mission_ids():
        mission, terrain = export_terrain(mid, seed)
        gallery = export_gallery(cat, mid, seed=seed, gen_status=gen_status, cad_dir=out_dir / "cad")
        d = out_dir / "missions" / mid
        d.mkdir(parents=True, exist_ok=True)
        for name, obj in (("mission.json", mission), ("terrain.json", terrain), ("gallery.json", gallery)):
            (d / name).write_text(dumps(obj), encoding="utf-8")
        modes: dict[str, int] = {}
        for e in gallery["entries"]:
            modes[e["result"]["mode"]] = modes.get(e["result"]["mode"], 0) + 1
        index.append(
            {k: mission[k] for k in ("id", "name", "body", "distance_m", "drive_model", "environment_preset", "soil")}
            | {
                "designs": len(gallery["entries"]),
                "modes": modes,
                "real_route": mission["route"] is not None,
                "generated": sum(e["kind"] == "generated" for e in gallery["entries"]),
                "fidelity": gallery["fidelity"],
            }
        )
    return index


def export_all(out_dir: Path = WEB_DATA, seed: int = 0) -> Path:
    """Write every web-app data file under ``web/public/data`` and return the folder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cat = experiment_catalog()
    mission, terrain = export_terrain(seed=seed)
    (out_dir / "gallery.json").unlink(missing_ok=True)  # superseded by missions/<id>/gallery.json
    gen_status = generator_status(cat)
    gif = REPO_ROOT / "docs" / "img" / "mujoco_drive.gif"
    if gif.exists():
        shutil.copyfile(gif, out_dir / "mujoco_drive.gif")
    files = {
        "catalog.json": export_catalog(cat),
        "mission.json": mission,  # mars_rocky_v1, used by the repairs view
        "terrain.json": terrain,
        "runs.json": export_runs(),
        "repairs.json": export_repairs(cat, terrain_seed=seed),
        "missions.json": {
            "seed": seed,
            "generator": {k: v for k, v in gen_status.items() if k != "path"},
            "missions": export_missions(cat, out_dir, seed, gen_status=gen_status),
        },
        "results.json": export_results(gif_available=gif.exists()),
    }
    for name, obj in files.items():
        (out_dir / name).write_text(dumps(obj), encoding="utf-8")
    return out_dir


# ---------------------------------------------------------------------------- results page


def _load_summary(name: str, runs_dir: Path) -> dict | None:
    f = runs_dir / "summaries" / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _ms(d: dict | None) -> list[float] | None:
    """{"mean", "std"} -> [mean, std], rounded."""
    return None if d is None else [_r(d["mean"]), _r(d["std"])]


def _results_full_run(d: dict) -> dict:
    rows = []
    for key, v in d.items():
        mission, budget = key.split("/")
        rows.append(
            {
                "mission": mission,
                "sims": v["sims"],
                "n": v["n"],
                **{
                    k: [_r(x) for x in v[k]]
                    for k in ("a_gap", "b_gap", "a_true_mean", "b_true_mean", "true_diff_b_minus_a")
                    if k in v
                },
                "b_better_calibrated": v["b_better_calibrated"],
                "b_higher_true": v["b_higher_true"],
            }
        )
    return {"source": "full_run_report.json", "ci": "mean and 95% CI half-width over seeds", "rows": rows}


def _results_gnn(d: dict) -> dict:
    keep = ("mae", "baseline_mae", "mode_accuracy", "coverage_2sigma")
    out = {}
    for mid, splits in d["missions"].items():
        out[mid] = {
            sp: {m: {k: _r(splits[sp][m][k]) for k in keep} | {"n_test": splits[sp]["n_test"]} for m in ("mlp", "gnn")}
            for sp in ("unseen_parts", "random_split")
            if sp in splits
        }
    return {"source": "gnn_vs_mlp.json", "n_train": d["config"]["n_train"], "missions": out}


def _results_corpus(d: dict) -> dict:
    arms = {}
    for model in ("mlp", "gnn"):
        for arm, v in d.get(model, {}).items():
            arms.setdefault(model, {})[arm] = {
                "n_train": v["n_train"],
                **{t: {k: _r(v[t][k]) for k in ("mae", "success_auc", "mode_acc")} for t in ("uniform", "boundary")},
            }
    return {"source": "corpus_value.json", "train_rows_full": d["train_rows_full"], "test": d["test"], "arms": arms}


def _results_calibration(d: dict) -> dict:
    methods = ("2sigma", "gauss_0.1", "split_0.1", "normalized_0.1", "mondrian_0.1")

    def pick(v: dict) -> dict:
        return {m: [_r(v[f"coverage_{m}"]), _r(v[f"width_{m}"])] for m in methods if f"coverage_{m}" in v}

    mlp = d["mlp"]
    return {
        "source": "calibration.json",
        "target": 0.9,
        "n_calib": mlp["n_calib"],
        "pooled": pick(mlp["pooled"]),
        "held_out": {k: pick(v) for k, v in mlp["held_out"].items()},
        "modes": {k: _r(mlp["modes"][k]) for k in ("accuracy", "ece_before", "ece_after", "temperature")},
    }


def _results_generative(d: dict) -> dict:
    metrics = ("robust_success_rate", "success_rate", "top10_score", "novelty")
    base = {
        mid: {meth: {k: _ms(v.get(k)) for k in metrics} for meth, v in rows.items()}
        for mid, rows in d["summary"].items()
    }
    up = d.get("upgrades") or {}
    upgrades = {
        mid: {meth: {k: _ms(v.get(k)) for k in metrics} for meth, v in rows.items()}
        for mid, rows in up.get("summary", {}).items()
    }
    return {
        "source": "generative_eval.json",
        "budget": d["config"]["budget"],
        "reps": d["config"]["reps"],
        "holdout": d["config"]["holdout"],
        "model": d["model"]["version"],
        "summary": base,
        "upgrades": {
            "holdout": up.get("config", {}).get("holdout", []),
            "reps": up.get("config", {}).get("reps"),
            "summary": upgrades,
        },
    }


def _results_multifidelity(d: dict, gif: bool) -> dict:
    s = d["summary"]
    runs = [
        {
            "mission": r["mission"],
            "seed": r["seed"],
            "baseline_fail_in_mujoco": r["baseline_fail_in_mujoco"],
            "verify_drives": r["verify_drives"],
            "verify_s": r["verify_s"],
            "screen_s": r["screen_s"],
            "baseline_pass": _r(r["baseline"]["heldout_mujoco_pass_rate"]),
            "mf_pass": _r(r["multifidelity"]["heldout_mujoco_pass_rate"]),
        }
        for r in d["runs"]
    ]
    return {
        "source": "multifidelity.json",
        "missions": d["missions"],
        "seeds": d["seeds"],
        "gif": "mujoco_drive.gif" if gif else None,
        "summary": {
            k: s[k]
            for k in (
                "runs",
                "picks_per_arm",
                "baseline_winners_failing_mujoco",
                "baseline_winners_total",
                "mean_screen_s",
                "mean_verify_s",
                "mean_verify_drives",
            )
        }
        | {
            k: {a: _r(v) for a, v in s[k].items()}
            for k in ("heldout_mujoco_pass_rate", "fast_score_mean", "heldout_fast_score_mean")
        },
        "runs": runs,
    }


def _results_bench(accel: dict | None, gpu: dict | None) -> dict:
    out: dict = {"source": ["bench_accel.json", "bench_gpu.json"]}
    if accel:
        ph = accel["physics"]
        out["physics"] = {
            "n_designs": ph["n_designs"],
            "n_segments": ph["n_segments"],
            "backend": ph["jax_backend"],
            "missions": {
                k: {f: _r(v[f]) for f in ("numpy_s", "jax_s", "speedup", "max_rel_err_power")}
                | {"drive_model": v["drive_model"]}
                for k, v in ph.items()
                if isinstance(v, dict)
            },
        }
        out["surrogate_cpu"] = {k: _r(v) for k, v in accel["surrogate"]["cpu"].items()} | {
            "n_infer": accel["surrogate"]["n_infer"]
        }
    if gpu:
        out["gpu"] = {
            "device": gpu["env"]["torch_device"],
            "rows": gpu["rows"],
            "predict_rows": gpu["predict_rows"],
            "results": gpu["results"],
        }
    return out


def export_results(runs_dir: Path = RUNS_DIR, gif_available: bool = False) -> dict:
    """Headline numbers for the Results page, compacted from runs/summaries/*.json.
    A section is null (and the page shows an empty state) when its summary has not been produced."""
    sections = {
        "full_run": ("full_run_report.json", _results_full_run),
        "gnn_vs_mlp": ("gnn_vs_mlp.json", _results_gnn),
        "corpus_value": ("corpus_value.json", _results_corpus),
        "calibration": ("calibration.json", _results_calibration),
        "generative": ("generative_eval.json", _results_generative),
        "multifidelity": ("multifidelity.json", lambda d: _results_multifidelity(d, gif_available)),
    }
    out: dict = {}
    for key, (name, fn) in sections.items():
        d = _load_summary(name, runs_dir)
        try:
            out[key] = fn(d) if d else None
        except (KeyError, TypeError, ValueError) as e:  # summary schema drifted: show empty state, keep exporting
            out[key] = {"error": f"{name}: {type(e).__name__} {e}"}
    accel, gpu = _load_summary("bench_accel.json", runs_dir), _load_summary("bench_gpu.json", runs_dir)
    out["bench"] = _results_bench(accel, gpu) if (accel or gpu) else None
    return out
