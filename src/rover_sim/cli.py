"""rover-sim command line: catalog | simulate | search | repair | report | generate.

Every command takes --seed (terrain seed for simulation, RNG seed for search).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _cat(real_only: bool):
    from rover_sim.catalog.experiment import experiment_catalog
    from rover_sim.catalog.parts import load_catalog

    return load_catalog() if real_only else experiment_catalog()


def _designs(args, cat):
    from rover_sim.catalog.design import Design, from_rover

    if getattr(args, "design", None):
        raw = json.loads(Path(args.design).read_text())
        items = raw if isinstance(raw, list) else [raw]
        return [(f"design{i}", Design.model_validate(x)) for i, x in enumerate(items)]
    rovers = args.rover or cat.rovers
    for r in rovers:
        if r not in cat.rovers:
            sys.exit(f"unknown rover '{r}'; choose from: {', '.join(cat.rovers)}")
    return [(r, from_rover(cat, r)) for r in rovers]


def cmd_catalog(args) -> int:
    """``rover-sim catalog``: list parts per slot."""
    cat = _cat(not args.synthetic)
    print(f"catalog {cat.version}")
    from rover_sim.catalog.parts import SLOTS

    for s in SLOTS:
        ids = cat.slot_ids(s)
        print(f"\n[{s}] {len(ids)} parts")
        for pid in ids:
            p = cat.get(pid)
            flag = " (est.)" if p.estimated else ""
            print(f"  {pid:28s} {p.mass_kg:8.2f} kg  {p.source_rover}{flag}")
    print("\nrovers: " + ", ".join(cat.rovers))
    return 0


def cmd_simulate(args) -> int:
    """``rover-sim simulate``: run named or random designs through a mission and print results."""
    from rover_sim.catalog.mission import load_mission
    from rover_sim.sim.simulator import simulate_batch

    cat = _cat(real_only=False)
    m = load_mission(args.mission)
    named = _designs(args, cat)
    res = simulate_batch([d for _, d in named], m, cat, seed=args.seed)
    if args.log:
        from rover_sim.data.experience import ExperienceLog

        ExperienceLog(args.log).record([d for _, d in named], res, m, cat, terrain_seed=args.seed, run_id="cli")
    if args.json:
        print(json.dumps([{"name": n, **r.summary()} for (n, _), r in zip(named, res)], indent=1))
        return 0
    print(f"mission {m.id}  terrain seed {args.seed}")
    print(f"{'design':16s} {'mode':13s} {'score':>6s} {'progress':>8s} {'sols':>6s} {'min SoC':>7s} {'tip deg':>7s}")
    for (n, _), r in zip(named, res):
        print(
            f"{n:16s} {r.mode.value:13s} {r.score:6.3f} {r.progress:8.0%} {r.time_sols:6.2f} {r.energy_margin:7.2f} {r.stability_margin_deg:7.1f}"
        )
    return 0


def cmd_search(args) -> int:
    """``rover-sim search``: fit a surrogate on random designs, run the GA, and simulate the winners."""
    from rover_sim.catalog.mission import load_mission
    from rover_sim.data.runs import new_run
    from rover_sim.ml.dataset import sample_valid_designs
    from rover_sim.search.genetic import GAConfig, GeneticSearch
    from rover_sim.sim.simulator import simulate_batch

    cat = _cat(real_only=False)
    m = load_mission(args.mission)
    cfg = GAConfig(pop=args.pop, generations=args.generations, seed=args.seed)
    run = new_run(
        "search",
        {"mission": m.id, **cfg.__dict__, "terrain_seed": args.terrain_seed},
        root=Path(args.out) if args.out else None,
        catalog_version=cat.version,
    )

    def fit(ds):
        return np.array([r.score for r in simulate_batch(ds, m, cat, seed=args.terrain_seed)])

    init = sample_valid_designs(cat, m, args.pop, np.random.default_rng(args.seed))
    h = GeneticSearch(cat, m, fit, cfg, initial=init).run()
    best = h.final[int(np.argmax(h.final_fitness))]
    r = simulate_batch([best], m, cat, seed=args.terrain_seed)[0]
    run.write_json(
        "results.json", {"best": best.model_dump(), "result": r.summary(), "best_curve": h.best, "mean_curve": h.mean}
    )
    print(f"best {best.hash}  {r.mode.value}  score {r.score:.3f}  ({run.path})")
    for s, pid in best.parts.items():
        print(f"  {s:11s} {pid}")
    return 0


def cmd_repair(args) -> int:
    """``rover-sim repair``: diagnose and repair a failed design, verifying each step by simulation."""
    from rover_sim.catalog.mission import load_mission
    from rover_sim.data.runs import new_run
    from rover_sim.search.fixing import crippled_perseverance, export_repair_gallery, repair_loop

    cat = _cat(real_only=False)
    m = load_mission(args.mission)
    named = [("crippled Perseverance", crippled_perseverance(cat))] if args.crippled else _designs(args, cat)
    run = new_run(
        "repair",
        {"mission": m.id, "budget": args.budget, "seed": args.seed},
        root=Path(args.out) if args.out else None,
        catalog_version=cat.version,
    )
    cases = []
    for n, d in named:
        t = repair_loop(d, cat, m, budget=args.budget, seed=args.seed)
        cases.append((n, t))
        print(
            f"{n}: {t.start_result.mode.value} ({t.start_result.score:.3f}) -> {t.final_result.mode.value} ({t.final_result.score:.3f}) in {t.sims_used} sims"
        )
        for s in t.steps:
            mark = "kept" if s.accepted else "rejected"
            print(f"  {s.slot}: {s.old} -> {s.new}  [{s.after_mode} {s.after_score:.3f}, {mark}]")
    out = export_repair_gallery(cases, cat, run.path / "gallery")
    run.write_json("results.json", [t.to_json() for _, t in cases])
    print(f"gallery: {out / 'index.html'}")
    return 0


def cmd_report(args) -> int:
    """``rover-sim report``: part credit statistics from the experience log."""
    from rover_sim.data.experience import DEFAULT_DB, ExperienceLog, credit_report

    db = Path(args.db) if args.db else DEFAULT_DB
    if not db.exists():
        sys.exit(f"no experience log at {db}; run `rover-sim simulate --log {db}` first")
    rows = ExperienceLog(db).query(terrain_kind=None if args.terrain == "all" else args.terrain)
    print(credit_report(rows, _cat(real_only=False), args.terrain, min_n=args.min_n))
    return 0


def cmd_generate(args) -> int:
    """``rover-sim generate``: sample designs from the trained CVAE and return only simulator-verified ones."""
    from rover_sim.catalog.mission import load_mission
    from rover_sim.ml import generative as G

    path = Path(args.model) if args.model else G.latest_model()
    if path is None or not (path / "model.json").exists():
        sys.exit("no trained generator; run `python scripts/ml/generative_eval.py` or pass --model DIR")
    cat = _cat(real_only=False)
    gen = G.DesignGenerator.load(path, cat)
    m = load_mission(args.mission)
    guide = None
    if args.guided:
        from rover_sim.ml.surrogate import Ensemble

        sur = sorted(path.glob("surrogate*/model.json"))
        if not sur:
            sys.exit(f"--guided needs a surrogate under {path}/surrogate*/")
        guide = G.SurrogateGuidance(Ensemble.load(sur[0].parent), cat, k=args.k)
    seeds = tuple(range(args.verify_seeds))
    filt = None
    if args.cad_filter:
        from rover_sim.fidelity.design_pipeline import CadFeasibilityFilter

        filt = CadFeasibilityFilter()
    r = G.generate(
        gen,
        m,
        args.n,
        cat,
        temperature=args.temperature,
        guidance=guide,
        seed=args.seed,
        verify_seeds=seeds,
        novel_parts="wheel" if args.novel_wheels else None,
        accept=filt,
    )
    if args.cad or args.mujoco or args.out:
        return _generate_pipeline(args, gen, m, r, seeds, filt)
    if args.json:
        print(
            json.dumps(
                {"model": gen.version, "mission": m.id, "metrics": r.metrics, "top": r.table(args.top)},
                indent=1,
                default=str,
            )
        )
        return 0
    mt = r.metrics
    print(f"generator {gen.version}  mission {m.id}  {len(r.designs)} designs verified on {len(seeds)} terrain seed(s)")
    print(
        f"success {mt['success_rate']:.0%}  robust {mt['robust_success_rate']:.0%}  top-10 {mt['top10_score']:.3f}  "
        f"valid before repair {mt['raw_valid_frac']:.0%}  novelty {mt['novelty']:.0%}  diversity {mt['diversity']:.2f}"
    )
    for row in r.table(args.top):
        print(
            f"  {row['hash']}  score {row['mean_score']:.3f}  {'ROBUST' if row['robust_success'] else '/'.join(row['modes'])}"
        )
    return 0


def _generate_pipeline(args, gen, m, r, seeds, filt) -> int:
    """``generate --cad/--mujoco/--out``: carry the verified designs through CAD and MuJoCo, write files."""
    from rover_sim.fidelity.design_pipeline import run_pipeline

    out = Path(args.out) if args.out else None
    rep = run_pipeline(
        r.designs,
        m,
        r.catalog,
        sim_seeds=seeds,
        cad=args.cad or args.mujoco,
        mujoco=args.mujoco,
        out_dir=out,
        max_drives=args.max_drives,
        sim=(r.scores, r.success, r.modes),
        log=None if args.json else print,
    )
    doc = {
        "model": gen.version,
        "mission": m.id,
        "generation": r.metrics,
        "cad_filter": filt.stats() if filt else None,
        **rep.to_json(),
    }
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    if args.json:
        print(json.dumps(doc, indent=1, default=str))
        return 0
    s = rep.summary()

    def pct(v):
        return "n/a" if v is None else f"{v:.0%}"

    print(f"generator {gen.version}  mission {m.id}  {s['n']} designs")
    print(
        f"fast-sim robust {pct(s['fast_robust_rate'])}  CAD feasible {pct(s['cad_feasible_rate'])} "
        f"(CAD failures among fast-sim passes {pct(s['cad_fail_given_fast_pass'])})  "
        f"MuJoCo pass {pct(s['mujoco_pass_rate'])} of {s['n_driven']}  survive {pct(s['survival_rate'])}"
    )
    if s["cad_failure_modes"]:
        print("CAD failure modes:", ", ".join(f"{k} {v}" for k, v in sorted(s["cad_failure_modes"].items())))
    if out is not None:
        print(f"wrote {out / 'report.json'} and STEP/GLB for {s['n_survivors']} survivor(s)")
    return 0


def cmd_serve(args) -> int:
    """``rover-sim serve``: run and stream mission runs for the web app (see ``rover_sim.server``)."""
    from rover_sim.server import serve

    serve(args.host, args.port, args.db)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``rover-sim`` argument parser with one subcommand per ``cmd_*`` function."""
    p = argparse.ArgumentParser(prog="rover-sim", description="BOGIE rover schematic planning simulator")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, mission=True):
        sp.add_argument("--seed", type=int, default=0)
        if mission:
            sp.add_argument("--mission", default="mars_rocky_v1")

    c = sub.add_parser("catalog", help="list parts and flown-rover reconstructions")
    common(c, mission=False)
    c.add_argument("--synthetic", action="store_true", help="include synthetic variants")
    c.set_defaults(fn=cmd_catalog)

    s = sub.add_parser("simulate", help="simulate flown rovers or designs from a JSON file")
    common(s)
    s.add_argument("--rover", action="append", help="rover id (repeatable); default all")
    s.add_argument("--design", help="JSON file with a design or a list of designs")
    s.add_argument("--json", action="store_true")
    s.add_argument("--log", help="append results to this experience SQLite file")
    s.set_defaults(fn=cmd_simulate)

    g = sub.add_parser("search", help="genetic search with the simulator as fitness")
    common(g)
    g.add_argument("--pop", type=int, default=48)
    g.add_argument("--generations", type=int, default=20)
    g.add_argument("--terrain-seed", type=int, default=0)
    g.add_argument("--out", help="runs root (default runs/)")
    g.set_defaults(fn=cmd_search)

    r = sub.add_parser("repair", help="diagnose and repair failed designs")
    common(r)
    r.add_argument("--crippled", action="store_true", help="demo: Perseverance with Sojourner's battery")
    r.add_argument("--rover", action="append")
    r.add_argument("--design")
    r.add_argument("--budget", type=int, default=8)
    r.add_argument("--out")
    r.set_defaults(fn=cmd_repair)

    rp = sub.add_parser("report", help="part credit report from the experience log")
    common(rp, mission=False)
    rp.add_argument("--db")
    rp.add_argument("--terrain", default="all")
    rp.add_argument("--min-n", type=int, default=1)
    rp.set_defaults(fn=cmd_report)

    gn = sub.add_parser("generate", help="propose new designs with the trained cVAE, then simulate them")
    common(gn)
    gn.add_argument("--n", type=int, default=20)
    gn.add_argument("--temperature", type=float, default=1.0)
    gn.add_argument("--model", help="generator checkpoint dir (default: latest under runs/models/generative)")
    gn.add_argument("--guided", action="store_true", help="rank an 8x pool by surrogate mean - k*std")
    gn.add_argument("--k", type=float, default=1.0)
    gn.add_argument("--novel-wheels", action="store_true", help="also invent new wheel parts")
    gn.add_argument("--verify-seeds", type=int, default=3)
    gn.add_argument("--top", type=int, default=5)
    gn.add_argument("--cad", action="store_true", help="build OpenCascade solids and run CAD feasibility checks")
    gn.add_argument("--cad-filter", action="store_true", help="reject CAD-infeasible proposals and resample")
    gn.add_argument("--mujoco", action="store_true", help="drive CAD-feasible fast-sim successes in MuJoCo")
    gn.add_argument("--max-drives", type=int, default=None, help="cap on MuJoCo drives (~10 s each)")
    gn.add_argument("--out", help="write report.json plus STEP/GLB of survivors to this folder")
    gn.add_argument("--json", action="store_true")
    gn.set_defaults(fn=cmd_generate)

    sv = sub.add_parser("serve", help="local server for the web app's live mission runs (127.0.0.1 only)")
    sv.add_argument("--host", default="127.0.0.1", help="loopback address to bind (non-loopback is refused)")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--db", default=None, help="run database (default runs/studio.sqlite)")
    sv.set_defaults(fn=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``rover-sim`` console script."""
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
