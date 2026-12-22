"""Export Design Studio replays into web/public/data/studio/.

For each mission x scenario: run the design iteration (`search.iterate`), record a MuJoCo drive
of every step's design over the route's hardest window, and write

    studio/index.json                              missions, scenarios, step counts, outcomes
    studio/<mission>/<scenario>.json               header + steps (no trajectories)
    studio/<mission>/<scenario>/step<N>.json       one step's MuJoCo trajectory (loaded lazily)

Usage:
    python scripts/web/export_studio.py                       # default 4 missions x 2 scenarios
    python scripts/web/export_studio.py --missions mars_jezero_real_v1 --scenarios crippled --steps 6
    python scripts/web/export_studio.py --no-drives           # fast-sim only (no MuJoCo)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.paths import WEB_DIR
from rover_sim.search.iterate import SCENARIOS, load_models
from rover_sim.viz.studio import FRAME_DT_S, WINDOW_M, stream_scenario

DEFAULT_MISSIONS = ["mars_jezero_real_v1", "mars_gale_real_v1", "lunar_south_pole_v1", "titan_dunes_v1"]


def _dump(path: Path, obj) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")
    return path.stat().st_size


def past_missions(data_dir: Path) -> list[dict]:
    """One-line outcome per exported mission (from missions.json and each gallery.json):
    gallery success rate, the most common failure mode and the best-scoring design."""
    idx = data_dir / "missions.json"
    if not idx.exists():
        return []
    out = []
    for m in json.loads(idx.read_text(encoding="utf-8"))["missions"]:
        modes = m.get("modes", {})
        fails = {k: v for k, v in modes.items() if k != "SUCCESS"}
        best = None
        gp = data_dir / "missions" / m["id"] / "gallery.json"
        if gp.exists():
            entries = json.loads(gp.read_text(encoding="utf-8"))["entries"]
            if entries:
                b = max(entries, key=lambda e: e["result"]["score"])
                best = {
                    "label": b["label"],
                    "score": b["result"]["score"],
                    "mode": b["result"]["mode"],
                    "mass_kg": b["mass_kg"],
                }
        out.append(
            {
                "id": m["id"],
                "name": m["name"],
                "body": m.get("body", ""),
                "distance_m": m.get("distance_m", 0.0),
                "real_route": bool(m.get("real_route")),
                "designs": m.get("designs", 0),
                "success_rate": round(modes.get("SUCCESS", 0) / max(m.get("designs", 0), 1), 3),
                "key_hazard": max(fails, key=fails.get) if fails else None,
                "best": best,
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--missions", nargs="+", default=DEFAULT_MISSIONS)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=float, default=WINDOW_M)
    ap.add_argument("--frame-dt", type=float, default=FRAME_DT_S)
    ap.add_argument("--no-drives", action="store_true")
    ap.add_argument("--summary-only", action="store_true", help="only refresh the past-missions summary in index.json")
    ap.add_argument("--out", type=Path, default=WEB_DIR / "public" / "data" / "studio")
    a = ap.parse_args()

    if a.summary_only:
        p = a.out / "index.json"
        index = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"missions": []}
        index["past"] = past_missions(a.out.parent)
        _dump(p, index)
        return 0
    cat = experiment_catalog()
    models = load_models(cat, target="single")  # Design Studio scores are single-seed
    print("models:", "; ".join(models.notes), flush=True)
    index = {
        "seed": a.seed,
        "window_m": a.window,
        "catalog": cat.version,
        "proposers": models.available,
        "missions": [],
    }
    old = a.out / "index.json"
    if old.exists():  # keep missions exported earlier that this run does not touch
        prev = json.loads(old.read_text(encoding="utf-8"))
        index["missions"] = [m for m in prev.get("missions", []) if m["id"] not in a.missions]
    for mid in a.missions:
        m = load_mission(mid)
        entry = {"id": mid, "name": m.name, "body": m.body_ref or "", "scenarios": []}
        for sc in a.scenarios:
            t0 = time.time()
            header, steps, drive_bytes = None, [], 0
            sdir = a.out / mid / sc
            for f in sdir.glob("step*.json") if sdir.exists() else []:
                f.unlink()
            for kind, obj in stream_scenario(
                m, sc, cat, models, a.seed, a.steps, not a.no_drives, a.window, a.frame_dt
            ):
                if kind == "header":
                    header = obj
                    continue
                drive = obj.pop("drive", None)
                if drive is not None:
                    drive_bytes += _dump(sdir / f"step{obj['index']}.json", drive)
                    obj["drive_file"] = f"{mid}/{sc}/step{obj['index']}.json"
                    obj["drive_summary"] = {
                        k: drive["result"][k]
                        for k in ("outcome", "distance_m", "max_roll_deg", "max_pitch_deg", "energy_wh", "sim_s")
                    }
                steps.append(obj)
                r = obj["result"]
                print(
                    f"  {mid} {sc} step {obj['index']} {obj['proposer'] or '-':10s} {r['mode']:13s} {r['score']:.3f}"
                    + (f"  mujoco {obj['drive_summary']['outcome']}" if drive is not None else ""),
                    flush=True,
                )
            main_bytes = _dump(a.out / mid / f"{sc}.json", {**header, "steps": steps})
            first, last = steps[0]["result"], steps[-1]["result"]
            entry["scenarios"].append(
                {
                    "id": sc,
                    "label": header["scenario_label"],
                    "file": f"{mid}/{sc}.json",
                    "n_steps": len(steps),
                    "start_mode": first["mode"],
                    "final_mode": last["mode"],
                    "start_score": first["score"],
                    "final_score": last["score"],
                    "bytes": main_bytes + drive_bytes,
                }
            )
            print(
                f"{mid}/{sc}: {len(steps)} steps, {main_bytes / 1024:.0f} KB + drives {drive_bytes / 1024:.0f} KB "
                f"[{time.time() - t0:.0f}s]",
                flush=True,
            )
        index["missions"].append(entry)
    index["past"] = past_missions(a.out.parent)
    _dump(a.out / "index.json", index)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
