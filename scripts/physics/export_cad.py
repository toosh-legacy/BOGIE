"""Export B-rep CAD (STEP, STL, GLB) of the 7 flown rovers plus geometric checks.

    python scripts/physics/export_cad.py [--grousers N]

Writes runs/cad/<rover>.step|.stl, web/public/data/cad/<design.hash>.glb and
runs/summaries/cad_checks.json. Needs `pip install build123d` (OpenCascade).
"""

import argparse
import json
import time
from pathlib import Path

from rover_sim.catalog.design import from_rover
from rover_sim.catalog.parts import load_catalog
from rover_sim.geometry.cad import (
    build_rover_solid,
    export_glb_file,
    export_step_file,
    export_stl_file,
    run_checks,
)

ROOT = Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser()
ap.add_argument("--grousers", type=int, default=12, help="grouser ribs per wheel (0 = plain cylinders)")
a = ap.parse_args()

cat = load_catalog()
out_cad = ROOT / "runs" / "cad"
out_glb = ROOT / "web" / "public" / "data" / "cad"
summary: dict = {"catalog_version": cat.version, "units": "m", "frame": "x fwd, y left, z up", "rovers": {}}
print(
    f"{'rover':13s} {'hash':16s} {'solids':>6s} {'bbox dx%':>8s} {'bbox dz%':>8s} "
    f"{'body-gnd':>8s} {'wheel gap':>9s} {'collide':>7s} {'dCoM cm':>7s}"
)
for rid in cat.rovers:
    t0 = time.time()
    d = from_rover(cat, rid)
    cad = build_rover_solid(d, cat, grousers=a.grousers)
    chk = run_checks(cad)
    step = export_step_file(cad, out_cad / f"{rid}.step")
    stl = export_stl_file(cad, out_cad / f"{rid}.stl")
    glb = export_glb_file(cad, out_glb / f"{d.hash}.glb")
    chk["files"] = {
        k: str(p.relative_to(ROOT)).replace("\\", "/") for k, p in (("step", step), ("stl", stl), ("glb", glb))
    }
    summary["rovers"][rid] = chk
    c, b, m = chk["clearance"], chk["bbox"]["span_rel_err"], chk["mass"]
    print(
        f"{rid:13s} {d.hash:16s} {chk['solids']:6d} {100 * b['x']:8.1f} {100 * b['z']:8.1f} "
        f"{c['body_ground_m']:8.3f} {c['min_wheel_gap_m']:9.3f} {str(c['collides']):>7s} "
        f"{100 * m['com_delta_m']:7.1f}  ({time.time() - t0:.1f}s)"
    )

p = ROOT / "runs" / "summaries" / "cad_checks.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("wrote", p)
