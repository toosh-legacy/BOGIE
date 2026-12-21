"""Accelerator benchmark: PyTorch surrogate and JAX physics on whatever device is present.

    python scripts/bench/bench_accel.py [--designs 10000] [--quick]

(a) surrogate training + inference on rover_sim.ml.device.torch_device() vs CPU
(b) NumPy drive_segments vs JAX jit/vmap, N designs x 1000 segments, both drive models
(c) jax.grad sensitivity of perseverance's traverse energy and time to wheel size and speed

Writes runs/summaries/bench_accel.json. Same script on a laptop CPU and an NVIDIA GPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _t(fn, reps=1):
    best = float("inf")
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def bench_surrogate(cat, quick: bool) -> dict:
    import torch

    from rover_sim.catalog.mission import load_mission
    from rover_sim.ml.dataset import generate_dataset
    from rover_sim.ml.device import torch_device
    from rover_sim.ml.surrogate import Ensemble, SurrogateConfig

    m = load_mission("mars_rocky_v1")
    data = generate_dataset(cat, m, n=600 if quick else 2000, seed=3)
    cfg = SurrogateConfig(members=5, hidden=128, epochs=10 if quick else 60, batch=256, seed=0)
    Xq = np.tile(data.X, (max(1, 100_000 // len(data.X)), 1))
    out = {"n_train": len(data.X), "n_infer": len(Xq), "config": dataclasses.asdict(cfg)}
    devices = ["cpu"]
    acc = str(torch_device())
    if acc != "cpu":
        devices.append(acc)
    for dev in devices:
        c = dataclasses.replace(cfg, device=dev)
        t_fit, ens = _t(lambda: Ensemble.fit(data, c))
        ens.predict(Xq[:1000])  # warm-up
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_pred, _ = _t(lambda: ens.predict(Xq), reps=3)
        out[dev] = {"fit_s": t_fit, "predict_s": t_pred, "predict_rows_per_s": len(Xq) / t_pred}
        print(f"  surrogate [{dev:>6}] fit {t_fit:7.2f}s   predict {len(Xq)} rows {t_pred:6.3f}s")
    if len(devices) == 1:
        out["note"] = "no accelerator found; CPU only"
    return out


def _route(mission, n_seg: int, seed: int = 0):
    from rover_sim.sim.terrain import generate_terrain

    t = generate_terrain(mission.terrain, seed)
    reps = -(-n_seg // len(t.slope_deg))
    fix = lambda a: None if a is None else np.tile(a, reps)[:n_seg]  # noqa: E731
    return dataclasses.replace(
        t,
        slope_deg=fix(t.slope_deg),
        slip=fix(t.slip),
        side_slope_deg=fix(t.side_slope_deg),
        soft=fix(t.soft),
        rock_field=fix(t.rock_field),
        x_m=fix(t.x_m),
    )


def bench_physics(cat, n_designs: int, n_seg: int, quick: bool) -> dict:
    import jax
    import jax.numpy as jnp

    from rover_sim.catalog.mission import load_mission
    from rover_sim.ml.dataset import sample_valid_designs
    from rover_sim.sim import jax_physics as J
    from rover_sim.sim import physics as P

    out = {"n_designs": n_designs, "n_segments": n_seg, "jax_backend": jax.default_backend()}
    for mid in ("mars_rocky_v1", "mars_jezero_delta_v1"):
        m = load_mission(mid)
        terr = _route(m, n_seg)
        base = sample_valid_designs(cat, m, 500, np.random.default_rng(0))
        p = P.design_params(base, cat, m).take(np.arange(n_designs) % len(base))
        jp, route, ms = J.to_jax(p), J.terrain_arrays(m, terr), J.mission_static(m)

        t_np, ref = _t(lambda: P.drive_segments(p, terr.slope_deg, terr.slip, m, terr.soft))
        run = lambda: jax.block_until_ready(J.drive_segments(jp, route, ms))  # noqa: E731
        t_first, _ = _t(run)
        t_jax, res = _t(run, reps=1 if quick else 3)
        err = float(np.max(np.abs(np.asarray(res[1]) - ref.power_w) / np.maximum(np.abs(ref.power_w), 1e-9)))
        tot = lambda: jax.block_until_ready(J.traverse_totals(jp, route, ms))  # noqa: E731
        tot()
        t_tot, _ = _t(tot, reps=1 if quick else 3)
        # float32 variant: what a consumer GPU would prefer
        jp32 = jax.tree_util.tree_map(lambda a: a.astype(jnp.float32), jp)
        r32 = jax.tree_util.tree_map(lambda a: a.astype(jnp.float32), route)
        run32 = lambda: jax.block_until_ready(J.drive_segments(jp32, r32, ms))  # noqa: E731
        run32()
        t_32, _ = _t(run32, reps=1 if quick else 3)
        out[mid] = {
            "drive_model": m.drive_model,
            "numpy_s": t_np,
            "jax_first_call_s": t_first,
            "jax_s": t_jax,
            "jax_f32_s": t_32,
            "jax_traverse_totals_s": t_tot,
            "speedup": t_np / t_jax,
            "design_segments_per_s_jax": n_designs * n_seg / t_jax,
            "max_rel_err_power": err,
        }
        print(
            f"  {mid:<22} ({m.drive_model:<14}) numpy {t_np:7.2f}s  jax {t_jax:7.3f}s "
            f"(first {t_first:.2f}s, f32 {t_32:.3f}s)  x{t_np / t_jax:5.1f}  rel err {err:.1e}"
        )
    return out


def bench_grad(cat) -> dict:
    import jax
    import jax.numpy as jnp

    from rover_sim.catalog.design import from_rover
    from rover_sim.catalog.mission import load_mission
    from rover_sim.sim import jax_physics as J
    from rover_sim.sim import physics as P
    from rover_sim.sim.terrain import generate_terrain

    names = ("wheel_d", "wheel_w", "speed_frac")
    out = {}
    print(
        f"  {'mission':<22} {'quantity':<16} " + " ".join(f"{'d/d ' + n:>14}" for n in names) + "   (elasticity in [])"
    )
    for mid in ("mars_rocky_v1", "mars_jezero_delta_v1"):
        m = load_mission(mid)
        t = generate_terrain(m.terrain, 0)
        p0 = J.take(J.to_jax(P.design_params([from_rover(cat, "perseverance")], cat, m)), 0)
        route, ms = J.terrain_arrays(m, t), J.mission_static(m)
        x0 = jnp.array([p0[n] for n in names])

        def totals(x):
            return J.traverse_one(J.with_design(p0, wheel_d=x[0], wheel_w=x[1], speed_frac=x[2]), route, ms)

        vals = jax.jit(totals)(x0)
        row = {"x": {n: float(x0[i]) for i, n in enumerate(names)}}
        for q in ("drive_energy_wh", "drive_time_h"):
            g = np.asarray(jax.jit(jax.grad(lambda x: totals(x)[q]))(x0))
            el = g * np.asarray(x0) / float(vals[q])
            row[q] = {
                "value": float(vals[q]),
                "grad": dict(zip(names, map(float, g))),
                "elasticity": dict(zip(names, map(float, el))),
            }
            print(f"  {mid:<22} {q:<16} " + " ".join(f"{gi:>9.1f} [{ei:+.2f}]" for gi, ei in zip(g, el)))
        out[mid] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", type=int, default=10_000)
    ap.add_argument("--segments", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="small sizes, for a smoke run")
    ap.add_argument("--skip-surrogate", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.designs = min(a.designs, 1000)

    from rover_sim.catalog.experiment import experiment_catalog
    from rover_sim.ml.device import describe

    desc = describe()
    print("device:", json.dumps(desc))
    cat = experiment_catalog()
    report = {"device": desc}
    if not a.skip_surrogate:
        print("(a) surrogate ensemble")
        report["surrogate"] = bench_surrogate(cat, a.quick)
    print(f"(b) drive physics, {a.designs} designs x {a.segments} segments")
    report["physics"] = bench_physics(cat, a.designs, a.segments, a.quick)
    print("(c) jax.grad sensitivities, perseverance")
    report["sensitivity"] = bench_grad(cat)
    path = ROOT / "runs" / "summaries" / "bench_accel.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
