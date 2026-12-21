"""Surrogate training/inference: CPU vs the local GPU (CUDA, ROCm, MPS or DirectML).

Run it in the environment that has your GPU backend. On an AMD iGPU under
Windows that is the DirectML venv:

    .venv-gpu\\Scripts\\python scripts/bench/bench_gpu.py

Writes runs/summaries/bench_gpu.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.ml.dataset import build_dataset, sample_valid_designs
from rover_sim.ml.device import describe, torch_device
from rover_sim.ml.surrogate import Ensemble, SurrogateConfig
from rover_sim.paths import RUNS_DIR
from rover_sim.sim.simulator import simulate_batch

SIZES = {  # name: (hidden, layers, batch, epochs)
    "small (default)": (128, 2, 128, 20),
    "wide": (512, 4, 1024, 20),
    "large": (1024, 4, 4096, 20),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=20_000)
    ap.add_argument("--predict", type=int, default=100_000)
    args = ap.parse_args()

    cat = experiment_catalog()
    mission = load_mission("mars_rocky_v1")
    designs = sample_valid_designs(cat, mission, args.rows, np.random.default_rng(0))
    data = build_dataset(designs, simulate_batch(designs, mission, cat, seed=0), cat, mission, {"bench": "gpu"})
    Xp = np.repeat(data.X, int(np.ceil(args.predict / len(data.X))), axis=0)[: args.predict]

    gpu = str(torch_device())
    devices = ["cpu"] + ([gpu] if gpu != "cpu" else [])
    out = {"env": describe(), "rows": len(data.X), "predict_rows": len(Xp), "results": []}
    for name, (h, n_layers, b, e) in SIZES.items():
        for dev in devices:
            cfg = SurrogateConfig(members=5, hidden=h, layers=n_layers, batch=b, epochs=e, device=dev)
            t = time.perf_counter()
            ens = Ensemble.fit(data, cfg)
            fit_s = time.perf_counter() - t
            t = time.perf_counter()
            ens.predict(Xp)
            pred_s = time.perf_counter() - t
            row = {"model": name, "device": dev, "fit_s": round(fit_s, 2), "predict_s": round(pred_s, 2)}
            out["results"].append(row)
            print(row, flush=True)

    path = RUNS_DIR / "summaries" / "bench_gpu.json"
    path.write_text(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
