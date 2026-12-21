"""GNN vs MLP surrogate: can either predict designs built from parts it never trained on?

For each mission (mars_rocky_v1, mars_jezero_delta_v1):

* unseen-parts split: hold out 30% of the synthetic part ids in every slot. Train
  designs are sampled from the catalog *without* them; test designs are sampled
  from the full catalog and must contain at least one held-out part. The MLP
  ensemble encodes parts one-hot (held-out columns are never active in
  training); the GraphEnsemble describes each part by its attributes.
* random split: 2000/500 random designs from the full catalog, the usual setting.

Reports score MAE (vs a train-mean baseline), failure-mode accuracy, and
2-sigma coverage of the ensemble spread. Writes runs/summaries/gnn_vs_mlp.json
and runs/summaries/gnn_vs_mlp.png.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.data.runs import RUNS_DIR, dumps
from rover_sim.ml.dataset import build_dataset, sample_valid_designs
from rover_sim.ml.gnn import GNNConfig, GraphEnsemble
from rover_sim.ml.surrogate import N_MODES, Ensemble, SurrogateConfig
from rover_sim.sim.simulator import simulate_batch
from rover_sim.viz.plots import BASALT, INK, PAPER, RUST, _style

N_TRAIN, N_TEST, HOLDOUT, SEED = 2000, 500, 0.30, 0
MISSIONS = ("mars_rocky_v1", "mars_jezero_delta_v1")
MLP_CFG = SurrogateConfig(epochs=200)
GNN_CFG = GNNConfig(epochs=100, batch=256, lr=3e-3)

t_start = time.time()
cat = experiment_catalog()
rng = np.random.default_rng(SEED)
held: set[str] = set()
for s in SLOTS:
    syn = [p.id for p in cat.by_slot[s] if p.synthetic]
    held |= set(rng.choice(syn, int(round(HOLDOUT * len(syn))), replace=False).tolist())
seen_cat = Catalog([p for p in cat.parts if p.id not in held], list(cat.rovers.values()), cat.version + "-seen")


def dataset(designs, mission, tag):
    res = simulate_batch(designs, mission, cat, seed=0)
    return build_dataset(designs, res, cat, mission, {"mission": mission.id, "split": tag})  # one-hot over FULL catalog


def metrics(pred, test, base):
    err = pred.score_mean - test.score
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "baseline_mae": float(np.abs(test.score - base).mean()),
        "mode_accuracy": float((pred.mode_probs.argmax(1) == test.mode).mean()),
        "mode_majority_rate": float(np.bincount(test.mode, minlength=N_MODES).max() / len(test)),
        "coverage_2sigma": float((np.abs(err) <= 2 * pred.score_std).mean()),
        "mean_std": float(pred.score_std.mean()),
    }


def compare(train, test, mission):
    base = float(train.score.mean())
    t0 = time.time()
    mlp = Ensemble.fit(train, MLP_CFG)
    t1 = time.time()
    gnn = GraphEnsemble.fit(train, GNN_CFG, seen_cat if train.meta["split"] == "unseen" else cat, mission)
    t2 = time.time()
    out = {
        "mlp": metrics(mlp.predict(test.X), test, base) | {"fit_seconds": t1 - t0},
        "gnn": metrics(gnn.predict_designs(test.designs, mission, cat), test, base) | {"fit_seconds": t2 - t1},
        "n_train": len(train),
        "n_test": len(test),
    }
    return out, mlp, gnn


results = {
    "config": {
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "holdout_frac": HOLDOUT,
        "n_heldout_parts": len(held),
        "mlp": MLP_CFG.__dict__,
        "gnn": GNN_CFG.__dict__,
        "catalog": cat.version,
    },
    "missions": {},
}
for mid in MISSIONS:
    mission = load_mission(mid)
    r = np.random.default_rng(SEED + 1)
    # unseen-parts split
    tr = dataset(sample_valid_designs(seen_cat, mission, N_TRAIN, r), mission, "unseen")
    pool = sample_valid_designs(cat, mission, 3 * N_TEST, r)
    te_designs = [d for d in pool if any(pid in held for pid in d.parts.values())][:N_TEST]
    te = dataset(te_designs, mission, "unseen_test")
    unseen, mlp, gnn = compare(tr, te, mission)
    # MAE by how many held-out parts a test design carries
    k = np.array([sum(pid in held for pid in d.parts.values()) for d in te.designs])
    pm, pg = mlp.predict(te.X).score_mean, gnn.predict_designs(te.designs, mission, cat).score_mean
    unseen["mae_by_n_heldout"] = {
        str(b): {
            "n": int((sel := (k == b) if b < 4 else (k >= 4)).sum()),
            "mlp": float(np.abs(pm - te.score)[sel].mean()),
            "gnn": float(np.abs(pg - te.score)[sel].mean()),
        }
        for b in (1, 2, 3, 4)
        if ((k == b) if b < 4 else (k >= 4)).any()
    }
    # random split
    allds = dataset(sample_valid_designs(cat, mission, N_TRAIN + N_TEST, r), mission, "random")
    idx = r.permutation(len(allds))
    sub = lambda ii: type(allds)(
        allds.X[ii],
        allds.score[ii],
        allds.mode[ii],
        allds.margins[ii],  # noqa: E731
        [allds.hashes[i] for i in ii],
        [allds.designs[i] for i in ii],
        allds.meta,
    )
    rand, _, _ = compare(sub(idx[:N_TRAIN]), sub(idx[N_TRAIN:]), mission)
    results["missions"][mid] = {"unseen_parts": unseen, "random_split": rand}
    for name, res in (("unseen", unseen), ("random", rand)):
        print(mid, name, {m: {k: round(v, 3) for k, v in res[m].items()} for m in ("mlp", "gnn")}, flush=True)

results["runtime_seconds"] = time.time() - t_start
out_dir = RUNS_DIR / "summaries"
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "gnn_vs_mlp.json").write_text(dumps(results), encoding="utf-8")

# figure: MAE / mode accuracy / coverage, grouped by mission x split
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=PAPER)
groups = [(mid, sp) for mid in MISSIONS for sp in ("unseen_parts", "random_split")]
labels = [f"{mid.replace('_v1', '').replace('mars_', '')}\n{sp.replace('_', ' ')}" for mid, sp in groups]
x = np.arange(len(groups))
for ax, (key, title) in zip(
    axes,
    (
        ("mae", "Score MAE (lower better)"),
        ("mode_accuracy", "Failure-mode accuracy"),
        ("coverage_2sigma", "2-sigma coverage (target ~0.95)"),
    ),
):
    for j, (model, col) in enumerate((("mlp", BASALT), ("gnn", RUST))):
        v = [results["missions"][m][sp][model][key] for m, sp in groups]
        ax.bar(x + (j - 0.5) * 0.38, v, 0.38, color=col, label=model.upper())
    if key == "mae":
        ax.scatter(
            x,
            [results["missions"][m][sp]["mlp"]["baseline_mae"] for m, sp in groups],
            marker="_",
            s=400,
            color=INK,
            label="train-mean baseline",
            zorder=3,
        )
    if key == "coverage_2sigma":
        ax.axhline(0.95, color=INK, lw=0.8, ls="--")
    _style(ax, title, "", key)
    ax.set_xticks(x, labels, fontsize=8)
axes[0].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(out_dir / "gnn_vs_mlp.png", dpi=150, facecolor=PAPER)
print(f"done in {results['runtime_seconds']:.0f}s")
