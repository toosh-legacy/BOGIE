"""Build the training corpus, or measure what it is worth.

    python scripts/data/build_corpus.py build --size 100000 --missions all --seeds 3 --workers 12 --version c1
    python scripts/data/build_corpus.py value --version c1 --workers 12

`--size` is the total number of (design, mission) pairs; each is simulated on `--seeds` terrain seeds.
Output goes to runs/corpus/<version>/ (runs/ is gitignored). Re-running `build` with the same
arguments resumes. `value` trains MLP ensembles (and a GNN on one mission) on 5k uniform vs 5k
smart-sampled vs the full corpus and writes runs/summaries/corpus_value.json + .png.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rover_sim.catalog.mission import MISSION_DIR, load_mission  # noqa: E402
from rover_sim.data import datagen as dg  # noqa: E402


def _missions(arg: str):
    ids = sorted(p.stem for p in MISSION_DIR.glob("*.yaml")) if arg == "all" else arg.split(",")
    out = []
    for i in ids:
        try:
            out.append(load_mission(i))
        except Exception as e:  # a mission being edited concurrently may not validate
            print(f"skip mission {i}: {e}")
    return out


def cmd_build(a):
    from rover_sim.catalog.experiment import experiment_catalog

    out = dg.CORPUS_ROOT / a.version
    cat = experiment_catalog(a.variants) if not (out / "catalog.pkl").exists() else dg.corpus_catalog(a.version)
    if (out / "config.json").exists():
        ms = [
            dg.corpus_mission(a.version, m) for m in json.loads((out / "config.json").read_text())["config"]["missions"]
        ]
    else:
        ms = _missions(a.missions)
    per = a.size // len(ms)
    print(
        f"corpus {a.version}: {len(ms)} missions x {per} designs x {a.seeds} seeds = {len(ms) * per * a.seeds} sims; catalog {cat.version}"
    )
    t0 = time.time()
    for attempt in range(a.retries + 1):  # the build is resumable: a crashed pool just restarts where it stopped
        try:
            card = dg.build_corpus(
                out,
                cat,
                ms,
                per,
                seeds=tuple(range(a.seeds)),
                workers=a.workers,
                chunk=a.chunk,
                rounds=a.rounds,
                seed=a.seed,
                surrogate_epochs=a.epochs,
                pool_factor=a.pool_factor,
                gnn_committee=a.gnn_committee,
                log_experience=a.log_experience,
                progress=lambda *x: print(f"{time.time() - t0:7.1f}s", *x, flush=True),
                chunk_timeout_s=a.chunk_timeout,
            )
            break
        except Exception as e:  # noqa: BLE001
            if attempt == a.retries:
                raise
            print(f"build attempt {attempt} failed ({type(e).__name__}: {e}); resuming", flush=True)
    print(
        json.dumps(
            {
                k: card[k]
                for k in (
                    "rows",
                    "sims_this_call",
                    "wall_seconds_this_call",
                    "sims_per_second_this_call",
                    "rows_per_mode",
                    "designs_per_strategy_total",
                )
            },
            indent=2,
        )
    )


# ----------------------------------------------------------------------------- value experiment
def _fresh_tests(version, cat, ms, n_per_mission, seeds, workers, exclude, seed=12345):
    """Uniform designs never in the corpus, simulated on the same seeds -> (uniform test, boundary-heavy test)."""
    tmp = dg.CORPUS_ROOT / f"{version}__testpool"
    dg.build_corpus(
        tmp,
        cat,
        ms,
        n_per_mission,
        seeds=seeds,
        mix={"uniform_valid": 1.0},
        workers=workers,
        seed=seed,
        progress=lambda *x: None,
    )
    agg = dg.load_corpus(tmp.name, aggregate=True)
    keep = np.flatnonzero([h not in exclude for h in agg.hashes])
    agg = dg.subset(agg, keep)
    sf = agg.meta["success_frac"]
    bnd = np.flatnonzero(((sf > 0) & (sf < 1)) | ((agg.score > 0.35) & (agg.score < 0.6)))
    return agg, dg.subset(agg, bnd)


def _metrics(pred, test):
    from sklearn.metrics import roc_auc_score

    err = pred.score_mean - test.score
    y = test.meta["success_frac"] >= 0.5
    out = {
        "n": len(test),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "mode_acc": float((pred.mode_probs.argmax(1) == test.mode).mean()),
        "success_acc": float(((pred.score_mean >= 0.5) == y).mean()),
    }
    if 0 < y.mean() < 1:
        out["success_auc"] = float(roc_auc_score(y, pred.score_mean))
    return out


def cmd_value(a):
    import torch

    from rover_sim.ml.surrogate import Ensemble, SurrogateConfig

    torch.set_num_threads(a.threads)
    t0 = time.time()
    full = dg.load_corpus(a.version, aggregate=True)
    tr, va, te = dg.split_by_hash(full)
    cat = dg.corpus_catalog(a.version)
    mids = list(full.meta["missions"])
    ms = [dg.corpus_mission(a.version, m) for m in mids]
    print(f"{time.time() - t0:.0f}s loaded {len(full)} design-mission rows; train {len(tr)}")
    seeds = tuple(json.loads((dg.CORPUS_ROOT / a.version / "config.json").read_text())["config"]["seeds"])
    uni_test, bnd_test = _fresh_tests(a.version, cat, ms, a.test_per_mission, seeds, a.workers, set(full.hashes))
    print(f"{time.time() - t0:.0f}s test sets: uniform {len(uni_test)}, boundary {len(bnd_test)}")
    rng = np.random.default_rng(0)
    strat = tr.meta["strategy"]
    u_idx = np.flatnonzero(strat == "uniform_valid")
    s_idx = np.flatnonzero(strat != "uniform_valid")
    arms = {
        "a_uniform_small": dg.subset(tr, rng.choice(u_idx, min(a.n_small, len(u_idx)), replace=False)),
        "b_smart_small": dg.subset(tr, rng.choice(s_idx, min(a.n_small, len(s_idx)), replace=False)),
        "c_full": tr,
    }
    res = {
        "corpus": a.version,
        "train_rows_full": len(tr),
        "test": {"uniform": len(uni_test), "boundary": len(bnd_test)},
        "label": "seed-mean score over the corpus terrain seeds; success = success_frac >= 0.5",
        "mlp": {},
        "gnn": {},
    }
    for name, d in arms.items():
        n = len(d)
        epochs = 200 if n <= 10_000 else max(8, int(200 * 5000 / n * 2))
        cfg = SurrogateConfig(
            members=5, hidden=128, epochs=epochs, batch=128 if n <= 10_000 else 512, seed=0, device="cpu"
        )
        t1 = time.time()
        ens = Ensemble.fit(d, cfg)
        res["mlp"][name] = {
            "n_train": n,
            "epochs": epochs,
            "fit_s": round(time.time() - t1, 1),
            "uniform": _metrics(ens.predict(uni_test.X), uni_test),
            "boundary": _metrics(ens.predict(bnd_test.X), bnd_test),
            "strategy_mix": {k: int(v) for k, v in zip(*np.unique(d.meta["strategy"], return_counts=True))},
        }
        print(
            f"{time.time() - t0:.0f}s MLP {name}: {json.dumps(res['mlp'][name]['uniform'])} | boundary {json.dumps(res['mlp'][name]['boundary'])}",
            flush=True,
        )
    if a.gnn_mission:
        from rover_sim.ml.gnn import GNNConfig, GraphEnsemble

        gm = a.gnn_mission
        mis = dg.corpus_mission(a.version, gm)
        sel = lambda d: dg.subset(d, np.flatnonzero(d.meta["mission_ids"] == gm))  # noqa: E731
        ut, bt = sel(uni_test), sel(bnd_test)
        trm = sel(tr)
        st = trm.meta["strategy"]
        ng = a.gnn_small
        garms = {
            "a_uniform_small": dg.subset(
                trm,
                rng.choice(
                    np.flatnonzero(st == "uniform_valid"), min(ng, int((st == "uniform_valid").sum())), replace=False
                ),
            ),
            "b_smart_small": dg.subset(
                trm,
                rng.choice(
                    np.flatnonzero(st != "uniform_valid"), min(ng, int((st != "uniform_valid").sum())), replace=False
                ),
            ),
            "c_full": trm,
        }
        for name, d in garms.items():
            d.meta["mission"] = gm
            t1 = time.time()
            g = GraphEnsemble.fit(
                d,
                GNNConfig(
                    members=3, epochs=a.gnn_epochs if len(d) <= 5000 else max(10, a.gnn_epochs * 3000 // len(d)), seed=0
                ),
                cat=cat,
                mission=mis,
                device="cpu",
            )
            res["gnn"][name] = {
                "mission": gm,
                "n_train": len(d),
                "fit_s": round(time.time() - t1, 1),
                "uniform": _metrics(g.predict_designs(ut.designs, mis), ut),
                "boundary": _metrics(g.predict_designs(bt.designs, mis), bt),
            }
            print(f"{time.time() - t0:.0f}s GNN {name}: {json.dumps(res['gnn'][name])}", flush=True)
    out = Path(a.out) if a.out else ROOT / "runs" / "summaries"
    out.mkdir(parents=True, exist_ok=True)
    (out / "corpus_value.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    _plot(res, out / "corpus_value.png")
    print(f"wrote {out / 'corpus_value.json'}")


def _plot(res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in ("mlp", "gnn") if res[m]]
    fig, axes = plt.subplots(len(models), 2, figsize=(9, 3.2 * len(models)), squeeze=False)
    colors = {"a_uniform_small": "#8a8f98", "b_smart_small": "#3b6fd4", "c_full": "#1f9e6e"}
    for r, m in enumerate(models):
        for c, (metric, lab) in enumerate(
            (("mae", "score MAE (lower is better)"), ("success_acc", "success accuracy"))
        ):
            ax = axes[r, c]
            arms = list(res[m])
            x = np.arange(2)
            for k, arm in enumerate(arms):
                vals = [res[m][arm][t][metric] for t in ("uniform", "boundary")]
                ax.bar(
                    x + (k - 1) * 0.26, vals, 0.26, color=colors.get(arm), label=f"{arm} (n={res[m][arm]['n_train']})"
                )
            ax.set_xticks(x, ["uniform test", "boundary-heavy test"])
            ax.set_title(f"{m.upper()}: {lab}", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0 and c == 0:
                ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--size", type=int, default=100_000)
    b.add_argument("--missions", default="all")
    b.add_argument("--seeds", type=int, default=3)
    b.add_argument("--workers", type=int, default=12)
    b.add_argument("--version", default="c1")
    b.add_argument("--chunk", type=int, default=500)
    b.add_argument("--rounds", type=int, default=2)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--epochs", type=int, default=20, help="quick-surrogate epochs for active stages")
    b.add_argument("--pool-factor", type=int, default=4)
    b.add_argument("--variants", type=int, default=15, help="synthetic variants per slot in the catalog")
    b.add_argument("--gnn-committee", action="store_true", help="add a small GNN to the uncertainty committee")
    b.add_argument("--retries", type=int, default=3)
    b.add_argument("--chunk-timeout", type=float, default=900.0)
    b.add_argument("--log-experience", default=None, help="also record into this SQLite ExperienceLog")
    v = sub.add_parser("value")
    v.add_argument("--version", default="c1")
    v.add_argument("--workers", type=int, default=12)
    v.add_argument("--threads", type=int, default=8)
    v.add_argument("--n-small", type=int, default=5000)
    v.add_argument("--test-per-mission", type=int, default=3000)
    v.add_argument("--gnn-mission", default="mars_jezero_delta_v1")
    v.add_argument("--gnn-epochs", type=int, default=60)
    v.add_argument("--out", default=None)
    v.add_argument("--gnn-small", type=int, default=3000, help="rows in the GNN small arms (one mission)")
    a = p.parse_args(argv)
    (cmd_build if a.cmd == "build" else cmd_value)(a)


if __name__ == "__main__":
    main()
