"""Evaluate the conditional-VAE design generator against baselines at equal simulator budgets.

    python scripts/generative_eval.py                 # full run (~5-15 min on CPU)
    python scripts/generative_eval.py --quick         # smoke run

Methods, each proposing `--budget` designs per mission (every one simulated on terrain seeds 0,1,2):
  random            uniform random valid designs (rejection sampling)
  random+surrogate  8x random pool, keep the top `budget` by surrogate mean - 1*std
  cvae              cVAE samples (temperature 1), repaired + deduped
  cvae+surrogate    8x cVAE pool, keep the top `budget` by surrogate mean - 1*std
  cvae_ask_fail     cVAE conditioned on success=0, quality=0.1 (sanity check of the conditioning)
  cvae_novel_wheel  cVAE + new wheels from the attribute head (+ surrogate ranking via parent wheel)
  ga (reference)    genetic search with the simulator (seed 0) as fitness, pop 20 x 10 evaluations = 200 sims

The cVAE and surrogate are trained WITHOUT the holdout mission (default titan_dunes_v1).
Outputs runs/summaries/generative_eval.{json,png}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rover_sim import datagen as dg  # noqa: E402
from rover_sim import generative as G  # noqa: E402
from rover_sim.compat import check_compatibility, resolve  # noqa: E402
from rover_sim.dataset import sample_valid_designs  # noqa: E402
from rover_sim.design import random_design  # noqa: E402
from rover_sim.search import GAConfig, GeneticSearch  # noqa: E402
from rover_sim.simulator import simulate_batch  # noqa: E402
from rover_sim.surrogate import Ensemble, SurrogateConfig  # noqa: E402

MISSIONS = ["mars_jezero_delta_v1", "mars_global_storm_v1", "europa_ice_v1", "lunar_south_pole_v1"]
HOLDOUT = "titan_dunes_v1"
SEEDS = (0, 1, 2)
METHODS = ["random", "random+surrogate", "cvae", "cvae+surrogate", "cvae_novel_wheel", "ga", "cvae_ask_fail"]


def random_validity(cat, m, rng, n=3000) -> float:
    ok = 0
    for _ in range(n):
        d = random_design(cat, rng)
        ok += not check_compatibility(resolve(cat, d.parts), m, d.array_tilt_deg)
    return ok / n


def nn_ham(gen, designs) -> float:
    return float(G.nearest_train_hamming(G.part_indices(designs, gen.enc), gen.train_idx).mean())


def run_ga(gen, cat, m, budget, seed, combos):
    pop = 20
    cfg = GAConfig(pop=pop, generations=budget // pop - 1, elite=2, seed=10_000 + seed)
    seq = []

    def fit(ds):
        r = simulate_batch(ds, m, cat, seed=0)
        seq.extend((d, x.completed) for d, x in zip(ds, r))
        return np.array([x.score for x in r])

    GeneticSearch(cat, m, fit, cfg).run()
    succ0 = np.array([s for _, s in seq])
    uniq = list({d.hash: d for d, _ in seq}.values())
    scores, succ, _ = G.verify(uniq, m, cat, SEEDS)
    met = G.design_metrics(uniq, scores, succ, combos)
    met["nn_train_hamming_mean"] = nn_ham(gen, uniq)
    met.update(n_sims_search=len(seq), success_rate=float(succ0.mean()),
               sims_to_first_success=int(np.argmax(succ0)) + 1 if succ0.any() else None, raw_valid_frac=None)
    return met


def evaluate_mission(gen, guide, cat, m, budget, seed, holdout):
    rng = np.random.default_rng(10_000 + seed)  # offset: the corpus's own uniform sampler used small seeds
    combos = gen.train_combos
    out = {}
    t = time.time()
    rand = sample_valid_designs(cat, m, budget * 8, rng)
    rv = random_validity(cat, m, np.random.default_rng(seed + 99))
    for name, ds in (("random", rand[:budget]),
                     ("random+surrogate", [rand[i] for i in np.argsort(-guide(rand, m), kind="stable")[:budget]])):
        sc, su, _ = G.verify(ds, m, cat, SEEDS)
        out[name] = {**G.design_metrics(ds, sc, su, combos), "raw_valid_frac": rv, "nn_train_hamming_mean": nn_ham(gen, ds)}
    for name, kw in (("cvae", {}), ("cvae+surrogate", {"guidance": guide}),
                     ("cvae_novel_wheel", {"guidance": guide, "novel_parts": "wheel"}),
                     ("cvae_ask_fail", {"success": 0.0, "quality": 0.1})):
        r = G.generate(gen, m, budget, cat, temperature=1.0, seed=seed, verify_seeds=SEEDS, **kw)
        out[name] = r.metrics
    out["ga"] = run_ga(gen, cat, m, budget, seed, combos)
    for k in out:
        out[k]["holdout"] = holdout
    print(f"  {m.id} seed {seed}: " + "  ".join(f"{k}={v['robust_success_rate']:.2f}/{v['top10_score']:.3f}" for k, v in out.items())
          + f"  ({time.time() - t:.0f}s)", flush=True)
    return out


def summarise(runs: dict) -> dict:
    """runs[mission][seed][method] -> mean/std over seeds."""
    keys = ["success_rate", "robust_success_rate", "mean_score", "top10_score", "best_score", "novelty", "diversity",
            "raw_valid_frac", "sims_to_first_success", "nn_train_hamming_mean"]
    out = {}
    for mid, seeds in runs.items():
        out[mid] = {}
        for meth in METHODS:
            rows = [seeds[s][meth] for s in seeds]
            out[mid][meth] = {}
            for k in keys:
                vals = [r.get(k) for r in rows]
                vals = [v for v in vals if v is not None]
                if vals:
                    out[mid][meth][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
                if k == "sims_to_first_success":
                    out[mid][meth]["never_succeeded"] = sum(r.get(k) is None for r in rows)
    return out


def plot(summary: dict, path: Path, holdout: str):
    from rover_sim import plots as P
    import matplotlib.pyplot as plt

    meths = ["random", "random+surrogate", "cvae", "cvae+surrogate", "cvae_novel_wheel", "ga"]
    colors = [P.BASALT, P.CONTOUR, P.OCHRE, P.RUST, P.SAGE, P.INK2]
    mids = list(summary)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), facecolor=P.PAPER)
    x = np.arange(len(mids))
    w = 0.8 / len(meths)
    labels = [m.replace("_v1", "") + (" (held out)" if m == holdout else "") for m in mids]
    for ax, key, title, ylab in ((axes[0, 0], "robust_success_rate", "Robust success (all 3 terrain seeds)", "fraction of designs"),
                                 (axes[0, 1], "top10_score", "Top-10 simulated score", "mean score"),
                                 (axes[1, 0], "sims_to_first_success", "Simulations to first success", "sims (log)")):
        for j, (mt, c) in enumerate(zip(meths, colors)):
            v = [summary[mid][mt].get(key, {}).get("mean", np.nan) for mid in mids]
            e = [summary[mid][mt].get(key, {}).get("std", 0) for mid in mids]
            ax.bar(x + (j - len(meths) / 2 + 0.5) * w, v, w, yerr=e, color=c, label=mt, error_kw={"lw": 0.7, "ecolor": P.INK2})
        ax.set_xticks(x, labels, rotation=15, fontsize=8)
        P._style(ax, title, "", ylab)
        if key == "sims_to_first_success":
            ax.set_yscale("log")
        if key == "top10_score":
            ax.set_ylim(0.85, 1.0)
    axes[0, 0].legend(fontsize=7, frameon=False, ncol=2)
    ax = axes[1, 1]
    for mt, c in zip(meths, colors):
        nov = np.mean([summary[mid][mt].get("nn_train_hamming_mean", {}).get("mean", np.nan) for mid in mids])
        div = np.mean([summary[mid][mt]["diversity"]["mean"] for mid in mids])
        ax.scatter(div, nov, s=90, color=c, label=mt, edgecolor=P.INK, linewidth=0.5)
        ax.annotate(mt, (div, nov), fontsize=8, color=P.INK2, xytext=(5, 4), textcoords="offset points")
    P._style(ax, "Distance from training data vs diversity (mean over missions)", "diversity: mean pairwise slot Hamming / 10",
             "slots differing from nearest training design")
    fig.suptitle("Generative design: cVAE vs baselines at 200 simulated designs per mission", color=P.INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, facecolor=P.PAPER)
    plt.close(fig)


def replot(json_path: Path) -> None:
    r = json.loads(json_path.read_text(encoding="utf-8"))
    plot(r["summary"], json_path.with_suffix(".png"), r["config"]["holdout"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="c1")
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--holdout", default=HOLDOUT)
    ap.add_argument("--surrogate-rows", type=int, default=60_000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "runs" / "summaries" / "generative_eval"))
    a = ap.parse_args(argv)
    if a.quick:
        a.budget, a.reps, a.epochs, a.surrogate_rows = 40, 1, 3, 5000

    t0 = time.time()
    cat = dg.corpus_catalog(a.corpus)
    ds = dg.load_corpus(a.corpus, aggregate=True)
    keep = np.flatnonzero(ds.meta["mission_ids"] != a.holdout)
    train = dg.subset(ds, keep)
    print(f"corpus {a.corpus}: {len(ds)} designs; training on {len(train)} (holdout {a.holdout}) [{time.time() - t0:.0f}s]", flush=True)

    cfg = G.CVAEConfig(epochs=a.epochs, device=a.device)
    root = ROOT / G.MODEL_ROOT
    probe = G.DesignGenerator(cat, G.CVAE([1], 2, 14, cfg), cfg, np.zeros((0, 10), int),
                              G.TrainLog(n_rows=len(train), missions=sorted(set(train.meta["mission_ids"].tolist()))))
    mdir = root / probe.version
    if (mdir / "model.json").exists():
        gen = G.DesignGenerator.load(mdir, cat)
        print(f"loaded cVAE {mdir}")
    else:
        gen = G.DesignGenerator.fit(train, cat, cfg, verbose=True)
        mdir = gen.save(root)
        print(f"trained cVAE in {gen.log.seconds:.0f}s, active units {gen.log.active_units}/{cfg.latent} -> {mdir}", flush=True)

    sdir = mdir / f"surrogate_{a.surrogate_rows}"
    if (sdir / "model.json").exists():
        ens = Ensemble.load(sdir)
    else:
        t = time.time()
        sub = dg.subset(train, np.random.default_rng(0).choice(len(train), min(a.surrogate_rows, len(train)), replace=False))
        ens = Ensemble.fit(sub, SurrogateConfig(members=4, hidden=128, epochs=8 if not a.quick else 2, batch=256, device=a.device))
        ens.save(sdir)
        print(f"trained surrogate ({len(sub)} rows) in {time.time() - t:.0f}s", flush=True)
    guide = G.SurrogateGuidance(ens, cat, k=1.0)

    runs = {}
    for mid in MISSIONS + [a.holdout]:
        m = dg.corpus_mission(a.corpus, mid)
        runs[mid] = {s: evaluate_mission(gen, guide, cat, m, a.budget, s, mid == a.holdout) for s in range(a.reps)}

    # temperature sweep on one mission (cVAE, unguided)
    m = dg.corpus_mission(a.corpus, MISSIONS[0])
    sweep = {}
    for temp in (0.3, 0.7, 1.0, 1.5, 2.5):
        r = G.generate(gen, m, a.budget, cat, temperature=temp, seed=0, verify_seeds=SEEDS)
        sweep[str(temp)] = {k: r.metrics[k] for k in ("robust_success_rate", "top10_score", "novelty", "diversity", "raw_valid_frac")}

    summary = summarise(runs)
    out = Path(a.out)
    res = {
        "config": {**vars(a), "missions": MISSIONS, "verify_seeds": SEEDS, "cvae": {**cfg.__dict__}},
        "model": {"path": str(mdir.relative_to(ROOT)) if mdir.is_relative_to(ROOT) else str(mdir), "version": gen.version,
                  "catalog_version": cat.version, "train": {k: v for k, v in gen.log.__dict__.items() if k not in ("loss", "recon", "kl")},
                  "final_loss": gen.log.loss[-1], "final_recon": gen.log.recon[-1], "final_kl": gen.log.kl[-1]},
        "summary": summary, "temperature_sweep": sweep, "runs": runs, "seconds": time.time() - t0,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    plot(summary, out.with_suffix(".png"), a.holdout)

    print(f"\n{'mission':24s} {'method':18s} {'succ':>5s} {'robust':>6s} {'top10':>6s} {'mean':>6s} {'novel':>6s} {'div':>5s} {'valid':>5s} {'1st':>5s} {'nnHam':>5s}")
    for mid, ms in summary.items():
        for meth, v in ms.items():
            g = lambda k: v.get(k, {}).get("mean", float("nan"))  # noqa: E731
            print(f"{mid:24s} {meth:18s} {g('success_rate'):5.2f} {g('robust_success_rate'):6.2f} {g('top10_score'):6.3f} {g('mean_score'):6.3f} "
                  f"{g('novelty'):6.2f} {g('diversity'):5.2f} {g('raw_valid_frac'):5.2f} {g('sims_to_first_success'):5.1f} {g('nn_train_hamming_mean'):5.2f}")
    print("temperature sweep:", json.dumps(sweep))
    print(f"done in {time.time() - t0:.0f}s -> {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
