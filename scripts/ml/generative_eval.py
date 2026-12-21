"""Evaluate the conditional-VAE design generator against baselines at equal simulator budgets.

    python scripts/ml/generative_eval.py                 # full run (~5-15 min on CPU)
    python scripts/ml/generative_eval.py --quick         # smoke run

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

    python scripts/ml/generative_eval.py --upgrades      # latent optimisation + unseen-mission study (~15 min)

`--upgrades` adds results under the json key "upgrades" (and generative_eval_upgrades.png), keeping the
original study. Two missions are held out of every model (titan_dunes_v1, earth_atacama_analog_v1);
every method gets the same budget of 200 designs, each simulated on seeds 0,1,2:
  in-distribution (jezero, lunar south pole):
    random, cvae+surrogate (mean - 1 sigma), cvae+surrogate_lb (conformal lower bound, alpha 0.1),
    cvae_latent_opt (CEM in z maximising the conformal lower bound)
  held out:
    random, ga, cvae (no augmentation), cvae_aug (mission-feature noise + dropout), cvae_aug+surrogate_lb,
    cvae_aug_latent_opt, fewshot_50 / fewshot_100 (N random designs simulated, cVAE + surrogate fine-tuned
    on them with replay, then 200-N guided cVAE designs; metrics over all 200 designs incl. the N)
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

from rover_sim.catalog.compat import check_compatibility, resolve  # noqa: E402
from rover_sim.catalog.design import random_design  # noqa: E402
from rover_sim.data import datagen as dg  # noqa: E402
from rover_sim.ml import generative as G  # noqa: E402
from rover_sim.ml.dataset import sample_valid_designs  # noqa: E402
from rover_sim.ml.surrogate import Ensemble, SurrogateConfig  # noqa: E402
from rover_sim.search.genetic import GAConfig, GeneticSearch  # noqa: E402
from rover_sim.sim.simulator import simulate_batch  # noqa: E402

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
    met.update(
        n_sims_search=len(seq),
        success_rate=float(succ0.mean()),
        sims_to_first_success=int(np.argmax(succ0)) + 1 if succ0.any() else None,
        raw_valid_frac=None,
    )
    return met


def evaluate_mission(gen, guide, cat, m, budget, seed, holdout):
    rng = np.random.default_rng(10_000 + seed)  # offset: the corpus's own uniform sampler used small seeds
    combos = gen.train_combos
    out = {}
    t = time.time()
    rand = sample_valid_designs(cat, m, budget * 8, rng)
    rv = random_validity(cat, m, np.random.default_rng(seed + 99))
    for name, ds in (
        ("random", rand[:budget]),
        ("random+surrogate", [rand[i] for i in np.argsort(-guide(rand, m), kind="stable")[:budget]]),
    ):
        sc, su, _ = G.verify(ds, m, cat, SEEDS)
        out[name] = {
            **G.design_metrics(ds, sc, su, combos),
            "raw_valid_frac": rv,
            "nn_train_hamming_mean": nn_ham(gen, ds),
        }
    for name, kw in (
        ("cvae", {}),
        ("cvae+surrogate", {"guidance": guide}),
        ("cvae_novel_wheel", {"guidance": guide, "novel_parts": "wheel"}),
        ("cvae_ask_fail", {"success": 0.0, "quality": 0.1}),
    ):
        r = G.generate(gen, m, budget, cat, temperature=1.0, seed=seed, verify_seeds=SEEDS, **kw)
        out[name] = r.metrics
    out["ga"] = run_ga(gen, cat, m, budget, seed, combos)
    for k in out:
        out[k]["holdout"] = holdout
    print(
        f"  {m.id} seed {seed}: "
        + "  ".join(f"{k}={v['robust_success_rate']:.2f}/{v['top10_score']:.3f}" for k, v in out.items())
        + f"  ({time.time() - t:.0f}s)",
        flush=True,
    )
    return out


def summarise(runs: dict) -> dict:
    """runs[mission][seed][method] -> mean/std over seeds."""
    keys = [
        "success_rate",
        "robust_success_rate",
        "mean_score",
        "top10_score",
        "best_score",
        "novelty",
        "diversity",
        "raw_valid_frac",
        "sims_to_first_success",
        "nn_train_hamming_mean",
    ]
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
    import matplotlib.pyplot as plt

    from rover_sim.viz import plots as P

    meths = ["random", "random+surrogate", "cvae", "cvae+surrogate", "cvae_novel_wheel", "ga"]
    colors = [P.BASALT, P.CONTOUR, P.OCHRE, P.RUST, P.SAGE, P.INK2]
    mids = list(summary)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), facecolor=P.PAPER)
    x = np.arange(len(mids))
    w = 0.8 / len(meths)
    labels = [m.replace("_v1", "") + (" (held out)" if m == holdout else "") for m in mids]
    for ax, key, title, ylab in (
        (axes[0, 0], "robust_success_rate", "Robust success (all 3 terrain seeds)", "fraction of designs"),
        (axes[0, 1], "top10_score", "Top-10 simulated score", "mean score"),
        (axes[1, 0], "sims_to_first_success", "Simulations to first success", "sims (log)"),
    ):
        for j, (mt, c) in enumerate(zip(meths, colors)):
            v = [summary[mid][mt].get(key, {}).get("mean", np.nan) for mid in mids]
            e = [summary[mid][mt].get(key, {}).get("std", 0) for mid in mids]
            ax.bar(
                x + (j - len(meths) / 2 + 0.5) * w,
                v,
                w,
                yerr=e,
                color=c,
                label=mt,
                error_kw={"lw": 0.7, "ecolor": P.INK2},
            )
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
    P._style(
        ax,
        "Distance from training data vs diversity (mean over missions)",
        "diversity: mean pairwise slot Hamming / 10",
        "slots differing from nearest training design",
    )
    fig.suptitle(
        "Generative design: cVAE vs baselines at 200 simulated designs per mission",
        color=P.INK,
        fontsize=13,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, facecolor=P.PAPER)
    plt.close(fig)


def replot(json_path: Path) -> None:
    r = json.loads(json_path.read_text(encoding="utf-8"))
    plot(r["summary"], json_path.with_suffix(".png"), r["config"]["holdout"])


# ----------------------------------------------------------------------------- upgrades study
UP_HOLDOUT = ["titan_dunes_v1", "earth_atacama_analog_v1"]
UP_INDIST = ["mars_jezero_delta_v1", "lunar_south_pole_v1"]
UP_METHODS_IN = ["random", "cvae+surrogate", "cvae+surrogate_lb", "cvae_latent_opt"]
UP_METHODS_HO = [
    "random",
    "ga",
    "cvae",
    "cvae_aug",
    "cvae_aug+surrogate_lb",
    "cvae_aug_latent_opt",
    "fewshot_50",
    "fewshot_100",
]


def _cvae(train, cat, cfg, root, log):
    probe = G.DesignGenerator(
        cat,
        G.CVAE([1], 2, 14, cfg),
        cfg,
        np.zeros((0, len(G.SLOTS)), int),
        G.TrainLog(n_rows=len(train), missions=sorted(set(train.meta["mission_ids"].tolist()))),
    )
    mdir = root / probe.version
    if (mdir / "model.json").exists():
        log(f"loaded cVAE {mdir.name}")
        return G.DesignGenerator.load(mdir, cat), mdir
    gen = G.DesignGenerator.fit(train, cat, cfg)
    log(f"trained cVAE {gen.version} in {gen.log.seconds:.0f}s (mf_noise {cfg.mf_noise}, mf_dropout {cfg.mf_dropout})")
    return gen, gen.save(root)


def _fewshot_data(designs, m, cat, scores, succ, modes):
    from rover_sim.catalog.design import DesignEncoder
    from rover_sim.ml.dataset import MODE_INDEX, encode_inputs
    from rover_sim.sim.simulator import FailureMode

    res = simulate_batch(designs, m, cat, seed=SEEDS[0])  # margins / mode targets from seed 0
    margins = np.array([[r.energy_margin, np.clip(r.stability_margin_deg / 30.0, -1, 2), r.progress] for r in res])
    mode = np.array([MODE_INDEX[FailureMode(md[0])] for md in modes])
    X = encode_inputs(designs, DesignEncoder(cat), m).astype(np.float32)
    meta = {"mission": m.id, "mission_ids": np.array([m.id] * len(designs)), "success_frac": succ.mean(1)}
    return dg.Dataset(X, scores.mean(1), mode, margins, [d.hash for d in designs], designs, meta)


def _fewshot(gen, ens, replay, cat, m, budget, n_shot, seed):
    from rover_sim.data.datagen import subset

    rng = np.random.default_rng(20_000 + seed)
    shot = sample_valid_designs(cat, m, n_shot, rng)
    sc0, su0, md0 = G.verify(shot, m, cat, SEEDS)
    fs = _fewshot_data(shot, m, cat, sc0, su0, md0)
    rp = subset(replay, np.random.default_rng(seed).choice(len(replay), min(20_000, len(replay)), replace=False))
    t = time.time()
    gen2 = gen.finetune(fs, epochs=40, lr=5e-4, replay=rp, replay_frac=0.5, steps_per_epoch=10, seed=seed)
    ens2 = ens.finetune(fs, epochs=30, lr=1e-3, replay=rp, replay_frac=0.5, steps_per_epoch=5, seed=seed)
    t_ft = time.time() - t
    r = G.generate(
        gen2,
        m,
        budget - n_shot,
        cat,
        temperature=1.0,
        guidance=G.SurrogateGuidance(ens2, cat, k=1.0),
        seed=seed,
        verify_seeds=SEEDS,
    )
    designs = shot + r.designs
    sc, su = np.vstack([sc0, r.scores]), np.vstack([su0, r.success])
    met = G.design_metrics(designs, sc, su, gen.train_combos)
    gen_only = G.design_metrics(r.designs, r.scores, r.success, gen.train_combos)
    met.update(
        n_shot=n_shot,
        finetune_seconds=t_ft,
        shot_robust_success=float(su0.all(1).mean()),
        generated_robust_success=gen_only["robust_success_rate"],
        generated_top10=gen_only["top10_score"],
        nn_train_hamming_mean=nn_ham(gen, designs),
    )
    return met


def eval_upgrades_mission(gens, ens, ens_lb, replay, cat, m, budget, seed, held_out):
    rng = np.random.default_rng(10_000 + seed)
    base, aug = gens["base"], gens["aug"]
    combos = base.train_combos
    out = {}
    t = time.time()
    rand = sample_valid_designs(cat, m, budget, rng)
    sc, su, _ = G.verify(rand, m, cat, SEEDS)
    out["random"] = {**G.design_metrics(rand, sc, su, combos), "nn_train_hamming_mean": nn_ham(base, rand)}
    g_sig = G.SurrogateGuidance(ens, cat, k=1.0)
    g_lb = G.SurrogateGuidance(ens_lb, cat, alpha=0.1)
    if not held_out:
        out["cvae+surrogate"] = G.generate(base, m, budget, cat, guidance=g_sig, seed=seed, verify_seeds=SEEDS).metrics
        out["cvae+surrogate_lb"] = G.generate(
            base, m, budget, cat, guidance=g_lb, seed=seed, verify_seeds=SEEDS
        ).metrics
        out["cvae_latent_opt"] = G.latent_search(base, m, g_lb, budget, cat, seed=seed, verify_seeds=SEEDS).metrics
    else:
        out["ga"] = run_ga(base, cat, m, budget, seed, combos)
        out["cvae"] = G.generate(base, m, budget, cat, seed=seed, verify_seeds=SEEDS).metrics
        out["cvae_aug"] = G.generate(aug, m, budget, cat, seed=seed, verify_seeds=SEEDS).metrics
        out["cvae_aug+surrogate_lb"] = G.generate(
            aug, m, budget, cat, guidance=g_lb, seed=seed, verify_seeds=SEEDS
        ).metrics
        out["cvae_aug_latent_opt"] = G.latent_search(aug, m, g_lb, budget, cat, seed=seed, verify_seeds=SEEDS).metrics
        for n in (budget // 4, budget // 2):  # 50 / 100 at the default budget of 200
            out[f"fewshot_{n}"] = _fewshot(aug, ens, replay, cat, m, budget, n, seed)
    print(
        f"  {m.id} seed {seed}: "
        + "  ".join(f"{k}={v['robust_success_rate']:.2f}/{v['top10_score']:.3f}" for k, v in out.items())
        + f"  ({time.time() - t:.0f}s)",
        flush=True,
    )
    return out


def summarise_any(runs: dict) -> dict:
    keys = [
        "success_rate",
        "robust_success_rate",
        "mean_score",
        "top10_score",
        "best_score",
        "novelty",
        "diversity",
        "sims_to_first_success",
        "nn_train_hamming_mean",
        "generated_robust_success",
        "generated_top10",
    ]
    out = {}
    for mid, seeds in runs.items():
        out[mid] = {}
        for meth in next(iter(seeds.values())):
            rows = [seeds[s][meth] for s in seeds]
            out[mid][meth] = {
                k: {
                    "mean": float(np.mean([r[k] for r in rows if r.get(k) is not None])),
                    "std": float(np.std([r[k] for r in rows if r.get(k) is not None])),
                }
                for k in keys
                if any(r.get(k) is not None for r in rows)
            }
    return out


def plot_upgrades(summary: dict, path: Path):
    import matplotlib.pyplot as plt

    from rover_sim.viz import plots as P

    palette = [P.BASALT, P.INK2, P.CONTOUR, P.OCHRE, P.RUST, P.SAGE, "#7a5c8a", "#2f7f86"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.8), facecolor=P.PAPER)
    for row, (mids, meths, title) in enumerate(
        (
            (UP_INDIST, UP_METHODS_IN, "in-distribution missions"),
            (UP_HOLDOUT, UP_METHODS_HO, "held-out missions (never trained on)"),
        )
    ):
        mids = [m for m in mids if m in summary]
        for col, (key, ylab) in enumerate(
            (("robust_success_rate", "robust success (all 3 seeds)"), ("top10_score", "top-10 simulated score"))
        ):
            ax = axes[row, col]
            x = np.arange(len(mids))
            w = 0.8 / len(meths)
            for j, mt in enumerate(meths):
                v = [summary[mid].get(mt, {}).get(key, {}).get("mean", np.nan) for mid in mids]
                e = [summary[mid].get(mt, {}).get(key, {}).get("std", 0) for mid in mids]
                ax.bar(
                    x + (j - len(meths) / 2 + 0.5) * w,
                    v,
                    w,
                    yerr=e,
                    color=palette[j % len(palette)],
                    label=mt,
                    error_kw={"lw": 0.7, "ecolor": P.INK2},
                )
            ax.set_xticks(x, [m.replace("_v1", "") for m in mids], fontsize=8)
            if key == "top10_score":
                ax.set_ylim(0.85 if row == 0 else 0.1, 1.0)
            P._style(ax, f"{ylab}: {title}", "", ylab)
            if col == 0:
                ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.suptitle(
        "Generative upgrades at 200 simulated designs per mission: latent optimisation, augmentation, few-shot adaptation",
        color=P.INK,
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=P.PAPER)
    plt.close(fig)


def upgrades(a) -> int:
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)

    cat = dg.corpus_catalog(a.corpus)
    ds = dg.load_corpus(a.corpus, aggregate=True)
    train = dg.subset(ds, np.flatnonzero(~np.isin(ds.meta["mission_ids"], UP_HOLDOUT)))
    log(f"corpus {a.corpus}: {len(ds)} designs; training on {len(train)} (held out {UP_HOLDOUT})")
    root = ROOT / G.MODEL_ROOT
    gens = {}
    gens["base"], mdir = _cvae(train, cat, G.CVAEConfig(epochs=a.epochs, device=a.device), root, log)
    gens["aug"], _ = _cvae(
        train,
        cat,
        G.CVAEConfig(epochs=a.epochs, device=a.device, mf_noise=a.mf_noise, mf_dropout=a.mf_dropout),
        root,
        log,
    )

    tr, ca, _ = dg.split_by_hash(train, (0.85, 0.15, 0.0))
    sdir = mdir / f"surrogate_lb_{a.surrogate_rows}"
    if (sdir / "model.json").exists():
        ens = Ensemble.load(sdir)
    else:
        sub = dg.subset(tr, np.random.default_rng(0).choice(len(tr), min(a.surrogate_rows, len(tr)), replace=False))
        ens = Ensemble.fit(
            sub, SurrogateConfig(members=4, hidden=128, epochs=8 if not a.quick else 2, batch=256, device=a.device)
        )
        cs = dg.subset(ca, np.random.default_rng(1).choice(len(ca), min(10_000, len(ca)), replace=False))
        ens.calibrate(cs.X, cs.score, cs.mode)
        ens.save(sdir)
        log(f"trained + calibrated surrogate ({len(sub)} rows, calib {len(cs)})")
    import copy

    ens_raw = copy.copy(ens)
    ens_raw.calibrator = None
    runs = {}
    for mid in UP_INDIST + UP_HOLDOUT:
        m = dg.corpus_mission(a.corpus, mid)
        runs[mid] = {
            s: eval_upgrades_mission(gens, ens_raw, ens, tr, cat, m, a.budget, s, mid in UP_HOLDOUT)
            for s in range(a.up_reps)
        }
    summary = summarise_any(runs)
    out = Path(a.out)
    jp = out.with_suffix(".json")
    res = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {}
    res["upgrades"] = {
        "config": {
            "holdout": UP_HOLDOUT,
            "in_distribution": UP_INDIST,
            "budget": a.budget,
            "reps": a.up_reps,
            "verify_seeds": SEEDS,
            "mf_noise": a.mf_noise,
            "mf_dropout": a.mf_dropout,
            "alpha_lower_bound": 0.1,
            "epochs": a.epochs,
            "latent_search": {"pop": 128, "iters": 8, "restarts": 8, "elite_frac": 0.2, "prior_weight": 0.02},
            "fewshot": {"cvae_epochs": 40, "cvae_steps_per_epoch": 10, "surrogate_epochs": 30, "replay_frac": 0.5},
        },
        "models": {
            k: {
                "version": g.version,
                "active_units": g.log.active_units,
                "final_loss": g.log.loss[-1] if g.log.loss else None,
            }
            for k, g in gens.items()
        },
        "surrogate_calibration": ens.calibrator.meta if ens.calibrator else None,
        "summary": summary,
        "runs": runs,
        "seconds": time.time() - t0,
    }
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    plot_upgrades(summary, out.parent / (out.name + "_upgrades.png"))
    for mid, ms in summary.items():
        for meth, v in ms.items():
            g = lambda k: v.get(k, {}).get("mean", float("nan"))  # noqa: E731
            print(
                f"{mid:26s} {meth:22s} robust {g('robust_success_rate'):.2f}  top10 {g('top10_score'):.3f}  mean {g('mean_score'):.3f}  "
                f"nnHam {g('nn_train_hamming_mean'):.2f}  div {g('diversity'):.2f}"
            )
    log(f"done -> {jp}")
    return 0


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
    ap.add_argument("--upgrades", action="store_true", help="run only the latent-optimisation / unseen-mission study")
    ap.add_argument("--up-reps", type=int, default=2)
    ap.add_argument("--replot", action="store_true", help="with --upgrades: redraw the upgrades png from the json")
    ap.add_argument("--mf-noise", type=float, default=0.1)
    ap.add_argument("--mf-dropout", type=float, default=0.15)
    ap.add_argument("--out", default=str(ROOT / "runs" / "summaries" / "generative_eval"))
    a = ap.parse_args(argv)
    if a.quick:
        a.budget, a.reps, a.up_reps, a.epochs, a.surrogate_rows = 40, 1, 1, 3, 5000
    if a.upgrades and a.replot:
        jp = Path(a.out).with_suffix(".json")
        plot_upgrades(
            json.loads(jp.read_text(encoding="utf-8"))["upgrades"]["summary"], jp.parent / (jp.stem + "_upgrades.png")
        )
        return 0
    if a.upgrades:
        return upgrades(a)

    t0 = time.time()
    cat = dg.corpus_catalog(a.corpus)
    ds = dg.load_corpus(a.corpus, aggregate=True)
    keep = np.flatnonzero(ds.meta["mission_ids"] != a.holdout)
    train = dg.subset(ds, keep)
    print(
        f"corpus {a.corpus}: {len(ds)} designs; training on {len(train)} (holdout {a.holdout}) [{time.time() - t0:.0f}s]",
        flush=True,
    )

    cfg = G.CVAEConfig(epochs=a.epochs, device=a.device)
    root = ROOT / G.MODEL_ROOT
    probe = G.DesignGenerator(
        cat,
        G.CVAE([1], 2, 14, cfg),
        cfg,
        np.zeros((0, len(G.SLOTS)), int),
        G.TrainLog(n_rows=len(train), missions=sorted(set(train.meta["mission_ids"].tolist()))),
    )
    mdir = root / probe.version
    if (mdir / "model.json").exists():
        gen = G.DesignGenerator.load(mdir, cat)
        print(f"loaded cVAE {mdir}")
    else:
        gen = G.DesignGenerator.fit(train, cat, cfg, verbose=True)
        mdir = gen.save(root)
        print(
            f"trained cVAE in {gen.log.seconds:.0f}s, active units {gen.log.active_units}/{cfg.latent} -> {mdir}",
            flush=True,
        )

    sdir = mdir / f"surrogate_{a.surrogate_rows}"
    if (sdir / "model.json").exists():
        ens = Ensemble.load(sdir)
    else:
        t = time.time()
        sub = dg.subset(
            train, np.random.default_rng(0).choice(len(train), min(a.surrogate_rows, len(train)), replace=False)
        )
        ens = Ensemble.fit(
            sub, SurrogateConfig(members=4, hidden=128, epochs=8 if not a.quick else 2, batch=256, device=a.device)
        )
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
        sweep[str(temp)] = {
            k: r.metrics[k] for k in ("robust_success_rate", "top10_score", "novelty", "diversity", "raw_valid_frac")
        }

    summary = summarise(runs)
    out = Path(a.out)
    res = {
        "config": {**vars(a), "missions": MISSIONS, "verify_seeds": SEEDS, "cvae": {**cfg.__dict__}},
        "model": {
            "path": str(mdir.relative_to(ROOT)) if mdir.is_relative_to(ROOT) else str(mdir),
            "version": gen.version,
            "catalog_version": cat.version,
            "train": {k: v for k, v in gen.log.__dict__.items() if k not in ("loss", "recon", "kl")},
            "final_loss": gen.log.loss[-1],
            "final_recon": gen.log.recon[-1],
            "final_kl": gen.log.kl[-1],
        },
        "summary": summary,
        "temperature_sweep": sweep,
        "runs": runs,
        "seconds": time.time() - t0,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    plot(summary, out.with_suffix(".png"), a.holdout)

    print(
        f"\n{'mission':24s} {'method':18s} {'succ':>5s} {'robust':>6s} {'top10':>6s} {'mean':>6s} {'novel':>6s} {'div':>5s} {'valid':>5s} {'1st':>5s} {'nnHam':>5s}"
    )
    for mid, ms in summary.items():
        for meth, v in ms.items():
            g = lambda k: v.get(k, {}).get("mean", float("nan"))  # noqa: E731
            print(
                f"{mid:24s} {meth:18s} {g('success_rate'):5.2f} {g('robust_success_rate'):6.2f} {g('top10_score'):6.3f} {g('mean_score'):6.3f} "
                f"{g('novelty'):6.2f} {g('diversity'):5.2f} {g('raw_valid_frac'):5.2f} {g('sims_to_first_success'):5.1f} {g('nn_train_hamming_mean'):5.2f}"
            )
    print("temperature sweep:", json.dumps(sweep))
    print(f"done in {time.time() - t0:.0f}s -> {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
