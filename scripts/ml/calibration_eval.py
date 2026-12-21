"""Calibrated uncertainty on the corpus: coverage / width / ECE before and after calibration.

    python scripts/ml/calibration_eval.py            # ~5-10 min on CPU
    python scripts/ml/calibration_eval.py --quick    # smoke run

Protocol
  * Rows are (design, mission, terrain seed) from corpus c1; the score target is the per-seed simulated score.
  * Train / calibration / test splits are by design hash (all seeds of a design land in one split).
  * MLP ensemble: one model over the training missions (mission features in the input).
    GNN ensemble: one model per mission (it is conditioned on a single mission).
  * Held-out missions (default titan_dunes_v1, earth_atacama_analog_v1) are never trained or calibrated on.
    We report (i) the in-distribution calibrator applied as-is (distribution shift) and
    (ii) re-calibrating on N = 25/50/100/200 simulated rows of the new mission (20 random draws each).
  * Intervals compared: mean +/- 2 sigma, Gaussian mean +/- z sigma, split conformal, normalized conformal
    (sigma-scaled), and Mondrian normalized conformal (one quantile per mission).
  * Mode probabilities: ECE / NLL / accuracy before and after temperature scaling.

Outputs runs/summaries/calibration.{json,png}.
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

from rover_sim.data import datagen as dg  # noqa: E402
from rover_sim.ml import calibration as C  # noqa: E402
from rover_sim.ml.surrogate import Ensemble, SurrogateConfig  # noqa: E402

HOLDOUT = ["titan_dunes_v1", "earth_atacama_analog_v1"]
GNN_MISSIONS = ["mars_jezero_delta_v1", "lunar_south_pole_v1", "europa_ice_v1"]
ALPHAS = (0.05, 0.1)
FEW_SHOT = (25, 50, 100, 200)


def take(ds, n, rng):
    return dg.subset(ds, np.sort(rng.choice(len(ds), min(n, len(ds)), replace=False)))


def concat(parts):
    out = parts[0]
    for p in parts[1:]:
        out = out.extend(p)
    out.meta = {"mission_ids": np.concatenate([p.meta["mission_ids"] for p in parts])}
    return out


def conformal_set(pred, y, groups):
    return {
        "split": C.ConformalInterval("split").fit(pred.score_mean, pred.score_std, y),
        "normalized": C.ConformalInterval("normalized").fit(pred.score_mean, pred.score_std, y),
        "mondrian": C.ConformalInterval("normalized").fit(pred.score_mean, pred.score_std, y, groups=groups),
    }


def mode_report(raw_probs, labels, ts: C.TemperatureScaler) -> dict:
    cal = ts.apply(raw_probs)
    return {
        "temperature": ts.T,
        "accuracy": float((raw_probs.argmax(1) == labels).mean()),
        "ece_before": C.ece(raw_probs, labels),
        "ece_after": C.ece(cal, labels),
        "nll_before": C.nll(raw_probs, labels),
        "nll_after": C.nll(cal, labels),
        "reliability_before": C.reliability(raw_probs, labels, 10),
        "reliability_after": C.reliability(cal, labels, 10),
    }


def report(pred, y, cps, groups=None) -> dict:
    rep = C.interval_report(
        pred.score_mean, pred.score_std, y, {k: v for k, v in cps.items() if k != "mondrian"}, ALPHAS
    )
    if "mondrian" in cps:
        for a in ALPHAS:
            lo, hi = cps["mondrian"].interval(pred.score_mean, pred.score_std, a, groups)
            rep[f"coverage_mondrian_{a}"] = float(np.mean((y >= lo) & (y <= hi)))
            rep[f"width_mondrian_{a}"] = float(np.mean(hi - lo))
    return rep


def run_mlp(a, rng, log):
    missions = json.loads((dg.CORPUS_ROOT / a.corpus / "config.json").read_text(encoding="utf-8"))["config"]["missions"]
    train_m = [m for m in missions if m not in HOLDOUT]
    tr, ca, te, ho = [], [], {}, {}
    for mid in missions:
        ds = dg.load_corpus(a.corpus, missions=[mid])
        s_tr, s_ca, s_te = dg.split_by_hash(ds, (0.7, 0.15, 0.15))
        if mid in train_m:
            tr.append(take(s_tr, a.train_per_mission, rng))
            ca.append(take(s_ca, a.calib_per_mission, rng))
            te[mid] = take(s_te, a.test_per_mission, rng)
        else:
            ho[mid] = {"pool": s_ca, "test": take(s_te, a.test_per_mission, rng)}
    train, calib = concat(tr), concat(ca)
    log(f"MLP: train {len(train)} rows / calib {len(calib)} over {len(train_m)} missions; held out {HOLDOUT}")
    t = time.time()
    ens = Ensemble.fit(train, SurrogateConfig(members=5, hidden=128, epochs=a.epochs, batch=256, seed=0))
    log(f"  fit {time.time() - t:.0f}s")
    pc = ens.predict(calib.X)
    cps = conformal_set(pc, calib.score, calib.meta["mission_ids"])
    ts = C.TemperatureScaler().fit(pc.mode_probs, calib.mode)

    out = {
        "n_train": len(train),
        "n_calib": len(calib),
        "fit_seconds": time.time() - t,
        "in_distribution": {},
        "held_out": {},
    }
    allp, ally, allg, allm = [], [], [], []
    for mid, d in te.items():
        p = ens.predict(d.X)
        out["in_distribution"][mid] = report(p, d.score, cps, d.meta["mission_ids"])
        allp.append(p), ally.append(d.score), allg.append(d.meta["mission_ids"]), allm.append(d.mode)
    from rover_sim.ml.surrogate import Prediction

    P = Prediction(
        np.concatenate([p.score_mean for p in allp]),
        np.concatenate([p.score_std for p in allp]),
        None,
        np.vstack([p.mode_probs for p in allp]),
        None,
    )
    Y, G, M = np.concatenate(ally), np.concatenate(allg), np.concatenate(allm)
    out["pooled"] = report(P, Y, cps, G)
    out["modes"] = mode_report(P.mode_probs, M, ts)

    for mid, d in ho.items():
        p = ens.predict(d["test"].X)
        r = {
            "global_calibrator": report(p, d["test"].score, cps),
            "modes": mode_report(p.mode_probs, d["test"].mode, ts),
        }
        pool = d["pool"]
        pp = ens.predict(pool.X)
        few = {}
        for n in FEW_SHOT:
            covs = {k: [] for k in ("split", "normalized")}
            wids = {k: [] for k in ("split", "normalized")}
            for rep in range(a.few_shot_draws):
                ix = np.random.default_rng(1000 * n + rep).choice(len(pool), n, replace=False)
                for kind in covs:
                    cp = C.ConformalInterval(kind).fit(pp.score_mean[ix], pp.score_std[ix], pool.score[ix])
                    lo, hi = cp.interval(
                        p.score_mean, p.score_std, 0.1
                    )  # alpha=0.1 (n=25 is too small for tight 0.05 quantiles)
                    covs[kind].append(float(np.mean((d["test"].score >= lo) & (d["test"].score <= hi))))
                    wids[kind].append(float(np.mean(hi - lo)))
            few[str(n)] = {
                k: {
                    "coverage_0.1_mean": float(np.mean(covs[k])),
                    "coverage_0.1_min": float(np.min(covs[k])),
                    "coverage_0.1_std": float(np.std(covs[k])),
                    "width_0.1_mean": float(np.mean(wids[k])),
                }
                for k in covs
            }
        r["few_shot_recalibration"] = few
        out["held_out"][mid] = r
        g = r["global_calibrator"]
        log(
            f"  held-out {mid}: 2sigma {g['coverage_2sigma']:.2f}  normalized@0.05 {g['coverage_normalized_0.05']:.2f}  "
            f"few-shot n=50 normalized@0.1 {few['50']['normalized']['coverage_0.1_mean']:.2f}"
        )
    q = out["pooled"]
    log(
        f"  in-dist pooled: 2sigma {q['coverage_2sigma']:.3f} (w {q['width_2sigma']:.3f})  split@0.05 {q['coverage_split_0.05']:.3f} "
        f"(w {q['width_split_0.05']:.3f})  normalized@0.05 {q['coverage_normalized_0.05']:.3f} (w {q['width_normalized_0.05']:.3f})  "
        f"ECE {out['modes']['ece_before']:.3f}->{out['modes']['ece_after']:.3f} T={ts.T:.2f}"
    )
    return out


def run_gnn(a, rng, log):
    from rover_sim.ml.gnn import GNNConfig, GraphEnsemble

    cat = dg.corpus_catalog(a.corpus)
    out = {}
    for mid in GNN_MISSIONS:
        m = dg.corpus_mission(a.corpus, mid)
        ds = dg.load_corpus(a.corpus, missions=[mid])
        s_tr, s_ca, s_te = dg.split_by_hash(ds, (0.7, 0.15, 0.15))
        tr, ca, te = (
            take(s_tr, a.gnn_train, rng),
            take(s_ca, a.calib_per_mission, rng),
            take(s_te, a.test_per_mission, rng),
        )
        t = time.time()
        g = GraphEnsemble.fit(tr, GNNConfig(epochs=a.gnn_epochs, batch=256, lr=3e-3), cat=cat, mission=m)
        pc = g.predict_designs(ca.designs, m)
        cps = conformal_set(pc, ca.score, None)
        cps.pop("mondrian")
        ts = C.TemperatureScaler().fit(pc.mode_probs, ca.mode)
        p = g.predict_designs(te.designs, m)
        out[mid] = {
            **report(p, te.score, cps),
            "modes": mode_report(p.mode_probs, te.mode, ts),
            "n_train": len(tr),
            "fit_seconds": time.time() - t,
        }
        r = out[mid]
        log(
            f"GNN {mid}: 2sigma {r['coverage_2sigma']:.2f} -> normalized@0.05 {r['coverage_normalized_0.05']:.2f} "
            f"(w {r['width_2sigma']:.3f} -> {r['width_normalized_0.05']:.3f}); ECE {r['modes']['ece_before']:.3f}->{r['modes']['ece_after']:.3f} "
            f"[{time.time() - t:.0f}s]"
        )
    return out


def plot(res: dict, path: Path):
    import matplotlib.pyplot as plt

    from rover_sim.viz import plots as P

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8), facecolor=P.PAPER)
    kinds = [
        ("2sigma", "mean ± 2σ", P.BASALT),
        ("gauss_0.05", "Gaussian 95%", P.CONTOUR),
        ("split_0.05", "split conformal", P.OCHRE),
        ("normalized_0.05", "normalized conformal", P.RUST),
        ("mondrian_0.05", "Mondrian (per mission)", P.SAGE),
    ]
    # (a) coverage per model/mission
    ax = axes[0, 0]
    groups = (
        [("MLP pooled", res["mlp"]["pooled"])]
        + [(f"GNN {m.replace('_v1', '')}", r) for m, r in res["gnn"].items()]
        + [
            (f"MLP {m.replace('_v1', '')}\n(held out)", r["global_calibrator"])
            for m, r in res["mlp"]["held_out"].items()
        ]
    )
    x = np.arange(len(groups))
    w = 0.8 / len(kinds)
    for j, (k, lab, c) in enumerate(kinds):
        ax.bar(
            x + (j - len(kinds) / 2 + 0.5) * w,
            [g.get(f"coverage_{k}", np.nan) for _, g in groups],
            w,
            color=c,
            label=lab,
        )
    ax.axhline(0.95, color=P.INK, lw=1, ls="--")
    ax.set_xticks(x, [g for g, _ in groups], fontsize=7, rotation=12)
    ax.set_ylim(0.0, 1.15)
    P._style(ax, "Score-interval coverage (target 0.95, dashed)", "", "fraction of true scores inside")
    ax.legend(fontsize=7, frameon=False, loc="upper center", ncol=3)
    # (b) widths
    ax = axes[0, 1]
    for j, (k, lab, c) in enumerate(kinds):
        ax.bar(
            x + (j - len(kinds) / 2 + 0.5) * w, [g.get(f"width_{k}", np.nan) for _, g in groups], w, color=c, label=lab
        )
    ax.set_xticks(x, [g for g, _ in groups], fontsize=7, rotation=12)
    P._style(ax, "Mean interval width (score units, clipped to [0,1])", "", "width")
    # (c) reliability
    ax = axes[1, 0]
    md = res["mlp"]["modes"]
    for key, lab, c in (
        ("reliability_before", f"raw ensemble (ECE {md['ece_before']:.3f})", P.BASALT),
        ("reliability_after", f"temperature T={md['temperature']:.2f} (ECE {md['ece_after']:.3f})", P.RUST),
    ):
        r = md[key]
        ax.plot(r["conf"], r["acc"], "o-", color=c, label=lab)
    ax.plot([0, 1], [0, 1], color=P.INK2, lw=0.8, ls=":")
    P._style(ax, "Failure-mode reliability (MLP, in-distribution)", "predicted confidence", "observed accuracy")
    ax.legend(fontsize=8, frameon=False)
    # (d) few-shot recalibration on held-out missions
    ax = axes[1, 1]
    for (mid, r), c in zip(res["mlp"]["held_out"].items(), (P.RUST, P.SAGE)):
        ns = [int(n) for n in r["few_shot_recalibration"]]
        mu = [r["few_shot_recalibration"][str(n)]["normalized"]["coverage_0.1_mean"] for n in ns]
        mn = [r["few_shot_recalibration"][str(n)]["normalized"]["coverage_0.1_min"] for n in ns]
        ax.plot(ns, mu, "o-", color=c, label=f"{mid.replace('_v1', '')}: mean of 20 draws")
        ax.plot(ns, mn, "x:", color=c, label="worst draw")
        ax.axhline(r["global_calibrator"]["coverage_normalized_0.1"], color=c, lw=0.8, ls="--")
    ax.axhline(0.9, color=P.INK, lw=1)
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    P._style(
        ax,
        "Held-out mission: re-calibrate on N new sims (target 0.90)\n(dashed = in-distribution calibrator, no new sims)",
        "N simulated rows from the new mission",
        "coverage at alpha = 0.1",
    )
    ax.legend(fontsize=7, frameon=False)
    fig.suptitle(
        "Calibrated uncertainty: conformal score intervals + temperature-scaled failure modes",
        color=P.INK,
        fontsize=13,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=P.PAPER)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="c1")
    ap.add_argument("--train-per-mission", type=int, default=6000)
    ap.add_argument("--calib-per-mission", type=int, default=1500)
    ap.add_argument("--test-per-mission", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--gnn-train", type=int, default=3000)
    ap.add_argument("--gnn-epochs", type=int, default=40)
    ap.add_argument("--few-shot-draws", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "runs" / "summaries" / "calibration"))
    ap.add_argument("--replot", action="store_true", help="redraw the png from the existing json")
    a = ap.parse_args(argv)
    if a.replot:
        out = Path(a.out)
        plot(json.loads(out.with_suffix(".json").read_text(encoding="utf-8")), out.with_suffix(".png"))
        return 0
    if a.quick:
        a.train_per_mission, a.calib_per_mission, a.test_per_mission, a.epochs = 500, 300, 300, 2
        a.gnn_train, a.gnn_epochs, a.few_shot_draws = 300, 2, 3
    t0 = time.time()
    rng = np.random.default_rng(0)

    def log(s):
        print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)

    res = {
        "config": {**vars(a), "holdout": HOLDOUT, "gnn_missions": GNN_MISSIONS, "alphas": ALPHAS, "few_shot": FEW_SHOT}
    }
    res["mlp"] = run_mlp(a, rng, log)
    res["gnn"] = run_gnn(a, rng, log)
    res["seconds"] = time.time() - t0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    plot(res, out.with_suffix(".png"))
    log(f"done -> {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
