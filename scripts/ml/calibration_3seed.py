"""Three-seed calibration for mission runs: coverage and width before / after, and the cache the server uses.

    python scripts/ml/calibration_3seed.py              # 14 missions x 300 designs, ~5 min, 4 workers
    python scripts/ml/calibration_3seed.py --n 40       # smoke run (does not overwrite the cache: --no-save)

Protocol
  * Target: a mission run's score, the MEAN over terrain seeds b, b+1, b+2 (`search.run_loop`), with a
    base seed b drawn from 0-4 per design (runs use seeds 0-2 by default, so terrains 0-4).
  * Designs per mission: half seeded random valid designs (like a run's start), half the surrogate
    beam's top 5 proposals (1-3 changes) from each of 30 random starts, ranked by the RAW ensemble lower bound.
  * Split 50/50 by design per mission: calibration half / held-out half.
  * Before: the calibration the runs used so far (single-seed scores on 4 missions, normalized,
    pooled; runs/models/studio/calibration-<version>.json). After: split / normalized conformal,
    pooled or Mondrian per mission, fitted on the calibration half. Coverage and mean width at 90 %.
  * A second held-out set: every design the saved mission runs simulated (runs/studio.sqlite),
    labelled with the run's own three-seed score. Those runs chose their designs with the old
    calibration, so this checks the new intervals on the loop's own proposals.
  * Fine-tune check (not deployed): the score head fine-tuned on half the calibration rows,
    calibrated on the other half, tested on the held-out rows; reported as finetune_experiment.
  * The chosen variant (smallest width with held-out coverage >= 0.89, Mondrian preferred on ties)
    is refitted on all rows and cached as runs/models/studio/calibration3-<version>.json.

Outputs runs/summaries/calibration_3seed.{json,png}.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rover_sim.catalog.design import Design  # noqa: E402
from rover_sim.catalog.experiment import experiment_catalog  # noqa: E402
from rover_sim.catalog.mission import load_mission  # noqa: E402
from rover_sim.ml import calibration as C  # noqa: E402
from rover_sim.ml import seed_calibration as S  # noqa: E402
from rover_sim.paths import CATALOG_DIR, RUNS_DIR  # noqa: E402
from rover_sim.search.iterate import STUDIO_MODEL_DIR, calibration3_path, load_models  # noqa: E402

ALPHA = 0.1
OUT = RUNS_DIR / "summaries"


def db_rows(db: Path, cat) -> S.SeedRows | None:
    """Designs the saved runs simulated, with their three-seed scores (deduplicated)."""
    if not db.exists():
        return None
    con = sqlite3.connect(db)
    q = (
        "SELECT r.mission, r.seed, i.design, i.design_hash, i.score, i.sim_mode, i.robust_success FROM iterations i"
        " JOIN runs r ON r.id = i.run_id WHERE r.n_seeds = 3 AND r.catalog_version = ?"
    )
    seen, out = set(), []
    for mid, seed, design, h, score, mode, robust in con.execute(q, (cat.version,)):
        if (mid, seed, h) in seen:
            continue
        seen.add((mid, seed, h))
        out.append((mid, seed, Design(**json.loads(design)), score, mode, robust))
    con.close()
    if not out:
        return None
    from rover_sim.ml.dataset import MODE_INDEX

    return S.SeedRows(
        np.array([o[0] for o in out]),
        [o[2] for o in out],
        np.array([o[1] for o in out]),
        np.array([o[3] for o in out], dtype=float),
        np.array([MODE_INDEX.get(o[4], 0) for o in out]),
        np.array([bool(o[5]) for o in out]),
        np.array(["run"] * len(out)),
    )


def table(ens, cat, rows, cals) -> dict:
    mu, sd, _ = S.raw_predictions(ens, cat, rows)
    rep = S.coverage_table(mu, sd, rows.y, rows.missions, cals, ALPHA)
    rep["_n"] = len(rows)
    rep["_mae"] = float(np.mean(np.abs(mu - rows.y)))
    return rep


def finetune_experiment(ens, cat, cal_rows, test_rows) -> dict:
    """Is a head fine-tuned on three-seed means worth it? Fine-tune on half the calibration rows,
    calibrate (split, Mondrian) on the other half, test on the held-out rows. Not deployed: the
    margin targets are the model's own predictions (the rows carry no margins), so only the
    score and mode heads learn anything."""
    from rover_sim.catalog.design import DesignEncoder
    from rover_sim.ml.dataset import Dataset, encode_inputs

    enc = DesignEncoder(cat)
    ft_rows, cb_rows = S.split_rows(cal_rows, 0.5, seed=1)

    def encode(rows):
        X = np.zeros((len(rows), ens.d_in))
        for mid in np.unique(rows.missions):
            idx = np.flatnonzero(rows.missions == mid)
            X[idx] = encode_inputs([rows.designs[i] for i in idx], enc, load_mission(mid))
        return X

    X = encode(ft_rows)
    cal, ens.calibrator = ens.calibrator, None
    margins = ens.predict(X).margins_mean
    ens.calibrator = cal
    data = Dataset(X, ft_rows.y, ft_rows.mode, margins, [d.hash for d in ft_rows.designs], ft_rows.designs, {})
    ft = ens.finetune(data, epochs=30)
    out = {"n_finetune": len(ft_rows), "n_calibration": len(cb_rows), "n_test": len(test_rows)}
    for name, model in (("base", ens), ("finetuned", ft)):
        mu, sd, probs = S.raw_predictions(model, cat, cb_rows)
        c = S.fit_from_predictions(mu, sd, cb_rows.y, probs, cb_rows.missions, "split", True, y_mode=cb_rows.mode)
        tmu, tsd, _ = S.raw_predictions(model, cat, test_rows)
        rep = S.coverage_table(tmu, tsd, test_rows.y, test_rows.missions, {name: c}, ALPHA)[name]
        rep.pop("per_group")
        out[name] = rep | {"mae": float(np.mean(np.abs(tmu - test_rows.y)))}
    return out


def plot(res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(res["variants"])
    test = res["held_out"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    cov = [test[n]["coverage"] for n in names]
    wid = [test[n]["width"] for n in names]
    col = ["#9a9a9a" if n == "before_single_seed" else ("#2f6f5e" if n == res["chosen"] else "#7fa89b") for n in names]
    y = np.arange(len(names))
    ax[0].barh(y, cov, color=col)
    ax[0].axvline(1 - ALPHA, color="k", lw=1, ls="--")
    ax[0].set_yticks(y, [n.replace("_", " ") for n in names])
    ax[0].set_xlim(0.5, 1.0)
    ax[0].set_xlabel("coverage, held-out three-seed designs")
    ax[0].invert_yaxis()
    ax[1].barh(y, wid, color=col)
    ax[1].set_yticks(y, [])
    ax[1].set_xlabel("mean 90% interval width")
    ax[1].invert_yaxis()
    ch, bf = test[res["chosen"]]["per_group"], test["before_single_seed"]["per_group"]
    ms = sorted(ch)
    x = np.arange(len(ms))
    ax[2].scatter(x - 0.1, [bf[m]["coverage"] for m in ms], color="#9a9a9a", label="before (single-seed)", s=22)
    ax[2].scatter(
        x + 0.1,
        [ch[m]["coverage"] for m in ms],
        color="#2f6f5e",
        label=f"after ({res['chosen'].replace('_', ' ')})",
        s=22,
    )
    ax[2].axhline(1 - ALPHA, color="k", lw=1, ls="--")
    ax[2].set_xticks(x, [m.replace("_v1", "").replace("_", " ") for m in ms], rotation=60, ha="right", fontsize=7)
    ax[2].set_ylabel("coverage per mission")
    ax[2].set_ylim(0.4, 1.02)
    ax[2].legend(fontsize=8, loc="lower left", frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Surrogate 90% intervals for the three-seed run score: before / after recalibration", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=300, help="designs per mission")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-save", action="store_true", help="do not write the cache")
    ap.add_argument("--db", default=str(RUNS_DIR / "studio.sqlite"))
    a = ap.parse_args()

    t0 = time.time()
    cat = experiment_catalog()
    ens = load_models(cat, calibrate=False).ensemble
    if ens is None:
        raise SystemExit("no surrogate for this catalog")
    mids = sorted(p.stem for p in (CATALOG_DIR / "missions").glob("*.yaml"))
    rows = S.sample_rows(cat, mids, a.n, raw_predict=S.raw_predict_fn(ens, cat), seed=0, workers=a.workers, per_start=5)
    print(f"{len(rows)} rows simulated on 3 seeds in {time.time() - t0:.0f} s")
    cal_rows, test_rows = S.split_rows(rows, 0.5, seed=0)
    mu, sd, probs = S.raw_predictions(ens, cat, cal_rows)

    cals = {}
    old = STUDIO_MODEL_DIR / f"calibration-{ens.version}.json"
    if old.exists():
        cals["before_single_seed"] = C.Calibrator.load(old)
    for name, kind, mondrian in S.VARIANTS:
        cals[name] = S.fit_from_predictions(
            mu, sd, cal_rows.y, probs, cal_rows.missions, kind, mondrian, y_mode=cal_rows.mode
        )

    held = table(ens, cat, test_rows, cals)
    runs_db = db_rows(Path(a.db), cat)
    held_db = table(ens, cat, runs_db, cals) if runs_db is not None else None
    ft = finetune_experiment(ens, cat, cal_rows, test_rows)
    print("fine-tune experiment:", json.dumps(ft))
    ok = [n for n, _, _ in S.VARIANTS if held[n]["coverage"] >= 1 - ALPHA - 0.01]
    chosen = min(ok or [n for n, _, _ in S.VARIANTS], key=lambda n: (round(held[n]["width"], 3), "mondrian" not in n))

    # mode probabilities: ECE of the worst-seed mode on the held-out half
    tmu, tsd, tprobs = S.raw_predictions(ens, cat, test_rows)
    ece = {"raw": C.ece(tprobs, test_rows.mode)}
    for n in ("before_single_seed", chosen):
        if n in cals and cals[n].temperature is not None:
            ece[n] = C.ece(cals[n].temperature.apply(tprobs), test_rows.mode)

    kind, mondrian = next((k, m) for n, k, m in S.VARIANTS if n == chosen)
    amu, asd, aprobs = S.raw_predictions(ens, cat, rows)
    final = S.fit_from_predictions(amu, asd, rows.y, aprobs, rows.missions, kind, mondrian, y_mode=rows.mode)
    final.meta.update({"variant": chosen, "surrogate": ens.version, "n_per_mission": a.n, "bases": list(S.BASES)})
    if not a.no_save:
        path = calibration3_path(ens.version)
        path.parent.mkdir(parents=True, exist_ok=True)
        final.save(path)
        print("cache:", path)

    strip = lambda rep: {k: v for k, v in rep.items()}  # noqa: E731
    res = {
        "alpha": ALPHA,
        "surrogate": ens.version,
        "n_rows": len(rows),
        "n_per_mission": a.n,
        "n_calibration": len(cal_rows),
        "n_held_out": len(test_rows),
        "missions": mids,
        "bases": list(S.BASES),
        "proposal_share": float(np.mean(rows.source == "proposal")),
        "variants": list(cals),
        "chosen": chosen,
        "held_out": strip(held),
        "held_out_by_source": {
            src: {
                n: S.coverage_table(
                    tmu[test_rows.source == src],
                    tsd[test_rows.source == src],
                    test_rows.y[test_rows.source == src],
                    test_rows.missions[test_rows.source == src],
                    {n: cals[n]},
                    ALPHA,
                )[n]
                | {"n": int((test_rows.source == src).sum())}
                for n in cals
            }
            for src in ("random", "proposal")
        },
        "saved_run_designs": held_db,
        "ece_worst_mode": ece,
        "finetune_experiment": ft,
        "quantile_90": {n: c.conformal.quantile(ALPHA) for n, c in cals.items()},
        "single_seed_vs_three_seed_note": "before = calibrated on single-seed scores (seed 7) of 4 missions",
        "seconds": round(time.time() - t0, 1),
    }
    for src in res["held_out_by_source"].values():
        for v in src.values():
            v.pop("per_group", None)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration_3seed.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    plot(res, OUT / "calibration_3seed.png")
    for n in cals:
        line = f"{n:22s} held-out cov {held[n]['coverage']:.3f} width {held[n]['width']:.3f}"
        if held_db:
            line += f" | run designs cov {held_db[n]['coverage']:.3f} width {held_db[n]['width']:.3f}"
        print(line)
    print("chosen:", chosen, f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
