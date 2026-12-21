"""Headline experiment: naive surrogate search (Run A) vs closed loop (Run B).

Both runs get the same simulator budget:

    Run A  n_initial + rounds*per_round random designs -> train once -> GA on
           the surrogate's mean prediction -> simulate the top_k winners.
    Run B  n_initial random designs, then `rounds` times: GA on
           (mean - kappa * std), simulate the per_round best unseen candidates,
           add them to the data, retrain. Final GA -> simulate top_k winners.
           With `acquisition="conformal"` the GA instead maximises the
           conformal lower bound at level `alpha` (`calibration.py`): each
           round fits on (1 - calib_frac) of the data by design hash and
           calibrates on the rest.

Budget = n_initial + rounds*per_round + top_k simulator calls for each. A
random held-out set (not part of either budget) measures the surrogate's
ordinary accuracy, so "accurate on average, wrong where the optimizer looks"
can be shown side by side.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from rover_sim.catalog.design import Design, DesignEncoder, dedupe
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import Mission, load_mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.data.runs import Run, new_run
from rover_sim.ml.dataset import Dataset, build_dataset, encode_inputs, generate_dataset
from rover_sim.ml.surrogate import Ensemble, SurrogateConfig, evaluate
from rover_sim.search.genetic import GAConfig, GeneticSearch
from rover_sim.sim.simulator import FailureMode, simulate_batch
from rover_sim.viz.gallery import GalleryEntry, export_gallery
from rover_sim.viz.plots import collapse_plot, curve_plot, error_vs_distance_plot


class ExperimentConfig(BaseModel):
    """Settings shared by Run A and Run B (mission, budgets, GA, surrogate, seeds)."""

    model_config = ConfigDict(frozen=True)

    mission: str = "mars_rocky_v1"
    n_initial: int = 400
    rounds: int = 6
    per_round: int = 25
    pop: int = 96
    generations: int = 40
    top_k: int = 16
    kappa: float = 1.5
    acquisition: str = "kappa"  # "kappa": mean - kappa*std | "conformal": calibrated lower bound at `alpha`
    alpha: float = 0.1
    calib_frac: float = 0.2
    holdout: int = 300
    terrain_seed: int = 0
    seed: int = 0
    surrogate: SurrogateConfig = SurrogateConfig(members=5, epochs=150, hidden=96, seed=0)

    @property
    def sim_budget(self) -> int:
        """Total simulator calls each run is allowed."""
        return self.n_initial + self.rounds * self.per_round + self.top_k


@dataclass
class RunOutcome:
    """A finished run: its folder, winners (predicted vs true score) and summary results."""

    name: str
    path: Path
    winners: list[dict]
    results: dict


def slot_distance(designs: list[Design], train: list[Design]) -> np.ndarray:
    """Number of slots in which each design differs from its nearest training design."""
    T = np.array([[d.parts[s] for s in SLOTS] for d in train])
    out = []
    for d in designs:
        row = np.array([d.parts[s] for s in SLOTS])
        out.append(int((T != row).sum(1).min()))
    return np.array(out)


def _surrogate_fitness(
    ens: Ensemble, enc: DesignEncoder, mission: Mission, kappa: float = 0.0, alpha: float | None = None
):
    def f(designs: list[Design]) -> np.ndarray:
        p = ens.predict(encode_inputs(designs, enc, mission))
        if alpha is not None and ens.calibrator is not None:
            return p.lower(alpha)
        return p.score_mean - kappa * p.score_std

    return f


def _top_unique(hist_pops, fitness_fn, k: int, exclude: set[str] = frozenset()) -> list[Design]:
    pool = dedupe([d for pop in hist_pops for d in pop])
    pool = [d for d in pool if d.hash not in exclude]
    fit = fitness_fn(pool)
    order = np.argsort(-fit, kind="stable")
    return [pool[i] for i in order[:k]]


def _validate(designs, cat, mission, cfg, ens, enc, train_designs):
    res = simulate_batch(designs, mission, cat, seed=cfg.terrain_seed)
    pred = ens.predict(encode_inputs(designs, enc, mission))
    dist = slot_distance(designs, train_designs)
    rows = []
    for i, (d, r) in enumerate(zip(designs, res)):
        rows.append(
            {
                "hash": d.hash,
                "design": d.model_dump(),
                "predicted": float(pred.score_mean[i]),
                "predicted_std": float(pred.score_std[i]),
                "predicted_mode": list(FailureMode)[int(pred.mode_probs[i].argmax())].value,
                "true": float(r.score),
                "mode": r.mode.value,
                "progress": r.progress,
                "fail_x_m": r.fail_x_m,
                "distance_slots": int(dist[i]),
                "summary": r.summary(),
            }
        )
    return rows, res


def _setup(cfg: ExperimentConfig) -> tuple[Catalog, Mission, DesignEncoder, Dataset]:
    cat = experiment_catalog()
    mission = load_mission(cfg.mission)
    enc = DesignEncoder(cat)
    holdout = generate_dataset(cat, mission, cfg.holdout, seed=cfg.seed + 10_007, terrain_seed=cfg.terrain_seed)
    return cat, mission, enc, holdout


def _finish(name, run: Run, cfg, cat, mission, ens, holdout, data, winners, extra) -> RunOutcome:
    rep = evaluate(ens, holdout, baseline_mean=float(data.score.mean()))
    ens.save(run.path / "model")
    true = np.array([w["true"] for w in winners])
    pred = np.array([w["predicted"] for w in winners])
    ok = np.array([w["mode"] == "SUCCESS" for w in winners])
    hp = ens.predict(holdout.X).score_mean
    collapse_plot(
        run.path / "collapse.png",
        [{"title": f"Run {name}", "pred": pred, "true": true, "success": ok}],
        holdout=(hp, holdout.score),
    )
    error_vs_distance_plot(
        run.path / "error_vs_distance.png",
        np.array([w["distance_slots"] for w in winners]),
        pred - true,
        f"Run {name}: error vs distance from training data",
    )
    results = {
        "run": name,
        "sim_budget": len(data) + len(winners),
        "model_version": ens.version,
        "catalog_version": cat.version,
        "mission": mission.id,
        "terrain_seed": cfg.terrain_seed,
        "surrogate_report": rep,
        "winners": winners,
        "winner_true_mean": float(true.mean()),
        "winner_pred_mean": float(pred.mean()),
        "winner_success_rate": float(ok.mean()),
        **extra,
    }
    run.write_json("results.json", results)
    entries = [
        GalleryEntry(
            design=Design.model_validate(w["design"]),
            label=f"Run {name} #{i + 1}",
            score=w["true"],
            failure_mode=w["mode"],
            extra={
                "predicted": w["predicted"],
                "predicted_std": w["predicted_std"],
                "fail_x_m": w["fail_x_m"],
                "distance_slots": w["distance_slots"],
            },
        )
        for i, w in enumerate(winners)
    ]
    export_gallery(
        entries,
        cat,
        run.path / "gallery",
        title=f"Run {name} winners",
        provenance=f"{run.path.name} · model {ens.version} · catalog {cat.version}",
        png=False,
    )
    return RunOutcome(name, run.path, winners, results)


def run_a(cfg: ExperimentConfig = ExperimentConfig(), root: Path | None = None) -> RunOutcome:
    """Run A: train once on random designs, search the surrogate mean, simulate the winners."""
    cat, mission, enc, holdout = _setup(cfg)
    run = new_run("runA", cfg.model_dump(mode="json"), root=root, catalog_version=cat.version)
    data = generate_dataset(
        cat, mission, cfg.n_initial + cfg.rounds * cfg.per_round, seed=cfg.seed, terrain_seed=cfg.terrain_seed
    )
    ens = Ensemble.fit(data, cfg.surrogate)
    fit = _surrogate_fitness(ens, enc, mission, kappa=0.0)
    ga = GeneticSearch(cat, mission, fit, GAConfig(pop=cfg.pop, generations=cfg.generations, seed=cfg.seed))
    hist = ga.run()
    winners_d = _top_unique(hist.populations, fit, cfg.top_k)
    winners, _ = _validate(winners_d, cat, mission, cfg, ens, enc, data.designs)
    curve_plot(
        run.path / "ga_curve.png",
        {"best predicted": hist.best, "mean predicted": hist.mean},
        "Run A: GA on surrogate mean",
        "generation",
        "predicted score",
    )
    return _finish(
        "A", run, cfg, cat, mission, ens, holdout, data, winners, {"ga_best": hist.best, "ga_mean": hist.mean}
    )


def _fit_acq(data: Dataset, scfg: SurrogateConfig, cfg: ExperimentConfig) -> Ensemble:
    """Surrogate for acquisition; with conformal acquisition, hold a hash split out for calibration."""
    if cfg.acquisition == "kappa":
        return Ensemble.fit(data, scfg)
    if cfg.acquisition != "conformal":
        raise ValueError(f"unknown acquisition {cfg.acquisition!r}")
    from rover_sim.data.datagen import split_by_hash

    tr, ca, _ = split_by_hash(data, (1 - cfg.calib_frac, cfg.calib_frac, 0.0))
    return Ensemble.fit(tr, scfg).calibrate(ca.X, ca.score, ca.mode)


def run_b(cfg: ExperimentConfig = ExperimentConfig(), root: Path | None = None) -> RunOutcome:
    """Run B: closed loop that retrains after each round of uncertainty-aware search and simulation."""
    cat, mission, enc, holdout = _setup(cfg)
    run = new_run("runB", cfg.model_dump(mode="json"), root=root, catalog_version=cat.version)
    data = generate_dataset(cat, mission, cfg.n_initial, seed=cfg.seed, terrain_seed=cfg.terrain_seed)
    rounds = []
    gens_per_round = max(cfg.generations // (cfg.rounds + 1), 3)
    for r in range(cfg.rounds):
        ens = _fit_acq(data, replace(cfg.surrogate, seed=cfg.surrogate.seed + r), cfg)
        fit = _surrogate_fitness(
            ens, enc, mission, kappa=cfg.kappa, alpha=cfg.alpha if cfg.acquisition == "conformal" else None
        )
        elites = [data.designs[i] for i in np.argsort(-data.score, kind="stable")[:8]]
        ga = GeneticSearch(
            cat,
            mission,
            fit,
            GAConfig(pop=cfg.pop, generations=gens_per_round, seed=cfg.seed + 100 + r),
            initial=elites,
        )
        hist = ga.run()
        cands = _top_unique(hist.populations, fit, cfg.per_round, exclude=set(data.hashes))
        rows, res = _validate(cands, cat, mission, cfg, ens, enc, data.designs)
        data = data.extend(build_dataset(cands, res, cat, mission, data.meta))
        err = np.array([w["predicted"] - w["true"] for w in rows])
        rounds.append(
            {
                "round": r,
                "validated": len(rows),
                "mae_on_validated": float(np.abs(err).mean()),
                "mean_gap_on_validated": float(err.mean()),
                "validated_true_mean": float(np.mean([w["true"] for w in rows])),
                "validated_success_rate": float(np.mean([w["mode"] == "SUCCESS" for w in rows])),
                "best_true_so_far": float(data.score.max()),
            }
        )
    ens = Ensemble.fit(data, replace(cfg.surrogate, seed=cfg.surrogate.seed + cfg.rounds))
    fit = _surrogate_fitness(ens, enc, mission, kappa=cfg.kappa)
    elites = [data.designs[i] for i in np.argsort(-data.score, kind="stable")[:8]]
    hist = GeneticSearch(
        cat, mission, fit, GAConfig(pop=cfg.pop, generations=gens_per_round, seed=cfg.seed + 999), initial=elites
    ).run()
    winners_d = _top_unique(hist.populations, fit, cfg.top_k)
    winners, _ = _validate(winners_d, cat, mission, cfg, ens, enc, data.designs)
    curve_plot(
        run.path / "rounds.png",
        {
            "validated MAE": [r["mae_on_validated"] for r in rounds],
            "validated true mean": [r["validated_true_mean"] for r in rounds],
        },
        "Run B: closed-loop rounds",
        "round",
        "score",
    )
    return _finish("B", run, cfg, cat, mission, ens, holdout, data, winners, {"rounds": rounds})


def compare(a: RunOutcome, b: RunOutcome, path: Path | None = None) -> dict:
    """Predicted vs true winner scores for Run A and Run B, with the optimism gap of each."""
    at = np.array([w["true"] for w in a.winners])
    ap = np.array([w["predicted"] for w in a.winners])
    bt = np.array([w["true"] for w in b.winners])
    bp = np.array([w["predicted"] for w in b.winners])
    c = {
        "a_true_mean": float(at.mean()),
        "b_true_mean": float(bt.mean()),
        "a_pred_mean": float(ap.mean()),
        "b_pred_mean": float(bp.mean()),
        "a_gap": float(ap.mean() - at.mean()),
        "b_gap": float(bp.mean() - bt.mean()),
        "a_success_rate": float(np.mean([w["mode"] == "SUCCESS" for w in a.winners])),
        "b_success_rate": float(np.mean([w["mode"] == "SUCCESS" for w in b.winners])),
        "a_best_true": float(at.max()),
        "b_best_true": float(bt.max()),
        "b_beats_a": bool(bt.mean() >= at.mean()),
        "budget_each": a.results["sim_budget"],
    }
    if path is not None:
        collapse_plot(
            path,
            [
                {
                    "title": "Run A: trust the surrogate",
                    "pred": ap,
                    "true": at,
                    "success": [w["mode"] == "SUCCESS" for w in a.winners],
                },
                {
                    "title": "Run B: closed loop",
                    "pred": bp,
                    "true": bt,
                    "success": [w["mode"] == "SUCCESS" for w in b.winners],
                },
            ],
            suptitle=f"Search winners: surrogate prediction vs simulator truth (same budget, {a.results['sim_budget']} sims)",
        )
    return c
