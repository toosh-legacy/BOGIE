"""Self-learning: warm-start proposals from experience (F5.3) and active learning (F5.4).

Warm start: for each slot, a part's sampling weight comes from its smoothed
success rate in *other* missions' experience (Beta-prior smoothing toward the
slot average, raised to `sharpness`). The target mission and anything on the
same terrain kind are excluded, so a held-out terrain is never learned from
before it is evaluated.

Active learning: score a pool of valid candidates with mean + beta * std,
spend real simulations on the top `batch`, retrain.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from rover_sim.catalog.design import KNOBS, Design, DesignEncoder
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.data.experience import ExperienceLog
from rover_sim.ml.dataset import Dataset, build_dataset, encode_inputs, sample_valid_designs
from rover_sim.search.genetic import repair
from rover_sim.sim.simulator import simulate_batch


def learned_rows(log: ExperienceLog, target: Mission) -> list[dict]:
    """Experience usable for `target`: other missions on other terrain kinds only."""
    return log.query(exclude_mission=target.id, exclude_terrain_kind=target.terrain.kind)


def part_weights(cat: Catalog, rows: list[dict], prior: float = 4.0, sharpness: float = 2.0) -> dict[str, np.ndarray]:
    """Per-slot sampling weights over catalog parts from smoothed success rates."""
    out = {}
    for s in SLOTS:
        ids = cat.slot_ids(s)
        succ, n = defaultdict(float), defaultdict(float)
        for r in rows:
            n[r[f"p_{s}"]] += 1
            succ[r[f"p_{s}"]] += r["mode"] == "SUCCESS"
        base = (sum(succ.values()) + 1) / (sum(n.values()) + 2)
        rate = np.array([(succ[i] + prior * base) / (n[i] + prior) for i in ids])
        w = rate**sharpness
        out[s] = w / w.sum()
    return out


def knob_prior(rows: list[dict]) -> dict[str, tuple[float, float]]:
    """Mean and spread of each knob over successful experiences (whole range if none)."""
    ok = [r for r in rows if r["mode"] == "SUCCESS"]
    pri = {}
    for k in KNOBS:
        vals = np.array([r[k.name] for r in ok]) if ok else np.array([(k.lo + k.hi) / 2])
        pri[k.name] = (float(vals.mean()), float(max(vals.std(), 0.1 * (k.hi - k.lo))))
    return pri


def warm_start_population(
    cat: Catalog, mission: Mission, rows: list[dict], n: int, rng: np.random.Generator, sharpness: float = 2.0
) -> list[Design]:
    """Sample a GA population from experience-weighted part and knob priors."""
    if not rows:
        return sample_valid_designs(cat, mission, n, rng)
    w = part_weights(cat, rows, sharpness=sharpness)
    kp = knob_prior(rows)
    out, seen = [], set()
    while len(out) < n:
        parts = {s: cat.slot_ids(s)[int(rng.choice(len(w[s]), p=w[s]))] for s in SLOTS}
        knobs = {k.name: float(np.clip(rng.normal(*kp[k.name]), k.lo, k.hi)) for k in KNOBS}
        d, _ = repair(Design(parts=parts, **knobs), cat, mission, rng)
        if d.hash not in seen:
            seen.add(d.hash)
            out.append(d)
    return out


def generations_to(best_curve: list[float], threshold: float) -> int | None:
    """First generation whose best fitness reaches ``threshold``, or None."""
    for i, v in enumerate(best_curve):
        if v >= threshold:
            return i
    return None


# ----------------------------------------------------------------------------- F5.4


@dataclass
class ActiveRound:
    """One active-learning round: designs queried, updated data and model, uncertainty before/after."""

    queried: list[Design]
    data: Dataset
    ensemble: object
    std_before: float
    std_after: float
    mae_on_queried: float


def active_learning_round(
    ens,
    data: Dataset,
    cat: Catalog,
    mission: Mission,
    pool: int,
    batch: int,
    beta: float,
    cfg,
    rng: np.random.Generator,
    terrain_seed: int = 0,
) -> ActiveRound:
    """Score a candidate pool by mean + beta*std, simulate the top ``batch``, retrain."""
    from rover_sim.ml.surrogate import Ensemble

    enc = DesignEncoder(cat)
    known = set(data.hashes)
    cands = [d for d in sample_valid_designs(cat, mission, pool, rng) if d.hash not in known]
    Xc = encode_inputs(cands, enc, mission)
    p = ens.predict(Xc)
    acq = p.score_mean + beta * p.score_std
    pick = np.argsort(-acq, kind="stable")[:batch]
    queried = [cands[i] for i in pick]
    res = simulate_batch(queried, mission, cat, seed=terrain_seed)
    new = build_dataset(queried, res, cat, mission, data.meta)
    data2 = data.extend(new)
    ens2 = Ensemble.fit(data2, cfg)
    Xq = Xc[pick]
    p2 = ens2.predict(Xq)
    return ActiveRound(
        queried,
        data2,
        ens2,
        float(p.score_std[pick].mean()),
        float(p2.score_std.mean()),
        float(np.abs(p.score_mean[pick] - new.score).mean()),
    )
