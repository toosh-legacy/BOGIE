"""Conformal calibration for the mission-run target: the mean score over three terrain seeds.

A mission run (`search.run_loop`) scores a design as the MEAN over terrain seeds `seed`,
`seed+1`, `seed+2`. The surrogate was trained, and first calibrated, on single-seed scores, whose
noise (one terrain draw) is larger than the noise of a three-seed mean, so those intervals are
the wrong width for this target. Here the calibration rows are simulated the way the run loop
simulates: each design gets a base seed `b` and its label is the mean over terrains b, b+1, b+2.

Rows mix two kinds of designs, because the run loop sees both:

    random    seeded random valid designs (`ml.dataset.sample_valid_designs`), like a run's start;
    proposal  designs one to three changes from a random start that the surrogate's beam ranks
              highest (raw ensemble lower bound mean - 1.645 sigma, so the calibrator being fitted
              does not choose its own rows), like the surrogate's proposals.

`split_rows` splits by design per mission; `fit_from_predictions` fits split or normalized
conformal, optionally Mondrian (one quantile per mission, pooled fallback for small groups);
`coverage_table` reports coverage and mean width overall and per mission.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from rover_sim.catalog.design import Design
from rover_sim.catalog.mission import Mission, load_mission
from rover_sim.catalog.parts import Catalog
from rover_sim.ml.calibration import Calibrator, ConformalInterval, TemperatureScaler

N_SEEDS = 3  # the run loop's robustness seeds
BASES = tuple(range(5))  # base seeds drawn for calibration rows (runs use seeds 0-2 by default)
VARIANTS = (  # name, conformal kind, Mondrian per mission
    ("split", "split", False),
    ("normalized", "normalized", False),
    ("split_mondrian", "split", True),
    ("normalized_mondrian", "normalized", True),
)
Z90 = 1.6449  # one-sided 95 % normal quantile, for the raw proposal ranking

RawPredict = Callable[[list[Design], Mission], tuple[np.ndarray, np.ndarray]]


@dataclass
class SeedRows:
    """Designs with their three-seed labels."""

    missions: np.ndarray  # mission id per row
    designs: list[Design]
    base: np.ndarray  # base terrain seed: label = mean over base .. base + N_SEEDS - 1
    y: np.ndarray  # mean score over the seeds
    mode: np.ndarray  # worst seed's failure-mode index (ml.dataset.MODE_INDEX)
    robust: np.ndarray  # finishes on every seed
    source: np.ndarray  # "random" | "proposal"

    def __len__(self) -> int:
        return len(self.designs)

    def subset(self, idx) -> SeedRows:
        """Rows at `idx`."""
        idx = np.asarray(idx, dtype=int)
        return SeedRows(
            self.missions[idx],
            [self.designs[i] for i in idx],
            self.base[idx],
            self.y[idx],
            self.mode[idx],
            self.robust[idx],
            self.source[idx],
        )

    @staticmethod
    def concat(parts: Sequence[SeedRows]) -> SeedRows:
        """Rows of every part, in order."""
        return SeedRows(
            np.concatenate([p.missions for p in parts]),
            [d for p in parts for d in p.designs],
            np.concatenate([p.base for p in parts]),
            np.concatenate([p.y for p in parts]),
            np.concatenate([p.mode for p in parts]),
            np.concatenate([p.robust for p in parts]),
            np.concatenate([p.source for p in parts]),
        )


def simulate_rows(
    cat: Catalog, mission: Mission, designs: Sequence[Design], bases, n_seeds: int = N_SEEDS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean score, worst-seed mode index, robust) per design, with the run loop's seed scheme."""
    from rover_sim.ml.dataset import MODE_INDEX
    from rover_sim.search.run_loop import evaluate
    from rover_sim.sim.terrain import generate_terrain

    bases = np.asarray(bases, dtype=int)
    y, mode, robust = np.zeros(len(designs)), np.zeros(len(designs), dtype=int), np.zeros(len(designs), dtype=bool)
    for b in np.unique(bases):
        idx = np.flatnonzero(bases == b)
        ts = [generate_terrain(mission.terrain, int(b) + k) for k in range(n_seeds)]
        for i, ev in zip(idx, evaluate([designs[i] for i in idx], mission, cat, ts)):
            y[i], mode[i], robust[i] = ev.score, MODE_INDEX[ev.worst.mode], ev.robust
    return y, mode, robust


def _proposals(cat: Catalog, mission: Mission, start: Design, raw: RawPredict, k: int, seen: set[str]) -> list[Design]:
    """The top `k` unseen designs of the surrogate beam (1-3 changes) from `start`."""
    from rover_sim.search.run_loop import beam_candidates

    def predict(ds):
        mu, sd = raw(ds, mission)
        return [{"mean": float(a), "lo": float(a - Z90 * s)} for a, s in zip(mu, sd)]

    out = []
    for _, d, _ in beam_candidates(start, cat, mission, predict, {start.hash}):
        if d.hash not in seen:
            out.append(d)
            seen.add(d.hash)
            if len(out) >= k:
                break
    return out


def _sim_task(args):
    cat, mid, designs, bases = args
    return simulate_rows(cat, load_mission(mid), designs, bases)


def sample_rows(
    cat: Catalog,
    mission_ids: Sequence[str],
    n_per_mission: int,
    bases: Sequence[int] = BASES,
    proposal_frac: float = 0.5,
    raw_predict: RawPredict | None = None,
    seed: int = 0,
    workers: int = 1,
    per_start: int = 3,
) -> SeedRows:
    """`n_per_mission` labelled designs per mission (random starts and beam proposals).

    Without `raw_predict` every row is a random design; with it, `proposal_frac` of the rows are
    the top `per_start` beam proposals from each of several random starts. Simulation runs per mission on up to
    `workers` processes (capped at 4)."""
    from rover_sim.ml.dataset import sample_valid_designs

    jobs, meta = [], []
    for i, mid in enumerate(mission_ids):
        m = load_mission(mid)
        rng = np.random.default_rng([seed, i, 0x3C])
        n_prop = int(round(n_per_mission * proposal_frac)) if raw_predict is not None else 0
        n_rand = n_per_mission - n_prop
        seen: set[str] = set()
        ds = []
        for d in sample_valid_designs(cat, m, n_rand, rng):
            if d.hash not in seen:
                seen.add(d.hash)
                ds.append(d)
        src = ["random"] * len(ds)
        props: list[Design] = []
        tries = 0
        while len(props) < n_prop and tries < 4 * n_prop + 8:
            tries += 1
            start = sample_valid_designs(cat, m, 1, rng)[0]
            props += _proposals(cat, m, start, raw_predict, min(per_start, n_prop - len(props)), seen)
        ds, src = ds + props, src + ["proposal"] * len(props)
        b = rng.choice(np.asarray(bases), len(ds))
        jobs.append((cat, mid, ds, b))
        meta.append((mid, ds, b, src))
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(min(4, workers)) as ex:
            res = list(ex.map(_sim_task, jobs))
    else:
        res = [_sim_task(j) for j in jobs]
    parts = [
        SeedRows(np.array([mid] * len(ds)), ds, np.asarray(b, dtype=int), y, mo, ro, np.array(src))
        for (mid, ds, b, src), (y, mo, ro) in zip(meta, res)
    ]
    return SeedRows.concat(parts)


def split_rows(rows: SeedRows, frac: float = 0.5, seed: int = 0) -> tuple[SeedRows, SeedRows]:
    """(first, second): a random `frac` of each mission's designs, and the rest."""
    rng = np.random.default_rng(seed)
    a = []
    for mid in np.unique(rows.missions):
        idx = np.flatnonzero(rows.missions == mid)
        a += rng.permutation(idx)[: int(round(frac * len(idx)))].tolist()
    a = np.sort(np.asarray(a, dtype=int))
    b = np.setdiff1d(np.arange(len(rows)), a)
    return rows.subset(a), rows.subset(b)


def raw_predict_fn(ens, cat: Catalog) -> RawPredict:
    """(mean, sigma) of the ensemble WITHOUT its calibrator, for one mission's designs."""
    from rover_sim.catalog.design import DesignEncoder
    from rover_sim.ml.dataset import encode_inputs

    enc = DesignEncoder(cat)

    def f(designs, mission):
        cal, ens.calibrator = ens.calibrator, None
        try:
            p = ens.predict(encode_inputs(list(designs), enc, mission))
        finally:
            ens.calibrator = cal
        return p.score_mean, p.score_std

    return f


def raw_predictions(ens, cat: Catalog, rows: SeedRows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uncalibrated (mean, sigma, mode probabilities) for every row."""
    from rover_sim.catalog.design import DesignEncoder
    from rover_sim.ml.dataset import encode_inputs

    enc = DesignEncoder(cat)
    mu, sd = np.zeros(len(rows)), np.zeros(len(rows))
    probs = None
    cal, ens.calibrator = ens.calibrator, None
    try:
        for mid in np.unique(rows.missions):
            idx = np.flatnonzero(rows.missions == mid)
            p = ens.predict(encode_inputs([rows.designs[i] for i in idx], enc, load_mission(mid)))
            if probs is None:
                probs = np.zeros((len(rows), p.mode_probs.shape[1]))
            mu[idx], sd[idx], probs[idx] = p.score_mean, p.score_std, p.mode_probs
    finally:
        ens.calibrator = cal
    return mu, sd, probs


def fit_from_predictions(
    mu,
    sigma,
    y,
    mode_probs=None,
    groups=None,
    kind: str = "normalized",
    mondrian: bool = True,
    min_group: int = 30,
    y_mode=None,
) -> Calibrator:
    """A `Calibrator` for the three-seed target from raw predictions on calibration rows."""
    cp = ConformalInterval(kind, min_group=min_group).fit(mu, sigma, y, groups if mondrian else None)
    ts = TemperatureScaler().fit(mode_probs, y_mode) if mode_probs is not None and y_mode is not None else None
    meta = {
        "n_calib": int(len(y)),
        "kind": kind,
        "mondrian": bool(mondrian),
        "groups": sorted(cp.group_scores),
        "target": "three_seed_mean",
        "n_seeds": N_SEEDS,
    }
    return Calibrator(cp, ts, meta)


def coverage_table(mu, sigma, y, groups, calibrators: dict, alpha: float = 0.1) -> dict:
    """{name: {coverage, width, per_group: {g: {coverage, width, n}}}} on held-out rows."""
    y, groups = np.asarray(y), np.asarray(groups).astype(str)
    out = {}
    for name, cal in calibrators.items():
        lo, hi = cal.interval(mu, sigma, alpha, groups if cal.conformal.group_scores else None)
        hit, w = (y >= lo) & (y <= hi), hi - lo
        out[name] = {
            "coverage": float(hit.mean()),
            "width": float(w.mean()),
            "per_group": {
                g: {
                    "coverage": float(hit[groups == g].mean()),
                    "width": float(w[groups == g].mean()),
                    "n": int((groups == g).sum()),
                }
                for g in np.unique(groups)
            },
        }
    return out


__all__ = [
    "SeedRows",
    "simulate_rows",
    "sample_rows",
    "split_rows",
    "raw_predict_fn",
    "raw_predictions",
    "fit_from_predictions",
    "coverage_table",
    "N_SEEDS",
    "BASES",
    "VARIANTS",
]
