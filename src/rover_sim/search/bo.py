"""BoTorch comparison (F4.6): Bayesian optimisation of the continuous knobs.

The part combination is fixed (e.g. the GA's best); BO tunes array tilt and
drive speed against the *simulator* directly, with a GP surrogate and Log
Expected Improvement. This is the regime BO is built for: a few continuous
dimensions and an expensive black box. The GA owns the combinatorial part
choice; BO polishes the knobs.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import torch

from rover_sim.catalog.design import KNOBS, Design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import Catalog
from rover_sim.sim.simulator import simulate_batch


@dataclass
class KnobSearch:
    """Designs evaluated during a knob search and their simulated scores."""

    designs: list[Design]
    scores: list[float]

    @property
    def best_index(self) -> int:
        """Index of the best simulated score."""
        return int(np.argmax(self.scores))

    @property
    def best_score(self) -> float:
        """Best simulated score."""
        return float(max(self.scores))

    @property
    def best_design(self) -> Design:
        """Design with the best simulated score."""
        return self.designs[self.best_index]

    def best_so_far(self) -> list[float]:
        """Running maximum of the score per evaluation."""
        return list(np.maximum.accumulate(self.scores))


def _from_unit(base: Design, u: np.ndarray) -> Design:
    return base.with_knobs(**{k.name: k.lo + float(u[j]) * (k.hi - k.lo) for j, k in enumerate(KNOBS)})


def _evaluate(designs: list[Design], cat: Catalog, mission: Mission, terrain_seed: int) -> list[float]:
    return [r.score for r in simulate_batch(designs, mission, cat, seed=terrain_seed)]


def random_knobs(
    base: Design, cat: Catalog, mission: Mission, n: int, seed: int = 0, terrain_seed: int = 0
) -> KnobSearch:
    """Random-search baseline: ``n`` uniform knob settings on a fixed part set, simulated."""
    rng = np.random.default_rng(seed)
    ds = [_from_unit(base, rng.uniform(size=len(KNOBS))) for _ in range(n)]
    return KnobSearch(ds, _evaluate(ds, cat, mission, terrain_seed))


def optimize_knobs(
    base: Design,
    cat: Catalog,
    mission: Mission,
    n_init: int = 5,
    n_iter: int = 15,
    seed: int = 0,
    terrain_seed: int = 0,
) -> KnobSearch:
    """Tune the knobs of a fixed part set with a BoTorch GP and Log Expected Improvement."""
    from botorch.acquisition.analytic import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = len(KNOBS)
    U = [rng.uniform(size=d) for _ in range(n_init)]
    designs = [_from_unit(base, u) for u in U]
    scores = _evaluate(designs, cat, mission, terrain_seed)
    bounds = torch.tensor([[0.0] * d, [1.0] * d], dtype=torch.float64)
    for _ in range(n_iter):
        X = torch.tensor(np.array(U), dtype=torch.float64)
        Y = torch.tensor(scores, dtype=torch.float64).unsqueeze(-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp = SingleTaskGP(X, Y, outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
            acq = LogExpectedImprovement(gp, best_f=Y.max())
            cand, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=5, raw_samples=64, options={"seed": seed})
        u = cand.detach().numpy()[0]
        U.append(u)
        dsg = _from_unit(base, u)
        designs.append(dsg)
        scores += _evaluate([dsg], cat, mission, terrain_seed)
    return KnobSearch(designs, scores)
