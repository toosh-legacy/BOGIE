"""Three-seed calibration: rows simulated with the run loop's seed scheme, Mondrian per mission."""

import numpy as np
import pytest

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.ml import calibration as C
from rover_sim.ml import seed_calibration as S
from rover_sim.ml.surrogate import Prediction
from rover_sim.search.run_loop import evaluate, random_start
from rover_sim.sim.simulator import FailureMode
from rover_sim.sim.terrain import generate_terrain

N_MODES = len(FailureMode)


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


class FakeEns:
    """Constant mean, sigma growing with row index; records the groups it was asked for."""

    def __init__(self, calibrator=None):
        self.calibrator = calibrator
        self.seen = "unset"

    def predict(self, X, groups=None):
        self.seen = groups
        n = len(X)
        p = Prediction(
            np.full(n, 0.5),
            np.linspace(0.05, 0.15, n) if n > 1 else np.full(n, 0.1),
            np.zeros((n, 2)),
            np.full((n, N_MODES), 1.0 / N_MODES),
            np.zeros((2, n)),
        )
        return self.calibrator.apply(p, groups) if self.calibrator is not None else p


def test_simulate_rows_matches_run_loop_seed_scheme(cat):
    m = load_mission("mars_rocky_v1")
    ds = [random_start(cat, m, s) for s in range(4)]
    bases = np.array([0, 2, 2, 5])
    y, mode, robust = S.simulate_rows(cat, m, ds, bases)
    for d, b, yi, ri in zip(ds, bases, y, robust):
        (ev,) = evaluate([d], m, cat, [generate_terrain(m.terrain, int(b) + k) for k in range(S.N_SEEDS)])
        assert yi == pytest.approx(ev.score) and ri == ev.robust
    assert mode.dtype.kind == "i" and len(mode) == 4


def test_sample_rows_mixes_random_starts_and_proposals(cat):
    def raw(designs, mission):
        w = np.array([cat.get(d.parts["wheel"]).diameter_m for d in designs])
        return w, np.full(len(designs), 0.05)

    rows = S.sample_rows(cat, ["titan_dunes_v1"], 8, bases=(0, 1), proposal_frac=0.5, raw_predict=raw, seed=3)
    assert len(rows) == 8 and set(rows.source) == {"random", "proposal"}
    assert set(rows.base.tolist()) <= {0, 1} and set(rows.missions.tolist()) == {"titan_dunes_v1"}
    assert len({d.hash for d in rows.designs}) == 8, "no duplicate designs"
    assert np.all((rows.y >= 0) & (rows.y <= 1))
    sub = rows.subset(np.arange(3))
    assert len(sub) == 3 and sub.designs == rows.designs[:3]
    both = S.SeedRows.concat([sub, rows.subset(np.arange(3, 8))])
    assert len(both) == 8 and np.allclose(both.y, rows.y)


def test_split_by_design_is_disjoint_and_per_mission(cat):
    rows = S.sample_rows(cat, ["titan_dunes_v1", "europa_ice_v1"], 10, bases=(0,), proposal_frac=0.0, seed=1)
    a, b = S.split_rows(rows, frac=0.5, seed=0)
    assert len(a) + len(b) == len(rows)
    assert not {d.hash for d in a.designs} & {d.hash for d in b.designs}
    for mid in ("titan_dunes_v1", "europa_ice_v1"):
        assert (a.missions == mid).sum() == 5


def test_fit_calibrator_mondrian_and_predictor_uses_mission_group(cat):
    from rover_sim.search.iterate import _Predictor

    rng = np.random.default_rng(0)
    n = 80
    mu, sig = np.full(n, 0.5), np.full(n, 0.1)
    groups = np.array(["mars_rocky_v1"] * 40 + ["titan_dunes_v1"] * 40)
    y = np.where(groups == "mars_rocky_v1", 0.5 + rng.normal(0, 0.01, n), 0.5 + rng.normal(0, 0.2, n))
    cal = S.fit_from_predictions(mu, sig, y, None, groups=groups, kind="split", min_group=30)
    assert set(cal.meta["groups"]) == {"mars_rocky_v1", "titan_dunes_v1"}
    assert cal.meta["target"] == "three_seed_mean"
    ens = FakeEns(cal)
    m = load_mission("mars_rocky_v1")
    d = random_start(cat, m, 0)
    p = _Predictor(ens, cat, m)([d, d])
    assert list(ens.seen) == ["mars_rocky_v1", "mars_rocky_v1"]
    narrow = p[0]["hi"] - p[0]["lo"]
    q_pool = cal.conformal.quantile(0.1)
    assert narrow < 2 * q_pool - 1e-6, "the rocky group's quantile, not the pooled one"
    # an uncalibrated / pooled calibrator gets no groups
    ens2 = FakeEns(
        C.Calibrator.fit(Prediction(mu, sig, np.zeros((n, 2)), np.full((n, N_MODES), 1 / N_MODES), np.zeros((2, n))), y)
    )
    _Predictor(ens2, cat, m)([d])
    assert ens2.seen is None


def test_report_covers_variants():
    rng = np.random.default_rng(1)
    n = 400
    mu = rng.uniform(0, 1, n)
    sig = rng.uniform(0.02, 0.2, n)
    y = np.clip(mu + rng.normal(0, 1, n) * sig, 0, 1)
    g = np.array(["a", "b"] * (n // 2))
    cal = {
        k: S.fit_from_predictions(mu[:200], sig[:200], y[:200], None, g[:200], kind, mondrian)
        for k, kind, mondrian in S.VARIANTS
    }
    rep = S.coverage_table(mu[200:], sig[200:], y[200:], g[200:], cal, alpha=0.1)
    for k, *_ in S.VARIANTS:
        assert 0 <= rep[k]["coverage"] <= 1 and rep[k]["width"] > 0
        assert set(rep[k]["per_group"]) == {"a", "b"}
