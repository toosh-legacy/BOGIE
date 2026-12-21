import numpy as np
import pytest

from rover_sim.ml import calibration as C
from rover_sim.ml.surrogate import Prediction


def _hetero(n, rng):
    """Heteroscedastic regression: noise scale known up to a factor of 3 (an over-confident ensemble)."""
    mu = rng.uniform(0.2, 0.8, n)
    sd = rng.uniform(0.01, 0.1, n)
    y = mu + rng.normal(0, 3 * sd)
    return mu, sd, y


def test_split_conformal_hits_target_coverage():
    rng = np.random.default_rng(0)
    mu, sd, y = _hetero(4000, rng)
    mt, st, yt = _hetero(20000, rng)
    naive = np.mean(np.abs(yt - mt) <= 2 * st)
    assert naive < 0.8  # the raw 2-sigma band under-covers
    for kind in ("split", "normalized"):
        cp = C.ConformalInterval(kind).fit(mu, sd, y)
        for alpha in (0.05, 0.1, 0.2):
            lo, hi = cp.interval(mt, st, alpha, clip=None)
            cov = np.mean((yt >= lo) & (yt <= hi))
            assert abs(cov - (1 - alpha)) < 0.02, (kind, alpha, cov)


def test_normalized_is_narrower_when_sigma_is_informative():
    rng = np.random.default_rng(1)
    mu, sd, y = _hetero(4000, rng)
    mt, st, yt = _hetero(10000, rng)
    w = {
        k: np.mean(np.subtract(*C.ConformalInterval(k).fit(mu, sd, y).interval(mt, st, 0.05, clip=None)[::-1]))
        for k in ("split", "normalized")
    }
    assert w["normalized"] < w["split"]


def test_mondrian_groups_and_unknown_group_fallback():
    rng = np.random.default_rng(2)
    mu, sd, y = _hetero(6000, rng)
    g = np.where(np.arange(6000) % 2 == 0, "a", "b")
    y = np.where(g == "b", mu + 4 * (y - mu), y)  # group b is much noisier
    cp = C.ConformalInterval("normalized").fit(mu, sd, y, groups=g)
    lo, hi = cp.interval(mu[:4], sd[:4], 0.1, groups=np.array(["a", "b", "zzz", "a"]), clip=None)
    assert (hi - lo)[1] > (hi - lo)[0]  # b wider than a
    lo2, hi2 = C.ConformalInterval("normalized").fit(mu, sd, y).interval(mu[2:3], sd[2:3], 0.1, clip=None)
    assert np.allclose([lo[2], hi[2]], [lo2[0], hi2[0]])  # unseen group -> pooled quantile


def test_quantile_is_finite_sample_conservative():
    cp = C.ConformalInterval("split").fit(np.zeros(9), np.ones(9), np.arange(1, 10, dtype=float))
    # n=9, alpha=0.1 -> ceil(10*0.9)=9th smallest score
    assert cp.quantile(0.1) == 9.0
    assert np.isinf(cp.quantile(0.01))


def test_temperature_scaling_reduces_ece_of_overconfident_probs():
    rng = np.random.default_rng(3)
    n, k = 5000, 4
    logits = rng.normal(0, 1, (n, k))
    true_p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    labels = np.array([rng.choice(k, p=p) for p in true_p])
    over = np.exp(3 * logits) / np.exp(3 * logits).sum(1, keepdims=True)  # sharpened 3x
    ts = C.TemperatureScaler().fit(over, labels)
    assert 2.0 < ts.T < 4.5
    assert C.ece(ts.apply(over), labels) < 0.5 * C.ece(over, labels)
    assert np.allclose(ts.apply(over).sum(1), 1)


def test_ece_perfect_and_bins():
    p = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert C.ece(p, np.array([0, 1])) == 0.0
    assert C.ece(p, np.array([1, 0])) == 1.0
    r = C.reliability(p, np.array([0, 1]), n_bins=5)
    assert sum(r["count"]) == 2


def test_calibrator_attaches_to_prediction_and_roundtrips(tmp_path):
    rng = np.random.default_rng(4)
    mu, sd, y = _hetero(2000, rng)
    probs = np.full((2000, 3), 1 / 3)
    modes = rng.integers(0, 3, 2000)
    pred = Prediction(mu, sd, np.zeros((2000, 3)), probs, np.stack([mu, mu]))
    cal = C.Calibrator.fit(pred, y, modes)
    p2 = cal.apply(Prediction(mu[:5], sd[:5], np.zeros((5, 3)), probs[:5], np.stack([mu[:5]] * 2)))
    lo, hi = p2.interval(0.1)
    assert np.all(lo <= p2.score_mean) and np.all(hi >= p2.score_mean) and np.all((lo >= 0) & (hi <= 1))
    assert np.allclose(p2.lower(0.1), lo)
    # uncalibrated prediction falls back to a Gaussian band
    lo0, hi0 = pred.interval(0.05)
    assert np.allclose(hi0 - pred.score_mean, 1.959964 * sd, atol=1e-4)
    cal.save(tmp_path / "cal.json")
    cal2 = C.Calibrator.load(tmp_path / "cal.json")
    assert np.allclose(cal2.apply(pred).interval(0.1)[0], cal.apply(pred).interval(0.1)[0])


def test_coverage_report_keys():
    rng = np.random.default_rng(5)
    mu, sd, y = _hetero(500, rng)
    rep = C.interval_report(mu, sd, y, None, alphas=(0.05,))
    assert {"coverage_2sigma", "width_2sigma", "coverage_gauss_0.05"} <= set(rep)


@pytest.mark.parametrize("kind", ["split", "normalized"])
def test_ensemble_interval_integration(kind):
    from rover_sim.catalog.experiment import experiment_catalog
    from rover_sim.catalog.mission import load_mission
    from rover_sim.ml.dataset import generate_dataset
    from rover_sim.ml.surrogate import Ensemble, SurrogateConfig

    cat, m = experiment_catalog(), load_mission("mars_rocky_v1")
    ds = generate_dataset(cat, m, 240, seed=0)
    from rover_sim.data.datagen import subset

    tr, ca = subset(ds, np.arange(160)), subset(ds, np.arange(160, 240))
    ens = Ensemble.fit(tr, SurrogateConfig(members=2, epochs=5, hidden=16))
    ens.calibrate(ca.X, ca.score, ca.mode, kind=kind)
    lo, hi = ens.interval(ca.X, 0.1)
    assert lo.shape == (80,) and np.all(hi >= lo)
    assert np.mean((ca.score >= lo) & (ca.score <= hi)) >= 0.85  # in-sample on the calibration set


def test_conformal_acquisition_option():
    from rover_sim.catalog.design import DesignEncoder
    from rover_sim.catalog.experiment import experiment_catalog
    from rover_sim.catalog.mission import load_mission
    from rover_sim.ml.dataset import generate_dataset
    from rover_sim.ml.surrogate import SurrogateConfig
    from rover_sim.search.experiments import ExperimentConfig, _fit_acq, _surrogate_fitness

    cat, m = experiment_catalog(), load_mission("mars_rocky_v1")
    ds = generate_dataset(cat, m, 150, seed=1)
    cfg = ExperimentConfig(
        acquisition="conformal", alpha=0.2, surrogate=SurrogateConfig(members=2, epochs=3, hidden=16)
    )
    ens = _fit_acq(ds, cfg.surrogate, cfg)
    assert ens.calibrator is not None and ens.n_train < len(ds)
    f = _surrogate_fitness(ens, DesignEncoder(cat), m, alpha=cfg.alpha)(ds.designs[:10])
    p = ens.predict(ds.X[:10])
    assert np.allclose(f, p.lower(0.2)) and np.all(f <= p.score_mean + 1e-9)


def test_ensemble_finetune_moves_predictions_toward_new_data():
    from rover_sim.catalog.experiment import experiment_catalog
    from rover_sim.catalog.mission import load_mission
    from rover_sim.ml.dataset import generate_dataset
    from rover_sim.ml.surrogate import Ensemble, SurrogateConfig

    cat = experiment_catalog()
    a = generate_dataset(cat, load_mission("mars_rocky_v1"), 200, seed=0)
    b = generate_dataset(cat, load_mission("mars_sandy_v1"), 60, seed=1)
    ens = Ensemble.fit(a, SurrogateConfig(members=2, epochs=5, hidden=16))
    ens.calibrate(a.X[:50], a.score[:50])
    ft = ens.finetune(b, epochs=20, lr=2e-3, replay=a)
    assert ft.calibrator is None and ens.calibrator is not None
    e0 = np.abs(ens.predict(b.X).score_mean - b.score).mean()
    e1 = np.abs(ft.predict(b.X).score_mean - b.score).mean()
    assert e1 < e0
