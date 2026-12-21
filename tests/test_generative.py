"""Conditional VAE design generator: sampling, repair, guidance, verification, persistence."""

import numpy as np
import pytest

from rover_sim.catalog.compat import check_compatibility, resolve
from rover_sim.catalog.design import Design
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import SLOTS
from rover_sim.catalog.synthetic import field_bounds
from rover_sim.ml import generative as G
from rover_sim.ml.dataset import generate_dataset

CFG = G.CVAEConfig(latent=4, hidden=32, epochs=4, batch=64, device="cpu")


@pytest.fixture(scope="module")
def setup():
    cat = experiment_catalog()
    m = load_mission("mars_rocky_v1")
    ds = generate_dataset(cat, m, 256, seed=1)
    gen = G.DesignGenerator.fit(ds, cat, CFG)
    return cat, m, ds, gen


def test_fit_logs_and_samples_are_designs(setup):
    cat, m, ds, gen = setup
    assert len(gen.log.loss) == CFG.epochs and np.isfinite(gen.log.loss).all()
    assert gen.log.n_rows == len(ds) and 0 <= gen.log.active_units <= CFG.latent
    raw, attrs = gen.sample(m, 20, 1.0, np.random.default_rng(0))
    assert len(raw) == 20 and attrs.shape == (20, len(G.WHEEL_FIELDS))
    for d in raw:
        assert set(d.parts) == set(SLOTS) and all(pid in cat for pid in d.parts.values())


def test_outcome_condition_ranges(setup):
    _, m, ds, gen = setup
    sf, q = G.DesignGenerator.outcome(ds)
    assert sf.min() >= 0 and sf.max() <= 1 and 0 < q.min() and q.max() < 1
    c = gen.condition(m, 1.0, 0.9)
    assert c.shape == (G.N_MF + 2,) and c[-2] == 1.0


def test_generate_verifies_valid_unique(setup):
    cat, m, _, gen = setup
    r = G.generate(gen, m, 16, cat, temperature=1.0, seed=0, verify_seeds=(0, 1))
    assert len(r.designs) == 16 and r.scores.shape == (16, 2) and r.success.shape == (16, 2)
    assert len({d.hash for d in r.designs}) == 16
    for d in r.designs:
        assert not check_compatibility(resolve(cat, d.parts), m, d.array_tilt_deg)
    mt = r.metrics
    for k in ("raw_valid_frac", "novelty", "diversity", "success_rate", "robust_success_rate"):
        assert 0.0 <= mt[k] <= 1.0
    assert mt["n_raw"] >= 16 and "nn_train_hamming_mean" in mt


def test_generate_is_seeded(setup):
    cat, m, _, gen = setup
    a = G.generate(gen, m, 8, cat, seed=3)
    b = G.generate(gen, m, 8, cat, seed=3)
    assert [d.hash for d in a.designs] == [d.hash for d in b.designs]


def test_guidance_selects_by_score(setup):
    cat, m, _, gen = setup
    target = cat.slot_ids("battery")[0]

    def guide(designs, mission):
        return np.array([float(d.parts["battery"] == target) for d in designs])

    plain = G.generate(gen, m, 8, cat, temperature=2.0, seed=0)
    guided = G.generate(gen, m, 8, cat, temperature=2.0, seed=0, guidance=guide, oversample=10)
    frac = lambda r: np.mean([d.parts["battery"] == target for d in r.designs])  # noqa: E731
    assert frac(guided) >= frac(plain) and guided.guidance_scores is not None
    assert np.all(np.diff(guided.guidance_scores) <= 0)


def test_temperature_controls_diversity(setup):
    _, m, _, gen = setup
    rng = np.random.default_rng(0)
    cold, _ = gen.sample(m, 60, 0.05, rng)
    hot, _ = gen.sample(m, 60, 3.0, rng)
    assert G.diversity(hot) > G.diversity(cold)


def test_diversity_novelty_helpers(setup):
    cat, *_ = setup
    rng = np.random.default_rng(0)
    from rover_sim.catalog.design import random_design

    a = random_design(cat, rng)
    assert G.diversity([a, a, a]) == 0.0
    b = Design(
        parts={s: (cat.slot_ids(s)[1] if a.parts[s] == cat.slot_ids(s)[0] else cat.slot_ids(s)[0]) for s in SLOTS}
    )
    assert G.diversity([a, b]) == 1.0
    assert G.novelty([a, b], {G.combo_key(a)}) == 0.5
    enc_idx = G.part_indices([a, b], G.DesignEncoder(cat))
    assert list(G.nearest_train_hamming(enc_idx, enc_idx[:1])) == [0, len(SLOTS)]


def test_save_load_roundtrip(setup, tmp_path):
    cat, m, _, gen = setup
    p = gen.save(tmp_path)
    assert (p / "model.json").exists() and p.name == gen.version
    g2 = G.DesignGenerator.load(p, cat)
    z = np.random.default_rng(0).standard_normal((5, CFG.latent))
    assert [d.hash for d in gen.sample(m, 5, 0, z=z)[0]] == [d.hash for d in g2.sample(m, 5, 0, z=z)[0]]
    assert G.latest_model(tmp_path) == p


def test_novel_wheels_within_envelope(setup):
    cat, m, _, gen = setup
    r = G.generate(gen, m, 6, cat, seed=0, novel_parts="wheel")
    assert len(r.designs) == 6 and r.metrics["n_new_parts"] >= 1
    b = field_bounds(cat, "wheel")
    for p in r.novel_parts:
        assert p.synthetic and p.id.startswith("wheel_gen_")
        for f in G.WHEEL_FIELDS:
            assert b[f][0] * 0.999 <= getattr(p, f) <= b[f][1] * 1.001
    assert all(d.parts["wheel"] in r.catalog for d in r.designs)


def test_rejects_wrong_catalog(setup):
    _, m, _, gen = setup
    from rover_sim.catalog.parts import load_catalog

    with pytest.raises(ValueError):
        G.generate(gen, m, 2, load_catalog())


def test_version_ignores_new_default_fields(setup):
    cat, m, ds, gen = setup
    assert "mf_noise" not in G._cfg_id(CFG) and "mf_dropout" not in G._cfg_id(CFG)
    aug = G.CVAEConfig(latent=4, hidden=32, epochs=1, batch=64, device="cpu", mf_noise=0.1, mf_dropout=0.2)
    assert G._cfg_id(aug)["mf_noise"] == 0.1


def test_mission_feature_augmentation_trains(setup):
    cat, m, ds, _ = setup
    cfg = G.CVAEConfig(latent=4, hidden=32, epochs=2, batch=64, device="cpu", mf_noise=0.2, mf_dropout=0.3)
    g = G.DesignGenerator.fit(ds, cat, cfg)
    assert np.isfinite(g.log.loss).all()
    raw, _ = g.sample(m, 5, 1.0, np.random.default_rng(0))
    assert len(raw) == 5


def test_finetune_returns_adapted_copy(setup):
    cat, m, ds, gen = setup
    before = {k: v.clone() for k, v in gen.model.state_dict().items()}
    small = G.Dataset(
        ds.X[:40], ds.score[:40], ds.mode[:40], ds.margins[:40], ds.hashes[:40], ds.designs[:40], {"mission": m.id}
    )
    g2 = gen.finetune(small, epochs=3, steps_per_epoch=2, replay=ds, replay_frac=0.5)
    assert g2 is not gen and g2.log.finetune["n"] == 40 and len(g2.log.loss) == 3
    assert g2.version != gen.version
    assert all(torch_equal(before[k], v) for k, v in gen.model.state_dict().items())  # original untouched
    assert any(not torch_equal(before[k], v) for k, v in g2.model.state_dict().items())
    assert len(g2.train_idx) == len(gen.train_idx) + 40


def torch_equal(a, b):
    return bool((a == b).all())


def test_latent_search_improves_guidance_and_verifies(setup):
    cat, m, ds, gen = setup
    enc_idx = {s: i for i, s in enumerate(SLOTS)}  # noqa: F841
    target = ds.designs[int(np.argmax(ds.score))]

    def guide(designs, mission):  # reward agreement with the best training design
        return np.array([np.mean([d.parts[s] == target.parts[s] for s in SLOTS]) for d in designs])

    r = G.latent_search(gen, m, guide, 6, cat, pop=24, iters=4, restarts=2, seed=0)
    assert len(r.designs) == 6 and r.scores.shape == (6, 1)
    for d in r.designs:
        assert not check_compatibility(resolve(cat, d.parts), m, d.array_tilt_deg)
    rnd = G.generate(gen, m, 6, cat, temperature=1.0, seed=0)
    assert r.guidance_scores.mean() >= guide(rnd.designs, m).mean()
    assert r.metrics["n_surrogate_evals"] == 2 * 4 * 24


def test_guidance_uses_conformal_lower_bound(setup):
    from rover_sim.ml.surrogate import Ensemble, SurrogateConfig

    cat, m, ds, gen = setup
    ens = Ensemble.fit(
        G.Dataset(ds.X[:200], ds.score[:200], ds.mode[:200], ds.margins[:200], ds.hashes[:200], ds.designs[:200], {}),
        SurrogateConfig(members=2, epochs=3, hidden=16),
    )
    ens.calibrate(ds.X[200:], ds.score[200:], ds.mode[200:])
    g = G.SurrogateGuidance(ens, cat, alpha=0.2)(ds.designs[:5], m)
    p = ens.predict(ds.X[:5])
    assert np.allclose(g, p.lower(0.2))
