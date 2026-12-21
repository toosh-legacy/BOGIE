"""Corpus builder (datagen): sampling strategies, sharded build, resume, loader, splits."""

import json

import numpy as np
import pytest

from rover_sim.catalog.compat import is_compatible, resolve
from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.data import datagen as dg
from rover_sim.ml.surrogate import Prediction
from rover_sim.sim.simulator import MODES


@pytest.fixture(scope="module")
def cat():
    return experiment_catalog()


@pytest.fixture(scope="module")
def mars():
    return load_mission("mars_rocky_v1")


def _valid(cat, m, ds):
    return all(is_compatible(resolve(cat, d.parts), m, d.array_tilt_deg) for d in ds)


def _fake_predict(designs):
    """Deterministic fake surrogate: score from the hash, mode from tilt."""
    s = np.array([int(d.hash[:6], 16) / 0xFFFFFF for d in designs])
    pr = np.zeros((len(designs), len(MODES)))
    pr[np.arange(len(designs)), (np.array([d.array_tilt_deg for d in designs]) // 7).astype(int) % len(MODES)] = 1.0
    return Prediction(s, 0.1 * s, np.zeros((len(designs), 3)), pr, np.stack([s, s * 0.8]))


@pytest.mark.parametrize("name", ["uniform_valid", "space_filling", "maximin"])
def test_generative_strategies_valid_unique_seeded(cat, mars, name):
    f = getattr(dg, name)
    a = f(cat, mars, 60, np.random.default_rng(3))
    b = f(cat, mars, 60, np.random.default_rng(3))
    assert len(a) == 60 and len({d.hash for d in a}) == 60
    assert [d.hash for d in a] == [d.hash for d in b]
    assert _valid(cat, mars, a)
    ex = {d.hash for d in a[:30]}
    c = f(cat, mars, 30, np.random.default_rng(3), exclude=ex)
    assert not ex & {d.hash for d in c}


def test_maximin_spreads_more_than_uniform(cat, mars):
    feat = dg.AttributeSpace(cat)
    u = dg.uniform_valid(cat, mars, 40, np.random.default_rng(0))
    m = dg.maximin(cat, mars, 40, np.random.default_rng(0))

    def min_dist(ds):
        F = feat.features(ds)
        d = np.linalg.norm(F[:, None] - F[None], axis=-1) + np.eye(len(ds)) * 1e9
        return d.min()

    assert min_dist(m) > min_dist(u)


def test_space_filling_covers_more_parts_than_uniform(cat, mars):
    u = dg.uniform_valid(cat, mars, 64, np.random.default_rng(1))
    s = dg.space_filling(cat, mars, 64, np.random.default_rng(1))
    tilt = np.array([d.array_tilt_deg for d in s])
    # Sobol knobs fill [lo, hi] evenly: every quarter of the tilt range is hit
    assert len(np.unique(np.minimum(tilt // 11.25, 3))) == 4
    # attribute-space coverage: random probes are closer (on average) to a space-filling sample
    sp = dg.AttributeSpace(cat)
    probe = sp.features(dg.uniform_valid(cat, mars, 400, np.random.default_rng(9)))

    def cover(ds):
        F = sp.features(ds)
        return np.linalg.norm(probe[:, None] - F[None], axis=-1).min(1).mean()

    assert cover(s) < cover(u)


def test_active_strategies(cat, mars):
    pool = dg.uniform_valid(cat, mars, 300, np.random.default_rng(2))
    p = _fake_predict(pool)
    b = dg.boundary(20, pool, _fake_predict)
    assert len(b) == 20
    sb = _fake_predict(b).score_mean
    assert np.abs(sb - 0.5).mean() < np.abs(p.score_mean - 0.5).mean()
    u = dg.uncertainty(20, pool, _fake_predict)
    assert _fake_predict(u).score_std.mean() > p.score_std.mean()
    u2 = dg.uncertainty(
        20,
        pool,
        _fake_predict,
        predict_b=lambda ds: Prediction(
            *[np.zeros_like(x) if i == 0 else x for i, x in enumerate(vars(_fake_predict(ds)).values())]
        ),
    )
    assert len(u2) == 20
    mb = dg.mode_balanced(28, pool, _fake_predict, np.random.default_rng(0))
    counts = np.bincount(_fake_predict(mb).mode_probs.argmax(1), minlength=len(MODES))
    avail = np.bincount(p.mode_probs.argmax(1), minlength=len(MODES))
    quota = 28 // (avail > 0).sum()
    assert np.all(counts >= np.minimum(avail, quota))  # every predicted mode gets its share (or all it has)


def test_failure_mutations_are_valid_and_near(cat, mars):
    fails = dg.uniform_valid(cat, mars, 10, np.random.default_rng(4))
    out = dg.failure_mutations(cat, mars, fails, 40, np.random.default_rng(4))
    assert len(out) == 40 and _valid(cat, mars, out)
    assert not {d.hash for d in fails} & {d.hash for d in out}
    # most mutants differ from some parent in at most 2 slots
    near = [min(sum(d.parts[s] != f.parts[s] for s in d.parts) for f in fails) <= 2 for d in out]
    assert np.mean(near) > 0.7


def test_build_resume_load_split(tmp_path, cat):
    ms = [load_mission("mars_rocky_v1"), load_mission("mars_sandy_v1")]
    kw = dict(
        cat=cat,
        missions=ms,
        size_per_mission=60,
        seeds=(0, 1),
        workers=0,
        chunk=25,
        rounds=1,
        surrogate_epochs=3,
        pool_factor=3,
        progress=lambda *a: None,
    )
    card = dg.build_corpus(tmp_path / "v0", **kw)
    assert card["rows"] == 2 * 60 * 2
    assert set(card["missions"]) == {"mars_rocky_v1", "mars_sandy_v1"}
    assert sum(card["designs_per_strategy"]["mars_rocky_v1"].values()) == 60
    assert card["score_version"] and card["catalog_version"] == cat.version
    assert sum(card["rows_per_mode"].values()) == card["rows"]
    shards = sorted((tmp_path / "v0" / "mars_rocky_v1").glob("shard_*.npz"))
    assert shards and (tmp_path / "v0" / "mars_rocky_v1" / "meta.jsonl").exists()
    mt = [p.stat().st_mtime_ns for p in shards]
    card2 = dg.build_corpus(tmp_path / "v0", **kw)  # resume: nothing re-simulated
    assert card2["rows"] == card["rows"] and card2["sims_this_call"] == 0
    assert [p.stat().st_mtime_ns for p in shards] == mt

    ds = dg.load_corpus("v0", root=tmp_path)
    assert len(ds) == 240 and ds.X.shape[0] == 240 and ds.X.dtype == np.float32
    assert len(set(zip(ds.hashes, ds.meta["mission_ids"], ds.meta["seed"]))) == 240
    one = dg.load_corpus("v0", missions=["mars_sandy_v1"], root=tmp_path)
    assert len(one) == 120 and one.meta["mission"] == "mars_sandy_v1"
    agg = dg.load_corpus("v0", root=tmp_path, aggregate=True)
    assert len(agg) == 120 and np.all((agg.meta["success_frac"] >= 0) & (agg.meta["success_frac"] <= 1))
    assert np.all(agg.meta["min_score"] <= agg.score + 1e-9)
    tr, va, te = dg.split_by_hash(ds)
    assert len(tr) + len(va) + len(te) == 240
    assert not set(tr.hashes) & set(te.hashes) and not set(tr.hashes) & set(va.hashes)
    j = json.loads((tmp_path / "v0" / "card.json").read_text())
    assert j["rows"] == 240


def test_parallel_matches_serial(tmp_path, cat):
    ms = [load_mission("mars_rocky_v1")]
    kw = dict(
        cat=cat,
        missions=ms,
        size_per_mission=30,
        seeds=(0,),
        chunk=10,
        rounds=1,
        surrogate_epochs=2,
        pool_factor=2,
        mix={"uniform_valid": 0.5, "space_filling": 0.5},
        progress=lambda *a: None,
    )
    a = dg.build_corpus(tmp_path / "a", workers=0, **kw)
    b = dg.build_corpus(tmp_path / "b", workers=2, **kw)
    da, db = dg.load_corpus("a", root=tmp_path), dg.load_corpus("b", root=tmp_path)
    oa, ob = np.argsort(da.hashes), np.argsort(db.hashes)
    assert np.allclose(da.score[oa], db.score[ob]) and a["rows"] == b["rows"]
