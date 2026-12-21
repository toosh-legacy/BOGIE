import numpy as np
import pytest
import torch

from rover_sim.catalog.experiment import experiment_catalog
from rover_sim.catalog.mission import load_mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.ml.dataset import Dataset, generate_dataset
from rover_sim.ml.gnn import (
    D_NODE,
    EDGES,
    N_NODES,
    AssemblyGNN,
    GNNConfig,
    GraphEnsemble,
    PartFeaturizer,
    edge_template,
)

SMALL = GNNConfig(members=2, hidden=16, epochs=4, batch=32)


@pytest.fixture(scope="module")
def setup():
    cat = experiment_catalog()
    mission = load_mission("mars_rocky_v1")
    data = generate_dataset(cat, mission, 120, seed=3)
    return cat, mission, data


def test_graph_construction(setup):
    cat, _, data = setup
    src, dst, typ = edge_template()
    assert len(src) == len(dst) == len(typ) == 2 * len(EDGES)
    pairs = set(zip(src.tolist(), dst.tolist()))
    assert all((j, i) in pairs for i, j in pairs)  # undirected
    assert all(0 <= i < N_NODES for i in src)
    assert set(src.tolist()) == set(range(N_NODES))  # every slot connected
    x = PartFeaturizer(cat).design_nodes(data.designs[:7], cat)
    assert x.shape == (7, len(SLOTS), D_NODE)
    assert np.isfinite(x).all()


def test_batch_permutation_invariance(setup):
    cat, mission, data = setup
    ens = GraphEnsemble.fit(data, SMALL, cat, device="cpu")
    designs = data.designs[:20]
    p = ens.predict_designs(designs, mission)
    perm = np.random.default_rng(0).permutation(20)
    q = ens.predict_designs([designs[i] for i in perm], mission)
    np.testing.assert_allclose(q.score_mean, p.score_mean[perm], atol=1e-5)
    np.testing.assert_allclose(q.mode_probs, p.mode_probs[perm], atol=1e-5)


def test_fit_reduces_loss(setup):
    cat, _, data = setup
    losses = []
    GraphEnsemble.fit(
        data,
        GNNConfig(members=1, hidden=32, epochs=25, batch=32),
        cat,
        device="cpu",
        log=lambda k, ep, loss: losses.append(loss),
    )
    assert losses[-1] < 0.7 * losses[0]


def test_predicts_unseen_part(setup):
    cat, mission, data = setup
    held = cat.slot_ids("wheel")[-1]
    seen = Catalog([p for p in cat.parts if p.id != held], list(cat.rovers.values()), cat.version + "-seen")
    keep = [i for i, d in enumerate(data.designs) if d.parts["wheel"] != held]
    sub = Dataset(
        data.X[keep],
        data.score[keep],
        data.mode[keep],
        data.margins[keep],
        [data.hashes[i] for i in keep],
        [data.designs[i] for i in keep],
        data.meta,
    )
    ens = GraphEnsemble.fit(sub, SMALL, seen, device="cpu")
    d = data.designs[0].with_part("wheel", held)
    p = ens.predict_designs([d], mission, cat)
    assert p.score_mean.shape == (1,) and np.isfinite(p.score_mean).all()
    assert 0.0 <= p.score_mean[0] <= 1.0
    assert p.mode_probs.shape[1] == AssemblyGNN(SMALL).mode.out_features


def test_deterministic(setup):
    cat, mission, data = setup
    a = GraphEnsemble.fit(data, SMALL, cat, device="cpu").predict_designs(data.designs[:10], mission)
    b = GraphEnsemble.fit(data, SMALL, cat, device="cpu").predict_designs(data.designs[:10], mission)
    np.testing.assert_array_equal(a.member_scores, b.member_scores)
    assert torch.get_default_dtype() == torch.float32
