"""Accelerator helpers and device-agnostic surrogate training."""

import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rover_sim.ml import device  # noqa: E402
from rover_sim.ml.dataset import Dataset  # noqa: E402
from rover_sim.ml.surrogate import Ensemble, SurrogateConfig  # noqa: E402
from rover_sim.sim.simulator import MODES  # noqa: E402

CFG = SurrogateConfig(members=2, epochs=5, hidden=16, seed=0)


def _toy(n=200, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    score = 1 / (1 + np.exp(-X[:, 0]))
    margins = np.stack([X[:, 1], X[:, 2], X[:, 3]], 1)
    mode = (X[:, 4] > 0).astype(int) % len(MODES)
    return Dataset(X, score, mode, margins, [str(i) for i in range(n)], [None] * n, {})


def test_torch_device_usable():
    dev = device.torch_device()
    x = torch.ones(3, device=dev) * 2
    assert float(x.sum().cpu()) == 6.0


def test_describe_keys():
    d = device.describe()
    assert {"platform", "jax"} <= set(d)
    assert "torch_device" in d


def test_fit_on_cpu_matches_default_cpu():
    data = _toy()
    a = Ensemble.fit(data, dataclasses.replace(CFG, device="cpu"))
    pa = a.predict(data.X[:20])
    assert pa.score_mean.shape == (20,) and np.isfinite(pa.score_mean).all()
    assert next(a.models[0].parameters()).device.type == "cpu"
    if device.torch_device().type == "cpu":
        b = Ensemble.fit(data, CFG)
        np.testing.assert_array_equal(pa.member_scores, b.predict(data.X[:20]).member_scores)
        assert a.version == b.version  # the device override is not part of the model identity


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cpu_vs_cuda_predictions_close():
    data = _toy()
    cpu = Ensemble.fit(data, dataclasses.replace(CFG, device="cpu"))
    gpu = Ensemble.fit(data, dataclasses.replace(CFG, device="cuda"))
    assert next(gpu.models[0].parameters()).device.type == "cuda"
    np.testing.assert_allclose(cpu.predict(data.X).score_mean, gpu.predict(data.X).score_mean, atol=2e-2)
