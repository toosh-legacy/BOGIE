"""PyTorch MLP ensemble surrogate (F4.2).

Each member is a small MLP with three heads:

    score   (sigmoid, the simulator's scalar score)
    margins (energy margin, stability margin / 30 deg, progress)
    mode    (logits over the 7 failure modes)

Members train on bootstrap resamples from different seeds; their disagreement
(std of the score head) is the uncertainty estimate. It is a heuristic, not a
calibrated posterior: `evaluate` reports how often truth falls inside 2 sigma
so the README can say how far to trust it.

A surrogate is trusted only where the simulator backs it up (Phase 4 Run B).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dataset import Dataset
from .simulator import MODES

N_MODES = len(MODES)


def _resolve_device(cfg: "SurrogateConfig"):
    if cfg.device:
        return torch.device(cfg.device)
    from .device import torch_device

    return torch_device()


def _hash_cfg(cfg: "SurrogateConfig") -> dict:
    d = asdict(cfg)
    d.pop("device", None)  # where it ran is not part of the model's identity
    return d


@dataclass(frozen=True)
class SurrogateConfig:
    members: int = 5
    hidden: int = 128
    layers: int = 2
    epochs: int = 200
    batch: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-4
    dropout: float = 0.0
    seed: int = 0
    bootstrap: bool = True
    w_score: float = 4.0
    w_margins: float = 1.0
    w_mode: float = 0.3
    device: str | None = None  # torch device override ("cpu", "cuda", ...); None = rover_sim.device.torch_device()


class MLP(nn.Module):
    def __init__(self, d_in: int, cfg: SurrogateConfig):
        super().__init__()
        layers: list[nn.Module] = []
        d = d_in
        for _ in range(cfg.layers):
            layers += [nn.Linear(d, cfg.hidden), nn.SiLU()]
            if cfg.dropout:
                layers.append(nn.Dropout(cfg.dropout))
            d = cfg.hidden
        self.body = nn.Sequential(*layers)
        self.score = nn.Linear(d, 1)
        self.margins = nn.Linear(d, 3)
        self.mode = nn.Linear(d, N_MODES)

    def forward(self, x):
        h = self.body(x)
        return torch.sigmoid(self.score(h)).squeeze(-1), self.margins(h), self.mode(h)


@dataclass
class Prediction:
    score_mean: np.ndarray
    score_std: np.ndarray
    margins_mean: np.ndarray
    mode_probs: np.ndarray
    member_scores: np.ndarray  # (members, n)

    def ucb(self, k: float) -> np.ndarray:
        return self.score_mean + k * self.score_std


class Ensemble:
    def __init__(self, models: list[MLP], cfg: SurrogateConfig, d_in: int, n_train: int = 0):
        self.models = models
        self.cfg = cfg
        self.d_in = d_in
        self.n_train = n_train

    # ------------------------------------------------------------------ training
    @classmethod
    def fit(cls, data: Dataset, cfg: SurrogateConfig = SurrogateConfig()) -> "Ensemble":
        """Train on `cfg.device` or `rover_sim.device.torch_device()`; CPU results are bit-for-bit unchanged."""
        dev = _resolve_device(cfg)
        X = torch.tensor(data.X, dtype=torch.float32).to(dev)
        ys = torch.tensor(data.score, dtype=torch.float32).to(dev)
        ym = torch.tensor(data.margins, dtype=torch.float32).to(dev)
        yc = torch.tensor(data.mode, dtype=torch.long).to(dev)
        n = len(X)
        models = []
        for k in range(cfg.members):
            torch.manual_seed(cfg.seed * 1000 + k)
            rng = np.random.default_rng(cfg.seed * 1000 + k)
            idx = rng.integers(0, n, n) if cfg.bootstrap else np.arange(n)
            idx_t = torch.tensor(idx)
            m = MLP(X.shape[1], cfg).to(dev)
            opt = torch.optim.Adam(m.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
            m.train()
            for _ in range(cfg.epochs):
                perm = idx_t[torch.tensor(rng.permutation(n))]
                for s in range(0, n, cfg.batch):
                    b = perm[s : s + cfg.batch].to(dev)
                    ps, pm, pc = m(X[b])
                    loss = (
                        cfg.w_score * nn.functional.mse_loss(ps, ys[b])
                        + cfg.w_margins * nn.functional.mse_loss(pm, ym[b])
                        + cfg.w_mode * nn.functional.cross_entropy(pc, yc[b])
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            m.eval()
            models.append(m)
        return cls(models, cfg, X.shape[1], n)

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict(self, X: np.ndarray) -> Prediction:
        dev = next(self.models[0].parameters()).device
        x = torch.tensor(np.asarray(X), dtype=torch.float32).to(dev)
        outs = [m(x) for m in self.models]
        s = torch.stack([o[0] for o in outs]).cpu().numpy().astype(np.float64)
        mg = torch.stack([o[1] for o in outs]).cpu().numpy().mean(0)
        pr = torch.stack([torch.softmax(o[2], -1) for o in outs]).cpu().numpy().mean(0)
        return Prediction(s.mean(0), s.std(0), mg, pr, s)

    # ------------------------------------------------------------------ versioning
    @property
    def version(self) -> str:
        h = hashlib.sha256(json.dumps(_hash_cfg(self.cfg), sort_keys=True).encode())
        for m in self.models:
            for t in m.state_dict().values():
                h.update(t.detach().cpu().numpy().tobytes())
        return h.hexdigest()[:12]

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        # weights go to CPU first so checkpoints from any device (CUDA, DirectML) load anywhere
        torch.save([{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in self.models], p / "members.pt")
        (p / "model.json").write_text(
            json.dumps({"config": _hash_cfg(self.cfg), "d_in": self.d_in, "n_train": self.n_train, "version": self.version}, indent=2),
            encoding="utf-8",
        )
        return p

    @classmethod
    def load(cls, path: Path | str) -> "Ensemble":
        p = Path(path)
        meta = json.loads((p / "model.json").read_text(encoding="utf-8"))
        cfg = SurrogateConfig(**meta["config"])
        states = torch.load(p / "members.pt", weights_only=True, map_location="cpu")
        dev = _resolve_device(cfg)
        models = []
        for st in states:
            m = MLP(meta["d_in"], cfg)
            m.load_state_dict(st)
            m.to(dev)
            m.eval()
            models.append(m)
        return cls(models, cfg, meta["d_in"], meta["n_train"])


def evaluate(ens: Ensemble, test: Dataset, baseline_mean: float, cat=None, mission=None) -> dict:
    """MAE/RMSE vs a mean predictor, 2-sigma coverage, failure-mode accuracy, speed-up."""
    t0 = time.perf_counter()
    pred = ens.predict(test.X)
    t_pred = time.perf_counter() - t0
    err = pred.score_mean - test.score
    rep = {
        "n": len(test),
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "baseline_mae": float(np.abs(test.score - baseline_mean).mean()),
        "coverage_2sigma": float((np.abs(err) <= 2 * pred.score_std).mean()),
        "mean_std": float(pred.score_std.mean()),
        "mode_accuracy": float((pred.mode_probs.argmax(1) == test.mode).mean()),
        "mode_majority_rate": float(np.bincount(test.mode, minlength=N_MODES).max() / len(test)),
        "predict_seconds": t_pred,
    }
    if cat is not None and mission is not None:
        from .simulator import simulate_batch

        t0 = time.perf_counter()
        simulate_batch(test.designs, mission, cat, seed=test.meta.get("terrain_seed", 0))
        t_sim = time.perf_counter() - t0
        rep["simulate_seconds"] = t_sim
        rep["speedup_vs_simulator"] = t_sim / max(t_pred, 1e-9)
    return rep
