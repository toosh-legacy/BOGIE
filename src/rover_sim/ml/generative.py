"""Conditional VAE that proposes rover designs for a mission, verified by the simulator.

    condition c = [ mission_features(mission) (12) | success_frac | quality ]
    encoder  q(z | x, c):  [one-hot parts | knobs | c] -> MLP -> (mu, logvar)      z in R^latent
    decoder  p(x | z, c):  [z | c] -> MLP -> per-slot logits (10 softmax heads, one per slot's catalog)
                                        + knob means in [0, 1]
                                        + wheel attributes (log-scaled to the real-anchor envelope)

`success_frac` is the fraction of terrain seeds the design survived and `quality` the design's
score percentile *within its mission*. Both are inputs, so the model learns from failures too, and
at generation time we ask for `success=1, quality=0.9`.

Loss (negative ELBO): sum of per-slot cross-entropies + knob MSE + wheel-attribute MSE
+ beta * KL(q(z|x,c) || N(0, I)), with KL warm-up and free bits against posterior collapse.
Rows are resampled each epoch with weights that favour robust successes.

`generate()` is the pipeline: sample z -> decode (categorical at a temperature) -> compat repair
-> dedupe -> optional guidance (e.g. surrogate mean - k*sigma) -> ALWAYS simulate. A proposal is
only trusted where the simulator backs it up.

`latent_search()` instead *optimises* z for a mission: a cross-entropy-method / diagonal-CMA search
in latent space whose fitness is the surrogate's (conformally calibrated) lower bound of the decoded,
repaired design, with a weak N(0, I) prior penalty; the top designs found are then simulated.

Unseen missions: `CVAEConfig.mf_noise` / `mf_dropout` augment the mission features during training
(Gaussian jitter; whole-vector dropout to zeros) so the decoder does not memorise the 10 training
missions, and `DesignGenerator.finetune()` adapts a trained model on N simulated designs from the
new mission (few-shot), replaying training rows so it does not forget.

Device: trains on `rover_sim.ml.device.torch_device()`; only Linear / ReLU / LayerNorm / log-softmax are
used, and all random sampling (eps, z, categorical draws) happens on CPU with numpy/torch CPU.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rover_sim.catalog.compat import check_compatibility, resolve
from rover_sim.catalog.design import KNOBS, Design, DesignEncoder
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.catalog.synthetic import NUMERIC_FIELDS, field_bounds
from rover_sim.ml.dataset import Dataset, encode_inputs, mission_features
from rover_sim.search.genetic import repair
from rover_sim.sim.simulator import FailureMode, simulate_batch

N_MF = 12
WHEEL_FIELDS = NUMERIC_FIELDS["wheel"]  # mass_kg, diameter_m, width_m, grip
MODEL_ROOT = Path("runs/models/generative")

Guidance = Callable[[list[Design], Mission], np.ndarray]
Accept = Callable[[list[Design], Catalog], np.ndarray]  # -> bool per design (e.g. a CAD-feasibility filter)


@dataclass(frozen=True)
class CVAEConfig:
    """Hyperparameters of the conditional VAE and its training loop."""

    latent: int = 16
    hidden: int = 256
    epochs: int = 30
    batch: int = 1024
    lr: float = 2e-3
    beta: float = 1.0
    kl_warmup: float = 0.3  # fraction of training over which beta ramps 0 -> beta
    free_bits: float = 0.02  # nats per latent dim not penalised (keeps z in use)
    w_knobs: float = 4.0
    w_attr: float = 2.0
    w_success: float = 3.0  # sampling weight: 1 + w_success*success_frac + w_quality*quality*success_frac
    w_quality: float = 3.0
    seed: int = 0
    device: str | None = None
    mf_noise: float = 0.0  # std of Gaussian jitter on (scaled) mission features during training
    mf_dropout: float = 0.0  # probability of zeroing a row's whole mission-feature vector during training


# fields added after the first saved models: left out of the version hash while at their default,
# so existing checkpoints keep their ids
_NEW_CFG_DEFAULTS = {"mf_noise": 0.0, "mf_dropout": 0.0}


def _cfg_id(cfg: CVAEConfig) -> dict:
    d = {**asdict(cfg), "device": None}
    for k, v in _NEW_CFG_DEFAULTS.items():
        if d.get(k) == v:
            d.pop(k)
    return d


def _device(cfg: CVAEConfig):
    if cfg.device:
        return torch.device(cfg.device)
    from rover_sim.ml.device import torch_device

    return torch_device()


# ----------------------------------------------------------------------------- helpers
class WheelAttr:
    """Log-scaled wheel attributes in [0, 1] over the real-anchor envelope (synthetic.field_bounds)."""

    def __init__(self, cat: Catalog):
        b = field_bounds(cat, "wheel")
        self.lo = np.log(np.array([b[f][0] for f in WHEEL_FIELDS]))
        self.hi = np.log(np.array([b[f][1] for f in WHEEL_FIELDS]))
        self.table = np.stack([self.encode_part(cat.get(pid)) for pid in cat.slot_ids("wheel")])

    def encode_part(self, p) -> np.ndarray:
        """Wheel attributes, log-scaled to [0, 1] within the real-anchor envelope."""
        v = np.log(np.array([float(getattr(p, f)) for f in WHEEL_FIELDS]))
        return (v - self.lo) / (self.hi - self.lo)

    def decode(self, u: np.ndarray) -> dict[str, float]:
        """Inverse of ``encode_part``: clipped unit vector to wheel attributes."""
        u = np.clip(u, 0.0, 1.0)
        v = np.exp(self.lo + u * (self.hi - self.lo))
        out = {f: float(x) for f, x in zip(WHEEL_FIELDS, v)}
        out["grip"] = min(out["grip"], 1.0)
        return out


def part_indices(designs: Sequence[Design], enc: DesignEncoder) -> np.ndarray:
    """Per-slot part index of each design, shape (n, n_slots)."""
    return np.array([[enc.index[s][d.parts[s]] for s in SLOTS] for d in designs], dtype=np.int64)


def diversity(designs: Sequence[Design]) -> float:
    """Mean pairwise slot Hamming distance, as a fraction of the 10 slots (0 = all identical)."""
    if len(designs) < 2:
        return 0.0
    ids = np.array([[d.parts[s] for s in SLOTS] for d in designs])
    _, codes = np.unique(ids, return_inverse=True)
    a = codes.reshape(ids.shape)
    tot, n = 0.0, len(a)
    for i in range(n - 1):
        tot += (a[i + 1 :] != a[i]).sum()
    return float(tot / (n * (n - 1) / 2) / len(SLOTS))


def combo_key(d: Design) -> tuple[str, ...]:
    """The part combination of a design (knobs ignored), used to measure novelty."""
    return tuple(d.parts[s] for s in SLOTS)


def novelty(designs: Sequence[Design], train_combos: set[tuple[str, ...]]) -> float:
    """Fraction of designs whose part combination (knobs ignored) never appears in training."""
    if not designs:
        return 0.0
    return float(np.mean([combo_key(d) not in train_combos for d in designs]))


def nearest_train_hamming(idx: np.ndarray, train_idx: np.ndarray, chunk: int = 50_000) -> np.ndarray:
    """Per generated design: slot Hamming distance to its nearest training design (0 = seen before)."""
    best = np.full(len(idx), len(SLOTS), dtype=np.int64)
    t = train_idx.astype(np.int16)
    for s in range(0, len(t), chunk):
        block = t[s : s + chunk]
        for i, row in enumerate(idx.astype(np.int16)):
            best[i] = min(best[i], int((block != row).sum(1).min()))
    return best


# ----------------------------------------------------------------------------- model
class CVAE(nn.Module):
    """Conditional VAE over designs: per-slot softmax heads, knob means and wheel attributes."""

    def __init__(self, slot_sizes: list[int], n_knobs: int, d_cond: int, cfg: CVAEConfig):
        super().__init__()
        self.slot_sizes = slot_sizes
        d_x = sum(slot_sizes) + n_knobs
        h = cfg.hidden
        self.enc = nn.Sequential(nn.Linear(d_x + d_cond, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.mu = nn.Linear(h, cfg.latent)
        self.logvar = nn.Linear(h, cfg.latent)
        self.dec = nn.Sequential(
            nn.Linear(cfg.latent + d_cond, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, h), nn.ReLU()
        )
        self.slot_head = nn.Linear(h, sum(slot_sizes))
        self.knob_head = nn.Linear(h, n_knobs)
        self.attr_head = nn.Linear(h, len(WHEEL_FIELDS))

    def encode(self, x, c) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and clamped log-variance of z given design x and condition c."""
        h = self.enc(torch.cat([x, c], -1))
        return self.mu(h), self.logvar(h).clamp(-8, 8)

    def decode(self, z, c) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Slot logits, knob means and wheel attributes for latent z and condition c."""
        h = self.dec(torch.cat([z, c], -1))
        return self.slot_head(h), torch.sigmoid(self.knob_head(h)), torch.sigmoid(self.attr_head(h))


def _train(
    model,
    T: dict,
    p: np.ndarray,
    sizes,
    cfg: CVAEConfig,
    epochs: int,
    lr: float,
    kl_warmup: float,
    rng: np.random.Generator,
    dev,
    log: TrainLog,
    verbose: bool = False,
    steps_per_epoch: int | None = None,
) -> None:
    """Negative-ELBO training loop shared by `fit` and `finetune` (rows drawn with probabilities `p`)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(T["x"])
    spe = steps_per_epoch or max(1, n // cfg.batch)
    batch = cfg.batch
    warm = max(1, int(kl_warmup * epochs * spe))
    step = 0
    model.train()
    for ep in range(epochs):
        order = rng.choice(n, size=spe * batch, p=p)  # weighted resampling, on CPU
        s_loss = s_rec = s_kl = 0.0
        for b in range(spe):
            sel = order[b * batch : (b + 1) * batch]
            bi = torch.from_numpy(sel).to(dev)
            xb, cb = T["x"][bi], T["c"][bi]
            if cfg.mf_noise > 0 or cfg.mf_dropout > 0:  # mission-feature augmentation (CPU RNG -> device)
                mf = cb[:, :N_MF] + torch.from_numpy(
                    rng.normal(0, cfg.mf_noise, (len(sel), N_MF)).astype(np.float32)
                ).to(dev)
                keep = torch.from_numpy((rng.random(len(sel)) >= cfg.mf_dropout).astype(np.float32)[:, None]).to(dev)
                cb = torch.cat([mf * keep, cb[:, N_MF:]], -1)
            mu, lv = model.encode(xb, cb)
            eps = torch.randn(mu.shape).to(dev)  # CPU RNG -> device
            z = mu + torch.exp(0.5 * lv) * eps
            logits, kh, ah = model.decode(z, cb)
            rec = (
                _slot_ce(logits, T["idx"][bi], sizes)
                + cfg.w_knobs * ((kh - T["kn"][bi]) ** 2).sum(-1)
                + cfg.w_attr * ((ah - T["attr"][bi]) ** 2).sum(-1)
            ).mean()
            kl_dim = 0.5 * (mu**2 + lv.exp() - 1 - lv).mean(0)
            kl = torch.clamp(kl_dim, min=cfg.free_bits).sum()
            beta = cfg.beta * min(1.0, step / warm)
            loss = rec + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            s_loss += float(loss.detach().cpu())
            s_rec += float(rec.detach().cpu())
            s_kl += float(kl_dim.sum().detach().cpu())
        log.loss.append(s_loss / spe)
        log.recon.append(s_rec / spe)
        log.kl.append(s_kl / spe)
        if verbose:
            print(
                f"  epoch {ep + 1}/{epochs} loss {log.loss[-1]:.3f} recon {log.recon[-1]:.3f} kl {log.kl[-1]:.3f}",
                flush=True,
            )


def _slot_ce(logits, target, sizes) -> torch.Tensor:
    loss, off = 0.0, 0
    for j, n in enumerate(sizes):
        lg = logits[:, off : off + n]
        loss = loss + nn.functional.cross_entropy(lg, target[:, j], reduction="none")
        off += n
    return loss


# ----------------------------------------------------------------------------- generator
@dataclass
class TrainLog:
    """Per-epoch losses and training metadata of a CVAE fit."""

    loss: list[float] = field(default_factory=list)
    recon: list[float] = field(default_factory=list)
    kl: list[float] = field(default_factory=list)
    active_units: int = 0
    seconds: float = 0.0
    n_rows: int = 0
    missions: list[str] = field(default_factory=list)
    finetune: dict = field(default_factory=dict)  # set by DesignGenerator.finetune


class DesignGenerator:
    """A trained CVAE bound to its catalog: samples, repairs and verifies designs for a mission."""

    def __init__(self, cat: Catalog, model: CVAE, cfg: CVAEConfig, train_idx: np.ndarray, log: TrainLog):
        self.cat = cat
        self.enc = DesignEncoder(cat)
        self.model = model
        self.cfg = cfg
        self.wattr = WheelAttr(cat)
        self.train_idx = train_idx  # (n, 10) part indices of every training design (for novelty)
        self.train_combos = {tuple(self.enc.slot_ids[s][i] for s, i in zip(SLOTS, row)) for row in train_idx}
        self.log = log

    # ------------------------------------------------------------------ training
    @staticmethod
    def outcome(ds: Dataset) -> tuple[np.ndarray, np.ndarray]:
        """(success_frac, quality percentile within mission) for every row."""
        succ_code = list(FailureMode).index(FailureMode.SUCCESS)
        sf = np.asarray(ds.meta.get("success_frac", (ds.mode == succ_code).astype(float)), dtype=np.float64)
        mids = ds.meta.get("mission_ids")
        mids = np.asarray(mids) if mids is not None else np.array(["?"] * len(ds))
        q = np.zeros(len(ds))
        for m in np.unique(mids):
            ix = np.flatnonzero(mids == m)
            r = np.argsort(np.argsort(ds.score[ix], kind="stable"), kind="stable")
            q[ix] = (r + 0.5) / len(ix)
        return sf, q

    @classmethod
    def _arrays(cls, ds: Dataset, cat: Catalog, enc: DesignEncoder, cfg: CVAEConfig) -> tuple[dict, np.ndarray]:
        """Training tensors (x, c, kn, attr, idx) and per-row sampling weights for a dataset."""
        idx = part_indices(ds.designs, enc)
        kn = ds.X[:, enc.knob_slice].astype(np.float32)
        x = np.asarray(ds.X[:, : enc.dim], dtype=np.float32)
        mf = np.asarray(ds.X[:, enc.dim : enc.dim + N_MF], dtype=np.float32)
        sf, q = cls.outcome(ds)
        c = np.hstack([mf, sf[:, None], q[:, None]]).astype(np.float32)
        attr = WheelAttr(cat).table[idx[:, SLOTS.index("wheel")]].astype(np.float32)
        w = 1.0 + cfg.w_success * sf + cfg.w_quality * q * sf
        return dict(x=x, c=c, kn=kn, attr=attr, idx=idx), w

    def finetune(
        self,
        ds: Dataset,
        epochs: int = 40,
        lr: float = 5e-4,
        replay: Dataset | None = None,
        replay_frac: float = 0.5,
        steps_per_epoch: int = 10,
        seed: int = 0,
    ) -> DesignGenerator:
        """Few-shot adaptation: continue training a copy on `ds` (e.g. N simulated designs from a new mission).

        `ds` needs the same X layout as the corpus (one-hot | knobs | mission features); quality is ranked
        within `ds`. Each batch draws `replay_frac` of its rows from `replay` (training rows) so the decoder
        keeps its general knowledge. KL weight is at full beta from the first step (no warm-up)."""
        import copy

        cfg = self.cfg
        dev = _device(cfg)
        torch.manual_seed(cfg.seed + 7919 + seed)
        rng = np.random.default_rng(cfg.seed + 7919 + seed)
        A, w = self._arrays(ds, self.cat, self.enc, cfg)
        p = w / w.sum()
        if replay is not None and replay_frac > 0:
            B, wb = self._arrays(replay, self.cat, self.enc, cfg)
            A = {k: np.concatenate([A[k], B[k]]) for k in A}
            p = np.concatenate([(1 - replay_frac) * p, replay_frac * wb / wb.sum()])
        model = copy.deepcopy(self.model).to(dev)
        T = {k: torch.tensor(v).to(dev) for k, v in A.items()}
        mids = ds.meta.get("mission_ids")
        new_m = sorted(set(np.asarray(mids).tolist())) if mids is not None else [str(ds.meta.get("mission", "?"))]
        ft = {
            "n": len(ds),
            "missions": new_m,
            "epochs": epochs,
            "lr": lr,
            "replay_frac": replay_frac if replay is not None else 0.0,
            "steps_per_epoch": steps_per_epoch,
            "seed": seed,
        }
        log = TrainLog(n_rows=self.log.n_rows, missions=self.log.missions, finetune=ft)
        t0 = time.time()
        _train(model, T, p, self.model.slot_sizes, cfg, epochs, lr, 0.0, rng, dev, log, steps_per_epoch=steps_per_epoch)
        model.eval()
        model.cpu()
        log.active_units, log.seconds = self.log.active_units, time.time() - t0
        new_idx = part_indices(ds.designs, self.enc)
        return DesignGenerator(self.cat, model, cfg, np.concatenate([self.train_idx, new_idx]), log)

    @classmethod
    def fit(cls, ds: Dataset, cat: Catalog, cfg: CVAEConfig = CVAEConfig(), verbose: bool = False) -> DesignGenerator:
        """Train a CVAE on a corpus dataset and return the bound generator."""
        t0 = time.time()
        enc = DesignEncoder(cat)
        dev = _device(cfg)
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        A, w = cls._arrays(ds, cat, enc, cfg)
        idx, c = A["idx"], A["c"]
        p = w / w.sum()

        sizes = [len(enc.slot_ids[s]) for s in SLOTS]
        model = CVAE(sizes, len(KNOBS), c.shape[1], cfg).to(dev)
        T = {k: torch.tensor(v).to(dev) for k, v in A.items()}
        n = len(idx)
        mids = ds.meta.get("mission_ids")
        missions = sorted(set(np.asarray(mids).tolist())) if mids is not None else [str(ds.meta.get("mission", "?"))]
        log = TrainLog(n_rows=n, missions=missions)
        _train(model, T, p, sizes, cfg, cfg.epochs, cfg.lr, cfg.kl_warmup, rng, dev, log, verbose)
        model.eval()
        # active units: latent dims whose posterior mean varies across data (Burda et al. 2016)
        with torch.no_grad():
            sub = torch.from_numpy(rng.choice(n, size=min(n, 20_000), replace=False)).to(dev)
            mu, _ = model.encode(T["x"][sub], T["c"][sub])
            log.active_units = int((mu.cpu().numpy().var(0) > 0.01).sum())
        log.seconds = time.time() - t0
        model.cpu()
        return cls(cat, model, cfg, idx, log)

    # ------------------------------------------------------------------ sampling
    def condition(self, mission: Mission, success: float = 1.0, quality: float = 0.9) -> np.ndarray:
        """Condition vector: mission features plus target success fraction and quality percentile."""
        return np.concatenate([mission_features(mission), [success, quality]]).astype(np.float32)

    @torch.no_grad()
    def decode_logits(self, z: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the decoder on latent samples z under condition c (NumPy in, NumPy out)."""
        zc = torch.from_numpy(z.astype(np.float32))
        cc = torch.from_numpy(np.tile(c, (len(z), 1)))
        lg, kh, ah = self.model.decode(zc, cc)
        return lg.numpy().astype(np.float64), kh.numpy().astype(np.float64), ah.numpy().astype(np.float64)

    def sample(
        self,
        mission: Mission,
        n: int,
        temperature: float = 1.0,
        rng: np.random.Generator | None = None,
        success: float = 1.0,
        quality: float = 0.9,
        z: np.ndarray | None = None,
    ) -> tuple[list[Design], np.ndarray]:
        """Raw decoded designs (may violate compat rules) and their predicted wheel attributes."""
        rng = rng or np.random.default_rng(0)
        if z is None:
            z = rng.standard_normal((n, self.cfg.latent))
        lg, kh, ah = self.decode_logits(z, self.condition(mission, success, quality))
        cols = []
        off = 0
        for s in SLOTS:
            k = len(self.enc.slot_ids[s])
            block = lg[:, off : off + k]
            off += k
            if temperature <= 0:
                cols.append(block.argmax(1))
                continue
            g = rng.gumbel(size=block.shape)  # Gumbel-max trick == categorical(softmax(logits / T))
            cols.append((block / temperature + g).argmax(1))
        idx = np.stack(cols, 1)
        kn = np.clip(kh + rng.normal(0, 0.05 * max(temperature, 0), kh.shape), 0, 1)
        out = []
        for row, kr in zip(idx, kn):
            parts = {s: self.enc.slot_ids[s][int(i)] for s, i in zip(SLOTS, row)}
            knobs = {k.name: k.lo + float(u) * (k.hi - k.lo) for k, u in zip(KNOBS, kr)}
            out.append(Design(parts=parts, **knobs))
        return out, ah

    # ------------------------------------------------------------------ persistence
    @property
    def version(self) -> str:
        """Hash of config, catalog version and training missions; names the model folder."""
        h = hashlib.sha256(
            json.dumps(
                {**_cfg_id(self.cfg), "catalog": self.cat.version, "missions": self.log.missions}, sort_keys=True
            ).encode()
        )
        h.update(str(self.log.n_rows).encode())
        if self.log.finetune:
            h.update(json.dumps(self.log.finetune, sort_keys=True).encode())
        return h.hexdigest()[:12]

    def save(self, root: Path | str = MODEL_ROOT) -> Path:
        """Write weights and metadata to ``root/<version>/``."""
        p = Path(root) / self.version
        p.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), p / "cvae.pt")
        np.save(p / "train_idx.npy", self.train_idx.astype(np.int16))
        cfg = _cfg_id(self.cfg)
        meta = {
            "config": cfg,
            "catalog_version": self.cat.version,
            "version": self.version,
            "slot_sizes": self.model.slot_sizes,
            "train": asdict(self.log),
        }
        (p / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path | str, cat: Catalog) -> DesignGenerator:
        """Load a saved generator; the catalog version must match the one it was trained on."""
        p = Path(path)
        meta = json.loads((p / "model.json").read_text(encoding="utf-8"))
        if meta["catalog_version"] != cat.version:
            raise ValueError(f"model trained on catalog {meta['catalog_version']}, got {cat.version}")
        cfg = CVAEConfig(**meta["config"])
        model = CVAE(meta["slot_sizes"], len(KNOBS), N_MF + 2, cfg)
        model.load_state_dict(torch.load(p / "cvae.pt", weights_only=True, map_location="cpu"))
        model.eval()
        log = TrainLog(**meta["train"])
        return cls(cat, model, cfg, np.load(p / "train_idx.npy").astype(np.int64), log)


# ----------------------------------------------------------------------------- guidance
class SurrogateGuidance:
    """Rank candidates by the surrogate ensemble's pessimistic score: mean - k * std, or, with `alpha`
    and a calibrated ensemble (`Ensemble.calibrate`), the conformal lower bound at miscoverage `alpha`."""

    def __init__(self, ens, cat: Catalog, k: float = 1.0, alpha: float | None = None):
        self.ens, self.enc, self.k, self.alpha = ens, DesignEncoder(cat), k, alpha

    def __call__(self, designs: list[Design], mission: Mission) -> np.ndarray:
        """Pessimistic score per design (higher is better)."""
        if len(designs) == 0:
            return np.zeros(0)
        # novel parts are not in the surrogate's one-hot vocabulary: map them to their nearest real part
        p = self.ens.predict(encode_inputs([self._known(d) for d in designs], self.enc, mission))
        if self.alpha is not None and p.calibrator is not None:
            return p.lower(self.alpha)
        return p.score_mean - self.k * p.score_std

    def _known(self, d: Design) -> Design:
        parts = {s: (pid if pid in self.enc.index[s] else self.enc.slot_ids[s][0]) for s, pid in d.parts.items()}
        return (
            d
            if parts == d.parts
            else Design(parts=parts, array_tilt_deg=d.array_tilt_deg, drive_speed_frac=d.drive_speed_frac)
        )


# ----------------------------------------------------------------------------- pipeline
@dataclass
class GenerationResult:
    """Generated designs with their validity, uniqueness and novelty statistics."""

    designs: list[Design]
    catalog: Catalog
    n_raw: int
    raw_valid_frac: float  # decoded designs passing every compat rule before repair
    repaired_frac: float
    unique_frac: float
    scores: np.ndarray  # (n, seeds) simulated score
    success: np.ndarray  # (n, seeds) bool
    modes: list[list[str]]
    metrics: dict
    guidance_scores: np.ndarray | None = None
    novel_parts: list = field(default_factory=list)

    def table(self, k: int = 10) -> list[dict]:
        """Top ``k`` designs by mean score with per-seed outcomes."""
        order = np.argsort(-self.scores.mean(1), kind="stable")[:k]
        return [
            {
                "hash": self.designs[i].hash,
                "mean_score": round(float(self.scores[i].mean()), 4),
                "robust_success": bool(self.success[i].all()),
                "modes": self.modes[i],
                "design": self.designs[i].model_dump(),
            }
            for i in order
        ]


def novel_wheels(
    gen: DesignGenerator, designs: list[Design], attrs: np.ndarray, rng: np.random.Generator, temperature: float = 1.0
) -> tuple[list[Design], list, Catalog]:
    """Replace each design's wheel with a new synthetic wheel from the decoder's attribute head."""
    from rover_sim.catalog.parts import PartBase  # noqa: F401  (type only)

    cat = gen.cat
    new_parts, out = [], []
    for d, a in zip(designs, attrs):
        u = np.clip(a + rng.normal(0, 0.05 * temperature, a.shape), 0, 1)
        near = int(np.argmin(((gen.wattr.table - u) ** 2).sum(1)))
        base = cat.get(cat.slot_ids("wheel")[near])
        vals = gen.wattr.decode(u)
        key = hashlib.sha256(json.dumps(vals, sort_keys=True).encode()).hexdigest()[:8]
        data = base.model_dump()
        data.update(
            vals,
            id=f"wheel_gen_{key}",
            name=f"Generated wheel {key}",
            source_rover="synthetic",
            source=f"cVAE attribute decoder {gen.version}; nearest catalog wheel {base.id}",
            estimated=True,
            notes="Generated by the cVAE wheel-attribute head; clipped to the real-anchor envelope +/-10%.",
            synthetic=True,
            parents=(base.id,),
        )
        part = type(base).model_validate(data)
        new_parts.append(part)
        out.append(d.with_part("wheel", part.id))
    uniq = {p.id: p for p in new_parts}
    return out, list(uniq.values()), cat.with_parts(list(uniq.values()), "gen")


def verify(
    designs: list[Design], mission: Mission, cat: Catalog, seeds: Sequence[int] = (0,)
) -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    """Simulate designs on each seed; return scores, success flags and failure modes, all (n, seeds)."""
    if not designs:
        return np.zeros((0, len(seeds))), np.zeros((0, len(seeds)), bool), []
    res = [simulate_batch(designs, mission, cat, seed=s) for s in seeds]
    scores = np.array([[r[i].score for r in res] for i in range(len(designs))])
    succ = np.array([[r[i].completed for r in res] for i in range(len(designs))])
    modes = [[r[i].mode.value for r in res] for i in range(len(designs))]
    return scores, succ, modes


def design_metrics(
    designs: list[Design],
    scores: np.ndarray,
    success: np.ndarray,
    train_combos: set | None = None,
) -> dict:
    """Shared metrics for any method's verified designs (rows in the order they were proposed)."""
    s0 = success[:, 0]
    first = int(np.argmax(s0)) + 1 if s0.any() else None
    mean = scores.mean(1)
    top = np.sort(mean)[::-1][:10]
    out = {
        "n": len(designs),
        "success_rate": float(s0.mean()) if len(s0) else 0.0,
        "robust_success_rate": float(success.all(1).mean()) if len(s0) else 0.0,
        "mean_score": float(mean.mean()) if len(mean) else 0.0,
        "top10_score": float(top.mean()) if len(top) else 0.0,
        "best_score": float(mean.max()) if len(mean) else 0.0,
        "sims_to_first_success": first,
        "diversity": diversity(designs),
        "unique_combos": len({combo_key(d) for d in designs}),
    }
    if train_combos is not None:
        out["novelty"] = novelty(designs, train_combos)
    return out


def generate(
    gen: DesignGenerator,
    mission: Mission,
    n: int,
    cat: Catalog | None = None,
    temperature: float = 1.0,
    guidance: Guidance | None = None,
    oversample: int = 8,
    seed: int = 0,
    success: float = 1.0,
    quality: float = 0.9,
    verify_seeds: Sequence[int] = (0,),
    novel_parts: str | None = None,
    max_rounds: int = 6,
    accept: Accept | None = None,
) -> GenerationResult:
    """sample -> decode -> repair -> dedupe -> (guidance) -> (accept filter) -> simulate.

    Returns n verified designs (fewer only if the model cannot produce n unique valid, accepted
    designs in ``max_rounds`` sampling rounds). ``accept`` is checked lazily in ranked order, so an
    expensive filter (e.g. ``fidelity.design_pipeline.CadFeasibilityFilter``) runs on about
    n / pass-rate designs; rejected designs trigger more sampling (reject and resample)."""
    cat = cat or gen.cat
    if cat.version != gen.cat.version:
        raise ValueError(f"generator catalog {gen.cat.version} != {cat.version}")
    rng = np.random.default_rng(seed)
    mult = oversample if guidance is not None else 1
    want = n * mult
    pool: dict[str, Design] = {}
    n_raw = n_valid = n_rep = 0
    new_parts: list = []
    work_cat = cat
    rounds = 0
    gcache: dict[str, float] = {}
    verdicts: dict[str, bool] = {}
    while True:
        while len(pool) < want and rounds < max_rounds:
            rounds += 1
            raw, attrs = gen.sample(mission, max(want - len(pool), 8), temperature, rng, success, quality)
            if novel_parts == "wheel":
                raw, parts, _ = novel_wheels(gen, raw, attrs, rng, temperature)
                new_parts += parts
                work_cat = cat.with_parts(list({p.id: p for p in new_parts}.values()), "gen")
            elif novel_parts:
                raise ValueError(f"novel_parts supports only 'wheel', got {novel_parts!r}")
            for d in raw:
                n_raw += 1
                ok = not check_compatibility(resolve(work_cat, d.parts), mission, d.array_tilt_deg)
                n_valid += ok
                if not ok:
                    d, _ = repair(d, work_cat, mission, rng)
                    n_rep += 1
                pool.setdefault(d.hash, d)
        ranked = list(pool.values())
        parent = {p.id: p.parents[0] for p in new_parts}
        if guidance is not None and ranked:
            todo = [d for d in ranked if d.hash not in gcache]
            if todo:
                g = np.asarray(guidance([gen_known(gen, d, parent) for d in todo], mission), dtype=float)
                gcache.update({d.hash: float(v) for d, v in zip(todo, g)})
            order = np.argsort(-np.array([gcache[d.hash] for d in ranked]), kind="stable")
            ranked = [ranked[i] for i in order]
        if accept is None:
            cands = ranked[:n]
            break
        cands = []
        for d in ranked:
            if d.hash not in verdicts:
                verdicts[d.hash] = bool(np.asarray(accept([d], work_cat))[0])
            if verdicts[d.hash]:
                cands.append(d)
                if len(cands) == n:
                    break
        if len(cands) >= n or rounds >= max_rounds:
            break
        want = len(pool) + 2 * (n - len(cands)) * mult
    gscores = np.array([gcache[d.hash] for d in cands]) if guidance is not None else None
    used = {d.parts["wheel"] for d in cands}
    new_parts = [p for p in {p.id: p for p in new_parts}.values() if p.id in used]
    if novel_parts:
        work_cat = cat.with_parts(new_parts, "gen")
    scores, succ, modes = verify(cands, mission, work_cat, verify_seeds)
    m = design_metrics(cands, scores, succ, gen.train_combos)
    m.update(
        raw_valid_frac=n_valid / max(n_raw, 1),
        repaired_frac=n_rep / max(n_raw, 1),
        unique_frac=len(pool) / max(n_raw, 1),
        n_raw=n_raw,
        temperature=temperature,
        guided=guidance is not None,
        novel_parts=novel_parts,
        n_new_parts=len(new_parts),
    )
    if accept is not None:
        n_chk = len(verdicts)
        m.update(
            accept_checked=n_chk,
            accept_rejected=n_chk - sum(verdicts.values()),
            accept_pass_frac=sum(verdicts.values()) / max(n_chk, 1),
        )
    if len(cands):
        m["nn_train_hamming_mean"] = float(
            nearest_train_hamming(
                part_indices([gen_known(gen, d, parent) for d in cands], gen.enc), gen.train_idx
            ).mean()
        )
    return GenerationResult(
        cands,
        work_cat,
        n_raw,
        m["raw_valid_frac"],
        m["repaired_frac"],
        m["unique_frac"],
        scores,
        succ,
        modes,
        m,
        gscores,
        new_parts,
    )


def latent_search(
    gen: DesignGenerator,
    mission: Mission,
    guidance: Guidance,
    n: int,
    cat: Catalog | None = None,
    pop: int = 128,
    iters: int = 8,
    restarts: int = 8,
    elite_frac: float = 0.2,
    prior_weight: float = 0.02,
    min_sigma: float = 0.05,
    per_combo: int = 2,
    seed: int = 0,
    success: float = 1.0,
    quality: float = 0.9,
    verify_seeds: Sequence[int] = (0,),
) -> GenerationResult:
    """Optimise z for `mission`: cross-entropy method (diagonal-Gaussian CMA-lite) in latent space.

    fitness(z) = guidance(repair(decode_argmax(z, c))) - prior_weight * mean(z**2)

    `guidance` is typically `SurrogateGuidance(ens, cat, alpha=0.1)` = the conformal lower bound; the prior
    term keeps the search where the decoder has seen data. `restarts` independent searches start from
    different points; every evaluated design goes into an archive and the best `n` (at most `per_combo`
    per part combination, relaxed if that leaves fewer than n) are then simulated on `verify_seeds`.
    Simulator calls = n * len(verify_seeds); surrogate calls = restarts * iters * pop."""
    cat = cat or gen.cat
    rng = np.random.default_rng(seed)
    L = gen.cfg.latent
    k = max(2, int(elite_frac * pop))
    archive: dict[str, tuple[Design, float]] = {}
    n_eval = n_valid = 0
    for _ in range(restarts):
        m, s = rng.standard_normal(L) * 0.5, np.ones(L)
        for _ in range(iters):
            Z = m + s * rng.standard_normal((pop, L))
            raw, _ = gen.sample(mission, pop, temperature=0.0, rng=rng, success=success, quality=quality, z=Z)
            ds = []
            for d in raw:
                ok = not check_compatibility(resolve(cat, d.parts), mission, d.array_tilt_deg)
                n_valid += ok
                ds.append(d if ok else repair(d, cat, mission, rng)[0])
            n_eval += len(ds)
            g = np.asarray(guidance(ds, mission), dtype=float)
            for d, gi in zip(ds, g):
                if d.hash not in archive or archive[d.hash][1] < gi:
                    archive[d.hash] = (d, float(gi))
            f = g - prior_weight * (Z**2).mean(1)
            el = np.argsort(-f, kind="stable")[:k]
            m = 0.3 * m + 0.7 * Z[el].mean(0)
            s = np.maximum(0.3 * s + 0.7 * Z[el].std(0), min_sigma)
    ranked = sorted(archive.values(), key=lambda t: -t[1])
    cands, gs, per = [], [], {}
    for d, gi in ranked:
        ck = combo_key(d)
        if per.get(ck, 0) < per_combo:
            per[ck] = per.get(ck, 0) + 1
            cands.append(d), gs.append(gi)
        if len(cands) == n:
            break
    if len(cands) < n:  # not enough distinct combos: fill with the next best
        chosen = {d.hash for d in cands}
        for d, gi in ranked:
            if len(cands) == n:
                break
            if d.hash not in chosen:
                cands.append(d), gs.append(gi)
    scores, succ, modes = verify(cands, mission, cat, verify_seeds)
    met = design_metrics(cands, scores, succ, gen.train_combos)
    met.update(
        raw_valid_frac=n_valid / max(n_eval, 1),
        n_surrogate_evals=n_eval,
        archive=len(archive),
        latent_search=True,
        guided=True,
        temperature=0.0,
    )
    if cands:
        met["nn_train_hamming_mean"] = float(nearest_train_hamming(part_indices(cands, gen.enc), gen.train_idx).mean())
    return GenerationResult(
        cands,
        cat,
        n_eval,
        met["raw_valid_frac"],
        1 - met["raw_valid_frac"],
        len(archive) / max(n_eval, 1),
        scores,
        succ,
        modes,
        met,
        np.array(gs),
    )


def gen_known(gen: DesignGenerator, d: Design, parent: dict[str, str] | None = None) -> Design:
    """Map generated parts (novel wheels) to their nearest catalog parent, for surrogate scoring and distances."""
    parent = parent or {}
    parts = {
        s: (pid if pid in gen.enc.index[s] else parent.get(pid, gen.enc.slot_ids[s][0])) for s, pid in d.parts.items()
    }
    return (
        d
        if parts == d.parts
        else Design(parts=parts, array_tilt_deg=d.array_tilt_deg, drive_speed_frac=d.drive_speed_frac)
    )


def latest_model(root: Path | str = MODEL_ROOT) -> Path | None:
    """Most recently written generator directory under ``root``, or None."""
    r = Path(root)
    if not r.exists():
        return None
    cands = sorted((p for p in r.iterdir() if (p / "model.json").exists()), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None
