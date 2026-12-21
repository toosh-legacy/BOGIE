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

Device: trains on `rover_sim.device.torch_device()`; only Linear / ReLU / LayerNorm / log-softmax are
used, and all random sampling (eps, z, categorical draws) happens on CPU with numpy/torch CPU.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

from .compat import check_compatibility, resolve
from .dataset import Dataset, encode_inputs, mission_features
from .design import KNOBS, Design, DesignEncoder
from .mission import Mission
from .parts import SLOTS, Catalog
from .search import repair
from .simulator import FailureMode, simulate_batch
from .synthetic import NUMERIC_FIELDS, field_bounds

N_MF = 12
WHEEL_FIELDS = NUMERIC_FIELDS["wheel"]  # mass_kg, diameter_m, width_m, grip
MODEL_ROOT = Path("runs/models/generative")

Guidance = Callable[[list[Design], Mission], np.ndarray]


@dataclass(frozen=True)
class CVAEConfig:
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


def _device(cfg: CVAEConfig):
    if cfg.device:
        return torch.device(cfg.device)
    from .device import torch_device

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
        v = np.log(np.array([float(getattr(p, f)) for f in WHEEL_FIELDS]))
        return (v - self.lo) / (self.hi - self.lo)

    def decode(self, u: np.ndarray) -> dict[str, float]:
        u = np.clip(u, 0.0, 1.0)
        v = np.exp(self.lo + u * (self.hi - self.lo))
        out = {f: float(x) for f, x in zip(WHEEL_FIELDS, v)}
        out["grip"] = min(out["grip"], 1.0)
        return out


def part_indices(designs: Sequence[Design], enc: DesignEncoder) -> np.ndarray:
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
    def __init__(self, slot_sizes: list[int], n_knobs: int, d_cond: int, cfg: CVAEConfig):
        super().__init__()
        self.slot_sizes = slot_sizes
        d_x = sum(slot_sizes) + n_knobs
        h = cfg.hidden
        self.enc = nn.Sequential(nn.Linear(d_x + d_cond, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.mu = nn.Linear(h, cfg.latent)
        self.logvar = nn.Linear(h, cfg.latent)
        self.dec = nn.Sequential(nn.Linear(cfg.latent + d_cond, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.slot_head = nn.Linear(h, sum(slot_sizes))
        self.knob_head = nn.Linear(h, n_knobs)
        self.attr_head = nn.Linear(h, len(WHEEL_FIELDS))

    def encode(self, x, c):
        h = self.enc(torch.cat([x, c], -1))
        return self.mu(h), self.logvar(h).clamp(-8, 8)

    def decode(self, z, c):
        h = self.dec(torch.cat([z, c], -1))
        return self.slot_head(h), torch.sigmoid(self.knob_head(h)), torch.sigmoid(self.attr_head(h))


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
    loss: list[float] = field(default_factory=list)
    recon: list[float] = field(default_factory=list)
    kl: list[float] = field(default_factory=list)
    active_units: int = 0
    seconds: float = 0.0
    n_rows: int = 0
    missions: list[str] = field(default_factory=list)


class DesignGenerator:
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
    def fit(cls, ds: Dataset, cat: Catalog, cfg: CVAEConfig = CVAEConfig(), verbose: bool = False) -> "DesignGenerator":
        t0 = time.time()
        enc = DesignEncoder(cat)
        dev = _device(cfg)
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        idx = part_indices(ds.designs, enc)
        kn = ds.X[:, enc.knob_slice].astype(np.float32)
        x = np.asarray(ds.X[:, : enc.dim], dtype=np.float32)
        mf = np.asarray(ds.X[:, enc.dim : enc.dim + N_MF], dtype=np.float32)
        sf, q = cls.outcome(ds)
        c = np.hstack([mf, sf[:, None], q[:, None]]).astype(np.float32)
        wattr = WheelAttr(cat)
        attr = wattr.table[idx[:, SLOTS.index("wheel")]].astype(np.float32)
        w = 1.0 + cfg.w_success * sf + cfg.w_quality * q * sf
        p = w / w.sum()

        sizes = [len(enc.slot_ids[s]) for s in SLOTS]
        model = CVAE(sizes, len(KNOBS), c.shape[1], cfg).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        T = {k: torch.tensor(v).to(dev) for k, v in dict(x=x, c=c, kn=kn, attr=attr, idx=idx).items()}
        n = len(x)
        steps_per_epoch = max(1, n // cfg.batch)
        total = cfg.epochs * steps_per_epoch
        warm = max(1, int(cfg.kl_warmup * total))
        mids = ds.meta.get("mission_ids")
        missions = sorted(set(np.asarray(mids).tolist())) if mids is not None else [str(ds.meta.get("mission", "?"))]
        log = TrainLog(n_rows=n, missions=missions)
        step = 0
        model.train()
        for ep in range(cfg.epochs):
            order = rng.choice(n, size=steps_per_epoch * cfg.batch, p=p)  # weighted resampling, on CPU
            s_loss = s_rec = s_kl = 0.0
            for b in range(steps_per_epoch):
                bi = torch.from_numpy(order[b * cfg.batch : (b + 1) * cfg.batch]).to(dev)
                xb, cb = T["x"][bi], T["c"][bi]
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
            log.loss.append(s_loss / steps_per_epoch)
            log.recon.append(s_rec / steps_per_epoch)
            log.kl.append(s_kl / steps_per_epoch)
            if verbose:
                print(f"  epoch {ep + 1}/{cfg.epochs} loss {log.loss[-1]:.3f} recon {log.recon[-1]:.3f} kl {log.kl[-1]:.3f}", flush=True)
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
        return np.concatenate([mission_features(mission), [success, quality]]).astype(np.float32)

    @torch.no_grad()
    def decode_logits(self, z: np.ndarray, c: np.ndarray):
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
        h = hashlib.sha256(json.dumps({**asdict(self.cfg), "device": None, "catalog": self.cat.version, "missions": self.log.missions}, sort_keys=True).encode())
        h.update(str(self.log.n_rows).encode())
        return h.hexdigest()[:12]

    def save(self, root: Path | str = MODEL_ROOT) -> Path:
        p = Path(root) / self.version
        p.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), p / "cvae.pt")
        np.save(p / "train_idx.npy", self.train_idx.astype(np.int16))
        cfg = {**asdict(self.cfg), "device": None}
        meta = {"config": cfg, "catalog_version": self.cat.version, "version": self.version, "slot_sizes": self.model.slot_sizes,
                "train": asdict(self.log)}
        (p / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path | str, cat: Catalog) -> "DesignGenerator":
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
    """Rank candidates by the surrogate ensemble's pessimistic score: mean - k * std."""

    def __init__(self, ens, cat: Catalog, k: float = 1.0):
        self.ens, self.enc, self.k = ens, DesignEncoder(cat), k

    def __call__(self, designs: list[Design], mission: Mission) -> np.ndarray:
        if len(designs) == 0:
            return np.zeros(0)
        # novel parts are not in the surrogate's one-hot vocabulary: map them to their nearest real part
        p = self.ens.predict(encode_inputs([self._known(d) for d in designs], self.enc, mission))
        return p.score_mean - self.k * p.score_std

    def _known(self, d: Design) -> Design:
        parts = {s: (pid if pid in self.enc.index[s] else self.enc.slot_ids[s][0]) for s, pid in d.parts.items()}
        return d if parts == d.parts else Design(parts=parts, array_tilt_deg=d.array_tilt_deg, drive_speed_frac=d.drive_speed_frac)


# ----------------------------------------------------------------------------- pipeline
@dataclass
class GenerationResult:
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
        order = np.argsort(-self.scores.mean(1), kind="stable")[:k]
        return [{"hash": self.designs[i].hash, "mean_score": round(float(self.scores[i].mean()), 4),
                 "robust_success": bool(self.success[i].all()), "modes": self.modes[i], "design": self.designs[i].model_dump()} for i in order]


def novel_wheels(gen: DesignGenerator, designs: list[Design], attrs: np.ndarray, rng: np.random.Generator,
                 temperature: float = 1.0) -> tuple[list[Design], list, Catalog]:
    """Replace each design's wheel with a new synthetic wheel from the decoder's attribute head."""
    from .parts import PartBase  # noqa: F401  (type only)

    cat = gen.cat
    new_parts, out = [], []
    for d, a in zip(designs, attrs):
        u = np.clip(a + rng.normal(0, 0.05 * temperature, a.shape), 0, 1)
        near = int(np.argmin(((gen.wattr.table - u) ** 2).sum(1)))
        base = cat.get(cat.slot_ids("wheel")[near])
        vals = gen.wattr.decode(u)
        key = hashlib.sha256(json.dumps(vals, sort_keys=True).encode()).hexdigest()[:8]
        data = base.model_dump()
        data.update(vals, id=f"wheel_gen_{key}", name=f"Generated wheel {key}", source_rover="synthetic",
                    source=f"cVAE attribute decoder {gen.version}; nearest catalog wheel {base.id}", estimated=True,
                    notes="Generated by the cVAE wheel-attribute head; clipped to the real-anchor envelope +/-10%.",
                    synthetic=True, parents=(base.id,))
        part = type(base).model_validate(data)
        new_parts.append(part)
        out.append(d.with_part("wheel", part.id))
    uniq = {p.id: p for p in new_parts}
    return out, list(uniq.values()), cat.with_parts(list(uniq.values()), "gen")


def verify(designs: list[Design], mission: Mission, cat: Catalog, seeds: Sequence[int] = (0,)) -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    if not designs:
        return np.zeros((0, len(seeds))), np.zeros((0, len(seeds)), bool), []
    res = [simulate_batch(designs, mission, cat, seed=s) for s in seeds]
    scores = np.array([[r[i].score for r in res] for i in range(len(designs))])
    succ = np.array([[r[i].completed for r in res] for i in range(len(designs))])
    modes = [[r[i].mode.value for r in res] for i in range(len(designs))]
    return scores, succ, modes


def design_metrics(designs: list[Design], scores: np.ndarray, success: np.ndarray, train_combos: set | None = None,
                   order_scores: np.ndarray | None = None) -> dict:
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
) -> GenerationResult:
    """sample -> decode -> repair -> dedupe -> (guidance) -> simulate. Returns n verified designs (fewer only
    if the model cannot produce n unique valid designs in `max_rounds` sampling rounds)."""
    cat = cat or gen.cat
    if cat.version != gen.cat.version:
        raise ValueError(f"generator catalog {gen.cat.version} != {cat.version}")
    rng = np.random.default_rng(seed)
    want = n * (oversample if guidance is not None else 1)
    pool: dict[str, Design] = {}
    n_raw = n_valid = n_rep = 0
    new_parts: list = []
    work_cat = cat
    for _ in range(max_rounds):
        need = want - len(pool)
        if need <= 0:
            break
        raw, attrs = gen.sample(mission, max(need, 8), temperature, rng, success, quality)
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
    cands = list(pool.values())
    parent = {p.id: p.parents[0] for p in new_parts}
    gscores = None
    if guidance is not None and cands:
        g = np.asarray(guidance([gen_known(gen, d, parent) for d in cands], mission), dtype=float)
        order = np.argsort(-g, kind="stable")[:n]
        cands, gscores = [cands[i] for i in order], g[order]
    else:
        cands = cands[:n]
    used = {d.parts["wheel"] for d in cands}
    new_parts = [p for p in {p.id: p for p in new_parts}.values() if p.id in used]
    if novel_parts:
        work_cat = cat.with_parts(new_parts, "gen")
    scores, succ, modes = verify(cands, mission, work_cat, verify_seeds)
    m = design_metrics(cands, scores, succ, gen.train_combos)
    m.update(raw_valid_frac=n_valid / max(n_raw, 1), repaired_frac=n_rep / max(n_raw, 1), unique_frac=len(pool) / max(n_raw, 1),
             n_raw=n_raw, temperature=temperature, guided=guidance is not None, novel_parts=novel_parts, n_new_parts=len(new_parts))
    if len(cands):
        m["nn_train_hamming_mean"] = float(nearest_train_hamming(part_indices([gen_known(gen, d, parent) for d in cands], gen.enc), gen.train_idx).mean())
    return GenerationResult(cands, work_cat, n_raw, m["raw_valid_frac"], m["repaired_frac"], m["unique_frac"], scores, succ, modes, m, gscores, new_parts)


def gen_known(gen: DesignGenerator, d: Design, parent: dict[str, str] | None = None) -> Design:
    """Map generated parts (novel wheels) to their nearest catalog parent, for surrogate scoring and distances."""
    parent = parent or {}
    parts = {s: (pid if pid in gen.enc.index[s] else parent.get(pid, gen.enc.slot_ids[s][0])) for s, pid in d.parts.items()}
    return d if parts == d.parts else Design(parts=parts, array_tilt_deg=d.array_tilt_deg, drive_speed_frac=d.drive_speed_frac)


def latest_model(root: Path | str = MODEL_ROOT) -> Path | None:
    r = Path(root)
    if not r.exists():
        return None
    cands = sorted((p for p in r.iterdir() if (p / "model.json").exists()), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None
