"""Training-corpus builder: smart sampling x missions x terrain seeds, parallel, sharded, resumable.

Strategies (each returns valid, unique designs and is deterministic in its rng):

* ``uniform_valid``     rejection sampling over part ids + knobs (the old default).
* ``space_filling``     scrambled Sobol points over the *continuous* part-attribute
                        space (every numeric field of every slot, log-scaled and
                        normalised to the catalog's range, plus the knobs); each
                        point snaps to the nearest catalog part per slot.
* ``maximin``           greedy farthest-point selection in that attribute space.
* ``boundary``          pool designs whose predicted score is nearest the
                        success/failure line (0.5) or whose mode probabilities are mixed.
* ``uncertainty``       pool designs with the largest ensemble disagreement, plus
                        disagreement between two different models (e.g. MLP vs GNN).
* ``mode_balanced``     stratified over the predicted failure mode, so rare modes are represented.
* ``failure_mutations`` 1-2 slot swaps / knob nudges / diagnosis-guided repairs of
                        known failures, densifying the near-failure region.

``build_corpus`` runs stage 0 (uniform, space-filling, maximin), then ``rounds``
active stages whose strategies use a quick surrogate retrained on the
corpus-so-far. Every design is simulated on every terrain seed. Output layout::

    <root>/<version>/card.json, catalog.pkl, missions/<id>.json
    <root>/<version>/<mission>/plan_<stage>.json, shard_<stage>_<chunk>.npz, meta.jsonl

Resume = run again with the same arguments: plans are reloaded, finished shards skipped.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import pickle
import time
import warnings
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from rover_sim.catalog.compat import check_compatibility, resolve
from rover_sim.catalog.design import KNOBS, Design, DesignEncoder, random_design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.catalog.synthetic import NUMERIC_FIELDS
from rover_sim.data.runs import RUNS_DIR, _git_commit
from rover_sim.ml.dataset import Dataset, mission_features
from rover_sim.paths import PACKAGE_DIR
from rover_sim.sim.simulator import MODES, SCORE_VERSION

CORPUS_ROOT = RUNS_DIR / "corpus"
SUCCESS = MODES.index(MODES[0])  # MODES[0] is SUCCESS
DEFAULT_MIX = {
    "space_filling": 0.30,
    "maximin": 0.10,
    "uniform_valid": 0.20,
    "boundary": 0.10,
    "mode_balanced": 0.05,
    "uncertainty": 0.15,
    "failure_mutations": 0.10,
}
ACTIVE = ("boundary", "mode_balanced", "uncertainty", "failure_mutations")
RESULT_FIELDS = (
    "score",
    "progress",
    "time_h",
    "drive_hours",
    "energy_margin",
    "stability_margin_deg",
    "thermal_margin_w",
    "fail_x_m",
    "stops_reached",
    "solar_in_wh",
    "load_wh",
)

Validator = Callable[[list[Design]], np.ndarray]
Predictor = Callable[[list[Design]], "object"]  # -> surrogate.Prediction


# ----------------------------------------------------------------------------- helpers
def is_valid(cat: Catalog, mission: Mission, d: Design) -> bool:
    """True when the design passes every compatibility rule for the mission."""
    return not check_compatibility(resolve(cat, d.parts), mission, d.array_tilt_deg)


def serial_validator(cat: Catalog, mission: Mission) -> Validator:
    """Validator that checks designs one by one in this process."""
    return lambda ds: np.array([is_valid(cat, mission, d) for d in ds], dtype=bool)


def _take_valid(cands: Iterable[Design], n: int, validate: Validator, exclude: set[str]) -> list[Design]:
    uniq, seen = [], set(exclude)
    for d in cands:
        if d.hash not in seen:
            seen.add(d.hash)
            uniq.append(d)
    if not uniq:
        return []
    ok = validate(uniq)
    return [d for d, v in zip(uniq, ok) if v][:n]


class AttributeSpace:
    """Per-slot numeric attributes, log-scaled and min-max normalised over the catalog."""

    def __init__(self, cat: Catalog):
        self.cat = cat
        self.ids: dict[str, list[str]] = {s: cat.slot_ids(s) for s in SLOTS}
        self.F: dict[str, np.ndarray] = {}
        for s in SLOTS:
            raw = np.array([[float(getattr(p, f)) for f in NUMERIC_FIELDS[s]] for p in cat.by_slot[s]])
            pos = np.where(raw > 0, raw, np.nan)
            med = np.nan_to_num(np.nanmedian(pos, 0), nan=1.0)
            z = np.log1p(np.maximum(raw, 0) / med)
            lo, hi = z.min(0), z.max(0)
            self.F[s] = (z - lo) / np.where(hi > lo, hi - lo, 1.0)
        self.dims = {s: self.F[s].shape[1] for s in SLOTS}
        self.dim = sum(self.dims.values()) + len(KNOBS)
        self.row = {s: {pid: i for i, pid in enumerate(self.ids[s])} for s in SLOTS}

    def features(self, designs: list[Design]) -> np.ndarray:
        """Normalised attribute vector of each design (parts' numeric fields + knobs)."""
        out = np.empty((len(designs), self.dim))
        for j, d in enumerate(designs):
            out[j] = np.concatenate(
                [self.F[s][self.row[s][d.parts[s]]] for s in SLOTS]
                + [[(getattr(d, k.name) - k.lo) / (k.hi - k.lo) for k in KNOBS]]
            )
        return out

    def snap(self, u: np.ndarray) -> list[Design]:
        """Unit-cube points (n, dim) -> designs with the nearest part per slot."""
        picks, off = {}, 0
        for s in SLOTS:
            k = self.dims[s]
            dist = ((u[:, None, off : off + k] - self.F[s][None]) ** 2).sum(-1)
            picks[s] = dist.argmin(1)
            off += k
        out = []
        for j in range(len(u)):
            kn = {k.name: float(k.lo + u[j, off + i] * (k.hi - k.lo)) for i, k in enumerate(KNOBS)}
            out.append(Design(parts={s: self.ids[s][picks[s][j]] for s in SLOTS}, **kn))
        return out


# ----------------------------------------------------------------------------- generative strategies
def uniform_valid(
    cat: Catalog,
    mission: Mission,
    n: int,
    rng: np.random.Generator,
    validate: Validator | None = None,
    exclude: Iterable[str] = (),
    max_rounds: int = 200,
) -> list[Design]:
    """Rejection-sample ``n`` unique valid designs, skipping hashes in ``exclude``."""
    validate = validate or serial_validator(cat, mission)
    out: list[Design] = []
    ex = set(exclude)
    for _ in range(max_rounds):
        got = _take_valid(
            (random_design(cat, rng) for _ in range(max(64, 2 * (n - len(out))))), n - len(out), validate, ex
        )
        out += got
        ex |= {d.hash for d in got}
        if len(out) >= n:
            return out
    raise RuntimeError(f"uniform_valid: only {len(out)}/{n} valid designs")


def space_filling(
    cat: Catalog,
    mission: Mission,
    n: int,
    rng: np.random.Generator,
    validate: Validator | None = None,
    exclude: Iterable[str] = (),
    space: AttributeSpace | None = None,
) -> list[Design]:
    """Scrambled Sobol points in part-attribute space, snapped to the nearest catalog part per slot."""
    from scipy.stats import qmc

    validate = validate or serial_validator(cat, mission)
    space = space or AttributeSpace(cat)
    sob = qmc.Sobol(space.dim, scramble=True, seed=rng)
    out: list[Design] = []
    ex = set(exclude)
    for _ in range(12):
        m = int(np.ceil(np.log2(max(2 * (n - len(out)), 16))))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u = sob.random_base2(m) if sob.num_generated == 0 else sob.random(2**m)
        got = _take_valid(space.snap(u), n - len(out), validate, ex)
        out += got
        ex |= {d.hash for d in got}
        if len(out) >= n:
            return out
    return out + uniform_valid(cat, mission, n - len(out), rng, validate, ex)


def maximin(
    cat: Catalog,
    mission: Mission,
    n: int,
    rng: np.random.Generator,
    validate: Validator | None = None,
    exclude: Iterable[str] = (),
    pool: list[Design] | None = None,
    existing: list[Design] | None = None,
    pool_factor: int = 8,
    space: AttributeSpace | None = None,
) -> list[Design]:
    """Greedy farthest-point: each pick maximises its distance to everything picked (and `existing`)."""
    space = space or AttributeSpace(cat)
    ex = set(exclude)
    if pool is None:
        pool = uniform_valid(cat, mission, min(n * pool_factor, max(n, 30_000)), rng, validate, ex)
    pool = [d for d in pool if d.hash not in ex]
    F = space.features(pool).astype(np.float32)
    dmin = np.full(len(pool), np.inf, dtype=np.float32)
    if existing:
        E = space.features(existing[:5000]).astype(np.float32)
        for s in range(0, len(E), 256):
            dmin = np.minimum(dmin, ((F[:, None] - E[None, s : s + 256]) ** 2).sum(-1).min(1))
        first = int(np.argmax(dmin))
    else:
        first = int(rng.integers(len(pool)))
    picked = []
    i = first
    for _ in range(min(n, len(pool))):
        picked.append(i)
        dmin = np.minimum(dmin, ((F - F[i]) ** 2).sum(1))
        dmin[i] = -1.0
        i = int(np.argmax(dmin))
    return [pool[i] for i in picked]


# ----------------------------------------------------------------------------- active strategies
def _top(pool: list[Design], key: np.ndarray, n: int) -> list[Design]:
    return [pool[i] for i in np.argsort(-key, kind="stable")[:n]]


def boundary(n: int, pool: list[Design], predict: Predictor, w_entropy: float = 0.5) -> list[Design]:
    """Closest to the success/failure line (score 0.5) and most mixed mode probabilities."""
    p = predict(pool)
    pr = np.clip(p.mode_probs, 1e-9, 1)
    ent = -(pr * np.log(pr)).sum(1) / np.log(pr.shape[1])
    key = (1 - 2 * np.abs(p.score_mean - 0.5)) + w_entropy * ent
    return _top(pool, key, n)


def uncertainty(n: int, pool: list[Design], predict: Predictor, predict_b: Predictor | None = None) -> list[Design]:
    """Largest committee disagreement: ensemble std (+ |model A - model B| when given)."""
    p = predict(pool)
    key = p.score_std.copy()
    if predict_b is not None:
        key += np.abs(p.score_mean - predict_b(pool).score_mean)
    return _top(pool, key, n)


def mode_balanced(n: int, pool: list[Design], predict: Predictor, rng: np.random.Generator) -> list[Design]:
    """Equal quota per predicted mode (rarest first); leftovers go to the most confident of the rest."""
    p = predict(pool)
    mode = p.mode_probs.argmax(1)
    conf = p.mode_probs.max(1)
    groups = {m: np.flatnonzero(mode == m) for m in np.unique(mode)}
    quota = n // max(len(groups), 1)
    chosen: list[int] = []
    for m in sorted(groups, key=lambda m: len(groups[m])):
        g = groups[m]
        chosen += list(g[np.argsort(-conf[g] + 1e-6 * rng.random(len(g)))][:quota])
    rest = np.setdiff1d(np.arange(len(pool)), chosen)
    chosen += list(rest[rng.permutation(len(rest))][: n - len(chosen)])
    return [pool[i] for i in chosen[:n]]


def failure_mutations(
    cat: Catalog,
    mission: Mission,
    failures: list[Design],
    n: int,
    rng: np.random.Generator,
    validate: Validator | None = None,
    exclude: Iterable[str] = (),
    results: list | None = None,
) -> list[Design]:
    """Neighbours of known failures. With `results` (Result-like, aligned with `failures`), a third of
    the mutants are fixing.propose_repairs suggestions (diagnosis-guided single-slot swaps)."""
    from rover_sim.search.genetic import repair

    validate = validate or serial_validator(cat, mission)
    ex = set(exclude) | {d.hash for d in failures}
    out: list[Design] = []
    if results is not None:
        from rover_sim.search.fixing import diagnose, propose_repairs

        order = rng.permutation(len(failures))
        for i in order:
            if len(out) >= n // 3:
                break
            try:
                dgn = diagnose(failures[i], results[i], cat, mission)
                reps = propose_repairs(failures[i], dgn, cat, mission, k=2, exclude=ex) if dgn else []
            except (AttributeError, KeyError, TypeError):  # Result-like view lacks a field a newer diagnose needs
                continue
            for rp in reps:
                if rp.design.hash not in ex:
                    out.append(rp.design)
                    ex.add(rp.design.hash)
    ids = {s: cat.slot_ids(s) for s in SLOTS}
    for _ in range(50):
        if len(out) >= n or not failures:
            break
        cands = []
        for _ in range(2 * (n - len(out)) + 8):
            d = failures[int(rng.integers(len(failures)))]
            r = rng.random()
            if r < 0.7:
                for s in rng.choice(SLOTS, size=1 if rng.random() < 0.7 else 2, replace=False):
                    d = d.with_part(str(s), ids[s][int(rng.integers(len(ids[s])))])
            if r >= 0.5:
                d = d.with_knobs(**{k.name: getattr(d, k.name) + rng.normal(0, 0.15) * (k.hi - k.lo) for k in KNOBS})
            cands.append(d)
        ok = validate(cands)
        for d, v in zip(cands, ok):
            if not v:
                d, swaps = repair(d, cat, mission, rng, max_swaps=2)
                if swaps > 2 or not is_valid(cat, mission, d):
                    continue
            if d.hash not in ex and len(out) < n:
                out.append(d)
                ex.add(d.hash)
    return out


# ----------------------------------------------------------------------------- worker side
_W: dict = {}


def _code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(PACKAGE_DIR.rglob("*.py")):
        h.update(p.relative_to(PACKAGE_DIR).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _w_init(cat_bytes: bytes, missions: dict, code_hash: str | None) -> None:
    if code_hash is not None and _code_hash() != code_hash:
        raise RuntimeError("rover_sim source changed between build start and worker start")
    _W["cat"] = pickle.loads(cat_bytes)
    _W["missions"] = {k: Mission.model_validate(v) for k, v in missions.items()}
    _W["ids"] = [_W["cat"].slot_ids(s) for s in SLOTS]


def _designs_from(idx: np.ndarray, knobs: np.ndarray, ids: list[list[str]]) -> list[Design]:
    return [
        Design(
            parts={s: ids[j][int(idx[i, j])] for j, s in enumerate(SLOTS)},
            **{k.name: float(knobs[i, q]) for q, k in enumerate(KNOBS)},
        )
        for i in range(len(idx))
    ]


def _w_valid(mid: str, idx: np.ndarray, knobs: np.ndarray) -> np.ndarray:
    cat, m = _W["cat"], _W["missions"][mid]
    return np.array([is_valid(cat, m, d) for d in _designs_from(idx, knobs, _W["ids"])], dtype=bool)


def _w_sample(mid: str, n: int, seed) -> tuple[np.ndarray, np.ndarray]:
    cat, m = _W["cat"], _W["missions"][mid]
    ds = uniform_valid(cat, m, n, np.random.default_rng(seed))
    return _to_arrays(ds, cat)


def _w_sim(mid: str, idx: np.ndarray, knobs: np.ndarray, seeds: tuple[int, ...]) -> dict:
    from rover_sim.sim.simulator import simulate_batch

    cat, m = _W["cat"], _W["missions"][mid]
    designs = _designs_from(idx, knobs, _W["ids"])
    cols: dict[str, list] = {f: [] for f in RESULT_FIELDS} | {"mode": [], "margins": [], "seed": [], "row": []}
    t0 = time.perf_counter()
    for sd in seeds:
        for i, r in enumerate(simulate_batch(designs, m, cat, seed=int(sd))):
            for f in RESULT_FIELDS:
                v = getattr(r, f)
                cols[f].append(np.nan if v is None else float(v))
            cols["mode"].append(MODES.index(r.mode))
            cols["margins"].append([r.energy_margin, np.clip(r.stability_margin_deg / 30.0, -1, 2), r.progress])
            cols["seed"].append(int(sd))
            cols["row"].append(i)
    out = {f: np.asarray(cols[f], dtype=np.float32) for f in RESULT_FIELDS}
    out.update(
        mode=np.asarray(cols["mode"], np.int8),
        margins=np.asarray(cols["margins"], np.float32),
        seed=np.asarray(cols["seed"], np.int32),
        row=np.asarray(cols["row"], np.int32),
        sim_seconds=time.perf_counter() - t0,
    )
    return out


def _init_inline(cat: Catalog, missions: list[Mission]) -> None:
    _W["cat"] = cat
    _W["missions"] = {m.id: m for m in missions}
    _W["ids"] = [cat.slot_ids(s) for s in SLOTS]


# ----------------------------------------------------------------------------- build
def _to_arrays(designs: list[Design], cat: Catalog) -> tuple[np.ndarray, np.ndarray]:
    row = [{pid: i for i, pid in enumerate(cat.slot_ids(s))} for s in SLOTS]
    idx = np.array([[row[j][d.parts[s]] for j, s in enumerate(SLOTS)] for d in designs], dtype=np.int16).reshape(
        -1, len(SLOTS)
    )
    knobs = np.array([[getattr(d, k.name) for k in KNOBS] for d in designs], dtype=np.float64).reshape(-1, len(KNOBS))
    return idx, knobs


class _Runner:
    """Runs validity checks and simulation chunks inline (workers=0) or on a process pool."""

    def __init__(self, cat: Catalog, missions: list[Mission], workers: int, chunk: int):
        self.cat, self.chunk, self.workers = cat, chunk, workers
        if workers > 0:
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            os.environ.setdefault("MKL_NUM_THREADS", "1")
            self.ex = ProcessPoolExecutor(
                workers,
                initializer=_w_init,
                initargs=(pickle.dumps(cat), {m.id: m.model_dump(mode="json") for m in missions}, _code_hash()),
            )
        else:
            self.ex = None
            _init_inline(cat, missions)

    def validator(self, mid: str) -> Validator:
        def v(ds: list[Design]) -> np.ndarray:
            idx, kn = _to_arrays(ds, self.cat)
            if self.ex is None or len(ds) < 256:
                if self.ex is None:
                    return _w_valid(mid, idx, kn)
                return np.array([is_valid(self.cat, _W_missions_main[mid], d) for d in ds], dtype=bool)
            step = max(256, -(-len(ds) // (self.workers * 2)))
            futs = [self.ex.submit(_w_valid, mid, idx[s : s + step], kn[s : s + step]) for s in range(0, len(ds), step)]
            return np.concatenate([f.result() for f in futs])

        return v

    def pool(self, mission: Mission, n: int, seed: int, exclude: set[str]) -> list[Design]:
        """`n` valid designs (uniform), sampled on the workers in parallel; deduped against `exclude`."""
        if self.ex is None:
            return uniform_valid(self.cat, mission, n, np.random.default_rng(seed), self.validator(mission.id), exclude)
        k = self.workers * 2
        per = -(-int(n * 1.05 + 32) // k)
        futs = [self.ex.submit(_w_sample, mission.id, per, [seed, j]) for j in range(k)]
        ids = [self.cat.slot_ids(s) for s in SLOTS]
        out, seen = [], set(exclude)
        for f in futs:
            for d in _designs_from(*f.result(), ids):
                if d.hash not in seen:
                    seen.add(d.hash)
                    out.append(d)
        return out[:n]

    def close(self, cancel: bool = False):
        if self.ex is not None:
            self.ex.shutdown(wait=not cancel, cancel_futures=cancel)


_W_missions_main: dict[str, Mission] = {}


def _load_plan(p: Path) -> list[tuple[Design, str]] | None:
    if not p.exists():
        return None
    return [(Design.model_validate(r["d"]), r["s"]) for r in json.loads(p.read_text(encoding="utf-8"))]


def _save_plan(p: Path, plan: list[tuple[Design, str]]) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps([{"d": d.model_dump(), "s": s} for d, s in plan]), encoding="utf-8")
    tmp.replace(p)


def _read_shards(mdir: Path) -> list[dict]:
    return [dict(np.load(p)) | {"_shard": p.name} for p in sorted(mdir.glob("shard_*.npz"))]


def _quick_surrogate(
    cat: Catalog,
    mission: Mission,
    designs: list[Design],
    shards: list[dict],
    epochs: int,
    seed: int,
    max_rows: int = 20_000,
    gnn: bool = False,
):
    """MLP ensemble (and optionally a small GNN) on the mission's corpus so far, seed-averaged."""
    from rover_sim.ml.surrogate import Ensemble, SurrogateConfig

    by_hash = {d.hash: d for d in designs}
    agg = _aggregate_rows(shards)
    hs = [h for h in agg["hash"] if h in by_hash]
    rng = np.random.default_rng(seed)
    if len(hs) > max_rows:
        hs = list(rng.choice(hs, max_rows, replace=False))
    pos = {h: i for i, h in enumerate(agg["hash"])}
    sel = np.array([pos[h] for h in hs])
    ds = [by_hash[h] for h in hs]
    enc = DesignEncoder(cat)
    mf = mission_features(mission)
    X = np.hstack([enc.encode_many(ds), np.tile(mf, (len(ds), 1))]).astype(np.float32)
    data = Dataset(X, agg["score"][sel], agg["mode"][sel], agg["margins"][sel], hs, ds, {"mission": mission.id})
    ens = Ensemble.fit(data, SurrogateConfig(members=4, hidden=128, epochs=epochs, batch=512, seed=seed, device="cpu"))

    def predict(dd: list[Design]):
        return ens.predict(np.hstack([enc.encode_many(dd), np.tile(mf, (len(dd), 1))]))

    predict_b = None
    if gnn:
        from rover_sim.ml.gnn import GNNConfig, GraphEnsemble

        sub = rng.permutation(len(ds))[: min(len(ds), 3000)]
        gd = Dataset(
            X[sub],
            data.score[sub],
            data.mode[sub],
            data.margins[sub],
            [hs[i] for i in sub],
            [ds[i] for i in sub],
            data.meta,
        )
        g = GraphEnsemble.fit(
            gd, GNNConfig(members=2, epochs=max(4, epochs // 3), seed=seed), cat=cat, mission=mission, device="cpu"
        )
        predict_b = lambda dd: g.predict_designs(dd, mission, cat)  # noqa: E731
    return predict, predict_b


def _aggregate_rows(shards: list[dict]) -> dict:
    """Seed-average rows per design hash: mean score/margins, modal mode, min score, success fraction."""
    if not shards:
        return {"hash": [], "score": np.zeros(0), "mode": np.zeros(0, int), "margins": np.zeros((0, 3))}
    h = np.concatenate([s["hash"] for s in shards])
    sc = np.concatenate([s["score"] for s in shards]).astype(np.float64)
    md = np.concatenate([s["mode"] for s in shards]).astype(np.int64)
    mg = np.concatenate([s["margins"] for s in shards]).astype(np.float64)
    uh, inv = np.unique(h, return_inverse=True)
    cnt = np.bincount(inv)
    mean = np.bincount(inv, sc) / cnt
    mgm = np.stack([np.bincount(inv, mg[:, k]) / cnt for k in range(3)], 1)
    mins = np.full(len(uh), np.inf)
    np.minimum.at(mins, inv, sc)
    succ = np.bincount(inv, (md == SUCCESS).astype(float)) / cnt
    votes = np.zeros((len(uh), len(MODES)))
    np.add.at(votes, (inv, md), 1)
    return {
        "hash": list(uh),
        "inv": inv,
        "score": mean,
        "mode": votes.argmax(1),
        "margins": mgm,
        "min_score": mins,
        "success_frac": succ,
        "n_seeds": cnt,
    }


def _stage_counts(size: int, mix: dict, rounds: int) -> list[dict[str, int]]:
    tot = sum(mix.values())
    want = {k: int(round(size * v / tot)) for k, v in mix.items() if v > 0}
    diff = size - sum(want.values())
    if want:
        k0 = max(want, key=want.get)
        want[k0] += diff
    stages = [{k: v for k, v in want.items() if k not in ACTIVE}]
    act = {k: v for k, v in want.items() if k in ACTIVE}
    if act:
        rounds = max(rounds, 1)
        for r in range(rounds):
            stages.append({k: v // rounds + (1 if r < v % rounds else 0) for k, v in act.items()})
    return stages


def build_corpus(
    out_dir: Path | str,
    cat: Catalog,
    missions: list[Mission],
    size_per_mission: int,
    seeds: tuple[int, ...] = (0, 1, 2),
    mix: dict | None = None,
    workers: int = 0,
    chunk: int = 500,
    rounds: int = 2,
    seed: int = 0,
    surrogate_epochs: int = 20,
    pool_factor: int = 4,
    gnn_committee: bool = False,
    log_experience: Path | str | None = None,
    progress: Callable[..., None] = print,
    chunk_timeout_s: float = 1800.0,
) -> dict:
    """Build (or resume) a sharded training corpus: sample per strategy mix, simulate every seed, write npz shards."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "missions").mkdir(exist_ok=True)
    mix = dict(mix or DEFAULT_MIX)
    seeds = tuple(int(s) for s in seeds)
    cfg = {
        "size_per_mission": size_per_mission,
        "seeds": list(seeds),
        "mix": mix,
        "rounds": rounds,
        "seed": seed,
        "surrogate_epochs": surrogate_epochs,
        "pool_factor": pool_factor,
        "gnn_committee": gnn_committee,
        "missions": [m.id for m in missions],
        "catalog_version": cat.version,
    }
    cfg_path = out / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if old["config"] != json.loads(json.dumps(cfg)):
            raise ValueError(f"{out} was built with a different config; use a new version name")
        cat = pickle.loads((out / "catalog.pkl").read_bytes())
    else:
        (out / "catalog.pkl").write_bytes(pickle.dumps(cat))
        cfg_path.write_text(
            json.dumps(
                {
                    "config": cfg,
                    "modes": [m.value for m in MODES],
                    "code_hash": _code_hash(),
                    "git_commit": _git_commit(),
                    "started": _dt.datetime.now().isoformat(timespec="seconds"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    for m in missions:
        (out / "missions" / f"{m.id}.json").write_text(m.model_dump_json(indent=2), encoding="utf-8")
        _W_missions_main[m.id] = m
    stages = _stage_counts(size_per_mission, mix, rounds)
    space = AttributeSpace(cat)
    runner = _Runner(cat, missions, workers, chunk)
    t_start, sims, sim_cpu = time.perf_counter(), 0, 0.0
    try:
        for si, counts in enumerate(stages):
            stage = f"s{si}"
            plans: dict[str, list[tuple[Design, str]]] = {}
            for mi, m in enumerate(missions):
                mdir = out / m.id
                mdir.mkdir(exist_ok=True)
                pp = mdir / f"plan_{stage}.json"
                plan = _load_plan(pp)
                if plan is None:
                    t0 = time.perf_counter()
                    plan = _make_plan(
                        si,
                        counts,
                        cat,
                        m,
                        mdir,
                        runner,
                        space,
                        seeds,
                        seed * 1000 + mi * 37 + si,
                        surrogate_epochs,
                        pool_factor,
                        gnn_committee,
                    )
                    _save_plan(pp, plan)
                    progress(
                        f"[{stage}] {m.id}: planned {len(plan)} designs {dict(Counter(s for _, s in plan))} in {time.perf_counter() - t0:.1f}s"
                    )
                plans[m.id] = plan
            # simulate every chunk not yet on disk
            jobs = []
            for m in missions:
                plan = plans[m.id]
                for ci, s in enumerate(range(0, len(plan), chunk)):
                    path = out / m.id / f"shard_{stage}_{ci:04d}.npz"
                    if not path.exists():
                        jobs.append((m, path, plan[s : s + chunk]))
            if not jobs:
                continue
            t0 = time.perf_counter()
            n_stage = 0

            def write(m, path, part, res):
                nonlocal sims, sim_cpu, n_stage
                ds = [d for d, _ in part]
                idx, kn = _to_arrays(ds, cat)
                r = res["row"]
                hashes = np.array([d.hash for d in ds])
                strat = np.array([s for _, s in part])
                arr = {k: v for k, v in res.items() if k not in ("row", "sim_seconds")}
                arr.update(
                    idx=idx[r],
                    knobs=kn[r].astype(np.float32),
                    hash=hashes[r],
                    strategy=strat[r],
                    stage=np.array([stage] * len(r)),  # noqa: B023 - write() runs within this stage iteration
                )
                tmp = path.with_name(path.stem + ".tmp.npz")
                np.savez_compressed(tmp, **arr)
                tmp.replace(path)
                sims += len(r)
                n_stage += len(r)
                sim_cpu += res["sim_seconds"]
                if log_experience:
                    _log_experience(log_experience, m, cat, [ds[i] for i in r], arr)

            if runner.ex is None:
                for m, path, part in jobs:
                    idx, kn = _to_arrays([d for d, _ in part], cat)
                    write(m, path, part, _w_sim(m.id, idx, kn, seeds))
            else:
                futs = {}
                for m, path, part in jobs:
                    idx, kn = _to_arrays([d for d, _ in part], cat)
                    futs[runner.ex.submit(_w_sim, m.id, idx, kn, seeds)] = (m, path, part)
                done = 0
                pending = set(futs)
                while pending:  # TimeoutError if no chunk finishes for chunk_timeout_s (workers died silently)
                    fin, pending = wait(pending, timeout=chunk_timeout_s, return_when=FIRST_COMPLETED)
                    if not fin:
                        raise TimeoutError(f"no chunk finished in {chunk_timeout_s:.0f}s ({len(pending)} pending)")
                    for f in fin:
                        write(*futs[f], f.result())
                        done += 1
                        if done % max(1, len(futs) // 10) == 0:
                            el = time.perf_counter() - t0
                            progress(
                                f"[{stage}] {done}/{len(futs)} chunks, {n_stage} sims, {n_stage / max(el, 1e-9):.0f} sims/s"
                            )
            el = time.perf_counter() - t0
            progress(f"[{stage}] done: {n_stage} sims in {el:.1f}s ({n_stage / max(el, 1e-9):.0f} sims/s)")
    except BaseException:
        runner.close(cancel=True)
        raise
    runner.close()
    wall = time.perf_counter() - t_start
    card = finalize_corpus(out)
    card.update(
        sims_this_call=sims,
        wall_seconds_this_call=round(wall, 1),
        sims_per_second_this_call=round(sims / wall, 1) if sims else None,
        sim_cpu_seconds_this_call=round(sim_cpu, 1),
        workers=workers,
    )
    (out / "card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


def _make_plan(
    si, counts, cat, m, mdir, runner, space, seeds, rs, epochs, pool_factor, gnn
) -> list[tuple[Design, str]]:
    rng = np.random.default_rng(rs)
    validate = runner.validator(m.id)
    seen: set[str] = set()
    prior: list[Design] = []
    for p in sorted(mdir.glob("plan_s*.json")):
        prior += [d for d, _ in _load_plan(p)]
    seen |= {d.hash for d in prior}
    plan: list[tuple[Design, str]] = []

    def add(ds, name):
        for d in ds:
            if d.hash not in seen:
                seen.add(d.hash)
                plan.append((d, name))

    if si == 0:
        if counts.get("uniform_valid"):
            add(uniform_valid(cat, m, counts["uniform_valid"], rng, validate, seen), "uniform_valid")
        if counts.get("space_filling"):
            add(space_filling(cat, m, counts["space_filling"], rng, validate, seen, space), "space_filling")
        if counts.get("maximin"):
            add(
                maximin(
                    cat,
                    m,
                    counts["maximin"],
                    rng,
                    validate,
                    seen,
                    existing=[d for d, _ in plan],
                    pool_factor=pool_factor,
                    space=space,
                ),
                "maximin",
            )
        return plan
    shards = _read_shards(mdir)
    predict, predict_b = _quick_surrogate(cat, m, prior, shards, epochs, rs, gnn=gnn)
    n_pool = sum(v for k, v in counts.items() if k != "failure_mutations")
    pool = runner.pool(m, min(max(n_pool * pool_factor, 64), 200_000), rs, seen)
    for name in ("boundary", "uncertainty", "mode_balanced"):
        k = counts.get(name, 0)
        if not k:
            continue
        pool = [d for d in pool if d.hash not in seen]
        if name == "boundary":
            add(boundary(k, pool, predict), name)
        elif name == "uncertainty":
            add(uncertainty(k, pool, predict, predict_b), name)
        else:
            add(mode_balanced(k, pool, predict, rng), name)
    k = counts.get("failure_mutations", 0)
    if k:
        fails, res = _failures(prior, shards, rng, 2000)
        got = failure_mutations(cat, m, fails, k, rng, validate, seen, results=res)
        if len(got) < k:
            got += uniform_valid(cat, m, k - len(got), rng, validate, seen | {d.hash for d in got})
        add(got, "failure_mutations")
    return plan


class _R:  # Result-like view for fixing.diagnose
    def __init__(self, mode, fail_x, thermal, stab, progress):
        self.mode, self.fail_x_m, self.thermal_margin_w, self.stability_margin_deg = mode, fail_x, thermal, stab
        self.progress = progress


def _failures(prior, shards, rng, k):
    by_hash = {d.hash: d for d in prior}
    if not shards:
        return [], None
    h = np.concatenate([s["hash"] for s in shards])
    md = np.concatenate([s["mode"] for s in shards])
    fx = np.concatenate([s["fail_x_m"] for s in shards])
    th = np.concatenate([s["thermal_margin_w"] for s in shards])
    st = np.concatenate([s["stability_margin_deg"] for s in shards])
    pg = np.concatenate([s["progress"] for s in shards])
    idx = np.flatnonzero(md != SUCCESS)
    _, first = np.unique(h[idx], return_index=True)
    idx = idx[first]
    idx = idx[rng.permutation(len(idx))][:k]
    fails = [by_hash[h[i]] for i in idx if h[i] in by_hash]
    res = [
        _R(MODES[int(md[i])], None if np.isnan(fx[i]) else float(fx[i]), float(th[i]), float(st[i]), float(pg[i]))
        for i in idx
        if h[i] in by_hash
    ]
    return fails, res


def _log_experience(db, m, cat, designs, arr):
    from rover_sim.data.experience import ExperienceLog
    from rover_sim.sim.simulator import Result

    log = ExperienceLog(db)
    try:
        for sd in np.unique(arr["seed"]):
            sel = np.flatnonzero(arr["seed"] == sd)
            res = [
                Result(
                    designs[i].hash,
                    MODES[int(arr["mode"][i])],
                    float(arr["progress"][i]),
                    0.0,
                    None if np.isnan(arr["fail_x_m"][i]) else float(arr["fail_x_m"][i]),
                    float(arr["time_h"][i]),
                    float(arr["drive_hours"][i]),
                    float(arr["energy_margin"][i]),
                    float(arr["stability_margin_deg"][i]),
                    float(arr["thermal_margin_w"][i]),
                    int(arr["stops_reached"][i]),
                    float(arr["score"][i]),
                    float(arr["solar_in_wh"][i]),
                    float(arr["load_wh"][i]),
                    np.zeros((0, 3)),
                    m.id,
                    int(sd),
                )
                for i in sel
            ]
            log.record([designs[i] for i in sel], res, m, cat, terrain_seed=int(sd), run_id="corpus")
    finally:
        log.close()


def finalize_corpus(out: Path | str) -> dict:
    """Rebuild meta.jsonl per mission and the dataset card from the shards on disk (dedupes)."""
    out = Path(out)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    names = cfg.get("modes") or [m.value for m in MODES]
    card = {
        "version": out.name,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "catalog_version": cfg["config"]["catalog_version"],
        "score_version": SCORE_VERSION,
        "git_commit": cfg["git_commit"],
        "code_hash_at_start": cfg["code_hash"],
        "code_hash_now": _code_hash(),
        "config": cfg["config"],
        "missions": {},
        "designs_per_strategy": {},
        "rows_per_mode": Counter(),
        "rows": 0,
        "duplicates_dropped": 0,
        "modes": names,
        "mission_list": cfg["config"]["missions"],
    }
    for mid in cfg["config"]["missions"]:
        mdir = out / mid
        shards = _read_shards(mdir) if mdir.exists() else []
        seen: set[tuple[str, int]] = set()
        strat_designs: dict[str, set] = {}
        modes: Counter = Counter()
        rows = dup = 0
        with open(mdir / "meta.jsonl", "w", encoding="utf-8") as fh:
            for s in shards:
                for i in range(len(s["hash"])):
                    key = (str(s["hash"][i]), int(s["seed"][i]))
                    if key in seen:
                        dup += 1
                        continue
                    seen.add(key)
                    rows += 1
                    mname = names[int(s["mode"][i])]
                    modes[mname] += 1
                    strat_designs.setdefault(str(s["strategy"][i]), set()).add(key[0])
                    fh.write(
                        json.dumps(
                            {
                                "hash": key[0],
                                "seed": key[1],
                                "strategy": str(s["strategy"][i]),
                                "stage": str(s["stage"][i]),
                                "mode": mname,
                                "score": round(float(s["score"][i]), 6),
                                "shard": s["_shard"],
                            }
                        )
                        + "\n"
                    )
        card["missions"][mid] = {"rows": rows, "designs": len({h for h, _ in seen}), "rows_per_mode": dict(modes)}
        card["designs_per_strategy"][mid] = {k: len(v) for k, v in strat_designs.items()}
        card["rows_per_mode"].update(modes)
        card["rows"] += rows
        card["duplicates_dropped"] += dup
    card["rows_per_mode"] = dict(card["rows_per_mode"])
    tot: Counter = Counter()
    for v in card["designs_per_strategy"].values():
        tot.update(v)
    card["designs_per_strategy_total"] = dict(tot)
    (out / "card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


# ----------------------------------------------------------------------------- loader
def _mode_remap(base: Path) -> np.ndarray:
    """Stored mode index -> current MODES index, via the mode names recorded at build time
    (FailureMode has grown; appended modes keep old indices, but never rely on that)."""
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    names = cfg.get("modes") or [m.value for m in MODES][:8]
    cur = {m.value: i for i, m in enumerate(MODES)}
    missing = [n for n in names if n not in cur]
    if missing:
        raise ValueError(f"corpus modes {missing} no longer exist in FailureMode")
    return np.array([cur[n] for n in names], dtype=np.int64)


def corpus_catalog(version: str, root: Path | str | None = None) -> Catalog:
    """Load the catalog a corpus version was built with (``catalog.pkl``)."""
    return pickle.loads((Path(root or CORPUS_ROOT) / version / "catalog.pkl").read_bytes())


def corpus_mission(version: str, mission_id: str, root: Path | str | None = None) -> Mission:
    """Load a mission exactly as frozen into a corpus version."""
    return Mission.model_validate_json(
        (Path(root or CORPUS_ROOT) / version / "missions" / f"{mission_id}.json").read_text(encoding="utf-8")
    )


def load_corpus(
    version: str,
    missions: list[str] | None = None,
    root: Path | str | None = None,
    aggregate: bool = False,
    strategies: Iterable[str] | None = None,
) -> Dataset:
    """Corpus -> `Dataset` (X float32 = one-hot design + knobs + mission features, as `encode_inputs`).

    Rows are (design, mission, terrain seed); `aggregate=True` gives one row per (design, mission) with the
    seed-mean score/margins, modal mode, and meta arrays `min_score`, `success_frac`, `n_seeds`.
    Per-row meta arrays: `mission_ids`, `seed` (-1 when aggregated), `strategy`.
    """
    base = Path(root or CORPUS_ROOT) / version
    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))["config"]
    cat = corpus_catalog(version, root)
    enc = DesignEncoder(cat)
    ids = [cat.slot_ids(s) for s in SLOTS]
    mids = missions or cfg["missions"]
    strat_ok = set(strategies) if strategies is not None else None
    remap = _mode_remap(base)
    parts: list[dict] = []
    for mid in mids:
        mf = mission_features(corpus_mission(version, mid, root)).astype(np.float32)
        shards = _read_shards(base / mid)
        if not shards:
            continue
        cat_arr = {
            k: np.concatenate([s[k] for s in shards])
            for k in ("idx", "knobs", "hash", "seed", "strategy", "score", "mode", "margins")
        }
        key = np.char.add(cat_arr["hash"].astype(str), np.char.add("|", cat_arr["seed"].astype(str)))
        _, keep = np.unique(key, return_index=True)
        keep = np.sort(keep)
        if strat_ok is not None:
            keep = keep[np.isin(cat_arr["strategy"][keep], list(strat_ok))]
        a = {k: v[keep] for k, v in cat_arr.items()}
        a["mode"] = remap[a["mode"].astype(np.int64)]
        extra = {}
        if aggregate:
            agg = _aggregate_rows(
                [{"hash": a["hash"], "score": a["score"], "mode": a["mode"], "margins": a["margins"]}]
            )
            _, first = np.unique(agg["inv"], return_index=True)
            a = {k: a[k][first] for k in ("idx", "knobs", "hash", "strategy")}
            a.update(score=agg["score"], mode=agg["mode"], margins=agg["margins"], seed=np.full(len(first), -1))
            extra = {"min_score": agg["min_score"], "success_frac": agg["success_frac"], "n_seeds": agg["n_seeds"]}
        designs = _designs_from(a["idx"], a["knobs"], ids)
        X = np.hstack([enc.encode_many(designs).astype(np.float32), np.tile(mf, (len(designs), 1))])
        parts.append({"X": X, "designs": designs, "mission_ids": np.array([mid] * len(designs)), **a, **extra})
    if not parts:
        raise FileNotFoundError(f"no shards for {mids} in {base}")
    cc = lambda k: np.concatenate([p[k] for p in parts])  # noqa: E731
    meta = {
        "corpus": version,
        "catalog_version": cat.version,
        "missions": mids,
        "aggregate": aggregate,
        "mission_ids": cc("mission_ids"),
        "seed": cc("seed"),
        "strategy": cc("strategy"),
    }
    if aggregate:
        meta.update(min_score=cc("min_score"), success_frac=cc("success_frac"), n_seeds=cc("n_seeds"))
    if len(mids) == 1:
        meta["mission"] = mids[0]
    designs = [d for p in parts for d in p["designs"]]
    return Dataset(
        cc("X"),
        cc("score").astype(np.float64),
        cc("mode").astype(np.int64),
        cc("margins").astype(np.float64),
        [str(h) for h in cc("hash")],
        designs,
        meta,
    )


def subset(ds: Dataset, idx: np.ndarray) -> Dataset:
    """Row subset of a dataset, slicing every per-row array in ``meta`` too."""
    idx = np.asarray(idx, dtype=int)
    n = len(ds)
    meta = {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in ds.meta.items()}
    return Dataset(
        ds.X[idx],
        ds.score[idx],
        ds.mode[idx],
        ds.margins[idx],
        [ds.hashes[i] for i in idx],
        [ds.designs[i] for i in idx],
        meta,
    )


def hash_bucket(h: str, buckets: int = 1000) -> int:
    """Stable bucket in ``[0, buckets)`` for a design hash, used for train/test splits."""
    return int(hashlib.sha256(h.encode()).hexdigest()[:8], 16) % buckets


def split_by_hash(ds: Dataset, fracs: tuple[float, float, float] = (0.8, 0.1, 0.1)) -> tuple[Dataset, Dataset, Dataset]:
    """Train/val/test by design hash: all seeds (and missions) of a design land in the same split."""
    b = np.array([hash_bucket(h) for h in ds.hashes]) / 1000.0
    c1, c2 = fracs[0], fracs[0] + fracs[1]
    return (
        subset(ds, np.flatnonzero(b < c1)),
        subset(ds, np.flatnonzero((b >= c1) & (b < c2))),
        subset(ds, np.flatnonzero(b >= c2)),
    )
