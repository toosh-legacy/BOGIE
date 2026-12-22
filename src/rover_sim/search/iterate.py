"""Design iteration (Design Studio): drive, diagnose, swap one part, drive again.

`iter_steps` turns a starting design into a sequence of `IterationStep`s, one simulated design
per step, each changed from the last by one part swap or one knob change:

1. Simulate the current design on the mission (fast simulator, `sim.simulator`).
2. If it failed, diagnose it (`search.fixing.diagnose`, extended here to the Phase 9 hazards):
   failure mode, where, and the suspect subsystems with evidence.
3. Collect candidate single changes from up to three proposers:

   repair      rule-based: swaps in the suspect slots that raise the diagnosed quantity
               (`fixing.propose_repairs`), ranked by gain against added mass;
   surrogate   every compatible single swap (and knob step), ranked by the surrogate
               ensemble's conformal lower bound (`ml.surrogate`, `ml.calibration`);
   generative  parts transplanted from designs the CVAE's latent search found for this
               mission (`ml.generative.latent_search`), ranked the same way.

4. Simulate the top few candidates (one vectorized batch) and keep the best if it beats the
   current score. Nothing is accepted on prediction alone.
5. Once the design succeeds with healthy margins, keep going for a few "improve" steps
   (lighter, faster, more margin), still one verified change at a time.

Each step records the change, who proposed it, the surrogate's prediction with its interval
*before* simulating, the simulated outcome with margins and a downsampled battery trace, the
alternatives that were tried, and a plain-language rationale assembled from those numbers.

The surrogate and generator are optional: without them only the repair proposer runs.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rover_sim.catalog.compat import is_compatible, resolve, total_mass
from rover_sim.catalog.design import KNOBS, Design, from_rover
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.paths import RUNS_DIR
from rover_sim.search.fixing import SUSPECTS, Diagnosis, crippled_perseverance, diagnose, propose_repairs
from rover_sim.sim.simulator import FailureMode, Result, simulate, simulate_batch
from rover_sim.sim.terrain import Terrain, generate_terrain

PROPOSERS = ("repair", "surrogate", "generative")
ALPHA = 0.1  # surrogate intervals are 90 % conformal intervals
VERIFY_K = 4  # candidates simulated per step
MIN_GAIN = 0.002  # score improvement needed to accept a change
GOOD_ENERGY = 0.25  # min state of charge counted as a healthy margin (rechargeable batteries)
GOOD_TIP_DEG = 5.0  # stability margin counted as healthy
TRACE_POINTS = 120
STUDIO_MODEL_DIR = RUNS_DIR / "models" / "studio"

# Suspects for the hazards `fixing.SUSPECTS` does not cover, with the quantity a swap should raise.
EXTRA_SUSPECTS: dict[str, list[str]] = {
    "OVERHEAT": ["avionics", "heater", "chassis"],
    "RADIATION_DOSE": ["avionics", "chassis"],
    "COMMS_LOSS": ["comms", "mast"],
    "WHEEL_FAILURE": ["wheel", "suspension"],
    "MOTOR_FAILURE": ["motor", "wheel"],
}
_EXTRA_METRIC = {
    ("OVERHEAT", "avionics"): lambda p: p.max_temp_c,
    ("OVERHEAT", "heater"): lambda p: -p.power_w - p.rhu_thermal_w,
    ("OVERHEAT", "chassis"): lambda p: p.length_m * p.width_m,
    ("RADIATION_DOSE", "avionics"): lambda p: p.radiation_tolerance_krad,
    ("RADIATION_DOSE", "chassis"): lambda p: p.mass_kg,
    ("COMMS_LOSS", "comms"): lambda p: p.data_rate_kbps,
    ("COMMS_LOSS", "mast"): lambda p: p.height_m,
    ("WHEEL_FAILURE", "wheel"): lambda p: p.diameter_m * p.width_m,
    ("WHEEL_FAILURE", "suspension"): lambda p: p.wheel_count,
    ("MOTOR_FAILURE", "motor"): lambda p: p.stall_torque_nm,
    ("MOTOR_FAILURE", "wheel"): lambda p: p.diameter_m,
}


# ----------------------------------------------------------------------------- models
@dataclass
class StudioModels:
    """The learned proposers: a surrogate ensemble (with conformal calibration) and a CVAE."""

    ensemble: object | None = None
    generator: object | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def available(self) -> list[str]:
        """Proposers these models support."""
        out = ["repair"]
        if self.ensemble is not None:
            out.append("surrogate")
            if self.generator is not None:
                out.append("generative")
        return out


def _calibration_set(cat: Catalog, missions: Sequence[str], n: int, seed: int) -> tuple[list, list]:
    """Fresh simulated designs for conformal calibration (not drawn from the training corpus)."""
    from rover_sim.catalog.mission import load_mission
    from rover_sim.ml.dataset import sample_valid_designs

    rows = []
    for i, mid in enumerate(missions):
        m = load_mission(mid)
        ds = sample_valid_designs(cat, m, n, np.random.default_rng([seed, i]))
        rows.append((m, ds, simulate_batch(ds, m, cat, seed=seed)))
    return rows, list(missions)


def calibration3_path(version: str) -> Path:
    """Cache of the three-seed (mission-run) calibration for surrogate `version`."""
    return STUDIO_MODEL_DIR / f"calibration3-{version}.json"


def _calibrate_three_seed(ens, cat: Catalog, n: int) -> object:
    """Mondrian normalized conformal on `n` fresh designs per mission, labelled like the run
    loop (mean over three terrain seeds). `scripts/ml/calibration_3seed.py` builds a larger
    calibration (and the report); this is the fallback when its cache is missing."""
    from rover_sim.ml import seed_calibration as S
    from rover_sim.paths import CATALOG_DIR

    mids = sorted(p.stem for p in (CATALOG_DIR / "missions").glob("*.yaml"))
    rows = S.sample_rows(cat, mids, n, raw_predict=S.raw_predict_fn(ens, cat), seed=11)
    mu, sd, probs = S.raw_predictions(ens, cat, rows)
    return S.fit_from_predictions(mu, sd, rows.y, probs, rows.missions, "normalized", True, y_mode=rows.mode)


def load_models(
    cat: Catalog,
    root: Path | str | None = None,
    calibrate: bool = True,
    calib_missions: Sequence[str] = ("mars_rocky_v1", "mars_sandy_v1", "europa_ice_v1", "titan_dunes_v1"),
    calib_n: int = 400,
    target: str = "runs",
    calib3_n: int = 60,
) -> StudioModels:
    """Load the newest generator trained on `cat`'s version and its surrogate, if any.

    A surrogate saved without calibration is calibrated once and the calibration is cached
    under runs/models/studio/. target "runs" (default, the mission runs' score: a mean over
    three terrain seeds) uses `calibration3-<version>.json`, built on `calib3_n` designs per
    mission when missing; target "single" (the Design Studio, one terrain seed) calibrates on
    `calib_n` single-seed designs per mission of `calib_missions`."""
    out = StudioModels()
    try:
        import torch  # noqa: F401
    except ImportError:
        out.notes.append("torch not installed: repair proposer only")
        return out
    from rover_sim.catalog.design import DesignEncoder
    from rover_sim.ml import generative as G
    from rover_sim.ml.calibration import Calibrator
    from rover_sim.ml.surrogate import Ensemble

    base = Path(root) if root else RUNS_DIR / "models" / "generative"
    if not base.exists():
        out.notes.append(f"no models under {base}: repair proposer only")
        return out
    from rover_sim.ml.generative import N_MF

    d_in = DesignEncoder(cat).dim + N_MF
    dirs = sorted((p for p in base.iterdir() if (p / "model.json").exists()), key=lambda p: -p.stat().st_mtime)
    for p in dirs:
        meta = json.loads((p / "model.json").read_text(encoding="utf-8"))
        if meta.get("catalog_version") != cat.version:
            continue
        try:
            out.generator = G.DesignGenerator.load(p, cat)
        except Exception as e:  # noqa: BLE001 - an unloadable model only disables that proposer
            out.notes.append(f"generator {p.name} not loadable: {e}")
        for s in sorted(p.glob("surrogate*/model.json")):
            sm = json.loads(s.read_text(encoding="utf-8"))
            if sm["d_in"] == d_in:
                out.ensemble = Ensemble.load(s.parent)
                break
        if out.ensemble is not None:
            out.notes.append(f"generator {p.name}, surrogate {out.ensemble.version}")
            break
    if out.ensemble is None:
        out.notes.append(f"no surrogate for catalog {cat.version}: repair proposer only")
        return out
    ens = out.ensemble
    if ens.calibrator is None and calibrate and target == "runs":
        from rover_sim.ml.calibration import Calibrator

        cache = calibration3_path(ens.version)
        if cache.exists():
            ens.calibrator = Calibrator.load(cache)
        else:
            ens.calibrator = _calibrate_three_seed(ens, cat, calib3_n)
            cache.parent.mkdir(parents=True, exist_ok=True)
            ens.calibrator.save(cache)
        meta = ens.calibrator.meta
        out.notes.append(
            f"conformal calibration on three-seed means ({meta.get('n_calib')} designs,"
            f" {meta.get('kind')}{', Mondrian per mission' if meta.get('groups') else ''})"
        )
    elif ens.calibrator is None and calibrate:
        cache = STUDIO_MODEL_DIR / f"calibration-{ens.version}.json"
        if cache.exists():
            ens.calibrator = Calibrator.load(cache)
        else:
            from rover_sim.ml.dataset import MODE_INDEX, encode_inputs

            enc = DesignEncoder(cat)
            rows, _ = _calibration_set(cat, calib_missions, calib_n, seed=7)
            X = np.vstack([encode_inputs(ds, enc, m) for m, ds, _ in rows])
            y = np.concatenate([[r.score for r in rs] for _, _, rs in rows])
            ym = np.concatenate([[MODE_INDEX[r.mode] for r in rs] for _, _, rs in rows])
            ens.calibrate(X, y, ym)
            cache.parent.mkdir(parents=True, exist_ok=True)
            ens.calibrator.save(cache)
        out.notes.append("conformal calibration on freshly simulated designs")
    return out


# ----------------------------------------------------------------------------- records
@dataclass
class Candidate:
    """One proposed single change, its prediction and (once tried) its simulated outcome."""

    design: Design
    change: dict
    proposers: list[str]
    rule_key: float = 0.0
    pred: dict | None = None
    sim: dict | None = None


@dataclass
class IterationStep:
    """One design in the sequence and how it came about."""

    index: int
    phase: str  # start | repair | improve
    design: Design
    change: dict | None
    proposer: str | None
    diagnosis: dict | None  # diagnosis of the design this step changed
    prediction: dict | None  # surrogate before simulating: mean, lo, hi, p_success
    result: dict
    trace: list[list[float]]  # [x_m, t_h, soc] along the route, downsampled
    considered: list[dict]
    rationale: str
    mass_kg: float
    drive: dict | None = None  # MuJoCo trajectory (attached by the exporter / server)

    def to_json(self, cat: Catalog | None = None) -> dict:
        """JSON-ready record. With `cat`, part names are included."""
        d = {
            "index": self.index,
            "phase": self.phase,
            "hash": self.design.hash,
            "design": {
                "parts": dict(self.design.parts),
                "array_tilt_deg": round(self.design.array_tilt_deg, 3),
                "drive_speed_frac": round(self.design.drive_speed_frac, 3),
            },
            "change": self.change,
            "proposer": self.proposer,
            "diagnosis": self.diagnosis,
            "prediction": self.prediction,
            "result": self.result,
            "trace": self.trace,
            "considered": self.considered,
            "rationale": self.rationale,
            "mass_kg": round(self.mass_kg, 2),
        }
        if cat is not None:
            d["part_names"] = {s: cat.get(p).name for s, p in self.design.parts.items()}
        if self.drive is not None:
            d["drive"] = self.drive
        return d


# ----------------------------------------------------------------------------- helpers
def _mode(r: Result) -> str:
    return r.mode.value if hasattr(r.mode, "value") else str(r.mode)


def _summary(r: Result) -> dict:
    s = r.summary()
    s["distance_m"] = round(r.distance_m, 1)
    return {k: v for k, v in s.items() if k not in ("design_hash",)}


def _trace(r: Result, n: int = TRACE_POINTS) -> list[list[float]]:
    tr = np.asarray(r.soc_trace)
    if len(tr) > n:
        tr = tr[np.unique(np.linspace(0, len(tr) - 1, n).round().astype(int))]
    return [[round(float(x), 1), round(float(t), 2), round(float(s), 3)] for t, x, s in tr]


def healthy(r: Result, d: Design, cat: Catalog) -> bool:
    """Success with a healthy stability margin and (for rechargeable batteries) energy margin."""
    if r.mode != FailureMode.SUCCESS or r.stability_margin_deg < GOOD_TIP_DEG:
        return False
    return r.energy_margin >= GOOD_ENERGY or not cat.get(d.parts["battery"]).rechargeable


def diagnose_any(d: Design, r: Result, cat: Catalog, mission: Mission) -> Diagnosis | None:
    """`fixing.diagnose`, extended with suspects for the Phase 9 hazards."""
    mode = _mode(r)
    if mode == "SUCCESS":
        return None
    if mode in SUSPECTS:
        return diagnose(d, r, cat, mission)
    where = f" at {r.fail_x_m:.0f} m ({r.progress:.0%} of route)" if r.fail_x_m is not None else ""
    ev = [f"failed with {mode}{where}"]
    parts = resolve(cat, d.parts)
    if mode == "OVERHEAT":
        ev.append(f"avionics rated to {parts['avionics'].max_temp_c:.0f} °C")
    elif mode == "RADIATION_DOSE":
        ev.append(f"avionics tolerate {parts['avionics'].radiation_tolerance_krad:.0f} krad")
    elif mode == "COMMS_LOSS":
        ev.append(f"comms {parts['comms'].data_rate_kbps:.1f} kbps")
    return Diagnosis(mode, list(EXTRA_SUSPECTS.get(mode, ["motor", "power"])), ev, r.fail_x_m)


def _part_change(cat: Catalog, slot: str, old: str, new: str) -> dict:
    return {
        "kind": "part",
        "slot": slot,
        "old": old,
        "new": new,
        "old_name": cat.get(old).name,
        "new_name": cat.get(new).name,
    }


def change_label(ch: dict) -> str:
    """'battery: A → B' or 'drive_speed_frac: 0.8 → 0.9'."""
    if ch["kind"] == "part":
        return f"{ch['slot']}: {ch['old_name']} → {ch['new_name']}"
    return f"{ch['name']}: {ch['old']:g} → {ch['new']:g}"


def _ok(d: Design, cat: Catalog, mission: Mission) -> bool:
    return is_compatible(resolve(cat, d.parts), mission, d.array_tilt_deg)


def single_swaps(d: Design, cat: Catalog, mission: Mission, slots: Sequence[str] = SLOTS, knobs: bool = True):
    """Every compatible design one part swap (or one knob step) away from `d`."""
    out: list[tuple[Design, dict]] = []
    for s in slots:
        for pid in cat.slot_ids(s):
            if pid == d.parts[s]:
                continue
            nd = d.with_part(s, pid)
            if _ok(nd, cat, mission):
                out.append((nd, _part_change(cat, s, d.parts[s], pid)))
    if knobs:
        steps = {"array_tilt_deg": 5.0, "drive_speed_frac": 0.1}
        for k in KNOBS:
            v = getattr(d, k.name)
            for dv in (-steps[k.name], steps[k.name]):
                nv = round(min(max(v + dv, k.lo), k.hi), 6)
                if abs(nv - v) < 1e-9:
                    continue
                nd = d.with_knobs(**{k.name: nv})
                if _ok(nd, cat, mission):
                    out.append((nd, {"kind": "knob", "name": k.name, "old": round(v, 3), "new": round(nv, 3)}))
    return out


def _extra_rule(d: Design, dg: Diagnosis, cat: Catalog, mission: Mission, k: int, exclude: set[str]):
    """Rule-based swaps for the hazards `fixing.propose_repairs` has no metric for."""
    m0 = total_mass(resolve(cat, d.parts))
    out = []
    for prio, slot in enumerate(dg.subsystems):
        f = _EXTRA_METRIC.get((dg.mode, slot))
        if f is None:
            continue
        base = f(cat.get(d.parts[slot]))
        for pid in cat.slot_ids(slot):
            nd = d.with_part(slot, pid)
            if pid == d.parts[slot] or nd.hash in exclude or f(cat.get(pid)) <= base or not _ok(nd, cat, mission):
                continue
            gain = min((f(cat.get(pid)) - base) / (abs(base) + 1e-9), 2.0)
            cost = max(total_mass(resolve(cat, nd.parts)) - m0, 0.0) / mission.mass_cap_kg
            out.append((cost - gain + 0.05 * prio, nd, slot, pid))
    out.sort(key=lambda t: t[0])
    return out[:k]


# ----------------------------------------------------------------------------- the loop
class _Predictor:
    """Surrogate predictions with conformal intervals and P(success). A Mondrian calibrator
    (one quantile per mission) gets the mission id as each row's group."""

    def __init__(self, ens, cat: Catalog, mission: Mission):
        from rover_sim.catalog.design import DesignEncoder

        self.ens, self.enc, self.mission = ens, DesignEncoder(cat), mission
        self.succ = list(FailureMode).index(FailureMode.SUCCESS)

    def __call__(self, designs: list[Design]) -> list[dict]:
        from rover_sim.ml.dataset import encode_inputs

        if not designs:
            return []
        cal = getattr(self.ens, "calibrator", None)
        mondrian = cal is not None and getattr(getattr(cal, "conformal", None), "group_scores", None)
        groups = [self.mission.id] * len(designs) if mondrian else None
        p = self.ens.predict(encode_inputs(designs, self.enc, self.mission), groups=groups)
        lo, hi = p.interval(ALPHA)
        return [
            {
                "mean": round(float(p.score_mean[i]), 4),
                "lo": round(float(lo[i]), 4),
                "hi": round(float(hi[i]), 4),
                "p_success": round(float(p.mode_probs[i, self.succ]), 3),
                "calibrated": p.calibrator is not None,
            }
            for i in range(len(designs))
        ]


def _generated(models: StudioModels, mission: Mission, cat: Catalog, seed: int) -> list[Design]:
    """Designs the CVAE latent search proposes for this mission (cheap settings)."""
    from rover_sim.ml import generative as G

    guide = G.SurrogateGuidance(models.ensemble, cat, alpha=ALPHA)
    r = G.latent_search(
        models.generator, mission, guide, 6, cat, pop=64, iters=4, restarts=2, seed=seed, verify_seeds=(seed,)
    )
    return list(r.designs)


def _rationale(
    phase: str, dg: Diagnosis | None, prev: Result, chosen: Candidate, n_pool: int, r: Result, dm: float
) -> str:
    parts = []
    if dg is not None:
        parts.append(dg.evidence[0][0].upper() + dg.evidence[0][1:] + ".")
        if len(dg.evidence) > 1:
            parts.append(dg.evidence[1][0].upper() + dg.evidence[1][1:] + ".")
        parts.append(f"Suspects: {', '.join(dg.subsystems)}.")
    else:
        parts.append(
            f"Succeeds (score {prev.score:.3f}, min charge {prev.energy_margin:.0%}, tip margin "
            f"{prev.stability_margin_deg:.0f}°); looking for a better score."
        )
    who = {
        "repair": "The rule-based repair picked",
        "surrogate": f"The surrogate ranked {n_pool} single changes and put first",
        "generative": "The generator's latent search suggested",
    }[chosen.proposers[0]]
    parts.append(f"{who} {change_label(chosen.change)}.")
    if chosen.pred:
        p = chosen.pred
        parts.append(
            f"Predicted score {p['mean']:.2f} (90% interval {p['lo']:.2f}–{p['hi']:.2f}, P(success) {p['p_success']:.0%})."
        )
    out = (
        "finished the route"
        if r.mode == FailureMode.SUCCESS
        else f"{_mode(r)} at {r.fail_x_m:.0f} m"
        if r.fail_x_m is not None
        else _mode(r)
    )
    parts.append(
        f"Simulator: {out}, score {prev.score:.3f} → {r.score:.3f}"
        + (f", mass {dm:+.1f} kg." if abs(dm) >= 0.05 else ".")
    )
    return " ".join(parts)


def iter_steps(
    mission: Mission,
    start: Design,
    cat: Catalog,
    steps: int = 10,
    seed: int = 0,
    proposer: str | Sequence[str] = "auto",
    models: StudioModels | None = None,
    terrain: Terrain | None = None,
    improve_steps: int = 4,
) -> Iterator[IterationStep]:
    """Yield the starting design and then one accepted change per step (see module docstring).

    proposer: "auto" (every proposer the models support), one name, or a list of names.
    steps: maximum accepted changes. improve_steps: maximum changes once the design is healthy."""
    models = models or StudioModels()
    use = list(models.available) if proposer == "auto" else [proposer] if isinstance(proposer, str) else list(proposer)
    use = [p for p in use if p in models.available] or ["repair"]
    terrain = terrain or generate_terrain(mission.terrain, seed)
    pred = _Predictor(models.ensemble, cat, mission) if models.ensemble is not None else None
    gen_pool: list[Design] | None = None

    cur = start
    cur_r = simulate(cur, mission, cat, seed=seed, terrain=terrain)
    cur_m = total_mass(resolve(cat, cur.parts))
    yield IterationStep(
        0,
        "start",
        cur,
        None,
        None,
        None,
        pred([cur])[0] if pred else None,
        _summary(cur_r),
        _trace(cur_r),
        [],
        f"Starting design: {'finishes' if cur_r.mode == FailureMode.SUCCESS else _mode(cur_r)}"
        + (f" at {cur_r.fail_x_m:.0f} m ({cur_r.progress:.0%} of the route)" if cur_r.fail_x_m is not None else "")
        + f", score {cur_r.score:.3f}.",
        cur_m,
    )
    tried: set[str] = {cur.hash}
    improved = 0
    i = 0
    rejected: list[dict] = []  # earlier rounds of this step whose picks were all worse
    for _ in range(3 * steps):
        if i >= steps:
            return
        phase = "improve" if healthy(cur_r, cur, cat) or cur_r.mode == FailureMode.SUCCESS else "repair"
        if phase == "improve" and improved >= improve_steps:
            return
        dg = diagnose_any(cur, cur_r, cat, mission)
        cands: dict[str, Candidate] = {}

        def add(d: Design, ch: dict, who: str, key: float = 0.0, _c: dict = cands) -> None:
            if d.hash in tried:
                return
            if d.hash in _c:
                if who not in _c[d.hash].proposers:
                    _c[d.hash].proposers.append(who)
            else:
                _c[d.hash] = Candidate(d, ch, [who], key)

        # repair proposer: rule-based swaps in the suspect slots
        if "repair" in use and dg is not None:
            if dg.mode in SUSPECTS:
                for rp in propose_repairs(cur, dg, cat, mission, k=2, exclude=tried):
                    add(rp.design, _part_change(cat, rp.slot, rp.old, rp.new), "repair", rp.rank_key)
            else:
                for key, nd, slot, pid in _extra_rule(cur, dg, cat, mission, 2, tried):
                    add(nd, _part_change(cat, slot, cur.parts[slot], pid), "repair", key)
        rule = list(cands.values())
        # surrogate proposer: rank every single change
        pool = [(d, ch) for d, ch in single_swaps(cur, cat, mission) if d.hash not in tried]
        n_pool = len(pool)
        sur, genc = [], []
        if pred is not None:
            preds = pred([d for d, _ in pool])
            order = np.argsort([-p["lo"] - 1e-3 * p["mean"] for p in preds], kind="stable")
            if "surrogate" in use:
                for j in order[:2]:
                    add(pool[j][0], pool[j][1], "surrogate")
                    sur.append(cands.get(pool[j][0].hash))
            # generative proposer: parts transplanted from CVAE designs
            if "generative" in use:
                if gen_pool is None:
                    gen_pool = _generated(models, mission, cat, seed)
                by_hash = {d.hash: (d, ch, p) for (d, ch), p in zip(pool, preds)}
                trans = []
                for g in gen_pool:
                    for s in SLOTS:
                        if g.parts[s] != cur.parts[s]:
                            h = cur.with_part(s, g.parts[s]).hash
                            if h in by_hash:
                                trans.append(by_hash[h])
                trans.sort(key=lambda t: -t[2]["lo"])
                for d, ch, _ in trans[:1]:
                    add(d, ch, "generative")
                    genc.append(cands.get(d.hash))
        if not cands:
            return
        cl = list(cands.values())
        if pred is not None:
            for c, p in zip(cl, pred([c.design for c in cl])):
                c.pred = p
        # verify: the top candidates by prediction (or rule order), simulated as one batch
        if pred is not None:
            cl.sort(key=lambda c: -c.pred["lo"])
        else:
            cl.sort(key=lambda c: c.rule_key)
        # keep at least one candidate from each proposer that offered any
        picks: list[Candidate] = []
        for group in (rule[:1], sur[:1], genc[:1], cl):
            for c in group:
                if c is not None and c not in picks and len(picks) < VERIFY_K:
                    picks.append(c)
        res = simulate_batch([c.design for c in picks], mission, cat, seed=seed, terrain=terrain)
        for c, r in zip(picks, res):
            c.sim = {"mode": _mode(r), "score": round(r.score, 4), "distance_m": round(r.distance_m, 1)}
            tried.add(c.design.hash)
        best_j = int(np.argmax([r.score for r in res]))
        best, best_r = picks[best_j], res[best_j]
        ok = best_r.score > cur_r.score + MIN_GAIN
        if phase == "improve":
            ok = ok and best_r.mode == FailureMode.SUCCESS
        if not ok:
            if phase == "improve" and len(rejected) >= VERIFY_K:
                return  # two rounds without a verified gain: stop improving
            rejected += [
                {
                    "change": c.change,
                    "label": change_label(c.change),
                    "proposers": c.proposers,
                    "pred": c.pred,
                    "sim": c.sim,
                }
                for c in picks
            ]
            continue  # every pick was worse: they are excluded now, try the next ones
        m_new = total_mass(resolve(cat, best.design.parts))
        i += 1
        considered = rejected + [
            {
                "change": c.change,
                "label": change_label(c.change),
                "proposers": c.proposers,
                "pred": c.pred,
                "sim": c.sim,
            }
            for c in picks
        ]
        step = IterationStep(
            i,
            phase,
            best.design,
            best.change,
            best.proposers[0],
            None if dg is None else {"mode": dg.mode, "subsystems": dg.subsystems, "evidence": dg.evidence},
            best.pred,
            _summary(best_r),
            _trace(best_r),
            considered,
            _rationale(phase, dg, cur_r, best, n_pool, best_r, m_new - cur_m),
            m_new,
        )
        rejected = []
        yield step
        if phase == "improve":
            improved += 1
        cur, cur_r, cur_m = best.design, best_r, m_new


def iterate_design(
    mission: Mission,
    start_design: Design,
    cat: Catalog,
    steps: int = 10,
    seed: int = 0,
    proposer: str | Sequence[str] = "auto",
    models: StudioModels | None = None,
    terrain: Terrain | None = None,
    improve_steps: int = 4,
) -> list[IterationStep]:
    """All steps of `iter_steps` as a list."""
    return list(iter_steps(mission, start_design, cat, steps, seed, proposer, models, terrain, improve_steps))


# ----------------------------------------------------------------------------- start designs
SCENARIOS = {
    "crippled": "Perseverance with Sojourner's primary battery and small wheels",
    "random": "A random compatible design that fails this mission",
}


CRIPPLE_EXTRA = (("wheel", "wheel_sojourner"), ("motor", "motor_sojourner"), ("heater", "heater_sojourner"))


def crippled_start(cat: Catalog, mission: Mission) -> Design:
    """Perseverance with Sojourner's battery, plus Sojourner's wheels, motors and heater where
    the result is still a compatible design (several faults to fix, one at a time)."""
    d = crippled_perseverance(cat)
    for slot, pid in CRIPPLE_EXTRA:
        w = d.with_part(slot, pid)
        if pid in cat.slot_ids(slot) and _ok(w, cat, mission):
            d = w
    return d


def random_failing_start(cat: Catalog, mission: Mission, seed: int = 0, terrain: Terrain | None = None) -> Design:
    """A seeded random compatible design that fails early, preferring a mobility failure."""
    from rover_sim.ml.dataset import sample_valid_designs

    ds = sample_valid_designs(cat, mission, 64, np.random.default_rng([seed, 0x57D]))
    rs = simulate_batch(ds, mission, cat, seed=seed, terrain=terrain)
    fails = [(d, r) for d, r in zip(ds, rs) if r.mode != FailureMode.SUCCESS and r.progress < 0.7]
    mobile = [t for t in fails if _mode(t[1]) in ("ROCK_BLOCK", "SLOPE_STALL", "TIP_OVER")]
    pick = (mobile or fails or list(zip(ds, rs)))[0]
    return pick[0]


def start_design(
    scenario: str, cat: Catalog, mission: Mission, seed: int = 0, terrain: Terrain | None = None
) -> Design:
    """Starting design for a named scenario (see `SCENARIOS`)."""
    if scenario == "crippled":
        return crippled_start(cat, mission)
    if scenario == "random":
        return random_failing_start(cat, mission, seed, terrain)
    if scenario in ("perseverance", "curiosity", "mer", "sojourner"):
        return from_rover(cat, scenario)
    raise ValueError(f"unknown scenario {scenario!r}; one of {sorted(SCENARIOS)}")


__all__ = [
    "IterationStep",
    "StudioModels",
    "load_models",
    "iter_steps",
    "iterate_design",
    "start_design",
    "single_swaps",
    "diagnose_any",
    "change_label",
    "SCENARIOS",
    "PROPOSERS",
]
