"""Multi-fidelity design loop: fast simulator screens, surrogate ranks, MuJoCo verifies.

Fidelity tiers
    fast simulator  (simulator.py)   ~1e-4 s/design, whole mission, terramechanics + energy + thermal
    surrogate       (surrogate.py)   ~1e-6 s/design, learned from fast-sim results
    MuJoCo drive    (mujoco_rover)   ~5-30 s/design-section, rigid-body dynamics of the CAD assembly

The loop for one mission and seed:

1. Screen: simulate `n_screen` random valid designs in the fast simulator, fit the
   surrogate ensemble, run the GA on it, and fast-simulate the GA's top candidates.
2. Rank by fast-sim score. The **fast-only baseline** stops here: its picks are the
   top `k` by fast-sim score.
3. Verify: drive the top designs in MuJoCo over the route's steepest window, in rank
   order, until `k` have passed or `verify_budget` drives are spent. Each verdict
   updates `FidelityCorrection`, a small logistic model of P(MuJoCo pass | physics
   features); later candidates are re-ranked by fast score x P(pass), so a failure
   pushes similar designs down the queue before any MuJoCo time is spent on them.
4. The **multi-fidelity picks** are the top `k` verified passes.

Evaluation is held out: every pick (baseline and multi-fidelity) drives the hardest
section of *other* terrain seeds of the same mission in MuJoCo. A pick is robust if
it passes all of them.

`fast_section` gives the fast simulator's verdict on one stretch of route so the two
tiers can be compared like for like (scripts/physics/validate_physics.py).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from rover_sim.catalog.design import Design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import Catalog
from rover_sim.sim.terrain import Terrain

_FAST_MODE = {1: "pass"}  # filled lazily from simulator codes


def _code_names() -> dict[int, str]:
    from rover_sim.sim.simulator import _CODE, FailureMode

    return {
        _CODE[FailureMode.SLOPE_STALL]: "stall",
        _CODE[FailureMode.ROCK_BLOCK]: "rock",
        _CODE[FailureMode.TIP_OVER]: "tip",
    }


def section_segments(terrain: Terrain, start_m: float, section_m: float) -> np.ndarray:
    """Indices of the terrain segments overlapping ``[start_m, start_m + section_m)``."""
    seg = terrain.segment_m
    i0 = int(np.floor(start_m / seg))
    i1 = int(np.ceil((start_m + section_m) / seg))
    return np.arange(max(i0, 0), min(i1, terrain.n_segments))


def fast_section(
    designs: list[Design], cat: Catalog, mission: Mission, terrain: Terrain, start_m: float, section_m: float
) -> list[dict]:
    """Fast-simulator verdict on [start_m, start_m + section_m] of the route.

    outcome: first fatal hazard in the section (stall | rock | tip) else pass.
    energy_j_per_m: tractive electrical energy per metre of ground (idle draw excluded),
    the quantity MuJoCo's actuator work / DRIVE_EFFICIENCY measures.
    """
    from rover_sim.sim.physics import IDLE_MOTOR_FRACTION, design_params, drive_segments
    from rover_sim.sim.simulator import segment_hazards

    p = design_params(designs, cat, mission)
    hz = segment_hazards(p, terrain, mission)
    dt = drive_segments(p, terrain.slope_deg, terrain.slip, mission, terrain.soft)
    segs = section_segments(terrain, start_m, section_m)
    names = _code_names()
    idle = p.n_wheels * IDLE_MOTOR_FRACTION * p.motor_power
    out = []
    for i in range(len(designs)):
        fatal = hz.fatal[i, segs]
        bad = np.nonzero(fatal)[0]
        outcome = names.get(int(fatal[bad[0]]), "fail") if len(bad) else "pass"
        v = dt.v_mps[i, segs]
        with np.errstate(divide="ignore", invalid="ignore"):
            jpm = np.where(v > 0, (dt.power_w[i, segs] - idle[i]) / v, np.nan)
        out.append(
            {
                "design_hash": designs[i].hash,
                "outcome": outcome,
                "energy_j_per_m": float(np.nanmean(jpm)) if np.isfinite(jpm).any() else float("nan"),
                "min_tip_margin_deg": float(hz.tip_margin[i, segs].min()),
            }
        )
    return out


# ----------------------------------------------------------------------------- correction model


def hf_features(
    designs: list[Design], cat: Catalog, mission: Mission, terrain: Terrain, segs: np.ndarray
) -> np.ndarray:
    """Physics features that decide a hard section: longitudinal traction, torque, rock,
    tip and combined friction-cone margins on that section (dimensionless; > 0 = margin left)."""
    from rover_sim.sim.physics import design_params, rock_limit_m, tip_margin_deg

    p = design_params(designs, cat, mission)
    slope = np.radians(np.maximum(terrain.slope_deg[segs].max(initial=0.0), 0.0))
    slip = float(terrain.slip[segs].mean()) if len(segs) else 0.0
    need = np.sin(slope) + p.crr * np.cos(slope)
    traction = p.grip * (1 - slip) * np.cos(slope) - need
    torque = 1 - need * p.weight_n * p.wheel_r / p.n_wheels / p.stall_torque
    rock = terrain.max_rock_per_segment()[segs].max(initial=0.0)
    rock_m = rock_limit_m(p, mission) - rock
    tip = (
        tip_margin_deg(
            p, terrain.side_slope_deg[segs], terrain.slope_deg[segs], terrain.max_rock_per_segment()[segs]
        ).min(axis=1)
        / 20.0
    )
    # friction cone: the grade pull and the side-slope pull share one Coulomb budget, which the
    # fast simulator's longitudinal-only traction check ignores
    phi = np.radians(np.abs(terrain.side_slope_deg[segs]).max(initial=0.0))
    cone = p.grip * (1 - slip) * np.cos(slope) * np.cos(phi) - np.hypot(need, np.sin(phi))
    return np.c_[traction, torque, rock_m / np.maximum(p.wheel_d, 1e-6), tip, cone]


@dataclass
class FidelityCorrection:
    """Logistic P(MuJoCo pass | features), L2-regularised, fitted by Newton steps.

    Neutral (P = 1) until it has seen at least one failure: with no evidence that the
    fast simulator is wrong, its ranking stands."""

    l2: float = 1.0
    X: list = field(default_factory=list)
    y: list = field(default_factory=list)
    w: np.ndarray | None = None
    mu: np.ndarray | None = None
    sd: np.ndarray | None = None

    def update(self, X: np.ndarray, passed: np.ndarray) -> None:
        """Add MuJoCo pass/fail labels for designs and refit the correction."""
        self.X += [np.asarray(x, float) for x in np.atleast_2d(X)]
        self.y += [float(v) for v in np.atleast_1d(passed)]
        y = np.array(self.y)
        if y.min() == 1.0:
            self.w = None
            return
        A = np.array(self.X)
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-6
        Z = np.c_[np.ones(len(A)), (A - self.mu) / self.sd]
        w = np.zeros(Z.shape[1])
        reg = self.l2 * np.eye(len(w))
        reg[0, 0] = 1e-6
        for _ in range(50):
            pr = 1 / (1 + np.exp(-Z @ w))
            g = Z.T @ (pr - y) + reg @ w
            H = (Z * (pr * (1 - pr))[:, None]).T @ Z + reg
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w = w

    def p_pass(self, X: np.ndarray) -> np.ndarray:
        """Predicted probability each design passes MuJoCo (1 until a failure has been seen)."""
        X = np.atleast_2d(np.asarray(X, float))
        if self.w is None:
            return np.ones(len(X))
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        return 1 / (1 + np.exp(-Z @ self.w))


def select_robust(designs: list[Design], fast_scores: np.ndarray, verdicts: dict[str, bool], k: int) -> list[Design]:
    """Top-k by fast score among designs MuJoCo passed (unverified and failed are skipped)."""
    order = np.argsort(-np.asarray(fast_scores), kind="stable")
    return [designs[i] for i in order if verdicts.get(designs[i].hash) is True][:k]


# ----------------------------------------------------------------------------- the loop


@dataclass
class LoopConfig:
    """Budgets for one multi-fidelity loop: screening size, GA settings, picks and MuJoCo drives."""

    n_screen: int = 300
    ga_pop: int = 64
    ga_generations: int = 20
    n_candidates: int = 40  # GA designs fast-simulated after the surrogate ranks them
    k: int = 3  # designs picked
    verify_budget: int = 8  # MuJoCo drives allowed in the verify phase
    section_m: float = 12.0
    window: str = "slope"  # mujoco_rover.hardest_start kind; slope+side-slope windows are where the tiers disagree
    holdout_seeds: tuple[int, ...] = (101, 202)
    surrogate_members: int = 3
    surrogate_epochs: int = 80


def screen(cat: Catalog, mission: Mission, seed: int, cfg: LoopConfig) -> tuple[list[Design], np.ndarray, dict]:
    """Fast sim + surrogate + GA. Returns unique designs and their fast-sim scores."""
    from rover_sim.catalog.design import DesignEncoder, dedupe
    from rover_sim.ml.dataset import encode_inputs, generate_dataset
    from rover_sim.ml.surrogate import Ensemble, SurrogateConfig
    from rover_sim.search.genetic import GAConfig, GeneticSearch
    from rover_sim.sim.simulator import simulate_batch

    t0 = time.perf_counter()
    enc = DesignEncoder(cat)
    data = generate_dataset(cat, mission, cfg.n_screen, seed=seed, terrain_seed=seed)
    ens = Ensemble.fit(
        data, SurrogateConfig(members=cfg.surrogate_members, epochs=cfg.surrogate_epochs, hidden=96, seed=seed)
    )

    def fit(ds: list[Design]) -> np.ndarray:
        return ens.predict(encode_inputs(ds, enc, mission)).score_mean

    elites = [data.designs[i] for i in np.argsort(-data.score, kind="stable")[:8]]
    hist = GeneticSearch(
        cat, mission, fit, GAConfig(pop=cfg.ga_pop, generations=cfg.ga_generations, seed=seed), initial=elites
    ).run()
    pool = dedupe([d for pop in hist.populations for d in pop])
    pool = [d for d in pool if d.hash not in set(data.hashes)]
    pf = fit(pool)
    cands = [pool[i] for i in np.argsort(-pf, kind="stable")[: cfg.n_candidates]]
    res = simulate_batch(cands, mission, cat, seed=seed)
    designs = list(data.designs) + cands
    scores = np.concatenate([data.score, [r.score for r in res]])
    return designs, scores, {"screen_s": time.perf_counter() - t0, "fast_sims": len(designs)}


def _drive(
    d: Design, cat: Catalog, mission: Mission, terrain: Terrain, cfg: LoopConfig, seed: int, cache: dict
) -> dict:
    from rover_sim.fidelity.mujoco_rover import drive_route, hardest_start

    key = (d.hash, int(terrain.seed))
    if key not in cache:
        st = hardest_start(terrain, cfg.section_m, cfg.window)
        r = drive_route(d, cat, mission, terrain, cfg.section_m, seed=seed, start_m=st)
        cache[key] = {
            "outcome": r.outcome,
            "passed": r.outcome == "pass",
            "distance_m": r.distance_m,
            "wall_s": r.wall_s,
            "max_roll_deg": r.max_roll_deg,
            "max_pitch_deg": r.max_pitch_deg,
            "energy_j_per_m": r.energy_j_per_m,
        }
    return cache[key]


def run_loop(cat: Catalog, mission: Mission, seed: int, cfg: LoopConfig = LoopConfig(), log=print) -> dict:
    """Baseline (fast-only) vs multi-fidelity picks for one mission and seed."""
    from rover_sim.sim.simulator import simulate_batch
    from rover_sim.sim.terrain import generate_terrain

    designs, scores, meta = screen(cat, mission, seed, cfg)
    terrain = generate_terrain(mission.terrain, seed)
    order = np.argsort(-scores, kind="stable")
    baseline = [designs[i] for i in order[: cfg.k]]
    cache: dict = {}

    # ---- verify phase (multi-fidelity)
    from rover_sim.fidelity.mujoco_rover import hardest_start

    t0 = time.perf_counter()
    st = hardest_start(terrain, cfg.section_m, cfg.window)
    segs = section_segments(terrain, st, cfg.section_m)
    corr = FidelityCorrection()
    verdicts: dict[str, bool] = {}
    queue = [designs[i] for i in order[: max(4 * cfg.verify_budget, cfg.k)]]
    qscore = scores[order[: len(queue)]]
    feats = hf_features(queue, cat, mission, terrain, segs)
    log_rows = []
    while len(verdicts) < cfg.verify_budget and sum(verdicts.values()) < cfg.k:
        pr = corr.p_pass(feats)
        rank = qscore * pr
        rank[[i for i, d in enumerate(queue) if d.hash in verdicts]] = -np.inf
        i = int(np.argmax(rank))
        if not np.isfinite(rank[i]):
            break
        r = _drive(queue[i], cat, mission, terrain, cfg, seed, cache)
        verdicts[queue[i].hash] = r["passed"]
        corr.update(feats[i : i + 1], np.array([r["passed"]]))
        log_rows.append(
            {"hash": queue[i].hash, "fast_rank": i, "fast_score": float(qscore[i]), "p_pass_before": float(pr[i]), **r}
        )
        log(
            f"    verify #{len(verdicts)} rank {i} score {qscore[i]:.3f} p={pr[i]:.2f} -> {r['outcome']} ({r['wall_s']:.1f} s)"
        )
    mf = select_robust(queue, qscore, verdicts, cfg.k)
    verify_s = time.perf_counter() - t0

    # ---- held-out evaluation
    picks = {d.hash: d for d in baseline + mf}
    held = {}
    for hs in cfg.holdout_seeds:
        ht = generate_terrain(mission.terrain, hs)
        for h, d in picks.items():
            held.setdefault(h, {})[hs] = _drive(d, cat, mission, ht, cfg, hs, cache)["passed"]
    fast_held = {}
    for hs in cfg.holdout_seeds:
        res = simulate_batch(list(picks.values()), mission, cat, seed=hs)
        for d, r in zip(picks.values(), res):
            fast_held.setdefault(d.hash, []).append(r.score)
    base_verify = {d.hash: _drive(d, cat, mission, terrain, cfg, seed, cache)["passed"] for d in baseline}

    def summary(ps: list[Design]) -> dict:
        if not ps:
            return {"n": 0}
        sc = {d.hash: float(scores[[x.hash for x in designs].index(d.hash)]) for d in ps}
        return {
            "n": len(ps),
            "hashes": [d.hash for d in ps],
            "fast_score_mean": float(np.mean(list(sc.values()))),
            "heldout_mujoco_pass_rate": float(np.mean([v for d in ps for v in held[d.hash].values()])),
            "robust_fraction": float(np.mean([all(held[d.hash].values()) for d in ps])),
            "heldout_fast_score_mean": float(np.mean([s for d in ps for s in fast_held[d.hash]])),
        }

    out = {
        "mission": mission.id,
        "seed": seed,
        "section_start_m": st,
        "fast_sims": meta["fast_sims"],
        "screen_s": round(meta["screen_s"], 2),
        "verify_drives": len(verdicts),
        "verify_s": round(verify_s, 2),
        "verify_log": log_rows,
        "baseline_fail_in_mujoco": int(sum(not v for v in base_verify.values())),
        "baseline": summary(baseline),
        "multifidelity": summary(mf),
        "correction_learned": corr.w is not None,
    }
    return out


__all__ = [
    "fast_section",
    "section_segments",
    "hf_features",
    "FidelityCorrection",
    "select_robust",
    "LoopConfig",
    "screen",
    "run_loop",
]
