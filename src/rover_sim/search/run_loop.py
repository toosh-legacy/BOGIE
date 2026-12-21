"""Mission runs: a random design, then up to ten rounds of surrogate vs critic part swaps.

This is the loop the web app's Mission view runs (`rover-sim serve`, `POST /api/runs`):

    iteration 0   a seeded random valid design (`ml.dataset.sample_valid_designs`).
    iteration i   two proposals for ONE change to the current design:
                    surrogate  the single swap or knob step with the highest 90 % conformal
                               lower bound under the surrogate ensemble (`iterate.single_swaps`,
                               same ranking as the Design Studio);
                    critic     diagnosis-driven: `iterate.diagnose_any` names suspect slots and
                               `fixing.propose_repairs` (or the Phase 9 hazard rules) picks the
                               swap that raises the diagnosed quantity for the least added mass.
                               An LLM critic (`search.llm`, opt-in, off by default) may suggest
                               instead; its swaps are checked like any other. On a design that
                               already succeeds, the critic shores up the weakest margin (charge,
                               tip) or, with healthy margins, sheds mass from the heaviest slot.
                  Both are simulated with the fast simulator on `n_seeds` terrain seeds
                  (robustness: score = mean over seeds, success = every seed finishes). The
                  better proposal "wins" the round; it is kept only if it beats the current
                  design by MIN_GAIN (and, once the design is robust, stays robust).

Stop rule (`stop_reason`):
    converged       the current design finishes on every seed and neither proposer's change
                    improved it this round: the loop's local optimum for these proposers;
    max_iterations  `max_iter` rounds done (at most 10);
    no_proposals    neither proposer has an untried compatible change left.

Nothing is kept on prediction alone, and both proposals are always simulated, so each round is
a head-to-head comparison: which proposer's swap did the simulator prefer. MuJoCo drives for
the animations are recorded separately (`viz.studio.stream_run`); they do not affect decisions.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from rover_sim.catalog.compat import resolve, total_mass
from rover_sim.catalog.design import Design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import Catalog
from rover_sim.search.fixing import SUSPECTS, Diagnosis, propose_repairs
from rover_sim.search.iterate import (
    GOOD_ENERGY,
    GOOD_TIP_DEG,
    MIN_GAIN,
    StudioModels,
    _extra_rule,
    _ok,
    _part_change,
    _Predictor,
    _trace,
    change_label,
    diagnose_any,
    single_swaps,
)
from rover_sim.sim.simulator import FailureMode, Result, simulate_batch
from rover_sim.sim.terrain import Terrain, generate_terrain
from rover_sim.sim.terrain_classes import classes_at

MAX_ITER = 10
N_SEEDS = 3
ROLES = ("start", "surrogate", "critic")
STOP_REASONS = {
    "converged": "Finishes on every seed and neither proposer improved it",
    "max_iterations": "Iteration limit reached",
    "no_proposals": "No untried compatible change left",
}
START_STREAM = 0xB061E  # rng stream for the random starting design

Predict = Callable[[list[Design]], list[dict]]


@dataclass
class Evaluation:
    """A design simulated on every robustness seed."""

    results: list[Result]
    terrains: list[Terrain]

    @property
    def score(self) -> float:
        """Mean score over seeds."""
        return float(np.mean([r.score for r in self.results]))

    @property
    def robust(self) -> bool:
        """Finishes on every seed."""
        return all(r.mode == FailureMode.SUCCESS for r in self.results)

    @property
    def worst(self) -> Result:
        """The lowest-scoring seed's result (a failing one when any seed fails)."""
        fails = [r for r in self.results if r.mode != FailureMode.SUCCESS]
        return min(fails or self.results, key=lambda r: r.score)

    def summary(self, mission: Mission) -> dict:
        """JSON-ready result: mean score, worst-case mode, margins, where it failed."""
        w = self.worst
        t = self.terrains[self.results.index(w)]
        fail_x = None if w.mode == FailureMode.SUCCESS else w.fail_x_m
        return {
            "score": round(self.score, 4),
            "mode": w.mode.value,
            "robust_success": self.robust,
            "n_success": sum(r.mode == FailureMode.SUCCESS for r in self.results),
            "distance_m": round(w.distance_m, 1),
            "progress": round(w.progress, 4),
            "energy_margin": round(min(r.energy_margin for r in self.results), 4),
            "stability_margin_deg": round(min(r.stability_margin_deg for r in self.results), 2),
            "fail_x_m": None if fail_x is None else round(fail_x, 1),
            "fail_seg": None if fail_x is None else int(fail_x // t.segment_m),
            "fail_seed": None if fail_x is None else t.seed,
            "fail_terrain": classes_at(mission, t, fail_x),
            "per_seed": [
                {
                    "seed": tt.seed,
                    "mode": r.mode.value,
                    "score": round(r.score, 4),
                    "distance_m": round(r.distance_m, 1),
                }
                for r, tt in zip(self.results, self.terrains)
            ],
        }


def evaluate(
    designs: Sequence[Design], mission: Mission, cat: Catalog, terrains: Sequence[Terrain]
) -> list[Evaluation]:
    """Simulate `designs` on each terrain (one vectorized batch per seed)."""
    per = [simulate_batch(list(designs), mission, cat, seed=t.seed, terrain=t) for t in terrains]
    return [Evaluation([per[k][j] for k in range(len(terrains))], list(terrains)) for j in range(len(designs))]


def random_start(cat: Catalog, mission: Mission, seed: int) -> Design:
    """The seeded random valid design every run starts from."""
    from rover_sim.ml.dataset import sample_valid_designs

    return sample_valid_designs(cat, mission, 1, np.random.default_rng([seed, START_STREAM]))[0]


def surrogate_pick(cur: Design, cat: Catalog, mission: Mission, predict: Predict | None, tried: set[str]):
    """(design, change, why) with the best conformal lower bound, or None."""
    if predict is None:
        return None
    pool = [(d, ch) for d, ch in single_swaps(cur, cat, mission) if d.hash not in tried]
    if not pool:
        return None
    preds = predict([d for d, _ in pool])
    j = int(np.argmax([p["lo"] + 1e-3 * p["mean"] for p in preds]))
    return pool[j][0], pool[j][1], f"Best 90% lower bound of {len(pool)} single changes"


def _improve_candidates(cur: Design, r: Result, cat: Catalog, mission: Mission, tried: set[str]):
    """Critic on a design that already finishes: weakest margin first, else shed mass."""
    parts = resolve(cat, cur.parts)
    if r.energy_margin < GOOD_ENERGY and parts["battery"].rechargeable:
        dg = Diagnosis("ENERGY_DEATH", SUSPECTS["ENERGY_DEATH"], [f"min charge {r.energy_margin:.0%}"])
    elif r.stability_margin_deg < GOOD_TIP_DEG:
        dg = Diagnosis("TIP_OVER", SUSPECTS["TIP_OVER"], [f"tip margin {r.stability_margin_deg:.0f}°"])
    else:
        dg = None
    if dg is not None:
        out = [
            (rp.design, _part_change(cat, rp.slot, rp.old, rp.new), f"Margin: {dg.evidence[0]}; raise {rp.slot}")
            for rp in propose_repairs(cur, dg, cat, mission, k=6, exclude=tried)
        ]
        if out:
            return out
    m0 = total_mass(parts)
    out = []
    for slot in sorted(cur.parts, key=lambda s: -parts[s].mass_kg):
        for pid in cat.slot_ids(slot):
            nd = cur.with_part(slot, pid)
            saved = parts[slot].mass_kg - cat.get(pid).mass_kg
            if saved <= 0 or nd.hash in tried or not _ok(nd, cat, mission):
                continue
            out.append((saved, nd, slot, pid))
        if len(out) >= 3:
            break
    out.sort(key=lambda t: -t[0])
    return [
        (
            nd,
            _part_change(cat, slot, cur.parts[slot], pid),
            f"Margins healthy: lighter {slot}, -{saved:.1f} kg of {m0:.0f} kg",
        )
        for saved, nd, slot, pid in out[:6]
    ]


def critic_pick(
    cur: Design, r: Result, cat: Catalog, mission: Mission, tried: set[str], avoid: str | None = None, llm=None
):
    """(design, change, why, source) from the diagnosis-driven critic, or None."""
    dg = diagnose_any(cur, r, cat, mission)
    skip = tried | ({avoid} if avoid else set())
    if dg is not None and llm is not None:
        from rover_sim.search.llm import critic_suggestions

        sugg, _ = critic_suggestions(llm, cur, r, dg, None, cat, mission)
        for s in sugg:
            if s.design.hash not in skip:
                ch = _part_change(cat, s.slot, cur.parts[s.slot], s.part)
                return s.design, ch, s.why or f"{dg.mode}: LLM suggestion", getattr(llm, "name", "llm")
    if dg is None:
        cands = _improve_candidates(cur, r, cat, mission, skip)
    elif dg.mode in SUSPECTS:
        cands = [
            (rp.design, _part_change(cat, rp.slot, rp.old, rp.new), f"{dg.evidence[0]}; {rp.why}")
            for rp in propose_repairs(cur, dg, cat, mission, k=6, exclude=skip)
        ]
    else:
        cands = [
            (nd, _part_change(cat, slot, cur.parts[slot], pid), f"{dg.evidence[0]}; raise {slot}")
            for _, nd, slot, pid in _extra_rule(cur, dg, cat, mission, 6, skip)
        ]
    for d, ch, why in cands:
        if d.hash not in skip:
            return d, ch, why, "rule"
    return None


def _entry(role: str, d: Design, ch, why: str, source: str, pred, ev: Evaluation, cat: Catalog, mission: Mission):
    return {
        "role": role,
        "source": source,
        "hash": d.hash,
        "design": {
            "parts": dict(d.parts),
            "array_tilt_deg": round(d.array_tilt_deg, 3),
            "drive_speed_frac": round(d.drive_speed_frac, 3),
        },
        "part_names": {s: cat.get(p).name for s, p in d.parts.items()},
        "change": ch,
        "label": change_label(ch) if ch else "Random start",
        "why": why,
        "pred": pred,
        "sim": ev.summary(mission),
        "mass_kg": round(total_mass(resolve(cat, d.parts)), 2),
        "trace": _trace(ev.worst),
        "won": False,
        "kept": False,
    }


def run_iterations(
    mission: Mission,
    cat: Catalog,
    seed: int = 0,
    max_iter: int = MAX_ITER,
    n_seeds: int = N_SEEDS,
    predict: Predict | None = None,
    models: StudioModels | None = None,
    llm=None,
    start: Design | None = None,
) -> Iterator[dict]:
    """Yield one record per iteration ({"idx", "entries", "winner", "kept", ...}), then a final
    {"done": True, "stop_reason", ...}. See the module docstring for the rules. Each iteration
    record also carries "_designs" ({role: Design}, not JSON): drop it before serializing.

    predict: surrogate predictions (defaults to the models' ensemble; None disables the
    surrogate proposer). llm: an optional `search.llm` proposer for the critic."""
    max_iter = max(0, min(int(max_iter), MAX_ITER))
    if predict is None and models is not None and models.ensemble is not None:
        predict = _Predictor(models.ensemble, cat, mission)
    terrains = [generate_terrain(mission.terrain, seed + k) for k in range(max(1, n_seeds))]
    cur = start or random_start(cat, mission, seed)
    (ev,) = evaluate([cur], mission, cat, terrains)
    p0 = predict([cur])[0] if predict else None
    e0 = _entry("start", cur, None, f"Random valid design (seed {seed})", "random", p0, ev, cat, mission)
    e0["won"] = e0["kept"] = True
    yield {
        "idx": 0,
        "entries": [e0],
        "winner": "start",
        "kept": "start",
        "current_score": e0["sim"]["score"],
        "_designs": {"start": cur},
    }
    tried = {cur.hash}
    best = (ev.score, cur.hash, e0["sim"]["mode"])
    stop, n = "max_iterations", 0
    for i in range(1, max_iter + 1):
        sp = surrogate_pick(cur, cat, mission, predict, tried)
        cp = critic_pick(cur, ev.worst, cat, mission, tried, sp[0].hash if sp else None, llm)
        props = []
        if sp:
            props.append(("surrogate", sp[0], sp[1], sp[2], "surrogate"))
        if cp:
            props.append(("critic", cp[0], cp[1], cp[2], cp[3]))
        if not props:
            stop = "no_proposals"
            break
        evs = evaluate([p[1] for p in props], mission, cat, terrains)
        preds = predict([p[1] for p in props]) if predict else [None] * len(props)
        entries = [
            _entry(role, d, ch, why, src, pr, e, cat, mission)
            for (role, d, ch, why, src), pr, e in zip(props, preds, evs)
        ]
        scores = [e.score for e in evs]
        j = int(np.argmax(scores))
        tie = len(scores) == 2 and abs(scores[0] - scores[1]) < 1e-9
        winner = "tie" if tie else props[j][0]
        better = evs[j].score > ev.score + MIN_GAIN and (evs[j].robust or not ev.robust)
        for e in entries:
            e["won"] = not tie and e["role"] == props[j][0]
        tried |= {p[1].hash for p in props}
        n = i
        if better:
            entries[j]["kept"] = True
            cur, ev = props[j][1], evs[j]
            if ev.score > best[0]:
                best = (ev.score, cur.hash, entries[j]["sim"]["mode"])
        yield {
            "idx": i,
            "entries": entries,
            "winner": winner,
            "kept": props[j][0] if better else None,
            "current_score": round(ev.score, 4),
            "_designs": {p[0]: p[1] for p in props},
        }
        if not better and ev.robust:
            stop = "converged"
            break
    yield {
        "done": True,
        "stop_reason": stop,
        "stop_label": STOP_REASONS[stop],
        "n_iterations": n,
        "best_score": round(best[0], 4),
        "best_design_hash": best[1],
        "best_mode": best[2],
    }


__all__ = [
    "Evaluation",
    "evaluate",
    "random_start",
    "surrogate_pick",
    "critic_pick",
    "run_iterations",
    "MAX_ITER",
    "N_SEEDS",
    "ROLES",
    "STOP_REASONS",
]
