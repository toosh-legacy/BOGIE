"""Mission runs: a random design, then up to ten rounds of surrogate vs critic proposals.

This is the loop the web app's Mission view runs (`rover-sim serve`, `POST /api/runs`):

    iteration 0   a seeded random valid design (`ml.dataset.sample_valid_designs`).
    iteration i   two proposals, each one to `max_changes` (default 3) part swaps / knob steps:
                    surrogate  beam search over combinations of single changes (width
                               BEAM_WIDTH, up to max_changes deep, every step compatible),
                               ranked by the 90 % conformal lower bound minus CHANGE_PENALTY
                               per extra change, so a combination wins only when the model is
                               confident it beats the best single change;
                    critic     diagnosis-driven: `iterate.diagnose_any` names suspect slots and
                               `fixing.propose_repairs` (or the Phase 9 hazard rules) picks the
                               swap that raises the diagnosed quantity for the least added mass.
                               It bundles a coupled repair (two or three suspect slots at once,
                               COUPLED) when the diagnosis implies one (energy death with
                               generation barely above standby), when its last fix left the
                               same failure mode, or when the run has stalled (STALL_ROUNDS
                               rounds without a kept change: two changes; twice that: three).
                               An LLM critic (`search.llm`, opt-in, off by default) may suggest
                               instead; its swaps are checked like any other. On a design that
                               already succeeds, the critic shores up the weakest margin (charge,
                               tip) or, with healthy margins, sheds mass from the heaviest slot.
                  Both are simulated with the fast simulator on `n_seeds` terrain seeds
                  (robustness: score = mean over seeds, success = every seed finishes). The
                  better proposal "wins" the round; it is kept only if it beats the current
                  design by MIN_GAIN (and, once the design is robust, stays robust).
                  `max_changes=1` is the original one-change-per-proposal loop.

Stop rule (`stop_reason`):
    converged       the current design finishes on every seed and neither proposer's change
                    improved it this round: the loop's local optimum for these proposers;
    max_iterations  `max_iter` rounds done (at most 10);
    no_proposals    neither proposer has an untried compatible change left.

Nothing is kept on prediction alone, and both proposals are always simulated, so each round is
a head-to-head comparison: which proposer's change did the simulator prefer. MuJoCo drives for
the animations are recorded separately (`viz.studio.stream_run`); they do not affect decisions.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from rover_sim.catalog.compat import daily_baseline_wh, daily_energy_in_wh, resolve, total_mass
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
MAX_CHANGES = 3  # changes per proposal (1 = the original single-change loop)
BEAM_WIDTH = 12  # surrogate beam: designs kept per depth
CHANGE_PENALTY = 0.01  # lower-bound points an extra change must earn
STALL_ROUNDS = 2  # rounds without a kept change before the critic bundles
# Coupled repairs: the slots a bundled critic fix changes together, first two used for a pair.
COUPLED: dict[str, tuple[str, ...]] = {
    "ENERGY_DEATH": ("battery", "power", "heater"),
    "COLD_SOAK": ("heater", "power"),
    "SLOPE_STALL": ("motor", "wheel"),
    "ROCK_BLOCK": ("wheel", "suspension"),
    "TIP_OVER": ("suspension", "mast", "arm"),
    "TIMEOUT": ("motor", "power"),
    "OVERHEAT": ("avionics", "heater", "chassis"),
    "RADIATION_DOSE": ("avionics", "chassis"),
    "COMMS_LOSS": ("comms", "mast"),
    "WHEEL_FAILURE": ("wheel", "suspension"),
    "MOTOR_FAILURE": ("motor", "wheel"),
}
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


def _ckey(ch: dict) -> str:
    return ch["slot"] if ch["kind"] == "part" else ch["name"]


def beam_candidates(
    cur: Design,
    cat: Catalog,
    mission: Mission,
    predict: Predict,
    tried: set[str],
    max_changes: int = MAX_CHANGES,
    width: int = BEAM_WIDTH,
    penalty: float = CHANGE_PENALTY,
) -> list[tuple[float, Design, list[dict]]]:
    """Designs up to `max_changes` changes from `cur`, best first: [(key, design, changes)].

    Depth 1 is every compatible single change; depth k+1 extends the `width` best designs of
    depth k by one more change in a slot (or knob) not yet changed, keeping only compatible
    designs. key = 90 % lower bound + 1e-3 mean - penalty * (changes - 1); ties prefer fewer
    changes. Designs in `tried` are expanded through but not returned."""
    seen = {cur.hash}
    frontier: list[tuple[Design, list[dict]]] = [(cur, [])]
    scored: list[tuple[float, int, Design, list[dict]]] = []
    for depth in range(1, max(1, max_changes) + 1):
        nxt = []
        for d, chs in frontier:
            used = {_ckey(c) for c in chs}
            for nd, ch in single_swaps(d, cat, mission):
                if _ckey(ch) in used or nd.hash in seen:
                    continue
                seen.add(nd.hash)
                nxt.append((nd, [*chs, ch]))
        if not nxt:
            break
        preds = predict([d for d, _ in nxt])
        lvl = [(p["lo"] + 1e-3 * p["mean"] - penalty * (depth - 1), d, chs) for (d, chs), p in zip(nxt, preds)]
        scored += [(k, depth, d, chs) for k, d, chs in lvl if d.hash not in tried]
        lvl.sort(key=lambda t: -t[0])
        frontier = [(d, chs) for _, d, chs in lvl[:width]]
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [(k, d, chs) for k, _, d, chs in scored]


def surrogate_pick(
    cur: Design,
    cat: Catalog,
    mission: Mission,
    predict: Predict | None,
    tried: set[str],
    max_changes: int = MAX_CHANGES,
):
    """(design, changes, why) with the best (penalized) conformal lower bound, or None."""
    if predict is None:
        return None
    ranked = beam_candidates(cur, cat, mission, predict, tried, max_changes)
    if not ranked:
        return None
    _, d, chs = ranked[0]
    if max_changes <= 1:
        return d, chs, f"Best 90% lower bound of {len(ranked)} single changes"
    n = len(chs)
    return (
        d,
        chs,
        (
            f"Best 90% lower bound of {len(ranked)} designs up to {max_changes} changes away "
            f"(beam {BEAM_WIDTH}, -{CHANGE_PENALTY:g} per extra change): {n} change{'s' if n > 1 else ''}"
        ),
    )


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


def _slot_repairs(cur: Design, dg: Diagnosis, cat: Catalog, mission: Mission, k: int = 3) -> dict[str, list]:
    """The `k` best single repairs per suspect slot: {slot: [(rank_key, pid, why)]}."""
    out: dict[str, list] = {}
    if dg.mode in SUSPECTS:
        reps = [(rp.rank_key, rp.slot, rp.new, rp.why) for rp in propose_repairs(cur, dg, cat, mission, k=500)]
    else:
        reps = [
            (key, slot, pid, f"{dg.mode}: raise {slot}")
            for key, _, slot, pid in _extra_rule(cur, dg, cat, mission, 500, set())
        ]
    for key, slot, pid, why in sorted(reps, key=lambda t: t[0]):
        if len(out.setdefault(slot, [])) < k:
            out[slot].append((key, pid, why))
    return out


def bundle_pick(cur: Design, dg: Diagnosis, cat: Catalog, mission: Mission, n: int, skip: set[str]):
    """(design, changes, why) changing `n` suspect slots together (fewer if no compatible
    bundle exists), the coupled slots first; None when no bundle of two or more fits."""
    reps = _slot_repairs(cur, dg, cat, mission)
    order = [s for s in (*COUPLED.get(dg.mode, ()), *dg.subsystems) if reps.get(s)]
    order = list(dict.fromkeys(order))
    for size in range(min(n, len(order)), 1, -1):
        best = None
        for slots in itertools.combinations(order[: size + 1], size):
            for combo in itertools.product(*(reps[s] for s in slots)):
                nd = cur
                for s, (_, pid, _) in zip(slots, combo):
                    nd = nd.with_part(s, pid)
                if nd.hash in skip or not _ok(nd, cat, mission):
                    continue
                key = sum(c[0] for c in combo) + 0.05 * sum(order.index(s) for s in slots)
                if best is None or key < best[0]:
                    best = (key, nd, slots, combo)
        if best is not None:
            _, nd, slots, combo = best
            chs = [_part_change(cat, s, cur.parts[s], pid) for s, (_, pid, _) in zip(slots, combo)]
            return nd, chs, f"{dg.evidence[0]}; bundled repair of {' + '.join(slots)}"
    return None


def coupled_diagnosis(cur: Design, dg: Diagnosis, cat: Catalog, mission: Mission) -> bool:
    """Does the diagnosis itself call for a coupled fix? Energy death with generation barely
    above standby: more storage alone cannot recharge, more generation alone cannot bridge."""
    if dg.mode != "ENERGY_DEATH":
        return False
    parts = resolve(cat, cur.parts)
    return daily_energy_in_wh(parts, mission, cur.array_tilt_deg) < 1.2 * daily_baseline_wh(parts, mission)


def critic_changes(
    cur: Design, dg: Diagnosis | None, cat: Catalog, mission: Mission, max_changes: int, stall: int, repeat: bool
) -> int:
    """How many changes the critic proposes this round (1 unless escalated)."""
    if max_changes <= 1 or dg is None:
        return 1
    if stall >= 2 * STALL_ROUNDS:
        n = 3
    elif stall >= STALL_ROUNDS or repeat or coupled_diagnosis(cur, dg, cat, mission):
        n = 2
    else:
        n = 1
    return min(n, max_changes)


def critic_pick(
    cur: Design,
    r: Result,
    cat: Catalog,
    mission: Mission,
    tried: set[str],
    avoid: str | None = None,
    llm=None,
    max_changes: int = 1,
    stall: int = 0,
    repeat: bool = False,
):
    """(design, changes, why, source) from the diagnosis-driven critic, or None.

    With `max_changes` > 1 the critic escalates to a bundled repair (`critic_changes`)."""
    dg = diagnose_any(cur, r, cat, mission)
    skip = tried | ({avoid} if avoid else set())
    if dg is not None and llm is not None:
        from rover_sim.search.llm import critic_suggestions

        sugg, _ = critic_suggestions(llm, cur, r, dg, None, cat, mission)
        for s in sugg:
            if s.design.hash not in skip:
                ch = _part_change(cat, s.slot, cur.parts[s.slot], s.part)
                return s.design, [ch], s.why or f"{dg.mode}: LLM suggestion", getattr(llm, "name", "llm")
    n = critic_changes(cur, dg, cat, mission, max_changes, stall, repeat)
    if n > 1:
        b = bundle_pick(cur, dg, cat, mission, n, skip)
        if b is not None:
            why = b[2] + (f" (stalled {stall} rounds)" if stall >= STALL_ROUNDS else " (coupled fix)")
            return b[0], b[1], why, "rule"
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
            return d, [ch], why, "rule"
    return None


def _entry(
    role: str, d: Design, chs, why: str, source: str, pred, ev: Evaluation, cat: Catalog, mission: Mission, play: bool
):
    chs = list(chs or [])
    out = {
        "role": role,
        "source": source,
        "hash": d.hash,
        "design": {
            "parts": dict(d.parts),
            "array_tilt_deg": round(d.array_tilt_deg, 3),
            "drive_speed_frac": round(d.drive_speed_frac, 3),
        },
        "part_names": {s: cat.get(p).name for s, p in d.parts.items()},
        "change": chs[0] if chs else None,
        "changes": chs,
        "n_changes": len(chs),
        "label": " · ".join(change_label(c) for c in chs) if chs else "Random start",
        "why": why,
        "pred": pred,
        "sim": ev.summary(mission),
        "mass_kg": round(total_mass(resolve(cat, d.parts)), 2),
        "trace": _trace(ev.worst),
        "won": False,
        "kept": False,
    }
    if play:  # the web player's full-route record, one per terrain seed (`search.playthrough`)
        from rover_sim.search.playthrough import playthrough

        out["play"] = [playthrough(d, r, t, cat, mission) for r, t in zip(ev.results, ev.terrains)]
    return out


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
    max_changes: int = MAX_CHANGES,
    play: bool = True,
) -> Iterator[dict]:
    """Yield one record per iteration ({"idx", "entries", "winner", "kept", ...}), then a final
    {"done": True, "stop_reason", ...}. See the module docstring for the rules. Each iteration
    record also carries "_designs" ({role: Design}, not JSON): drop it before serializing.

    predict: surrogate predictions (defaults to the models' ensemble; None disables the
    surrogate proposer). llm: an optional `search.llm` proposer for the critic.
    max_changes: changes per proposal (1 = the original single-change loop).
    play: attach each entry's full-route playthrough per seed (`search.playthrough`, "play")."""
    max_changes = max(1, min(int(max_changes), MAX_CHANGES))
    max_iter = max(0, min(int(max_iter), MAX_ITER))
    if predict is None and models is not None and models.ensemble is not None:
        predict = _Predictor(models.ensemble, cat, mission)
    terrains = [generate_terrain(mission.terrain, seed + k) for k in range(max(1, n_seeds))]
    cur = start or random_start(cat, mission, seed)
    (ev,) = evaluate([cur], mission, cat, terrains)
    p0 = predict([cur])[0] if predict else None
    e0 = _entry("start", cur, None, f"Random valid design (seed {seed})", "random", p0, ev, cat, mission, play)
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
    n_sims = len(terrains)
    stall, repeat_mode = 0, None  # rounds without a kept change; mode the critic's last fix left
    for i in range(1, max_iter + 1):
        mode_now = ev.worst.mode
        sp = surrogate_pick(cur, cat, mission, predict, tried, max_changes)
        cp = critic_pick(
            cur,
            ev.worst,
            cat,
            mission,
            tried,
            sp[0].hash if sp else None,
            llm,
            max_changes,
            stall,
            repeat_mode is not None and repeat_mode == mode_now,
        )
        props = []
        if sp:
            props.append(("surrogate", sp[0], sp[1], sp[2], "surrogate"))
        if cp:
            props.append(("critic", cp[0], cp[1], cp[2], cp[3]))
        if not props:
            stop = "no_proposals"
            break
        evs = evaluate([p[1] for p in props], mission, cat, terrains)
        n_sims += len(props) * len(terrains)
        preds = predict([p[1] for p in props]) if predict else [None] * len(props)
        entries = [
            _entry(role, d, ch, why, src, pr, e, cat, mission, play)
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
        ci = next((k for k, p in enumerate(props) if p[0] == "critic"), None)
        crit_left = None if ci is None else evs[ci].worst.mode
        if better:
            entries[j]["kept"] = True
            cur, ev = props[j][1], evs[j]
            if ev.score > best[0]:
                best = (ev.score, cur.hash, entries[j]["sim"]["mode"])
        stall_in = stall
        stall = 0 if better else stall + 1
        repeat_mode = mode_now if crit_left is not None and crit_left == mode_now != FailureMode.SUCCESS else None
        yield {
            "idx": i,
            "entries": entries,
            "winner": winner,
            "kept": props[j][0] if better else None,
            "current_score": round(ev.score, 4),
            "stall": stall_in,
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
        "n_sims": n_sims,
        "max_changes": max_changes,
    }


__all__ = [
    "Evaluation",
    "evaluate",
    "random_start",
    "beam_candidates",
    "surrogate_pick",
    "bundle_pick",
    "critic_pick",
    "MAX_CHANGES",
    "run_iterations",
    "MAX_ITER",
    "N_SEEDS",
    "ROLES",
    "STOP_REASONS",
]
