"""Genetic search over part slots + continuous knobs (F4.3).

The GA is fitness-agnostic: pass any `fitness(designs) -> np.ndarray` (higher
is better) - the surrogate's prediction (Run A), an uncertainty-penalised
prediction (Run B), or the simulator itself.

Every individual in every generation is a valid design: offspring that break
a compatibility rule are repaired by violation-guided single-slot swaps, and
replaced by a fresh valid sample only if repair fails.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from rover_sim.catalog.compat import ViolationCode as V
from rover_sim.catalog.compat import check_compatibility, resolve
from rover_sim.catalog.design import KNOBS, Design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.ml.dataset import sample_valid_designs

Fitness = Callable[[list[Design]], np.ndarray]

# which slots can plausibly fix each violation (used by repair and by Phase 6)
VIOLATION_SLOTS: dict[V, tuple[str, ...]] = {
    V.MASS_CAP: ("chassis", "arm", "battery", "power", "mast", "wheel"),
    V.SUSPENSION_OVERLOAD: ("suspension", "chassis", "arm"),
    V.ARRAY_FOOTPRINT: ("power", "chassis"),
    V.WHEEL_CLEARANCE: ("wheel", "suspension"),
    V.WHEEL_SPACING: ("wheel", "suspension"),
    V.MOTOR_TORQUE: ("motor", "wheel"),
    V.POWER_BUDGET: ("power", "chassis", "heater", "comms"),
    V.BATTERY_RESERVE: ("battery", "heater"),
}


@dataclass(frozen=True)
class GAConfig:
    """Genetic-search settings: population, generations, elitism, tournament and mutation rates."""

    pop: int = 64
    generations: int = 30
    elite: int = 4
    tournament: int = 3
    p_mutate_slot: float = 0.12
    knob_sigma: float = 0.12
    immigrants: float = 0.05
    max_repair_swaps: int = 8
    seed: int = 0


@dataclass
class History:
    """Per-generation best/mean fitness, populations and repair counts."""

    best: list[float] = field(default_factory=list)
    mean: list[float] = field(default_factory=list)
    populations: list[list[Design]] = field(default_factory=list)
    fitness: list[np.ndarray] = field(default_factory=list)
    repairs: list[int] = field(default_factory=list)

    @property
    def final(self) -> list[Design]:
        """Last population, best first."""
        order = np.argsort(-self.fitness[-1], kind="stable")
        return [self.populations[-1][i] for i in order]

    @property
    def final_fitness(self) -> np.ndarray:
        """Last population's fitness, best first."""
        return np.sort(self.fitness[-1])[::-1]


def repair(
    d: Design, cat: Catalog, mission: Mission, rng: np.random.Generator, max_swaps: int = 8
) -> tuple[Design, int]:
    """Make `d` valid with violation-guided single-slot swaps. Returns (design, swaps used)."""
    swaps = 0
    for _ in range(max_swaps):
        viol = check_compatibility(resolve(cat, d.parts), mission, d.array_tilt_deg)
        if not viol:
            return d, swaps
        code = viol[int(rng.integers(len(viol)))].code
        slots = VIOLATION_SLOTS[code]
        slot = slots[int(rng.integers(len(slots)))]
        ids = cat.slot_ids(slot)
        d = d.with_part(slot, ids[int(rng.integers(len(ids)))])
        swaps += 1
    if not check_compatibility(resolve(cat, d.parts), mission, d.array_tilt_deg):
        return d, swaps
    return sample_valid_designs(cat, mission, 1, rng)[0], swaps + 1


class GeneticSearch:
    """Genetic search over part slots and knobs that keeps every individual valid."""

    def __init__(
        self,
        cat: Catalog,
        mission: Mission,
        fitness: Fitness,
        cfg: GAConfig = GAConfig(),
        initial: Sequence[Design] | None = None,
    ):
        self.cat, self.mission, self.fitness, self.cfg = cat, mission, fitness, cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.initial = list(initial or [])
        self.history = History()

    # -- operators
    def _crossover(self, a: Design, b: Design) -> Design:
        parts = {s: (a.parts[s] if self.rng.random() < 0.5 else b.parts[s]) for s in SLOTS}
        knobs = {}
        for k in KNOBS:
            w = self.rng.random()
            knobs[k.name] = w * getattr(a, k.name) + (1 - w) * getattr(b, k.name)
        return Design(parts=parts, **knobs)

    def _mutate(self, d: Design) -> Design:
        parts = dict(d.parts)
        for s in SLOTS:
            if self.rng.random() < self.cfg.p_mutate_slot:
                ids = self.cat.slot_ids(s)
                parts[s] = ids[int(self.rng.integers(len(ids)))]
        knobs = {}
        for k in KNOBS:
            v = getattr(d, k.name) + self.rng.normal(0, self.cfg.knob_sigma * (k.hi - k.lo))
            knobs[k.name] = float(np.clip(v, k.lo, k.hi))
        return Design(parts=parts, **knobs)

    def _tournament(self, pop: list[Design], fit: np.ndarray) -> Design:
        idx = self.rng.integers(0, len(pop), self.cfg.tournament)
        return pop[int(idx[np.argmax(fit[idx])])]

    def _valid(self, d: Design) -> tuple[Design, int]:
        return repair(d, self.cat, self.mission, self.rng, self.cfg.max_repair_swaps)

    # -- loop
    def _record(self, pop: list[Design], fit: np.ndarray, repairs: int) -> None:
        h = self.history
        best = float(fit.max())
        h.best.append(max(best, h.best[-1]) if h.best else best)
        h.mean.append(float(fit.mean()))
        h.populations.append(pop)
        h.fitness.append(fit)
        h.repairs.append(repairs)

    def initial_population(self) -> list[Design]:
        """Seed designs (made valid) topped up with random valid designs."""
        seeds = [self._valid(d)[0] for d in self.initial][: self.cfg.pop]
        rest = (
            sample_valid_designs(self.cat, self.mission, self.cfg.pop - len(seeds), self.rng)
            if len(seeds) < self.cfg.pop
            else []
        )
        return seeds + rest

    def step(self, pop: list[Design], fit: np.ndarray) -> tuple[list[Design], int]:
        """One generation: elitism, tournament selection, crossover, mutation and repair."""
        cfg = self.cfg
        order = np.argsort(-fit, kind="stable")
        nxt = [pop[i] for i in order[: cfg.elite]]
        repairs = 0
        n_imm = int(round(cfg.immigrants * cfg.pop))
        while len(nxt) < cfg.pop - n_imm:
            child = self._mutate(self._crossover(self._tournament(pop, fit), self._tournament(pop, fit)))
            child, r = self._valid(child)
            repairs += r > 0
            nxt.append(child)
        if n_imm:
            nxt += sample_valid_designs(self.cat, self.mission, n_imm, self.rng)
        return nxt, repairs

    def run(self, generations: int | None = None) -> History:
        """Evolve for ``generations`` and return the history."""
        pop = self.initial_population()
        fit = np.asarray(self.fitness(pop), dtype=float)
        self._record(pop, fit, 0)
        for _ in range(generations if generations is not None else self.cfg.generations):
            pop, rep = self.step(pop, fit)
            fit = np.asarray(self.fitness(pop), dtype=float)
            self._record(pop, fit, rep)
        return self.history
