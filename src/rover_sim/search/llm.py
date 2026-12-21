"""LLM proposer/critic (Phase 7): advisory only, never trusted without simulation.

F7.1  Proposer protocol: NullProposer (default), OllamaProposer (local), APIProposer
      (key from ANTHROPIC_API_KEY, never logged or stored). Network failures return ""
      and set `last_error`; they never raise into the pipeline.
F7.2  critic_suggestions: the LLM reads the diagnosis + repair trace and proposes swaps
      as JSON. Every swap is checked (known slot, known part, compatible, under caps)
      before it may be simulated; llm_repair_loop only accepts a swap if the simulator
      says the score rose.
F7.3  explain: deterministic template text; any LLM prose is appended under a label
      marking it unreviewed. A human reviews it before anything is published.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, is_dataclass
from typing import Protocol, runtime_checkable

from rover_sim.catalog.compat import is_compatible, resolve, total_mass
from rover_sim.catalog.design import Design
from rover_sim.catalog.mission import Mission
from rover_sim.catalog.parts import SLOTS, Catalog
from rover_sim.search.fixing import Diagnosis, RepairStep, RepairTrace, diagnose, repair_loop
from rover_sim.sim.simulator import FailureMode, Result, simulate

MAX_SWAPS = 5


@runtime_checkable
class Proposer(Protocol):
    """Anything that turns a prompt context into text; never trusted without simulation."""

    name: str

    def suggest(self, context: dict) -> str:
        """Text reply for ``context['prompt']``; empty string on any failure."""


class NullProposer:
    """Default proposer: suggests nothing."""

    name = "null"
    last_error = ""

    def suggest(self, context: dict) -> str:
        """Always the empty string."""
        return ""


class OllamaProposer:
    """Proposer backed by a local Ollama server."""

    def __init__(self, model: str = "llama3.1", host: str = "http://127.0.0.1:11434", timeout: float = 60.0):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.name = f"ollama:{model}"
        self.last_error = ""

    def suggest(self, context: dict) -> str:
        """Generate with the local Ollama model; empty string and ``last_error`` on failure."""
        body = json.dumps({"model": self.model, "prompt": context.get("prompt", ""), "stream": False}).encode()
        req = urllib.request.Request(
            f"{self.host}/api/generate", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return str(json.loads(resp.read()).get("response", ""))
        except Exception as e:  # noqa: BLE001 - advisory component must never break the pipeline
            self.last_error = f"{type(e).__name__}: {e}"
            return ""


class APIProposer:
    """Anthropic Messages API. The key is read from the environment at call time only."""

    ENV = "ANTHROPIC_API_KEY"
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str = "claude-haiku-5-5", max_tokens: int = 800, timeout: float = 60.0):
        self.model, self.max_tokens, self.timeout = model, max_tokens, timeout
        self.name = f"api:{model}"
        self.last_error = ""

    def __repr__(self) -> str:
        return f"APIProposer(model={self.model!r})"

    def suggest(self, context: dict) -> str:
        """Generate via the hosted API (key from the environment); empty string if unset or failing."""
        key = os.environ.get(self.ENV)
        if not key:
            self.last_error = f"{self.ENV} not set; behaving as NullProposer"
            return ""
        body = json.dumps(
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": context.get("prompt", "")}],
            }
        ).encode()
        req = urllib.request.Request(
            self.URL,
            data=body,
            headers={"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
            data = json.loads(resp.read())
            return "".join(b.get("text", "") for b in data.get("content", []) if isinstance(b, dict))
        except Exception as e:  # noqa: BLE001
            self.last_error = type(e).__name__  # never echo request (it carries the key)
            return ""


# ----------------------------------------------------------------------------- F7.2


@dataclass
class Suggestion:
    """A checked single-slot swap proposed by the LLM, with its stated reason."""

    design: Design
    slot: str
    part: str
    why: str


def _jsonable(x):
    if x is None:
        return None
    if is_dataclass(x) and not isinstance(x, type):
        if isinstance(x, RepairTrace):
            return x.to_json()
        return asdict(x)
    return x


def build_prompt(
    design: Design, result: Result, diagnosis: Diagnosis | None, trace: RepairTrace | None, cat: Catalog
) -> str:
    """Prompt with the design, its result, the diagnosis, the repair trace and allowed parts."""
    options = {s: cat.slot_ids(s) for s in (diagnosis.subsystems if diagnosis else SLOTS)}
    ctx = {
        "design": design.parts,
        "result": {
            "mode": result.mode.value,
            "score": result.score,
            "progress": result.progress,
            "energy_margin": result.energy_margin,
            "stability_margin_deg": result.stability_margin_deg,
            "thermal_margin_w": result.thermal_margin_w,
        },
        "diagnosis": _jsonable(diagnosis),
        "repair_trace": _jsonable(trace),
        "part_options": options,
    }
    return (
        "You are reviewing a failed planetary rover design from a simulator.\n"
        f"Context (JSON):\n{json.dumps(ctx, default=str)}\n\n"
        "Suggest up to 5 single-part swaps that could fix the failure. Use only slots and part ids "
        "listed in part_options. Reply with JSON only, shaped "
        '{"swaps":[{"slot":"...","part":"...","why":"..."}]}'
    )


def parse_swaps(text: str) -> list[dict]:
    """First JSON object in `text` that has a list under "swaps"; [] on anything else."""
    if not isinstance(text, str):
        return []
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            sw = obj.get("swaps")
            return [x for x in sw if isinstance(x, dict)] if isinstance(sw, list) else []
        i = text.find("{", i + 1)
    return []


def critic_suggestions(
    proposer,
    design: Design,
    result: Result,
    diagnosis: Diagnosis | None,
    trace: RepairTrace | None,
    cat: Catalog,
    mission: Mission,
) -> tuple[list[Suggestion], list[dict]]:
    """Ask the proposer for swaps and keep only those that pass slot, part and compatibility checks."""
    try:
        text = proposer.suggest({"prompt": build_prompt(design, result, diagnosis, trace, cat)})
    except Exception as e:  # noqa: BLE001
        return [], [{"swap": None, "reason": f"proposer error {type(e).__name__}"}]
    ok: list[Suggestion] = []
    rejected: list[dict] = []
    seen: set[str] = set()
    for sw in parse_swaps(text):
        slot, part, why = sw.get("slot"), sw.get("part"), str(sw.get("why", ""))[:300]
        if len(ok) >= MAX_SWAPS:
            rejected.append({"swap": sw, "reason": f"over cap of {MAX_SWAPS}"})
            continue
        if not isinstance(slot, str) or slot not in SLOTS:
            rejected.append({"swap": sw, "reason": "unknown slot"})
            continue
        if not isinstance(part, str) or part not in cat.slot_ids(slot):
            rejected.append({"swap": sw, "reason": "unknown part"})
            continue
        if part == design.parts[slot]:
            rejected.append({"swap": sw, "reason": "no-op swap"})
            continue
        nd = design.with_part(slot, part)
        if nd.hash in seen:
            rejected.append({"swap": sw, "reason": "duplicate"})
            continue
        parts = resolve(cat, nd.parts)
        if not is_compatible(parts, mission, nd.array_tilt_deg) or total_mass(parts) > mission.mass_cap_kg:
            rejected.append({"swap": sw, "reason": "incompatible"})
            continue
        seen.add(nd.hash)
        ok.append(Suggestion(nd, slot, part, why))
    return ok, rejected


def llm_repair_loop(
    design: Design,
    cat: Catalog,
    mission: Mission,
    proposer,
    budget: int = 10,
    seed: int = 0,
    llm_budget: int = 3,
) -> RepairTrace:
    """Rule-based repair_loop first; then, if still failing, up to `llm_budget` simulated LLM swaps.

    With NullProposer (or any proposer returning nothing) the result is exactly repair_loop's.
    """
    trace = repair_loop(design, cat, mission, budget=budget, seed=seed)
    spent = 0
    while trace.final_result.mode != FailureMode.SUCCESS and spent < llm_budget:
        dg = diagnose(trace.final, trace.final_result, cat, mission)
        sugs, _ = critic_suggestions(proposer, trace.final, trace.final_result, dg, trace, cat, mission)
        tried = {s.tried for s in trace.steps} | {trace.start.hash}
        sugs = [s for s in sugs if s.design.hash not in tried]
        if not sugs:
            break
        improved = False
        for s in sugs:
            if spent >= llm_budget:
                break
            r = simulate(s.design, mission, cat, seed=seed)
            spent += 1
            trace.sims_used += 1
            cur = trace.final_result
            ok = r.score > cur.score
            trace.steps.append(
                RepairStep(
                    asdict(dg) if dg else {},
                    s.design.hash,
                    s.slot,
                    trace.final.parts[s.slot],
                    s.part,
                    f"llm[{getattr(proposer, 'name', '?')}]: {s.why}",
                    cur.mode.value,
                    cur.score,
                    r.mode.value,
                    r.score,
                    ok,
                )
            )
            if ok:
                trace.final, trace.final_result = s.design, r
                improved = True
                break
        if not improved:
            break
    return trace


# ----------------------------------------------------------------------------- F7.3


def explain(
    design: Design, result: Result, diagnosis: Diagnosis | None = None, proposer=None, cat: Catalog | None = None
) -> str:
    """Plain-language account of a result; optionally adds the proposer's commentary."""
    mode = result.mode.value
    lines = []
    if mode == "SUCCESS":
        lines.append(f"Completed the traverse in {result.time_h:.1f} h with score {result.score:.3f}.")
    else:
        where = f" at {result.fail_x_m:.0f} m" if result.fail_x_m is not None else ""
        lines.append(f"Failed with {mode}{where}, {result.progress:.0%} of the route; score {result.score:.3f}.")
    lines.append(
        f"Margins: lowest battery {result.energy_margin:.0%}, stability {result.stability_margin_deg:.1f}°, "
        f"thermal {result.thermal_margin_w:.1f} W."
    )
    if cat is not None:
        parts = resolve(cat, design.parts)
        lines.append(
            f"Mass {total_mass(parts):.0f} kg; power {parts['power'].name}; battery {parts['battery'].name}; "
            f"wheels {parts['wheel'].name}."
        )
    else:
        lines.append(
            f"Power {design.parts['power']}; battery {design.parts['battery']}; wheels {design.parts['wheel']}."
        )
    if diagnosis is not None:
        lines.append(f"Suspect subsystems: {', '.join(diagnosis.subsystems)}. " + " ".join(diagnosis.evidence[1:]))
    text = "\n".join(lines)
    if proposer is not None:
        try:
            draft = proposer.suggest(
                {
                    "prompt": "Explain in two plain sentences why this rover design "
                    f"{'won' if mode == 'SUCCESS' else 'failed'}:\n{text}"
                }
            )
        except Exception:  # noqa: BLE001
            draft = ""
        if draft and draft.strip():
            text += "\n\nLLM draft (unreviewed; needs human review before publishing):\n" + draft.strip()
    return text
