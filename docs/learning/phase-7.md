# Phase 7: LLM proposer and critic (optional, local-first)

## 1. What we built
- `rover_sim/search/llm.py` defines a `Proposer` protocol with three implementations:
  - `NullProposer`, the default, which proposes nothing.
  - `OllamaProposer`, which calls a local model over HTTP.
  - `APIProposer`, which calls the Anthropic Messages API with a key read from `ANTHROPIC_API_KEY` at call time. The key is never stored, logged or included in `repr`.
- The LLM reads the diagnosis and the repair trace, then suggests part swaps as JSON.
- Every suggestion goes through the same checks as rule-based repairs before the simulator tests it: the slot must exist, the part must be in the catalog, and the design must stay compatible and under the mass cap. A swap is kept only if the simulated score goes up.
- `explain()` always produces deterministic template text. Any LLM prose is appended under a heading that says it is unreviewed.

## 2. Concepts you now own
- **LLM as proposer vs LLM as judge.** A proposer only widens the set of candidates; the simulator still decides. A judge's opinion becomes the result, which is what we avoid here. *Why it matters:* a hallucinated part id or a bad physical intuition costs at most one simulation and never corrupts a result. *Try:* swap `Fake` in `tests/test_llm.py` for a proposer that returns confident nonsense, and watch it get rejected or fail to beat the current design.
- **Validation boundary.** Model output is untrusted input. The parser extracts the first JSON object, then whitelists slots and part ids, checks compatibility, and caps the list at 5 suggestions. *Why it matters:* the pipeline never raises on model output, so a malformed reply makes the LLM step a no-op. *Read:* OWASP's guidance on LLM output handling, in its section on insecure output handling.
- **Parity with the LLM off.** With `NullProposer`, `llm_repair_loop` returns exactly what `repair_loop` returns, and a test enforces this. *Why it matters:* the core results never depend on the optional component being present.
- **Local vs API.** Ollama is private, free and works offline, but smaller models follow JSON instructions less reliably. The API is stronger but costs money, needs a key and sends design data off the machine. Both are optional; the default is Null.

## 3. Decisions and trade-offs
- **Raw `urllib` instead of the SDKs.** No new dependency, and easy to mock in tests. The cost is no retries or streaming; the LLM is advisory, so neither is needed.
- **LLM swaps run only after the rule-based loop and have their own budget (`llm_budget`).** This keeps the rule-based path, and its sim count, reproducible.
- **Suggestions are limited to swaps of existing catalog parts.** The spec also mentions "new synthetic part ideas"; that is deferred. Accepting a new part would need the parameters checked against the catalog's anchor envelope, like `synthetic.py` does, plus provenance, so it is left out for now.
- **`explain()` keeps the template text authoritative.** LLM text is labeled "LLM draft (unreviewed)" and must not go into the README or gallery without a human pass (spec §13).

## 4. Check yourself
1. Why can't a malformed or hostile LLM reply make the pipeline report a better design than it really has?
2. The suggested swap is valid and compatible, but its simulated score is lower. What happens, and what gets recorded?
3. When would you choose the API proposer over Ollama, and what data leaves the machine if you do?

## 5. Where it can break
- Prompts include part ids and the trace as JSON. A long trace can exceed a small local model's context window; the prompt is not truncated yet.
- The first-JSON-object extraction accepts JSON wrapped in prose. A model that emits several objects, with the swaps in a later one, gets ignored.
- The API proposer has no retry or rate-limit handling, and any error becomes an empty suggestion. Only the exception's type name is stored in `last_error`; its message is not.
- The parity guarantee covers only the case where the LLM is off. With the LLM on, results depend on the model's output, so they are not reproducible across model versions.
