# Overnight report — 2026-12-20

## What was built

Phases 1–8 of `rover-simulator-build-spec.md`. Each phase is committed as `feat(phase-N)` work, and closed with a `chore: phase N complete` commit and a learning guide in `docs/learning/`.

| Phase | Result |
|---|---|
| 1–2 Catalog, compatibility, schematics | 7 flown rovers rebuilt from cited parts, with synthetic variants. 8 compatibility rules. SVG side and top drawings, and a gallery. |
| 3 Simulator | Vectorised traverse: drive, energy, thermal, tip-over. 1000 designs simulate in about 0.4 s. |
| 4 Surrogate + search | MLP ensemble, GA with repair, budget-matched Run A vs Run B, BoTorch over the knobs. |
| 5 Self-learning | Append-only SQLite log, credit stats, warm start on a held-out sandy terrain, active learning. |
| 6 Self-fixing | Diagnosis, single-swap repairs, verified repair loop, repair gallery. |
| 7 LLM (optional) | Null / Ollama / API proposers. Suggestions are validated and then simulated. The pipeline is identical with the LLM off. |
| 8 Packaging | `rover-sim` CLI, `scripts/demo.py`, README story, Vite + React viewer (`web/`). |

## Test results

- **218 tests pass** (`pytest`, 52 s on CPU).
- Fresh-clone check: `git clone` → new venv → `pip install -e ".[ml,dev]"` → pytest → `scripts/demo.py`. All of it passes, and the demo finishes in 23 s.
- The web app runs `npm run build` cleanly. Playwright screenshots at desktop and mobile size, in light and dark, show no console errors and no overflow. `impeccable detect` reports nothing.

## Headline numbers (honest)

- **A vs B at 166 simulations (3 seeds pooled):** naive winners were predicted at 0.998 and scored 0.905 in the simulator. Closed-loop winners were predicted at 0.973 and scored 0.960.
- **A vs B at 566 simulations:** neither run has a consistent edge. Logged in `BLOCKERS.md`.
- **Score v1 gave a null headline.** Under v1 every finisher scored about 0.99. Score v2 adds launch mass to the score; the v1 result is kept in `runs/summaries/*scorev1*`.
- **Warm start on held-out terrain:** initial population mean rose from 0.53 to 0.67 on every seed. Final best is unchanged.
- **Repair:** crippled Perseverance was fixed in 2 simulations. 101 of 114 random failed designs were repaired, averaging 2.7 simulations each.

## Plots and artifacts

- `docs/img/`: collapse plots at both budgets, the transfer curve, the repair sheets, and the flown-rover sheet.
- `runs/summaries/`: sweep, pooled headline, transfer and repair JSON.
- Full run folders are under `runs/` and gitignored. Regenerate them with the `scripts/*.py` files.

## Needs your eyes / approval-gated (§13, not done)

- **Push.** Nothing has been pushed. `origin` points at `github.com/toosh-legacy/BOGIE`; confirm that it is the repo and its visibility before I push.
- **README review.** The README was written by Claude. Review it before anyone outside sees it. LLM explanation text is labelled "unreviewed" by design.
- **Mission story choice.** The naive-collapse effect only appears when simulations are scarce. Making it sharper would mean changing the mission: a harder traverse, a tighter mass cap, or no compatibility filter during search. That changes the story, so it is your call.
- **Contacting Nostia, publishing the gallery, paid APIs:** none done.

## Known limits / open items

- The simulator stops short of real physics: no terramechanics, rigid bodies, single-node thermal model, path slope capped at 20°. See the README's "Where the physics stops".
- Surrogate predictions saturate near 1.0, so Run A's winners are effectively tied in the model's eyes.
- SLOPE_STALL is the weakest repair case (23 of 33 fixed), because one swap can't change grip and diameter together.
- Schematic labels are small at card size in the web viewer. The fix belongs in `schematic.py`.
- Not done: the F8.3 three.js viewer (stretch), the LLM proposing new synthetic parts, and an impeccable finish-review and documenter pass (DESIGN.md).
- Impeccable v4.13.16 is available (`npx impeccable update`). It has not been applied.
