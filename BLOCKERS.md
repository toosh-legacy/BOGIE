# Blockers and honest negative results

## 2026-12-20 — Phase 4: closed loop beats naive only at a small simulator budget

- **Score v1 hid the effect.** With v1 (no mass term) every RTG-class finisher scored ~0.99, so Run A
  and Run B winners were indistinguishable on seed 0 (kept as `runs/summaries/headline_scorev1_seed0.json`).
  Fixed by score v2 (`SCORE_VERSION = "v2-mass"`): launch mass is 45% of a finisher's score.
- **Budget sweep (score v2, seeds 0-2, `runs/summaries/sweep.json`):**
  - 166 sims each: B beats A on all 3 seeds. Pooled winners: A predicted 0.998 / true 0.905 (gap 0.093),
    B predicted 0.973 / true 0.960 (gap 0.013).
  - 566 sims each: no consistent winner. A true 0.952, B true 0.936; B's gap 0.062 vs A's 0.048.
    With ~550 random training designs the surrogate is good enough that exploiting it is not punished.
- **No "collapse to failure".** In every run the naive winners still *complete* the mission; the collapse
  is in score (lighter-than-feasible designs that are slower / lower margin than promised), not in mode.
  The compatibility filter keeps search inside the region where most designs finish.
- **What would make it sharper (not done):** harder mission, tighter mass cap, or no compatibility
  filter during search. Left as-is: changing the mission to tell a better story needs Tushaar's sign-off (§13).

## 2026-12-20 — Phase 5: warm start helps the initial population, not time-to-good-design

- Held-out `mars_sandy_v1`, experience from 1500 rocky sims, 5 seeds (`runs/summaries/transfer.json`).
- Initial population mean score: cold 0.535, warm 0.669 (better on all 5 seeds).
- Generations to best >= 0.9: 0 for both (a random 40-design population already contains a 0.9+ design).
  Final best after 15 generations: cold 0.977, warm 0.976. So no measurable speed-up in search;
  the benefit is fewer wasted simulations on bad designs.
