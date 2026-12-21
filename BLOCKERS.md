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

## 2026-12-20 — Realism upgrade: calibration choices and what still does not collapse

- **Drift sand recalibrated.** Viking drift values (phi ~18 deg) in the rigid-wheel Bekker-Wong model left
  every flown rover unable to cross *level* drift, which contradicts Sojourner/MER/MSL traverses. Calibrated to
  phi 28, c 1.0 kPa (Curiosity holds ~13 deg, MER ~6, Sojourner ~3). The citation string says so.
- **Grouser reference.** Catalog wheel grip 0.55 = soil-model reference wheel; higher grip scales thrust up to 1.3x.
  A first choice (0.75) made Perseverance stall on 16 deg firm regolith.
- **Planned path through sand capped at 8 deg** (`soft_slope_max_deg`): without it a single steep sand segment ended
  every mission, which no rover team would drive.
- **Rock limit 0.75 D for rocker-bogies on realistic missions.** MuJoCo (plain friction) gives ~0.4 D; the classic
  1.0 D assumes grouser grip on edges. MuJoCo rocker-bogie geometry is approximate (pivot positions guessed).
- **A vs B on tough missions** (`runs/summaries/headline_all_missions.json`): at 166 sims the closed loop is
  better calibrated on 9/9 mission-seeds and has higher true score on 6/9; at 566 sims 4/9. Naive winners still never
  fail outright on any mission - the compatibility filter plus surrogate's failure-mode head keep search inside
  the finishing region. The collapse is in score, not survival.

## 2026-12-20 — Generalization and data: what did not work as hoped

- **Smart sampling is not free.** At equal size (5k designs), uncertainty/boundary/failure-targeted sampling improved boundary accuracy slightly but raised error on typical designs (MAE 0.114 → 0.136). For the graph network it made no difference. Volume (660k simulations) was the bigger lever.
- **Tip-over never happens.** Zero tip-over outcomes in 660k simulations: the slope caps keep every route inside static tip margins. No model can learn this mode; a mission with steep cross-slopes is needed.
- **Uncertainty is under-calibrated.** 2σ coverage is 0.54–0.75 for the MLP ensemble and 0.71–0.81 for the graph ensemble (target 0.95).
- **Two new missions are easier than intended.** Lunar south pole and Europa: 45–49% of random valid designs succeed, because compatibility rules already remove the solar designs and the RTG designs that remain are heavy, warm and shielded.
- **Estimated thermal and radiation numbers.** Convection multipliers, the hot-case factor and RTG heat coupling are engineering estimates; flown rovers sit within ~7 °C of the Atacama overheat limit, so small changes flip outcomes. Europa's dose rate is order-of-magnitude.
- **GPU path unverified.** All accelerated code runs on CPU here; CUDA results are untested.
