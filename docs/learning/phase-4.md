# Phase 4: Surrogate, search, and the headline experiment

## What we built

- `dataset.py` simulates thousands of valid random designs and encodes them into vectors: one-hot parts, knobs and mission features.
- `surrogate.py` is a PyTorch ensemble of 5 bootstrap MLPs. Each predicts the score, the margins and the failure mode. Where the members disagree, that disagreement is the uncertainty.
- `search.py` is a genetic algorithm over part combinations and knobs. Every child is repaired back to compatibility by swapping out the part that broke a rule.
- `experiments.py` runs the headline comparison at equal simulator budget:
  - **Run A** trains once on random data and trusts the surrogate.
  - **Run B** alternates search, simulator validation and retraining, and penalises uncertainty (mean − κ·std).
- `bo.py` is BoTorch Bayesian optimisation for the two continuous knobs, with the parts fixed.

## Concepts you now own

**Surrogate exploitation (the optimizer's curse).** An optimizer picks the points where the model is most *optimistic*, so it selects for model error. A surrogate can be accurate on average (held-out MAE 0.22) and still systematically wrong exactly where the search goes. In our small-budget runs, Run A's winners were predicted at 0.998 and simulated at 0.905.
*Read:* Smith and Winkler, "The Optimizer's Curse" (2006). *Try:* `scripts/experiments/sweep.py`, then compare the `a_gap` values.

**Ensemble disagreement as uncertainty.** Bootstrap members see different data and agree only where the data constrains them. Penalising the standard deviation (mean − κ·std, a lower confidence bound) steers search toward regions the model actually knows. The OOD test checks that disagreement is higher on compatibility-violating designs, which the model has never seen.
*Read:* Lakshminarayanan et al., "Deep Ensembles" (2017).

**Closed-loop (active) optimisation.** Spend real simulations on the candidates the search likes most, add them to the training data, and retrain. The model then gets corrected exactly where it was optimistic. Run B's gap on its winners fell to 0.013.

**Where each optimizer fits.** The GA handles the combinatorial part choice: 10 slots with about 20 options each, where each slot is a categorical choice. BO with a Gaussian process (GP) suits a few continuous knobs and an expensive black box. Running BO over the one-hot part space would be wasteful.

## Decisions and trade-offs

- **Score v2 adds mass.** Under v1, every finisher scored about 0.99, so there was nothing for the search to exploit. The headline came out null, and that result is kept in `runs/summaries/*scorev1*`. Mass is the real trade in rover design, and adding it gave the score range.
- **Equal simulator budgets** for A and B, counting training data, validation and the final top-k check. Any other comparison would be unfair to A.
- **Ran a budget sweep instead of picking one budget.** The effect is real at 166 sims and gone at 566 (see BLOCKERS.md). Showing both is the honest story: closed loops matter most when simulations are scarce, which is the expensive real-world case.
- **Repair over rejection in the GA.** Random crossover of compatible parents is usually incompatible. Repairing children keeps the population diverse.

## Check yourself

1. The surrogate's held-out MAE is fine, yet Run A's winners are 0.09 worse than predicted. How can both be true?
2. Why does the advantage of the closed loop shrink as the random-data budget grows?
3. When would you use BoTorch rather than the GA, and why not use it for part selection?

## Where it can break

- The surrogate output is a sigmoid, so predictions saturate at 1.0. Run A's winners all sit at about 0.998, and the ranking among them is effectively arbitrary.
- κ is fixed at 1.5 and untuned. Rounds and per-round batch sizes are set by hand.
- Only 3 seeds per budget. The small-budget effect is consistent, but its size is not well estimated.
- The naive winners never fail outright, because the compatibility filter keeps search inside the region of designs that finish.
