# Phase 5: Self-learning

## What we built

- `experience.py` keeps an append-only SQLite log of every simulation. It stores the design, mission, terrain kind and seed, the outcome, and the catalog and score versions. Triggers make UPDATE and DELETE fail, and a repeated identical experience is deduplicated.
- **Credit stats** give per-part and per-pair success rates and mean margins, sliced by terrain kind. `credit_report` prints the best and worst parts per slot.
- `learning.py` provides:
  - **Warm start:** sample parts weighted by smoothed success rate learned on *other* terrains.
  - **Active learning:** query where predicted score + β·std is highest, then retrain.
- `mars_sandy_v1` is a held-out terrain, never in the log before it is evaluated. `scripts/experiments/transfer.py` measures warm start against cold start on it.

## Concepts you now own

**Credit assignment.** A mission outcome belongs to the whole design. Credit stats spread it across the parts that were present. This is a crude marginal: a part that is always paired with a great RTG looks good too, which is why there are pair stats. Smoothing toward the slot average (a Beta prior) stops a part seen once with one success from scoring 100%.
*Try:* compare `credit_report(rows, cat, "rocky")` with `"sandy"` once sandy data is logged.

**Active learning.** Simulations are the budget, so spend them where the model is unsure *and* the design is promising. The test checks that the queried region's ensemble standard deviation drops after retraining. That is the whole point: uncertainty is consumed where it was.
*Read:* Settles, "Active Learning Literature Survey", §3 (uncertainty sampling).

**Distribution shift across terrains.** Rocky-terrain statistics reflect rocky-terrain failures: rock blocks and stalls. Sandy terrain has fewer rocks but more slip and a longer route. Transfer helps where failure causes are shared (energy and cold soak are terrain-independent) and can mislead where they are not. Excluding the target terrain kind from the stats is what makes "held out" mean something.

## Decisions and trade-offs

- **Append-only log with versions in the unique key.** Changing the score or the catalog creates new experiences instead of silently overwriting old ones. Old rows stay interpretable.
- **Leakage guard at the query level** (`learned_rows` excludes both the target mission and its terrain kind). The test inserts sandy records and checks they never reach sandy proposals.
- **Warm start biases sampling instead of copying past winners.** Sampled designs are still repaired to compatibility, and random diversity remains.

## Result (honest)

On held-out sandy terrain over 5 seeds, the warm population's mean score is 0.669 against 0.535 cold, better on every seed. But both reach a 0.9 design at generation 0, and the final best is equal (0.976 against 0.977). Experience means fewer simulations wasted on bad designs, not faster convergence (BLOCKERS.md).

## Check yourself

1. Why must the target terrain be excluded from the stats when measuring warm start?
2. What does a part's high success rate *not* tell you, and how do pair stats help?
3. In active learning, why use mean + β·std and not std alone?

## Where it can break

- Credit is marginal, not causal. Confounded parts get credit they did not earn.
- There are only two Mars terrains. Shift to a different body (lunar) would be larger and is untested.
- The threshold of 0.9 for "good design" turned out too easy to separate the two arms.
- The SQLite log grows without bound and there is no compaction yet.
