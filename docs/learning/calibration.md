# Calibrated uncertainty: conformal intervals and temperature scaling

Code: `src/rover_sim/ml/calibration.py` · tests: `tests/test_calibration.py` ·
evaluation: `scripts/ml/calibration_eval.py` → `runs/summaries/calibration.{json,png}`

## The problem

Both surrogates (the MLP ensemble in `surrogate.py` and the graph network in `gnn.py`) report an
uncertainty: the spread `σ` of their five members' predictions. The quick reading "the true score is
within mean ± 2σ about 95 % of the time" is **wrong here**. On held-out designs from corpus c1 the
2σ band covered only **49.5 %** of true scores (MLP), and **51–66 %** for the GNN. Ensembles of
networks trained on the same data agree with each other more than they agree with reality, so σ is
a useful *ranking* signal but a poor *probability*.

## Split conformal prediction (the fix for score intervals)

You need three disjoint sets of designs: **train**, **calibration** and **test**. We split by design
hash (`datagen.split_by_hash`), so all terrain seeds of one design land in the same split.

1. Train the ensemble on the training set as usual.
2. On the calibration set, compute a *nonconformity score* per row: how wrong was the model?
   * plain split conformal: `s_i = |y_i − μ_i|`
   * normalized ("CQR-style") conformal: `s_i = |y_i − μ_i| / (σ_i + ε)`, so the error is measured in units of the
     ensemble's own spread
3. Sort the n scores and take `q` = the ⌈(n+1)(1−α)⌉-th smallest.
4. For a new design the interval is `μ ± q` (split) or `μ ± q·(σ + ε)` (normalized).

**Guarantee:** if the calibration rows and the new row are *exchangeable* (drawn the same way), then
P(y ∈ interval) ≥ 1 − α. That holds for any model and with no distribution assumptions. The only
assumption is exchangeability, and that is the one that breaks under distribution shift (see below).

Normalized conformal keeps the guarantee but makes intervals narrow where the members agree and
wide where they do not, so σ is still used, but only as a *relative* scale.

**Mondrian conformal:** one quantile per group (here, per mission). Coverage then holds *within each
mission* instead of only on average over missions. A group never seen in calibration falls back to the
pooled quantile.

## Temperature scaling (the fix for failure-mode probabilities)

The mode head outputs a probability over the 11 failure modes. Temperature scaling (Guo et al.
2017) fits one number T on the calibration set by minimising negative log-likelihood and then uses
`p ← softmax(log p / T)`. T > 1 softens over-confident probabilities and T < 1 sharpens them.
It never changes which mode is predicted, so accuracy is unchanged.

**ECE (expected calibration error):** bin the predictions by confidence (top-class probability),
and in each bin compare the mean confidence with the accuracy. ECE is the size-weighted mean gap.
A value of 0 means that "80 % sure" is right 80 % of the time.

## How to use it

```python
ens = Ensemble.fit(train, cfg)
ens.calibrate(calib.X, calib.score, calib.mode, kind="normalized")  # or kind="split"
p = ens.predict(X)  # mode_probs are now temperature-scaled (raw in p.mode_probs_raw)
lo, hi = p.interval(alpha=0.05)  # 95 % conformal interval, clipped to [0, 1]
lb = p.lower(alpha=0.1)  # pessimistic bound used for acquisition / guidance
ens.save(path)  # writes calibration.json next to the weights; load() restores it
```

`GraphEnsemble.calibrate(designs, mission, y_score, y_mode)` works the same way. An uncalibrated
`Prediction.interval` falls back to the Gaussian band μ ± z·σ.

Calibrated bounds are wired into search:
* closed loop: `ExperimentConfig(acquisition="conformal", alpha=0.1)` makes Run B fit each round on 80 % of
  its data (by hash), calibrate on the other 20 %, and run the GA on the conformal lower bound instead of
  `mean − κσ`;
* generative design: `SurrogateGuidance(ens, cat, alpha=0.1)` ranks cVAE samples, and `latent_search`
  optimises z, both on the lower bound (see `generative.md`).

## Results (corpus c1, `runs/summaries/calibration.json`)

Setup: MLP ensemble (5 members) trained on 54 000 rows from 9 missions, calibrated on 13 500 rows,
tested on 2 000 rows per mission. The target is the per-seed simulated score. GNN: one model per
mission (3 000 training rows). Two missions (titan_dunes_v1, earth_atacama_analog_v1) are never
trained or calibrated on.

| model / set | 2σ coverage | split conformal 95 % | normalized 95 % | width 2σ → normalized |
|---|---|---|---|---|
| MLP, pooled over 9 missions | 0.495 | **0.951** | **0.947** | 0.22 → 0.56 |
| MLP, Mondrian (per mission) | — | — | 0.942–0.959 in every mission | 0.56 |
| GNN mars_jezero_delta | 0.509 | 0.954 | 0.970 | 0.36 → 0.67 |
| GNN lunar_south_pole | 0.598 | 0.962 | 0.966 | 0.31 → 0.68 |
| GNN europa_ice | 0.656 | 0.949 | 0.946 | 0.20 → 0.44 |

* With pooled calibration, per-mission coverage ranges from 0.90 (jezero) to 0.99 (lunar daylight).
  Mondrian calibration evens that out to 0.94–0.96 in every mission.
* Normalized intervals are 18 % narrower than split ones at the same coverage (0.56 vs 0.69), so σ does
  carry information about *where* the model is wrong.
* The intervals are **wide** (about 0.5 of the [0, 1] score range). That is the honest answer: per-seed
  scores are bimodal (a design either finishes at about 0.9 or fails early near 0), and a regression
  head cannot tell which side a borderline design falls on. A 2σ band that looked tight was tight
  because it was wrong half the time.
* Failure modes: the MLP's mode probabilities were already well calibrated (ECE **0.005**; fitted T = 0.96;
  after scaling ECE 0.010, i.e. no gain). For the GNN, temperature scaling cut ECE from **0.066 → 0.026**
  (jezero, T = 1.24) and 0.026 → 0.020 (lunar south pole). Europa stayed at 0.019 → 0.021.

### Distribution shift: a mission the model never saw

| held-out mission | 2σ | normalized conformal 95 % (calibrated on other missions) | after re-calibrating on N new sims (target 90 %) |
|---|---|---|---|
| earth_atacama_analog | 0.34 | **0.79** | N=25: 0.89 · N=50: 0.92 · N=100: 0.90 · N=200: 0.89 |
| titan_dunes | 0.29 | **0.68** | N=25: 0.93 · N=50: 0.89 · N=100: 0.90 · N=200: 0.90 |

(mean over 20 random draws of the N rows. The worst draw is 0.72–0.87. Few-shot coverage is
reported at α = 0.1 because 25 points are too few for a stable 95 % quantile.)

* Conformal coverage **is not preserved under shift**: 0.68–0.79 instead of 0.95. It is still far better
  than 2σ (0.29–0.34), but the guarantee does not apply.
* The fix is cheap. Simulate a few dozen designs on the new mission and re-calibrate. No retraining
  is needed, and mean coverage returns to the 0.90 target from N = 25 onward. The spread between
  draws shrinks as N grows.
* Mode probabilities do not transfer to the held-out missions. Mode accuracy there is 0.15 / 0.34 and
  ECE is 0.51–0.58, and temperature scaling cannot fix a classifier that predicts the wrong class.

## Three-seed calibration for mission runs (`runs/summaries/calibration_3seed.json`)

A mission run (`search.run_loop`, the web app's Mission view) scores a design as the **mean over
three terrain seeds** (`seed`, `seed+1`, `seed+2`), but its surrogate intervals had been calibrated
on single-seed scores of four missions. `scripts/ml/calibration_3seed.py` (`ml.seed_calibration`)
recalibrates for the run target:

* 300 designs per mission × 14 missions, each with a base seed `b` drawn from 0–4 and labelled with
  the mean over terrains `b, b+1, b+2`, as the run loop does. Half are seeded random valid designs
  (like a run's start); half are the surrogate beam's top proposals (one to three changes) from
  random starts, ranked by the raw ensemble lower bound so the calibrator does not choose its own rows.
* Split 50/50 by design within each mission; fit on one half, report on the other (2,100 rows), at
  90 %.

| Interval (90 %) | Held-out coverage | Mean width | Random designs | Proposals |
|---|---|---|---|---|
| Before: normalized, single-seed scores, 4 missions | 0.842 | 0.349 | 0.909 | **0.772** |
| Split, pooled | 0.894 | 0.408 | 0.892 | 0.897 |
| Normalized, pooled | 0.915 | 0.471 | 0.958 | 0.871 |
| **Split, Mondrian per mission (deployed)** | **0.904** | **0.383** | 0.887 | 0.921 |
| Normalized, Mondrian per mission | 0.896 | 0.446 | 0.933 | 0.857 |

* **More honest, not tighter.** The old intervals were *too narrow* for this target, not too wide:
  0.84 coverage overall and 0.77 on proposals, the designs the loop actually ranks. The deployed
  split Mondrian calibrator reaches 0.90 overall and 0.92 on proposals with intervals 10 % wider
  (0.383 vs 0.349). The hypothesis that a three-seed mean would make intervals narrower did not
  hold: the surrogate's error (MAE 0.114) is mostly model error, not seed noise.
* **Per mission** the old calibration ranged from 0.55 (Titan dunes) and 0.61 (Mars sandy) to 0.96;
  Mondrian puts 12 of 14 missions at 0.86–0.96 (the other two: Mars global storm 0.85, Mars
  sandy 0.84; with 150 held-out rows per mission, ±0.025 is sampling noise). Intervals got tighter where the model is good (lunar daylight 0.26 → 0.18, steep
  traverse 0.41 → 0.28, Jezero real route 0.37 → 0.31) and wider where it is not. **Titan's interval
  is the whole [0, 1] range** (coverage 0.96, width 1.00): the surrogate does not know Titan, and an
  honest interval says so. On Titan the loop's surrogate ranks by its mean alone.
* **The run loop's own designs** (99 designs from the eight earlier saved runs, chosen with the old
  calibration): before 0.93 coverage at width 0.44; deployed 0.96 at width 0.50.
* Normalized conformal (σ-scaled) is wider here: the ensemble's spread is a poor guide to the
  three-seed error on proposals (0.87 coverage on them pooled).
* **Fine-tuning the score head on three-seed means** (1,050 rows, calibrated on another 1,050) cut
  MAE from 0.114 to 0.107 but widened the calibrated interval (0.397 → 0.427); not deployed.
* Temperature scaling on the worst seed's failure mode: ECE 0.147 raw, 0.064 with the new
  temperature (the old single-seed temperature gave 0.051 on these rows; P(success) is shown, not
  used for decisions).

The server and `scripts/web/seed_runs.py` use the cached calibrator
(`runs/models/studio/calibration3-<surrogate version>.json`); `_Predictor` passes the mission as
the Mondrian group. Without the cache, `iterate.load_models` builds a smaller one (60 designs per
mission). The Design Studio (`scripts/web/export_studio.py`, single-seed scores) keeps the
single-seed calibration (`load_models(target="single")`).

![Three-seed calibration](../../runs/summaries/calibration_3seed.png)

## Limits

* The guarantee is marginal (on average over designs), not per design. Mondrian gives per-group
  coverage but needs at least 30 calibration rows per group (`min_group`).
* Exchangeability fails under distribution shift: new missions, new parts, and the designs an
  optimizer selects. A GA picks exactly the designs where the surrogate is most optimistic, so
  intervals on *selected* designs under-cover even in distribution. That is why every proposal is
  still simulated.
* Calibration costs data: the calibration split is not used for training. In the closed loop that is
  20 % of each round's data.
* Interval width reflects the per-seed noise in the score and the model's error. For the mission
  runs' three-seed mean the model error dominates: recalibrating on three-seed means made the
  intervals honest, not narrower (section above).
* Mission-run proposals are selected by the same model; the calibration rows include beam
  proposals to match, but the loop's later rounds start from better designs than a random start.

## Interview soundbite

"Our ensemble's 2σ band covered only half the true scores. I added split and normalized conformal
prediction on a hash-separated calibration set, which gives 95 % coverage by construction (measured
0.947–0.951), and Mondrian calibration to get 95 % in every mission. Under distribution shift (an
unseen mission) coverage dropped to 0.68–0.79. Re-calibrating on 25–50 new simulations brought it
back to the 90 % target without retraining. Temperature scaling cut the GNN's failure-mode ECE from
0.066 to 0.026."
